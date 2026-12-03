"""
Selvstendig Kvadtre (4x4–32x32) + Intra-prediksjon + Aritmetisk kodek (JQIP v3 / 'JQ3!')
med 3 uavhengige, kombinerbare forbedringer og full 2^3 = 8 faktoriell støtte:

  - A (RDOQ)  : MSE-optimal trellis-kvantisering + eksakt EOB-avkorting i RDO-sløyfen.
  - B (CfL)   : Chroma-from-Luma krysskomponent intra-prediksjon (32 kvantiserte alpha).
  - C (CABAC) : Enhetlig ren-binær kontekst-adaptiv aritmetisk koder (én bitstrøm).
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

from color_and_dct import (
    downsample_420,
    get_dct_matrices,
    get_dst7_matrices,
    pad_to_multiple,
    rgb_to_ycbcr,
    upsample_420,
    ycbcr_to_rgb,
)
from constants import (
    ALL_BLOCK_SIZES,
    CHROMINANCE_QTABLE,
    LUMINANCE_QTABLE,
    chroma_size_bounds,
    get_zigzag_indices,
    scale_qtable,
)
from entropy import (
    AdaptiveEscapeModel,
    ArithmeticDecoder,
    ArithmeticEncoder,
    BitReader,
    dec_bypass_bit,
    dec_bypass_bits,
    dec_mpm_rem6,
    dec_rice_eg_bypass,
    dec_tree4,
    decode_blocks_baseline_arithmetic,
    enc_bypass_bit,
    enc_bypass_bits,
    enc_mpm_rem6,
    enc_rice_eg_bypass,
    enc_tree4,
    encode_blocks_baseline_arithmetic,
    encode_split_flags,
    estimate_block_bits_batch,
    get_cabac_scan_tables,
    new_cabac_contexts,
)
from predictors import (
    fill_causal_boundary_vec,
    get_linear_predictor_ops,
    get_mpm_candidates,
    mode_to_mpm_symbol,
    mpm_symbol_to_mode,
    predict_block_fast,
)

# =============================================================================
# Binærformat (JQIP v3), CfL-tabell og 2^3 kombinasjonsregister
# =============================================================================

MAGIC_V3 = b"JQ3!"
_HDR_V3_FMT = "<4sHHHHBBBBBBB"  # 19 bytes
_HDR_V3_SIZE = struct.calcsize(_HDR_V3_FMT)

FLAG_RDOQ = 1 << 0   # A
FLAG_CFL = 1 << 1    # B
FLAG_CABAC = 1 << 2  # C

# AV1-stil 32 ikke-null CfL alpha-verdier i [-2.0, +2.0] med steg 0.125
CFL_ALPHA_TABLE: np.ndarray = np.array(
    [k * 0.125 for k in range(-16, 0)] + [k * 0.125 for k in range(1, 17)],
    dtype=np.float64,
)

COMBO_SPECS: tuple[tuple[str, bool, bool, bool], ...] = (
    ("000", False, False, False),
    ("100", True, False, False),
    ("010", False, True, False),
    ("001", False, False, True),
    ("110", True, True, False),
    ("101", True, False, True),
    ("011", False, True, True),
    ("111", True, True, True),
)

COMBO_ORDER: tuple[str, ...] = tuple(spec[0] for spec in COMBO_SPECS)

COMBO_META: dict[str, dict] = {
    "000": {
        "code": "000",
        "short": "Baseline (Arith.)",
        "label": "Baseline (QT+Intra+Arith.)",
        "color": "#525252",
        "marker": "o",
        "linestyle": "-",
    },
    "100": {
        "code": "100",
        "short": "+A (RDOQ)",
        "label": "+A: RDOQ",
        "color": "#d95f02",
        "marker": "s",
        "linestyle": "--",
    },
    "010": {
        "code": "010",
        "short": "+B (CfL)",
        "label": "+B: Chroma-from-Luma (CfL)",
        "color": "#2b8cbe",
        "marker": "^",
        "linestyle": "--",
    },
    "001": {
        "code": "001",
        "short": "+C (CABAC)",
        "label": "+C: Enhetlig CABAC",
        "color": "#1b9e77",
        "marker": "D",
        "linestyle": "--",
    },
    "110": {
        "code": "110",
        "short": "+A+B (RDOQ+CfL)",
        "label": "+A+B: RDOQ + CfL",
        "color": "#7570b3",
        "marker": "v",
        "linestyle": "-.",
    },
    "101": {
        "code": "101",
        "short": "+A+C (RDOQ+CABAC)",
        "label": "+A+C: RDOQ + CABAC",
        "color": "#e7298a",
        "marker": "P",
        "linestyle": "-.",
    },
    "011": {
        "code": "011",
        "short": "+B+C (CfL+CABAC)",
        "label": "+B+C: CfL + CABAC",
        "color": "#66a61e",
        "marker": "X",
        "linestyle": "-.",
    },
    "111": {
        "code": "111",
        "short": "+A+B+C (Alle 3)",
        "label": "+A+B+C: RDOQ + CfL + CABAC",
        "color": "#b2182b",
        "marker": "*",
        "linestyle": "-",
    },
}


class EncodeCancelled(Exception):
    """Kastes når en pågående enkoding avbrytes øyeblikkelig ved bildebytte i GUI."""


def combo_code(use_rdoq: bool, use_cfl: bool, use_cabac: bool) -> str:
    return f"{int(use_rdoq)}{int(use_cfl)}{int(use_cabac)}"


# =============================================================================
# Datastrukturer
# =============================================================================

@dataclass
class QuantizedChannel:
    """Mellomrepresentasjon for én kvantisert kanal (Y, Cb eller Cr)."""

    shape: tuple[int, int]
    min_bs: int
    max_bs: int
    allowed_sizes: tuple[int, ...]
    is_luma: bool
    split_flags: list[int]
    mpm_symbols: list[int]
    cfl_alpha_indices: list[int]  # 0..31 for hver løvblokk med mode == 8
    blocks_by_size: dict[int, np.ndarray]
    recon: np.ndarray
    size_map: np.ndarray
    mode_map: np.ndarray | None
    leaf_records: list[tuple[int, int, int, int]]


@dataclass
class QuantizedImage:
    """Komplett kvantisert bilde for en gitt (use_rdoq, use_cfl)-tilstand."""

    orig_rgb: np.ndarray
    orig_shape: tuple[int, int, int]
    pad_shape: tuple[int, int]
    quality: int
    y_min: int
    y_max: int
    c_min: int
    c_max: int
    use_rdoq: bool
    use_cfl: bool
    y_ch: QuantizedChannel
    cb_ch: QuantizedChannel
    cr_ch: QuantizedChannel
    rgb_enc: np.ndarray
    mse: float
    psnr_db: float
    y_size_area_pct: dict[int, float]
    cfl_block_count: int
    chroma_block_count: int
    zero_block_count: int
    total_block_count: int


@dataclass
class StreamBreakdown:
    """Eksakt byte-regnskap for én ferdig kodet JQ3!-bitstrøm."""

    combo: str
    header_bytes: int
    split_bytes: float
    mode_cfl_bytes: float
    coeff_bytes: float
    total_bytes: int
    encode_ms: float
    decode_ms: float
    cfl_block_pct: float
    zero_block_pct: float


@dataclass
class CompressionResult:
    """Komplett resultat for én av de 8 kombinasjonene."""

    combo: str
    use_rdoq: bool
    use_cfl: bool
    use_cabac: bool
    quality: int
    min_block_size: int
    max_block_size: int
    original_shape: tuple[int, int, int]
    payload: bytes
    reconstructed: np.ndarray
    total_bytes: int
    total_bits: int
    bpp: float
    compression_ratio: float
    psnr_db: float
    mse: float
    roundtrip_verified: bool
    breakdown: StreamBreakdown
    cfl_block_count: int
    chroma_block_count: int
    zero_block_count: int
    total_block_count: int
    y_size_area_pct: dict[int, float]
    cb_mode_map: np.ndarray | None = None
    cr_mode_map: np.ndarray | None = None


# =============================================================================
# Hjelpefunksjoner: sammenslått invers matrise, metrikk, BD-Rate, Yates-kontrast
# =============================================================================

@lru_cache(maxsize=64)
def _get_fused_inv_mat(n: int, quality: int, is_luma: bool, use_dst: bool) -> np.ndarray:
    """Sammenslått (L, L)-matrise for n <= 8: dekvantisering + un-zigzag + 2D invers transform."""
    base_q8 = LUMINANCE_QTABLE if is_luma else CHROMINANCE_QTABLE
    qn = scale_qtable(base_q8, quality, block_size=n)
    zz_idx, inv_zz_idx = get_zigzag_indices(n)
    q_zz = qn.ravel()[zz_idx]
    m_tr, mt_tr = get_dst7_matrices(n) if (use_dst and n == 4) else get_dct_matrices(n)
    L = n * n
    eye_2d = np.diag(q_zz)[:, inv_zz_idx].reshape(L, n, n)
    return np.ascontiguousarray(((mt_tr @ eye_2d) @ m_tr).reshape(L, L).T)


def compute_metrics(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


def compute_bd_rate(
    ref_bpps: list[float],
    ref_psnrs: list[float],
    test_bpps: list[float],
    test_psnrs: list[float],
) -> float:
    """
    Bjøntegaard Delta Rate (BD-Rate, %): gjennomsnittlig prosentvis bitrate-endring
    ved identisk PSNR over overlappende kvalitetsintervall (negativ = bedre).
    """
    r_pts = sorted(
        [(p, b) for b, p in zip(ref_bpps, ref_psnrs) if np.isfinite(p) and b > 0],
        key=lambda x: x[0],
    )
    t_pts = sorted(
        [(p, b) for b, p in zip(test_bpps, test_psnrs) if np.isfinite(p) and b > 0],
        key=lambda x: x[0],
    )
    if len(r_pts) < 2 or len(t_pts) < 2:
        return 0.0

    trapz = getattr(np, "trapezoid", None) or np.trapz
    if len(r_pts) == len(t_pts) and all(abs(a[0] - b[0]) < 1e-6 for a, b in zip(r_pts, t_pts)):
        ps = np.array([x[0] for x in r_pts], dtype=np.float64)
        log_ratio = np.log(
            np.array([x[1] for x in t_pts], dtype=np.float64)
            / np.array([x[1] for x in r_pts], dtype=np.float64)
        )
        span = ps[-1] - ps[0]
        if span <= 1e-9:
            return float((np.exp(np.mean(log_ratio)) - 1.0) * 100.0)
        avg_diff = float(trapz(log_ratio, ps) / span)
        return float((np.exp(avg_diff) - 1.0) * 100.0)

    def _dedup(pts):
        out_p, out_l = [], []
        for p, b in pts:
            if out_p and abs(p - out_p[-1]) < 1e-6:
                out_l[-1] = 0.5 * (out_l[-1] + np.log(b))
            else:
                out_p.append(p)
                out_l.append(np.log(b))
        return np.array(out_p, dtype=np.float64), np.array(out_l, dtype=np.float64)

    rp, rl = _dedup(r_pts)
    tp, tl = _dedup(t_pts)
    lo = max(rp[0], tp[0])
    hi = min(rp[-1], tp[-1])
    if hi <= lo + 1e-6:
        return float("nan")

    deg_r = min(3, len(rp) - 1)
    deg_t = min(3, len(tp) - 1)
    pr = np.polyfit(rp, rl, deg_r)
    pt = np.polyfit(tp, tl, deg_t)
    grid = np.linspace(lo, hi, 400)
    avg_diff = float(trapz(np.polyval(pt, grid) - np.polyval(pr, grid), grid) / (hi - lo))
    return float((np.exp(avg_diff) - 1.0) * 100.0)


def compute_factorial_effects(metric_by_combo: dict[str, float]) -> dict[str, float]:
    """Eksakt 2^3 faktoriell analyse (Yates-kontraster) på BD-Rate (%) mot 000."""
    y = metric_by_combo
    eff_a = 0.25 * ((y["100"] - y["000"]) + (y["110"] - y["010"]) + (y["101"] - y["001"]) + (y["111"] - y["011"]))
    eff_b = 0.25 * ((y["010"] - y["000"]) + (y["110"] - y["100"]) + (y["011"] - y["001"]) + (y["111"] - y["101"]))
    eff_c = 0.25 * ((y["001"] - y["000"]) + (y["101"] - y["100"]) + (y["011"] - y["010"]) + (y["111"] - y["110"]))
    int_ab = 0.25 * (((y["110"] - y["010"]) + (y["111"] - y["011"])) - ((y["100"] - y["000"]) + (y["101"] - y["001"])))
    int_ac = 0.25 * (((y["101"] - y["001"]) + (y["111"] - y["011"])) - ((y["100"] - y["000"]) + (y["110"] - y["010"])))
    int_bc = 0.25 * (((y["011"] - y["001"]) + (y["111"] - y["101"])) - ((y["010"] - y["000"]) + (y["110"] - y["100"])))
    int_abc = 0.25 * (((y["111"] - y["011"]) - (y["101"] - y["001"])) - ((y["110"] - y["010"]) - (y["100"] - y["000"])))
    return {
        "A (RDOQ)": float(eff_a),
        "B (CfL)": float(eff_b),
        "C (CABAC)": float(eff_c),
        "A×B": float(int_ab),
        "A×C": float(int_ac),
        "B×C": float(int_bc),
        "A×B×C": float(int_abc),
    }


def compute_multiplicative_synergy(bd_by_combo: dict[str, float]) -> dict[str, dict[str, float]]:
    """Sammenligner observert kombinert BD-Rate mot rent uavhengig multiplikativt produkt."""
    r = lambda code: 1.0 + bd_by_combo[code] / 100.0
    pairs = {
        "A+B (110)": (bd_by_combo["110"], (r("100") * r("010") - 1.0) * 100.0),
        "A+C (101)": (bd_by_combo["101"], (r("100") * r("001") - 1.0) * 100.0),
        "B+C (011)": (bd_by_combo["011"], (r("010") * r("001") - 1.0) * 100.0),
        "A+B+C (111)": (bd_by_combo["111"], (r("100") * r("010") * r("001") - 1.0) * 100.0),
    }
    return {
        k: {
            "observed_pct": round(obs, 3),
            "expected_indep_pct": round(exp, 3),
            "synergy_pct": round(obs - exp, 3),  # negativ = bedre enn uavhengig (synergi)
        }
        for k, (obs, exp) in pairs.items()
    }


# =============================================================================
# Forbedring A: MSE-optimal RDOQ (trellis-nivåvelging + eksakt EOB-avkorting)
# =============================================================================

_AC_RATE_LUT = np.zeros(16385, dtype=np.float64)
_AC_RATE_LUT[1:] = 2.50 + 1.65 * (np.floor(np.log2(np.arange(1, 16385))).astype(np.int32) + 1)


def rdoq_quantize_batch(
    t_all: np.ndarray,
    q_zz: np.ndarray,
    q_inv_zz: np.ndarray,
    lam_rdoq: float,
) -> np.ndarray:
    """Vektorisert Parseval-MSE RDOQ over (M, L) transformkoeffisienter med EOB-avkorting."""
    M, L = t_all.shape
    abs_t = np.abs(t_all)
    scaled = abs_t * q_inv_zz[None, :]
    q_lo = np.floor(scaled).astype(np.int32)
    q_hi = q_lo + 1
    q_lo_c = np.minimum(q_lo, 16383)
    q_hi_c = np.minimum(q_hi, 16383)

    d0 = t_all * t_all
    d_lo = (abs_t - q_lo_c * q_zz[None, :]) ** 2
    d_hi = (abs_t - q_hi_c * q_zz[None, :]) ** 2

    r_hi = _AC_RATE_LUT[q_hi_c]
    r_lo = _AC_RATE_LUT[q_lo_c]
    j_hi = d_hi + lam_rdoq * r_hi
    j_lo = np.where(q_lo_c > 0, d_lo + lam_rdoq * r_lo, np.inf)

    use_hi = j_hi < j_lo
    cand_q = np.where(use_hi, q_hi_c, q_lo_c)
    cand_j = np.where(use_hi, j_hi, j_lo)

    j_zero_int = d0 + lam_rdoq * 0.45
    keep_nz = cand_j < j_zero_int
    q_inner = np.where(keep_nz, cand_q, 0)
    j_inner = np.where(keep_nz, cand_j, j_zero_int)

    delta_int = j_inner[:, 1:] - d0[:, 1:]
    delta_cand = cand_j[:, 1:] - d0[:, 1:]
    pref = np.cumsum(delta_int, axis=1)

    costs_k = np.zeros((M, L), dtype=np.float64)
    costs_k[:, 1] = delta_cand[:, 0]
    if L > 2:
        costs_k[:, 2:] = pref[:, :-1] + delta_cand[:, 1:]

    best_k = np.argmin(costs_k, axis=1)
    out = np.zeros((M, L), dtype=np.int32)
    out[:, 0] = np.clip(np.rint(t_all[:, 0] * q_inv_zz[0]), -32767, 32767).astype(np.int32)

    idx_col = np.arange(L)[None, :]
    mask_lt = (idx_col >= 1) & (idx_col < best_k[:, None])
    out[mask_lt] = q_inner[mask_lt]

    has_ac = best_k > 0
    if np.any(has_ac):
        rows_m = np.arange(M)[has_ac]
        bk = best_k[has_ac]
        out[rows_m, bk] = cand_q[rows_m, bk]

    ac_neg = t_all[:, 1:] < 0
    out[:, 1:] = np.where(ac_neg, -out[:, 1:], out[:, 1:])
    return out


# =============================================================================
# Forbedring B: Chroma-from-Luma (CfL) hjelper
# =============================================================================

def quantize_cfl_alpha(alpha_opt: float) -> int:
    """Kvantiserer alpha_opt til nærmeste ikke-null indeks i CFL_ALPHA_TABLE (0..31), eller -1."""
    if abs(alpha_opt) < 0.0625:
        return -1
    step_k = int(np.clip(round(alpha_opt * 8.0), -16, 16))
    if step_k == 0:
        return -1
    return (step_k + 16) if step_k < 0 else (step_k + 15)


# =============================================================================
# Lukket-sløyfe kvadtre + intra-prediksjon (+ valgfri RDOQ og CfL)
# =============================================================================

def _quantize_channel(
    channel: np.ndarray,
    base_q8: np.ndarray,
    quality: int,
    min_bs: int,
    max_bs: int,
    is_luma: bool,
    use_rdoq: bool = False,
    y_recon_sub: np.ndarray | None = None,
    need_maps: bool = False,
    cancel_event=None,
) -> QuantizedChannel:
    h, w = channel.shape
    allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
    q8 = scale_qtable(base_q8, quality, block_size=8)
    base_lambda = 0.134 * (float(np.mean(q8[:4, :4])) ** 2)
    lam_rdoq = 0.15 * (float(q8[0, 0]) ** 2)
    min_leaf_cost = 5.95 * base_lambda

    pre = {}
    for n in allowed_sizes:
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        use_dst = is_luma and (n == 4)
        m_tr, mt_tr = get_dst7_matrices(n) if use_dst else get_dct_matrices(n)
        zz_idx, inv_zz_idx = get_zigzag_indices(n)
        qn = scale_qtable(base_q8, quality, block_size=n)
        q_zz = np.ascontiguousarray(qn.ravel()[zz_idx])
        q_inv_zz = np.ascontiguousarray(1.0 / q_zz)
        p_flat, tp_mat, t_ones_zz = get_linear_predictor_ops(n, use_dst)
        inv_mat = _get_fused_inv_mat(n, quality, is_luma, use_dst) if n <= 8 else None

        bh, bw = h // n, w // n
        blks = channel.reshape(bh, n, bw, n).swapaxes(1, 2)
        x_t = (m_tr @ blks) @ mt_tr
        x_t_zz = np.ascontiguousarray(x_t.reshape(bh, bw, n * n)[:, :, zz_idx])

        if y_recon_sub is not None:
            y_blks = y_recon_sub.reshape(bh, n, bw, n).swapaxes(1, 2)
            y_ac = np.ascontiguousarray(y_blks - y_blks.mean(axis=(2, 3), keepdims=True))
            yt = (m_tr @ y_ac) @ mt_tr
            yt_zz = np.ascontiguousarray(yt.reshape(bh, bw, n * n)[:, :, zz_idx])
            yt_ac_energy = np.einsum("ijk,ijk->ij", yt_zz[:, :, 1:], yt_zz[:, :, 1:])
        else:
            y_ac = None
            yt_zz = None
            yt_ac_energy = None

        b_buf = np.empty(3 * n + 1, dtype=np.float64)
        pre[n] = (
            q_zz, q_inv_zz, inv_zz_idx, m_tr, mt_tr, p_flat, tp_mat,
            t_ones_zz, inv_mat, x_t_zz, b_buf, y_ac, yt_zz, yt_ac_energy,
        )

    recon = np.zeros((h, w), dtype=np.float64)
    avail = np.zeros((h, w), dtype=bool)
    mode_px = np.full((h, w), -1, dtype=np.int16)
    actual_mode_px = np.full((h, w), -1, dtype=np.int16) if need_maps else None
    size_map = np.zeros((h, w), dtype=np.uint8)

    leaves_by_size: dict[int, list[np.ndarray]] = {s: [] for s in allowed_sizes}
    leaf_records: list[tuple[int, int, int, int]] = []
    split_flags: list[int] = []
    cfl_alpha_indices: list[int] = []

    def _solve_node(r: int, c: int, n: int, budget: float):
        (
            q_zz, q_inv_zz, inv_zz_idx, m_tr, mt_tr, p_flat, tp_mat,
            t_ones_zz, inv_mat, x_t_zz, b_buf, y_ac, yt_zz, yt_ac_energy,
        ) = pre[n]
        has_top, has_left = fill_causal_boundary_vec(recon, avail, r, c, n, w, b_buf)
        by, bx = r // n, c // n
        x_zz = x_t_zz[by, bx]
        L = n * n
        t_all = x_zz[None, :] - (tp_mat @ b_buf).reshape(8, L)

        dc_override = None
        if not (has_top and has_left):
            if has_top:
                dc_override = float(b_buf[n + 1 : 2 * n + 1].mean())
            elif has_left:
                dc_override = float(b_buf[:n].mean())
            else:
                dc_override = 128.0
            t_all[0] = x_zz - dc_override * t_ones_zz

        if use_rdoq:
            q_all = rdoq_quantize_batch(t_all, q_zz, q_inv_zz, lam_rdoq)
        else:
            q_all = np.rint(t_all * q_inv_zz[None, :]).astype(np.int32)

        diff = t_all - q_all * q_zz[None, :]
        distortions = np.einsum("ij,ij->i", diff, diff)
        rates = estimate_block_bits_batch(q_all)

        m_top = int(mode_px[r - 1, c]) if (r > 0 and avail[r - 1, c]) else -1
        m_left = int(mode_px[r, c - 1]) if (c > 0 and avail[r, c - 1]) else -1
        if m_left >= 0:
            mpm0 = m_left
            mpm1 = m_top if (m_top >= 0 and m_top != mpm0) else (3 if mpm0 != 3 else 0)
        elif m_top >= 0:
            mpm0 = m_top
            mpm1 = 3 if mpm0 != 3 else 0
        else:
            mpm0, mpm1 = 3, 0

        costs = distortions + base_lambda * (rates + 3.55)
        costs[mpm0] -= base_lambda * 2.20
        costs[mpm1] -= base_lambda * 1.30

        best_mode = int(costs.argmin())
        single_cost = float(costs[best_mode])
        best_zz = q_all[best_mode]
        alpha_out = -1

        cfl_pred_arr = None
        if y_ac is not None:
            y_en = float(yt_ac_energy[by, bx])
            if y_en > 4.0:
                yt_vec = yt_zz[by, bx]
                if dc_override is not None:
                    dc_val_pred = dc_override
                else:
                    dc_val_pred = float(0.5 * (b_buf[:n].mean() + b_buf[n + 1 : 2 * n + 1].mean()))
                t_dc_res = x_zz - dc_val_pred * t_ones_zz
                alpha_opt = float(np.dot(t_dc_res[1:], yt_vec[1:]) / y_en)
                a_idx = quantize_cfl_alpha(alpha_opt)
                if a_idx >= 0:
                    alpha_q = float(CFL_ALPHA_TABLE[a_idx])
                    t_cfl = (t_dc_res - alpha_q * yt_vec)[None, :]
                    if use_rdoq:
                        q_cfl = rdoq_quantize_batch(t_cfl, q_zz, q_inv_zz, lam_rdoq)
                    else:
                        q_cfl = np.rint(t_cfl * q_inv_zz[None, :]).astype(np.int32)
                    diff_c = t_cfl - q_cfl * q_zz[None, :]
                    dist_c = float(np.einsum("ij,ij->i", diff_c, diff_c)[0])
                    rate_c = float(estimate_block_bits_batch(q_cfl)[0])
                    cfl_cost = dist_c + base_lambda * (rate_c + 7.5)
                    if cfl_cost < single_cost:
                        best_mode = 8
                        single_cost = cfl_cost
                        best_zz = q_cfl[0]
                        alpha_out = a_idx
                        cfl_pred_arr = dc_val_pred + alpha_q * y_ac[by, bx]

        if best_mode == 8:
            pred_best = cfl_pred_arr
        elif best_mode == 0 and dc_override is not None:
            pred_best = dc_override
        else:
            pred_best = (p_flat[best_mode] @ b_buf).reshape(n, n)

        if not best_zz.any():
            single_rec = np.clip(pred_best, 0.0, 255.0)
        elif inv_mat is not None:
            spatial = (inv_mat @ best_zz.astype(np.float64)).reshape(n, n)
            single_rec = np.clip(pred_best + spatial, 0.0, 255.0)
        else:
            deq_2d = (best_zz * q_zz)[inv_zz_idx].reshape(n, n)
            single_rec = np.clip(pred_best + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)

        mode_for_mpm = 0 if best_mode == 8 else best_mode

        def _commit_leaf():
            recon[r : r + n, c : c + n] = single_rec
            avail[r : r + n, c : c + n] = True
            mode_px[r : r + n, c : c + n] = mode_for_mpm
            if actual_mode_px is not None:
                actual_mode_px[r : r + n, c : c + n] = best_mode

        if n == min_bs:
            _commit_leaf()
            return single_cost, [], [(r, c, n, best_mode, best_zz, alpha_out)]

        keep_cost = single_cost + base_lambda
        split_limit = keep_cost if keep_cost < budget else budget

        if 4.0 * min_leaf_cost + base_lambda >= split_limit:
            _commit_leaf()
            return keep_cost, [0], [(r, c, n, best_mode, best_zz, alpha_out)]

        half = n // 2
        rem = split_limit - base_lambda
        c00, f00, l00 = _solve_node(r, c, half, rem - 3.0 * min_leaf_cost)
        if c00 + 3.0 * min_leaf_cost >= rem:
            _commit_leaf()
            return keep_cost, [0], [(r, c, n, best_mode, best_zz, alpha_out)]

        c01, f01, l01 = _solve_node(r, c + half, half, rem - c00 - 2.0 * min_leaf_cost)
        if c00 + c01 + 2.0 * min_leaf_cost >= rem:
            _commit_leaf()
            return keep_cost, [0], [(r, c, n, best_mode, best_zz, alpha_out)]

        c10, f10, l10 = _solve_node(r + half, c, half, rem - c00 - c01 - min_leaf_cost)
        if c00 + c01 + c10 + min_leaf_cost >= rem:
            _commit_leaf()
            return keep_cost, [0], [(r, c, n, best_mode, best_zz, alpha_out)]

        c11, f11, l11 = _solve_node(r + half, c + half, half, rem - c00 - c01 - c10)
        split_cost = c00 + c01 + c10 + c11 + base_lambda

        if keep_cost <= split_cost:
            _commit_leaf()
            return keep_cost, [0], [(r, c, n, best_mode, best_zz, alpha_out)]

        return split_cost, [1] + f00 + f01 + f10 + f11, l00 + l01 + l10 + l11

    inf = float("inf")
    for r in range(0, h, max_bs):
        if cancel_event is not None and cancel_event.is_set():
            raise EncodeCancelled()
        for c in range(0, w, max_bs):
            _, nf, nl = _solve_node(r, c, max_bs, inf)
            split_flags.extend(nf)
            for lr, lc, lsz, lmode, lzz, aidx in nl:
                size_map[lr : lr + lsz, lc : lc + lsz] = lsz
                leaves_by_size[lsz].append(lzz)
                leaf_records.append((lr, lc, lsz, lmode))
                if lmode == 8:
                    cfl_alpha_indices.append(aidx)

    mpm_avail = np.zeros((h, w), dtype=bool)
    mpm_mode_px = np.full((h, w), -1, dtype=np.int16)
    mpm_symbols: list[int] = []
    for lr, lc, lsz, lmode in leaf_records:
        mpm0, mpm1 = get_mpm_candidates(mpm_mode_px, mpm_avail, lr, lc)
        if lmode == 8:
            mpm_symbols.append(8)
            mpm_mode_px[lr : lr + lsz, lc : lc + lsz] = 0
        else:
            mpm_symbols.append(mode_to_mpm_symbol(lmode, mpm0, mpm1))
            mpm_mode_px[lr : lr + lsz, lc : lc + lsz] = lmode
        mpm_avail[lr : lr + lsz, lc : lc + lsz] = True

    blocks_by_size: dict[int, np.ndarray] = {
        s: (np.stack(leaves_by_size[s], axis=0) if leaves_by_size[s] else np.zeros((0, s * s), dtype=np.int32))
        for s in allowed_sizes
    }

    return QuantizedChannel(
        shape=(h, w),
        min_bs=min_bs,
        max_bs=max_bs,
        allowed_sizes=allowed_sizes,
        is_luma=is_luma,
        split_flags=split_flags,
        mpm_symbols=mpm_symbols,
        cfl_alpha_indices=cfl_alpha_indices,
        blocks_by_size=blocks_by_size,
        recon=recon,
        size_map=size_map,
        mode_map=(actual_mode_px.astype(np.uint8) if actual_mode_px is not None else mode_px.astype(np.uint8)),
        leaf_records=leaf_records,
    )


def extract_quantized_image(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    use_rdoq: bool = False,
    use_cfl: bool = False,
    need_maps: bool = False,
    cancel_event=None,
) -> QuantizedImage:
    """Kjører YCbCr + 4:2:0 + kvadtre + intra (+ valgfri RDOQ og CfL)."""
    y_min, y_max = int(min_block_size), int(max_block_size)
    if y_min not in ALL_BLOCK_SIZES or y_max not in ALL_BLOCK_SIZES or y_min > y_max:
        raise ValueError(f"Ugyldig blokkstørrelsesintervall: {y_min}..{y_max}")

    c_min, c_max = chroma_size_bounds(y_min, y_max)
    pad_mult = max(y_max, 2 * c_max)

    orig_h, orig_w = rgb.shape[:2]
    padded = pad_to_multiple(rgb, pad_mult)
    pad_h, pad_w = padded.shape[:2]

    y, cb, cr = rgb_to_ycbcr(padded)
    cb_sub = downsample_420(cb)
    cr_sub = downsample_420(cr)

    y_ch = _quantize_channel(
        y, LUMINANCE_QTABLE, quality, y_min, y_max,
        is_luma=True, use_rdoq=use_rdoq, y_recon_sub=None, need_maps=need_maps, cancel_event=cancel_event,
    )
    y_rec_sub = downsample_420(y_ch.recon) if use_cfl else None

    cb_ch = _quantize_channel(
        cb_sub, CHROMINANCE_QTABLE, quality, c_min, c_max,
        is_luma=False, use_rdoq=use_rdoq, y_recon_sub=y_rec_sub, need_maps=need_maps, cancel_event=cancel_event,
    )
    cr_ch = _quantize_channel(
        cr_sub, CHROMINANCE_QTABLE, quality, c_min, c_max,
        is_luma=False, use_rdoq=use_rdoq, y_recon_sub=y_rec_sub, need_maps=need_maps, cancel_event=cancel_event,
    )

    rgb_enc = ycbcr_to_rgb(y_ch.recon, upsample_420(cb_ch.recon), upsample_420(cr_ch.recon))[:orig_h, :orig_w]
    mse, psnr = compute_metrics(rgb, rgb_enc)

    cropped_size_map = y_ch.size_map[:orig_h, :orig_w]
    total_px = float(orig_h * orig_w)
    size_area_pct = {s: float(np.sum(cropped_size_map == s) * 100.0 / total_px) for s in ALL_BLOCK_SIZES}

    cfl_cnt = len(cb_ch.cfl_alpha_indices) + len(cr_ch.cfl_alpha_indices)
    chroma_cnt = len(cb_ch.leaf_records) + len(cr_ch.leaf_records)

    zero_cnt = 0
    tot_cnt = 0
    for ch in (y_ch, cb_ch, cr_ch):
        for arr in ch.blocks_by_size.values():
            if len(arr) > 0:
                tot_cnt += len(arr)
                zero_cnt += int(np.sum(~np.any(arr != 0, axis=1)))

    return QuantizedImage(
        orig_rgb=rgb,
        orig_shape=rgb.shape,
        pad_shape=(pad_h, pad_w),
        quality=quality,
        y_min=y_min,
        y_max=y_max,
        c_min=c_min,
        c_max=c_max,
        use_rdoq=use_rdoq,
        use_cfl=use_cfl,
        y_ch=y_ch,
        cb_ch=cb_ch,
        cr_ch=cr_ch,
        rgb_enc=rgb_enc,
        mse=mse,
        psnr_db=psnr,
        y_size_area_pct=size_area_pct,
        cfl_block_count=cfl_cnt,
        chroma_block_count=chroma_cnt,
        zero_block_count=zero_cnt,
        total_block_count=tot_cnt,
    )


# =============================================================================
# Forbedring C: Enhetlig ren-binær CABAC enkoding & dekoding
# =============================================================================

def _encode_cabac_unified(qimg: QuantizedImage) -> tuple[bytes, float, float, float]:
    ac = ArithmeticEncoder()
    ctx_sets = new_cabac_contexts()
    use_cfl = qimg.use_cfl

    split_bytes_acc = 0.0
    mode_bytes_acc = 0.0
    coeff_bytes_acc = 0.0

    for ch in (qimg.y_ch, qimg.cb_ch, qimg.cr_ch):
        ct = ctx_sets[1 if ch.is_luma else 0]
        h, w = ch.shape
        min_bs, max_bs = ch.min_bs, ch.max_bs

        # 1. Kontekstkodede kvadtre-splittflagg
        b0 = ac.current_bits_estimate()
        sz_map = np.zeros((h, w), dtype=np.int16)
        f_idx = 0
        flags = ch.split_flags
        split_ctxs = ct["split"]

        def _walk_enc(r: int, c: int, n: int, depth: int):
            nonlocal f_idx
            if n == min_bs:
                sz_map[r : r + n, c : c + n] = n
                return
            flag = flags[f_idx]
            f_idx += 1
            l_sm = 1 if (c > 0 and sz_map[r, c - 1] > 0 and sz_map[r, c - 1] < n) else 0
            t_sm = 1 if (r > 0 and sz_map[r - 1, c] > 0 and sz_map[r - 1, c] < n) else 0
            split_ctxs[(depth if depth < 2 else 2) * 4 + l_sm + t_sm].encode(ac, flag)
            if flag == 0:
                sz_map[r : r + n, c : c + n] = n
            else:
                half = n // 2
                _walk_enc(r, c, half, depth + 1)
                _walk_enc(r, c + half, half, depth + 1)
                _walk_enc(r + half, c, half, depth + 1)
                _walk_enc(r + half, c + half, half, depth + 1)

        if min_bs < max_bs:
            for r in range(0, h, max_bs):
                for c in range(0, w, max_bs):
                    _walk_enc(r, c, max_bs, 0)
        b1 = ac.current_bits_estimate()
        split_bytes_acc += (b1 - b0) / 8.0

        # 2. Kontekstkodede MPM (+ CfL på krominans)
        mpm0_ctxs = ct["mpm0"]
        mpm1_ctxs = ct["mpm1"]
        mrem_ctxs = ct["mpm_rem"]
        cfl_flag_ctxs = ct["cfl_flag"]
        cfl_sign_ctxs = ct["cfl_sign"]
        cfl_mag_ctxs = ct["cfl_mag"]

        m_avail = np.zeros((h, w), dtype=bool)
        m_px = np.full((h, w), -1, dtype=np.int16)
        cfl_map = np.zeros((h, w), dtype=np.int8)
        cfl_sign_map = np.zeros((h, w), dtype=np.int8)
        a_cursor = 0
        alphas = ch.cfl_alpha_indices
        allow_cfl_here = use_cfl and (not ch.is_luma)

        for idx_l, (lr, lc, lsz, lmode) in enumerate(ch.leaf_records):
            sz_cls = 0 if lsz == 4 else (1 if lsz == 8 else (2 if lsz == 16 else 3))
            sym = ch.mpm_symbols[idx_l]

            if allow_cfl_here:
                l_cfl = int(cfl_map[lr, lc - 1]) if lc > 0 else 0
                t_cfl = int(cfl_map[lr - 1, lc]) if lr > 0 else 0
                is_cfl = 1 if sym == 8 else 0
                cfl_flag_ctxs[sz_cls * 3 + l_cfl + t_cfl].encode(ac, is_cfl)
                if is_cfl:
                    a_idx = alphas[a_cursor]
                    a_cursor += 1
                    if a_idx < 16:
                        a_sign = 0
                        a_mag_m1 = 15 - a_idx
                    else:
                        a_sign = 1
                        a_mag_m1 = a_idx - 16
                    s_ctx = 0
                    if lc > 0 and cfl_sign_map[lr, lc - 1] > 0:
                        s_ctx = int(cfl_sign_map[lr, lc - 1])
                    elif lr > 0 and cfl_sign_map[lr - 1, lc] > 0:
                        s_ctx = int(cfl_sign_map[lr - 1, lc])
                    cfl_sign_ctxs[s_ctx].encode(ac, a_sign)
                    enc_tree4(ac, cfl_mag_ctxs, a_mag_m1)
                    cfl_map[lr : lr + lsz, lc : lc + lsz] = 1
                    cfl_sign_map[lr : lr + lsz, lc : lc + lsz] = 2 if a_sign else 1
                    m_px[lr : lr + lsz, lc : lc + lsz] = 0
                    m_avail[lr : lr + lsz, lc : lc + lsz] = True
                    continue

            m_top = int(m_px[lr - 1, lc]) if (lr > 0 and m_avail[lr - 1, lc]) else -1
            m_left = int(m_px[lr, lc - 1]) if (lc > 0 and m_avail[lr, lc - 1]) else -1
            agree = 1 if (m_top >= 0 and m_left >= 0 and m_top == m_left) else 0
            if sym == 0:
                mpm0_ctxs[agree * 4 + sz_cls].encode(ac, 1)
            else:
                mpm0_ctxs[agree * 4 + sz_cls].encode(ac, 0)
                if sym == 1:
                    mpm1_ctxs[sz_cls].encode(ac, 1)
                else:
                    mpm1_ctxs[sz_cls].encode(ac, 0)
                    enc_mpm_rem6(ac, mrem_ctxs, sym - 2)
            m_px[lr : lr + lsz, lc : lc + lsz] = lmode
            m_avail[lr : lr + lsz, lc : lc + lsz] = True

        b2 = ac.current_bits_estimate()
        mode_bytes_acc += (b2 - b1) / 8.0

        # 3. Kontekstkodede transformkoeffisienter (CBF + LastNZ + 2D-sig + gt1/gt2 + Rice)
        cbf_ctxs = ct["cbf"]
        last_ctxs = ct["last_grp"]
        sig_ctxs = ct["sig"]
        gt1_ctxs = ct["gt1"]
        gt2_ctxs = ct["gt2"]

        cbf_map = np.zeros((h, w), dtype=np.int8)
        cursors = {s: 0 for s in ch.allowed_sizes}
        for lr, lc, lsz, _ in ch.leaf_records:
            vec = ch.blocks_by_size[lsz][cursors[lsz]]
            cursors[lsz] += 1
            sz_cls = 0 if lsz == 4 else (1 if lsz == 8 else (2 if lsz == 16 else 3))
            l_cbf = int(cbf_map[lr, lc - 1]) if lc > 0 else 0
            t_cbf = int(cbf_map[lr - 1, lc]) if lr > 0 else 0
            nz_indices = np.flatnonzero(vec)
            has_nz = 1 if len(nz_indices) > 0 else 0
            cbf_ctxs[sz_cls * 4 + l_cbf + t_cbf].encode(ac, has_nz)
            cbf_map[lr : lr + lsz, lc : lc + lsz] = has_nz
            if not has_nz:
                continue

            last_nz = int(nz_indices[-1])
            max_bl = (lsz * lsz - 1).bit_length()
            bl = last_nz.bit_length()
            l_arr = last_ctxs[sz_cls]
            for i in range(bl):
                l_arr[i].encode(ac, 1)
            if bl < max_bl:
                l_arr[bl].encode(ac, 0)
            if bl > 1:
                enc_bypass_bits(ac, last_nz - (1 << (bl - 1)), bl - 1)

            nbrs_tbl, bands_tbl = get_cabac_scan_tables(lsz)
            sig_arr = [0] * (last_nz + 1)
            sig_arr[last_nz] = 1
            gt1_cnt = 0
            rice_k = 0
            sz_base = sz_cls * 18

            for p in range(last_nz, -1, -1):
                val = int(vec[p])
                if p < last_nz:
                    sig = 1 if val != 0 else 0
                    ns = 0
                    for nb_p in nbrs_tbl[p]:
                        if nb_p <= last_nz and sig_arr[nb_p]:
                            ns += 1
                    if ns > 2:
                        ns = 2
                    sig_ctxs[sz_base + bands_tbl[p] * 3 + ns].encode(ac, sig)
                    if sig == 0:
                        continue
                    sig_arr[p] = 1

                av = -val if val < 0 else val
                gb = 0 if p == 0 else (1 if bands_tbl[p] <= 2 else (2 if bands_tbl[p] <= 3 else 3))
                gc = gb * 4 + (gt1_cnt if gt1_cnt < 3 else 3)
                if av == 1:
                    gt1_ctxs[gc].encode(ac, 0)
                else:
                    gt1_ctxs[gc].encode(ac, 1)
                    if av == 2:
                        gt2_ctxs[gc].encode(ac, 0)
                    else:
                        gt2_ctxs[gc].encode(ac, 1)
                        enc_rice_eg_bypass(ac, av - 3, rice_k)
                        if av > (3 << rice_k) and rice_k < 3:
                            rice_k += 1
                    gt1_cnt += 1
                enc_bypass_bit(ac, 1 if val < 0 else 0)

        b3 = ac.current_bits_estimate()
        coeff_bytes_acc += (b3 - b2) / 8.0

    raw = ac.finish()
    est_sum = split_bytes_acc + mode_bytes_acc + coeff_bytes_acc
    if est_sum > 0:
        scale = len(raw) / est_sum
        split_bytes_acc *= scale
        mode_bytes_acc *= scale
        coeff_bytes_acc *= scale
    return raw, split_bytes_acc, mode_bytes_acc, coeff_bytes_acc


def _decode_cabac_unified(
    data: bytes,
    offset: int,
    pad_h: int,
    pad_w: int,
    quality: int,
    y_min: int,
    y_max: int,
    c_min: int,
    c_max: int,
    use_cfl: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dec = ArithmeticDecoder(data, offset)
    ctx_sets = new_cabac_contexts()

    specs = [
        ((pad_h, pad_w), LUMINANCE_QTABLE, y_min, y_max, True),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max, False),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max, False),
    ]
    decoded_channels: list[np.ndarray] = []
    y_rec_sub: np.ndarray | None = None

    for (h, w), base_q8, min_bs, max_bs, is_luma in specs:
        ct = ctx_sets[1 if is_luma else 0]
        allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)

        sz_map = np.zeros((h, w), dtype=np.int16)
        leaf_layout: list[tuple[int, int, int]] = []
        split_ctxs = ct["split"]

        def _walk_dec(r: int, c: int, n: int, depth: int):
            if n == min_bs:
                sz_map[r : r + n, c : c + n] = n
                leaf_layout.append((r, c, n))
                return
            l_sm = 1 if (c > 0 and sz_map[r, c - 1] > 0 and sz_map[r, c - 1] < n) else 0
            t_sm = 1 if (r > 0 and sz_map[r - 1, c] > 0 and sz_map[r - 1, c] < n) else 0
            flag = split_ctxs[(depth if depth < 2 else 2) * 4 + l_sm + t_sm].decode(dec)
            if flag == 0:
                sz_map[r : r + n, c : c + n] = n
                leaf_layout.append((r, c, n))
            else:
                half = n // 2
                _walk_dec(r, c, half, depth + 1)
                _walk_dec(r, c + half, half, depth + 1)
                _walk_dec(r + half, c, half, depth + 1)
                _walk_dec(r + half, c + half, half, depth + 1)

        if min_bs < max_bs:
            for r in range(0, h, max_bs):
                for c in range(0, w, max_bs):
                    _walk_dec(r, c, max_bs, 0)
        else:
            for r in range(0, h, max_bs):
                for c in range(0, w, max_bs):
                    leaf_layout.append((r, c, max_bs))

        mpm0_ctxs = ct["mpm0"]
        mpm1_ctxs = ct["mpm1"]
        mrem_ctxs = ct["mpm_rem"]
        cfl_flag_ctxs = ct["cfl_flag"]
        cfl_sign_ctxs = ct["cfl_sign"]
        cfl_mag_ctxs = ct["cfl_mag"]

        m_avail = np.zeros((h, w), dtype=bool)
        m_px = np.full((h, w), -1, dtype=np.int16)
        cfl_map = np.zeros((h, w), dtype=np.int8)
        cfl_sign_map = np.zeros((h, w), dtype=np.int8)
        allow_cfl_here = use_cfl and (not is_luma)

        modes_out: list[int] = []
        alphas_out: list[int] = []
        for lr, lc, lsz in leaf_layout:
            sz_cls = 0 if lsz == 4 else (1 if lsz == 8 else (2 if lsz == 16 else 3))
            if allow_cfl_here:
                l_cfl = int(cfl_map[lr, lc - 1]) if lc > 0 else 0
                t_cfl = int(cfl_map[lr - 1, lc]) if lr > 0 else 0
                if cfl_flag_ctxs[sz_cls * 3 + l_cfl + t_cfl].decode(dec) == 1:
                    s_ctx = 0
                    if lc > 0 and cfl_sign_map[lr, lc - 1] > 0:
                        s_ctx = int(cfl_sign_map[lr, lc - 1])
                    elif lr > 0 and cfl_sign_map[lr - 1, lc] > 0:
                        s_ctx = int(cfl_sign_map[lr - 1, lc])
                    a_sign = cfl_sign_ctxs[s_ctx].decode(dec)
                    a_mag_m1 = dec_tree4(dec, cfl_mag_ctxs)
                    a_idx = (16 + a_mag_m1) if a_sign else (15 - a_mag_m1)
                    modes_out.append(8)
                    alphas_out.append(a_idx)
                    cfl_map[lr : lr + lsz, lc : lc + lsz] = 1
                    cfl_sign_map[lr : lr + lsz, lc : lc + lsz] = 2 if a_sign else 1
                    m_px[lr : lr + lsz, lc : lc + lsz] = 0
                    m_avail[lr : lr + lsz, lc : lc + lsz] = True
                    continue

            m_top = int(m_px[lr - 1, lc]) if (lr > 0 and m_avail[lr - 1, lc]) else -1
            m_left = int(m_px[lr, lc - 1]) if (lc > 0 and m_avail[lr, lc - 1]) else -1
            agree = 1 if (m_top >= 0 and m_left >= 0 and m_top == m_left) else 0
            if mpm0_ctxs[agree * 4 + sz_cls].decode(dec) == 1:
                sym = 0
            elif mpm1_ctxs[sz_cls].decode(dec) == 1:
                sym = 1
            else:
                sym = 2 + dec_mpm_rem6(dec, mrem_ctxs)

            mpm0, mpm1 = get_mpm_candidates(m_px, m_avail, lr, lc)
            lmode = mpm_symbol_to_mode(sym, mpm0, mpm1)
            modes_out.append(lmode)
            alphas_out.append(-1)
            m_px[lr : lr + lsz, lc : lc + lsz] = lmode
            m_avail[lr : lr + lsz, lc : lc + lsz] = True

        cbf_ctxs = ct["cbf"]
        last_ctxs = ct["last_grp"]
        sig_ctxs = ct["sig"]
        gt1_ctxs = ct["gt1"]
        gt2_ctxs = ct["gt2"]

        dec_ops = {}
        for s in allowed_sizes:
            use_dst = is_luma and (s == 4)
            m_tr, mt_tr = get_dst7_matrices(s) if use_dst else get_dct_matrices(s)
            zz_idx, inv_zz_idx = get_zigzag_indices(s)
            q_zz = scale_qtable(base_q8, quality, block_size=s).ravel()[zz_idx]
            p_flat, _, _ = get_linear_predictor_ops(s, use_dst)
            inv_mat = _get_fused_inv_mat(s, quality, is_luma, use_dst) if s <= 8 else None
            b_buf = np.empty(3 * s + 1, dtype=np.float64)
            dec_ops[s] = (q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf)

        recon = np.zeros((h, w), dtype=np.float64)
        avail = np.zeros((h, w), dtype=bool)
        cbf_map = np.zeros((h, w), dtype=np.int8)

        for idx_l, (lr, lc, lsz) in enumerate(leaf_layout):
            q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf = dec_ops[lsz]
            sz_cls = 0 if lsz == 4 else (1 if lsz == 8 else (2 if lsz == 16 else 3))
            l_cbf = int(cbf_map[lr, lc - 1]) if lc > 0 else 0
            t_cbf = int(cbf_map[lr - 1, lc]) if lr > 0 else 0
            has_nz = cbf_ctxs[sz_cls * 4 + l_cbf + t_cbf].decode(dec)
            cbf_map[lr : lr + lsz, lc : lc + lsz] = has_nz

            zz_vec = np.zeros(lsz * lsz, dtype=np.int32)
            if has_nz:
                max_bl = (lsz * lsz - 1).bit_length()
                l_arr = last_ctxs[sz_cls]
                bl = 0
                while bl < max_bl and l_arr[bl].decode(dec) == 1:
                    bl += 1
                if bl == 0:
                    last_nz = 0
                elif bl == 1:
                    last_nz = 1
                else:
                    last_nz = (1 << (bl - 1)) + dec_bypass_bits(dec, bl - 1)

                nbrs_tbl, bands_tbl = get_cabac_scan_tables(lsz)
                sig_arr = [0] * (last_nz + 1)
                sig_arr[last_nz] = 1
                gt1_cnt = 0
                rice_k = 0
                sz_base = sz_cls * 18

                for p in range(last_nz, -1, -1):
                    if p < last_nz:
                        ns = 0
                        for nb_p in nbrs_tbl[p]:
                            if nb_p <= last_nz and sig_arr[nb_p]:
                                ns += 1
                        if ns > 2:
                            ns = 2
                        sig = sig_ctxs[sz_base + bands_tbl[p] * 3 + ns].decode(dec)
                        if sig == 0:
                            continue
                        sig_arr[p] = 1

                    gb = 0 if p == 0 else (1 if bands_tbl[p] <= 2 else (2 if bands_tbl[p] <= 3 else 3))
                    gc = gb * 4 + (gt1_cnt if gt1_cnt < 3 else 3)
                    if gt1_ctxs[gc].decode(dec) == 0:
                        av = 1
                    else:
                        if gt2_ctxs[gc].decode(dec) == 0:
                            av = 2
                        else:
                            av = 3 + dec_rice_eg_bypass(dec, rice_k)
                            if av > (3 << rice_k) and rice_k < 3:
                                rice_k += 1
                        gt1_cnt += 1
                    neg = dec_bypass_bit(dec)
                    zz_vec[p] = -av if neg else av

            lmode = modes_out[idx_l]
            has_top, has_left = fill_causal_boundary_vec(recon, avail, lr, lc, lsz, w, b_buf)
            if lmode == 8:
                if has_top and has_left:
                    dc_val = float(0.5 * (b_buf[:lsz].mean() + b_buf[lsz + 1 : 2 * lsz + 1].mean()))
                elif has_top:
                    dc_val = float(b_buf[lsz + 1 : 2 * lsz + 1].mean())
                elif has_left:
                    dc_val = float(b_buf[:lsz].mean())
                else:
                    dc_val = 128.0
                yb = y_rec_sub[lr : lr + lsz, lc : lc + lsz]
                pred = dc_val + float(CFL_ALPHA_TABLE[alphas_out[idx_l]]) * (yb - yb.mean())
            else:
                pred = predict_block_fast(p_flat, b_buf, has_top, has_left, lmode, lsz)

            if not has_nz:
                recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred, 0.0, 255.0)
            elif inv_mat is not None:
                spatial = (inv_mat @ zz_vec.astype(np.float64)).reshape(lsz, lsz)
                recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + spatial, 0.0, 255.0)
            else:
                deq_2d = (zz_vec * q_zz)[inv_zz_idx].reshape(lsz, lsz)
                recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)
            avail[lr : lr + lsz, lc : lc + lsz] = True

        decoded_channels.append(recon)
        if is_luma and use_cfl:
            y_rec_sub = downsample_420(recon)

    return decoded_channels[0], decoded_channels[1], decoded_channels[2]


# =============================================================================
# Baseline 0.-ordens adaptiv aritmetisk koder (med valgfri CfL-modus 8)
# =============================================================================

def _encode_baseline_arithmetic(qimg: QuantizedImage) -> tuple[bytes, int, int, int, int]:
    parts: list[bytes] = []
    extra_hdr = 3 * 4
    split_tot = 0
    mode_tot = 0
    coeff_tot = 0

    for ch in (qimg.y_ch, qimg.cb_ch, qimg.cr_ch):
        flag_bytes = encode_split_flags(ch.split_flags)
        allow_cfl_here = qimg.use_cfl and (not ch.is_luma)

        if ch.mpm_symbols:
            enc_m = ArithmeticEncoder()
            m_mod = AdaptiveEscapeModel(9 if allow_cfl_here else 8, step=2)
            a_mod = AdaptiveEscapeModel(32, step=2) if allow_cfl_here else None
            a_cur = 0
            for s in ch.mpm_symbols:
                m_mod.encode_symbol(enc_m, s)
                if s == 8:
                    a_mod.encode_symbol(enc_m, ch.cfl_alpha_indices[a_cur])
                    a_cur += 1
            mode_bytes = enc_m.finish()
        else:
            mode_bytes = b""

        ch_parts = [struct.pack("<II", len(flag_bytes), len(mode_bytes)), flag_bytes, mode_bytes]
        extra_hdr += 8
        split_tot += len(flag_bytes)
        mode_tot += len(mode_bytes)

        for s in ch.allowed_sizes:
            arr = ch.blocks_by_size[s]
            count = len(arr)
            c_bytes = encode_blocks_baseline_arithmetic(arr) if count > 0 else b""
            ch_parts.append(struct.pack("<II", count, len(c_bytes)))
            extra_hdr += 8
            coeff_tot += len(c_bytes)
            ch_parts.append(c_bytes)

        ch_blob = b"".join(ch_parts)
        parts.append(struct.pack("<I", len(ch_blob)))
        parts.append(ch_blob)

    return b"".join(parts), extra_hdr, split_tot, mode_tot, coeff_tot


def _decode_baseline_arithmetic(
    data: bytes,
    offset: int,
    pad_h: int,
    pad_w: int,
    quality: int,
    y_min: int,
    y_max: int,
    c_min: int,
    c_max: int,
    use_cfl: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    specs = [
        ((pad_h, pad_w), LUMINANCE_QTABLE, y_min, y_max, True),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max, False),
        ((pad_h // 2, pad_w // 2), CHROMINANCE_QTABLE, c_min, c_max, False),
    ]
    decoded_channels: list[np.ndarray] = []
    y_rec_sub: np.ndarray | None = None

    for (h, w), base_q8, min_bs, max_bs, is_luma in specs:
        (ch_len,) = struct.unpack_from("<I", data, offset)
        offset += 4
        ch_data = data[offset : offset + ch_len]
        offset += ch_len

        allowed_sizes = tuple(s for s in ALL_BLOCK_SIZES if min_bs <= s <= max_bs)
        flag_len, mode_len = struct.unpack_from("<II", ch_data, 0)
        pos = 8
        flag_bytes = ch_data[pos : pos + flag_len]
        pos += flag_len
        mode_bytes = ch_data[pos : pos + mode_len]
        pos += mode_len

        leaf_layout: list[tuple[int, int, int]] = []
        reader = BitReader(flag_bytes, 0) if flag_len > 0 else None

        def _walk_tree(r: int, c: int, n: int):
            if n == min_bs:
                leaf_layout.append((r, c, n))
                return
            if reader.read_bit() == 0:
                leaf_layout.append((r, c, n))
            else:
                half = n // 2
                _walk_tree(r, c, half)
                _walk_tree(r, c + half, half)
                _walk_tree(r + half, c, half)
                _walk_tree(r + half, c + half, half)

        for r in range(0, h, max_bs):
            for c in range(0, w, max_bs):
                _walk_tree(r, c, max_bs)

        allow_cfl_here = use_cfl and (not is_luma)
        mpm_syms: list[int] = []
        alpha_list: list[int] = []
        if leaf_layout:
            dec_m = ArithmeticDecoder(mode_bytes, 0)
            m_mod = AdaptiveEscapeModel(9 if allow_cfl_here else 8, step=2)
            a_mod = AdaptiveEscapeModel(32, step=2) if allow_cfl_here else None
            for _ in range(len(leaf_layout)):
                s = m_mod.decode_symbol(dec_m)
                mpm_syms.append(s)
                if s == 8:
                    alpha_list.append(a_mod.decode_symbol(dec_m))

        decoded_by_size: dict[int, np.ndarray] = {}
        for s in allowed_sizes:
            count, c_len = struct.unpack_from("<II", ch_data, pos)
            pos += 8
            c_bytes = ch_data[pos : pos + c_len]
            pos += c_len
            decoded_by_size[s] = decode_blocks_baseline_arithmetic(c_bytes, count, block_len=s * s)

        dec_ops = {}
        for s in allowed_sizes:
            use_dst = is_luma and (s == 4)
            m_tr, mt_tr = get_dst7_matrices(s) if use_dst else get_dct_matrices(s)
            zz_idx, inv_zz_idx = get_zigzag_indices(s)
            q_zz = scale_qtable(base_q8, quality, block_size=s).ravel()[zz_idx]
            p_flat, _, _ = get_linear_predictor_ops(s, use_dst)
            inv_mat = _get_fused_inv_mat(s, quality, is_luma, use_dst) if s <= 8 else None
            b_buf = np.empty(3 * s + 1, dtype=np.float64)
            dec_ops[s] = (q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf)

        recon = np.zeros((h, w), dtype=np.float64)
        avail = np.zeros((h, w), dtype=bool)
        mode_px = np.full((h, w), -1, dtype=np.int16)
        cursors = {s: 0 for s in allowed_sizes}
        a_cur = 0

        for idx_l, (lr, lc, lsz) in enumerate(leaf_layout):
            q_zz, inv_zz_idx, m_tr, mt_tr, p_flat, inv_mat, b_buf = dec_ops[lsz]
            zz_vec = decoded_by_size[lsz][cursors[lsz]]
            cursors[lsz] += 1

            sym = mpm_syms[idx_l]
            has_top, has_left = fill_causal_boundary_vec(recon, avail, lr, lc, lsz, w, b_buf)
            if sym == 8:
                a_idx = alpha_list[a_cur]
                a_cur += 1
                if has_top and has_left:
                    dc_val = float(0.5 * (b_buf[:lsz].mean() + b_buf[lsz + 1 : 2 * lsz + 1].mean()))
                elif has_top:
                    dc_val = float(b_buf[lsz + 1 : 2 * lsz + 1].mean())
                elif has_left:
                    dc_val = float(b_buf[:lsz].mean())
                else:
                    dc_val = 128.0
                yb = y_rec_sub[lr : lr + lsz, lc : lc + lsz]
                pred = dc_val + float(CFL_ALPHA_TABLE[a_idx]) * (yb - yb.mean())
                lmode_store = 0
            else:
                mpm0, mpm1 = get_mpm_candidates(mode_px, avail, lr, lc)
                lmode = mpm_symbol_to_mode(sym, mpm0, mpm1)
                pred = predict_block_fast(p_flat, b_buf, has_top, has_left, lmode, lsz)
                lmode_store = lmode

            if not zz_vec.any():
                recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred, 0.0, 255.0)
            elif inv_mat is not None:
                spatial = (inv_mat @ zz_vec.astype(np.float64)).reshape(lsz, lsz)
                recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + spatial, 0.0, 255.0)
            else:
                deq_2d = (zz_vec * q_zz)[inv_zz_idx].reshape(lsz, lsz)
                recon[lr : lr + lsz, lc : lc + lsz] = np.clip(pred + (mt_tr @ deq_2d @ m_tr), 0.0, 255.0)

            mode_px[lr : lr + lsz, lc : lc + lsz] = lmode_store
            avail[lr : lr + lsz, lc : lc + lsz] = True

        decoded_channels.append(recon)
        if is_luma and use_cfl:
            y_rec_sub = downsample_420(recon)

    return decoded_channels[0], decoded_channels[1], decoded_channels[2]


# =============================================================================
# Offentlig kodek-API
# =============================================================================

def decode_payload(payload: bytes) -> np.ndarray:
    """Selvstendig bit-eksakt dekoding av JQ3!-bitstrøm for alle 8 kombinasjoner."""
    (
        magic,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        quality,
        y_min,
        y_max,
        c_min,
        c_max,
        pred_flag,
        feat_mask,
    ) = struct.unpack_from(_HDR_V3_FMT, payload, 0)
    if magic != MAGIC_V3:
        raise ValueError(f"Ugyldig JQ3!-header: {magic!r}")
    if not pred_flag:
        raise ValueError("JQ3! krever intra-prediksjon aktivert.")

    use_cfl = bool(feat_mask & FLAG_CFL)
    use_cabac = bool(feat_mask & FLAG_CABAC)

    if use_cabac:
        y_r, cb_r, cr_r = _decode_cabac_unified(
            payload, _HDR_V3_SIZE, pad_h, pad_w, quality, y_min, y_max, c_min, c_max, use_cfl
        )
    else:
        y_r, cb_r, cr_r = _decode_baseline_arithmetic(
            payload, _HDR_V3_SIZE, pad_h, pad_w, quality, y_min, y_max, c_min, c_max, use_cfl
        )
    rgb_pad = ycbcr_to_rgb(y_r, upsample_420(cb_r), upsample_420(cr_r))
    return rgb_pad[:orig_h, :orig_w]


def encode_from_quantized(
    qimg: QuantizedImage,
    use_cabac: bool = False,
    verify_roundtrip: bool = True,
    measure_decode_time: bool = True,
    timing_repeats: int = 1,
) -> CompressionResult:
    """Pakker et kvantisert bilde med baseline aritmetisk eller enhetlig CABAC."""
    orig_h, orig_w = qimg.orig_shape[:2]
    pad_h, pad_w = qimg.pad_shape
    feat_mask = (
        (FLAG_RDOQ if qimg.use_rdoq else 0)
        | (FLAG_CFL if qimg.use_cfl else 0)
        | (FLAG_CABAC if use_cabac else 0)
    )
    header = struct.pack(
        _HDR_V3_FMT,
        MAGIC_V3,
        orig_h,
        orig_w,
        pad_h,
        pad_w,
        qimg.quality,
        qimg.y_min,
        qimg.y_max,
        qimg.c_min,
        qimg.c_max,
        1,
        feat_mask,
    )

    reps = max(1, int(timing_repeats))
    t0 = time.perf_counter()
    if use_cabac:
        body = b""
        sp_b = mo_b = co_b = 0.0
        for _ in range(reps):
            body, sp_b, mo_b, co_b = _encode_cabac_unified(qimg)
        hdr_b = _HDR_V3_SIZE
    else:
        body = b""
        ex_hdr = sp_b = mo_b = co_b = 0
        for _ in range(reps):
            body, ex_hdr, sp_b, mo_b, co_b = _encode_baseline_arithmetic(qimg)
        hdr_b = _HDR_V3_SIZE + ex_hdr
    encode_ms = (time.perf_counter() - t0) * 1000.0 / reps

    payload = header + body

    decode_ms = 0.0
    rgb_dec = qimg.rgb_enc
    verified = True
    if measure_decode_time or verify_roundtrip:
        dec_reps = reps if measure_decode_time else 1
        td0 = time.perf_counter()
        for _ in range(dec_reps):
            rgb_dec = decode_payload(payload)
        decode_ms = (time.perf_counter() - td0) * 1000.0 / dec_reps
        if verify_roundtrip:
            verified = bool(np.array_equal(qimg.rgb_enc, rgb_dec))

    total_bytes = len(payload)
    total_bits = total_bytes * 8
    raw_bytes = orig_h * orig_w * 3
    code = combo_code(qimg.use_rdoq, qimg.use_cfl, use_cabac)
    cfl_pct = qimg.cfl_block_count * 100.0 / max(1, qimg.chroma_block_count)
    zero_pct = qimg.zero_block_count * 100.0 / max(1, qimg.total_block_count)

    bd = StreamBreakdown(
        combo=code,
        header_bytes=hdr_b,
        split_bytes=float(sp_b),
        mode_cfl_bytes=float(mo_b),
        coeff_bytes=float(co_b),
        total_bytes=total_bytes,
        encode_ms=encode_ms,
        decode_ms=decode_ms,
        cfl_block_pct=cfl_pct,
        zero_block_pct=zero_pct,
    )

    return CompressionResult(
        combo=code,
        use_rdoq=qimg.use_rdoq,
        use_cfl=qimg.use_cfl,
        use_cabac=use_cabac,
        quality=qimg.quality,
        min_block_size=qimg.y_min,
        max_block_size=qimg.y_max,
        original_shape=qimg.orig_shape,
        payload=payload,
        reconstructed=rgb_dec,
        total_bytes=total_bytes,
        total_bits=total_bits,
        bpp=total_bits / float(orig_h * orig_w),
        compression_ratio=raw_bytes / float(total_bytes),
        psnr_db=qimg.psnr_db,
        mse=qimg.mse,
        roundtrip_verified=verified,
        breakdown=bd,
        cfl_block_count=qimg.cfl_block_count,
        chroma_block_count=qimg.chroma_block_count,
        zero_block_count=qimg.zero_block_count,
        total_block_count=qimg.total_block_count,
        y_size_area_pct=qimg.y_size_area_pct,
        cb_mode_map=qimg.cb_ch.mode_map,
        cr_mode_map=qimg.cr_ch.mode_map,
    )


def compress_image(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    use_rdoq: bool = True,
    use_cfl: bool = True,
    use_cabac: bool = True,
    verify_roundtrip: bool = True,
    measure_decode_time: bool = True,
    need_maps: bool = False,
    cancel_event=None,
) -> CompressionResult:
    """Komprimerer bilde med valgt kombinasjon av (RDOQ, CfL, CABAC)."""
    qimg = extract_quantized_image(
        rgb,
        quality=quality,
        min_block_size=min_block_size,
        max_block_size=max_block_size,
        use_rdoq=use_rdoq,
        use_cfl=use_cfl,
        need_maps=need_maps,
        cancel_event=cancel_event,
    )
    return encode_from_quantized(
        qimg,
        use_cabac=use_cabac,
        verify_roundtrip=verify_roundtrip,
        measure_decode_time=measure_decode_time,
    )


def compress_all_8_combinations(
    rgb: np.ndarray,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    verify_roundtrip: bool = True,
    measure_decode_time: bool = False,
    timing_repeats: int = 1,
    need_maps: bool = False,
    cancel_event=None,
) -> dict[str, CompressionResult]:
    """
    Evaluerer alle 2^3 = 8 kombinasjoner av (RDOQ, CfL, CABAC) effektivt:
    kvantiserer kun de 4 unike (use_rdoq, use_cfl)-tilstandene én gang hver.
    """
    results: dict[str, CompressionResult] = {}
    for use_rdoq in (False, True):
        for use_cfl in (False, True):
            if cancel_event is not None and cancel_event.is_set():
                raise EncodeCancelled()
            qimg = extract_quantized_image(
                rgb,
                quality=quality,
                min_block_size=min_block_size,
                max_block_size=max_block_size,
                use_rdoq=use_rdoq,
                use_cfl=use_cfl,
                need_maps=need_maps,
                cancel_event=cancel_event,
            )
            for use_cabac in (False, True):
                if cancel_event is not None and cancel_event.is_set():
                    raise EncodeCancelled()
                code = combo_code(use_rdoq, use_cfl, use_cabac)
                results[code] = encode_from_quantized(
                    qimg,
                    use_cabac=use_cabac,
                    verify_roundtrip=verify_roundtrip,
                    measure_decode_time=measure_decode_time,
                    timing_repeats=timing_repeats,
                )
    return results
