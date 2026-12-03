"""Generates 200-DPI English IEEE publication figures and exact Q=20/50/85 breakdown telemetry."""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from codec import COMBO_META, COMBO_ORDER, compress_all_8_combinations
from predictors import warmup_predictor_cache
from test_images import (
    generate_complex_composite,
    generate_highfreq_pattern,
    generate_natural_fbm_texture,
    generate_sharp_ui_scene,
    generate_smooth_landscape,
    generate_synthetic_test_image,
)

EN_COMBO = {
    "000": {"short": "Baseline (Arith.)", "label": "Baseline (QT+Intra+Arith.)"},
    "100": {"short": "+A (RDOQ)", "label": "+A: RDOQ"},
    "010": {"short": "+B (CfL)", "label": "+B: Chroma-from-Luma (CfL)"},
    "001": {"short": "+C (CABAC)", "label": "+C: Unified CABAC"},
    "110": {"short": "+A+B (RDOQ+CfL)", "label": "+A+B: RDOQ + CfL"},
    "101": {"short": "+A+C (RDOQ+CABAC)", "label": "+A+C: RDOQ + CABAC"},
    "011": {"short": "+B+C (CfL+CABAC)", "label": "+B+C: CfL + CABAC"},
    "111": {"short": "+A+B+C (All 3)", "label": "+A+B+C: RDOQ + CfL + CABAC"},
}

EN_SCENES = [
    ("Synthetic\n(Standard)", generate_synthetic_test_image),
    ("Smooth\nLandscape", generate_smooth_landscape),
    ("Sharp\nEdges / UI", generate_sharp_ui_scene),
    ("Natural\nTexture (fBm)", generate_natural_fbm_texture),
    ("High-Freq.\nPattern", generate_highfreq_pattern),
    ("Complex\nComposite", generate_complex_composite),
]


def save_fig(fig: Figure, path: str, dpi: int = 200) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")


def main() -> None:
    warmup_predictor_cache()
    paper_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(paper_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    with open(os.path.join(ROOT, "benchmark_results.json"), encoding="utf-8") as fh:
        data = json.load(fh)

    synth = generate_synthetic_test_image(256)
    res_q20 = compress_all_8_combinations(synth, quality=20, verify_roundtrip=False, measure_decode_time=False, need_maps=False)
    res_q50 = compress_all_8_combinations(synth, quality=50, verify_roundtrip=False, measure_decode_time=False, need_maps=True)
    res_q85 = compress_all_8_combinations(synth, quality=85, verify_roundtrip=False, measure_decode_time=False, need_maps=False)

    # Restore benchmark timing from benchmark_results.json for consistency
    for c in COMBO_ORDER:
        res_q50[c].breakdown.encode_ms = data["q_main"][c]["encode_ms"]
        res_q50[c].breakdown.decode_ms = data["q_main"][c]["decode_ms"]

    # Save Q=20/50/85 exact breakdown telemetry for Table III
    telem = {"breakdown_by_q": {}}
    for qv, rmap in ((20, res_q20), (50, res_q50), (85, res_q85)):
        telem["breakdown_by_q"][str(qv)] = {
            c: {
                "hdr": rmap[c].breakdown.header_bytes,
                "split": round(rmap[c].breakdown.split_bytes, 1),
                "mode_cfl": round(rmap[c].breakdown.mode_cfl_bytes, 1),
                "coeff": round(rmap[c].breakdown.coeff_bytes, 1),
                "total": rmap[c].total_bytes,
                "psnr": round(rmap[c].psnr_db, 2),
                "zero_pct": round(rmap[c].breakdown.zero_block_pct, 1),
                "cfl_pct": round(rmap[c].breakdown.cfl_block_pct, 1),
            }
            for c in COMBO_ORDER
        }
    with open(os.path.join(paper_dir, "paper_telemetry.json"), "w", encoding="utf-8") as fh:
        json.dump(telem, fh, indent=2)

    # =========================================================================
    # Fig 1: Visual Comparison & Chroma CfL Mode Activity at Q = 50
    # =========================================================================
    r000 = res_q50["000"]
    r111 = res_q50["111"]
    fig1 = Figure(figsize=(12.2, 3.35), dpi=100, constrained_layout=True)
    axes = fig1.subplots(1, 4)

    axes[0].imshow(synth)
    axes[0].set_title("(a) Original RGB (256×256)\nUncompressed: 196,608 B", fontsize=8.6, fontweight="bold")

    axes[1].imshow(r000.reconstructed)
    axes[1].set_title(
        f"(b) Baseline 000 (Q=50)\n{r000.total_bytes:,} B ({r000.bpp:.3f} bpp) | {r000.psnr_db:.2f} dB",
        fontsize=8.6, fontweight="bold",
    )

    axes[2].imshow(r111.reconstructed)
    diff_b = (r111.total_bytes / r000.total_bytes - 1.0) * 100.0
    diff_p = r111.psnr_db - r000.psnr_db
    axes[2].set_title(
        f"(c) +A+B+C: 111 (Q=50)\n{r111.total_bytes:,} B ({diff_b:+.1f}%) | {r111.psnr_db:.2f} dB ({diff_p:+.2f} dB)",
        fontsize=8.6, fontweight="bold", color="#7a0e1b",
    )

    vis_map = (r111.cb_mode_map == 8).astype(np.int32) + 2 * (r111.cr_mode_map == 8).astype(np.int32)
    cmap_cfl = ListedColormap(["#e8ecf1", "#2b8cbe", "#31a354", "#b2182b"])
    axes[3].imshow(vis_map, cmap=cmap_cfl, vmin=0, vmax=3, interpolation="nearest")
    axes[3].set_title(
        f"(d) Chroma CfL Map (111, Q=50)\n{r111.cfl_block_count}/{r111.chroma_block_count} blocks ({r111.breakdown.cfl_block_pct:.1f}%) use CfL",
        fontsize=8.6, fontweight="bold",
    )
    handles = [
        Patch(facecolor="#e8ecf1", edgecolor="#555555", label="Spatial (0–7)"),
        Patch(facecolor="#2b8cbe", edgecolor="#555555", label="CfL Cb only"),
        Patch(facecolor="#31a354", edgecolor="#555555", label="CfL Cr only"),
        Patch(facecolor="#b2182b", edgecolor="#555555", label="CfL Cb & Cr"),
    ]
    axes[3].legend(handles=handles, loc="lower right", fontsize=6.7, framealpha=0.92)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    save_fig(fig1, os.path.join(fig_dir, "fig1_visual_cfl_overview.png"))

    # =========================================================================
    # Fig 2: All 8 Combinations — 6-Scene Mean BD-Rate & Synthetic Q = 50
    # =========================================================================
    fig2 = Figure(figsize=(12.8, 5.4), dpi=100, constrained_layout=True)
    gs = fig2.add_gridspec(1, 2, width_ratios=[1.02, 1.18])
    ax1 = fig2.add_subplot(gs[0, 0])
    ax2 = fig2.add_subplot(gs[0, 1])

    y = np.arange(len(COMBO_ORDER), dtype=np.float64)
    labels = [f"{c}  {EN_COMBO[c]['short']}" for c in COMBO_ORDER]
    colors = [COMBO_META[c]["color"] for c in COMBO_ORDER]

    scene_bd_by_combo = {c: [rec["bd_rate_vs_000_pct"][c] for rec in data["multiscene"]] for c in COMBO_ORDER}
    means = [float(np.mean(scene_bd_by_combo[c])) for c in COMBO_ORDER]
    mins = [float(np.min(scene_bd_by_combo[c])) for c in COMBO_ORDER]
    maxs = [float(np.max(scene_bd_by_combo[c])) for c in COMBO_ORDER]

    ax1.barh(y, means, height=0.62, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.92)
    for i, c in enumerate(COMBO_ORDER):
        if c == "000":
            continue
        ax1.plot([mins[i], maxs[i]], [y[i], y[i]], color="#111111", linewidth=1.4, alpha=0.75)
        ax1.plot([mins[i], mins[i]], [y[i] - 0.14, y[i] + 0.14], color="#111111", linewidth=1.3, alpha=0.75)
        ax1.plot([maxs[i], maxs[i]], [y[i] - 0.14, y[i] + 0.14], color="#111111", linewidth=1.3, alpha=0.75)

    ax1.axvline(0.0, color="#222222", linewidth=1.0)
    ax1.set_xlim(min(mins) * 1.24, 12.0)
    for i, c in enumerate(COMBO_ORDER):
        if c == "000":
            ax1.text(0.8, y[i], "ref (0.0%)", va="center", ha="left", fontsize=8.1, fontweight="bold", color="#333333")
        else:
            ax1.text(
                min(means[i], mins[i]) - 1.2, y[i], f"{means[i]:+.2f}%",
                va="center", ha="right", fontsize=8.1,
                fontweight="bold" if c == "111" else "normal",
                color="#7a0e1b" if c == "111" else "#114d3a",
            )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_ylim(len(COMBO_ORDER) + 0.25, -0.65)
    ax1.set_xlabel("Cross-Scene Mean BD-Rate (%) vs. Baseline 000 (Lower = Better)", fontsize=8.3)
    ax1.set_title("(a) Cross-Scene Mean BD-Rate (Q = 15–90, Min–Max Whiskers)", fontsize=9.4, fontweight="bold", pad=6)
    ax1.grid(axis="x", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bpps = [res_q50[c].bpp for c in COMBO_ORDER]
    bars2 = ax2.barh(y, bpps, height=0.62, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.92)
    ax2.axvline(r000.bpp, color="#525252", linestyle=":", linewidth=1.3, label=f"Baseline 000 ({r000.bpp:.3f} bpp | {r000.total_bytes:,} B)")
    max_bpp = max(bpps)
    ax2.set_xlim(0.0, max_bpp * 1.84)
    for i, (bar, c) in enumerate(zip(bars2, COMBO_ORDER)):
        r = res_q50[c]
        dpct = (r.total_bytes / r000.total_bytes - 1.0) * 100.0
        txt = f"{r.bpp:.3f} bpp | {r.total_bytes:,} B ({dpct:+.1f}%) | {r.compression_ratio:.1f}× | {r.psnr_db:.2f} dB"
        ax2.text(
            bar.get_width() + max_bpp * 0.018, y[i], txt,
            va="center", ha="left", fontsize=7.5,
            fontweight="bold" if c in ("000", "111") else "normal",
            color="#7a0e1b" if c == "111" else "#222222",
        )
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(COMBO_ORDER))
    ax2.set_ylim(len(COMBO_ORDER) + 0.45, -0.65)
    ax2.set_xlabel("Bitrate at Q = 50 (bits per pixel — Lower = Better)", fontsize=8.3)
    ax2.set_title("(b) Standard Synthetic Benchmark at Q = 50 (Bitrate, CR & PSNR)", fontsize=9.4, fontweight="bold", pad=6)
    ax2.grid(axis="x", linestyle="--", alpha=0.30)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    save_fig(fig2, os.path.join(fig_dir, "fig2_combinations_overview.png"))

    # =========================================================================
    # Fig 3: RD Curves (Q = 10..92) & Exact 2^3 Yates Factorial Decomposition
    # =========================================================================
    fig3 = Figure(figsize=(12.8, 5.2), dpi=100, constrained_layout=True)
    gs = fig3.add_gridspec(1, 2, width_ratios=[1.18, 1.0])
    ax1 = fig3.add_subplot(gs[0, 0])
    ax2 = fig3.add_subplot(gs[0, 1])

    img_bd = data["image_bd_rate_vs_000_pct"]
    for c in COMBO_ORDER:
        m = COMBO_META[c]
        lw = 2.3 if c in ("000", "111") else 1.4
        ms = 6.8 if c == "111" else 4.6
        bd_s = "ref" if c == "000" else f"{img_bd[c]:+.1f}%"
        ax1.plot(
            data["rd_bpp"][c], data["rd_psnr_db"][c],
            color=m["color"], linestyle=m["linestyle"], marker=m["marker"],
            linewidth=lw, markersize=ms,
            alpha=0.95 if c in ("000", "111", "011", "110") else 0.84,
            label=f"{c} {EN_COMBO[c]['short']} ({bd_s})",
        )
    ax1.set_xlabel("Bitrate (bits per pixel — Lower = Better)", fontsize=8.5)
    ax1.set_ylabel("PSNR (dB — Higher = Better)", fontsize=8.5)
    ax1.set_title("(a) Rate-Distortion Curves on Synthetic 256×256 (Q = 10–92)", fontsize=9.4, fontweight="bold", pad=6)
    ax1.grid(True, linestyle="--", alpha=0.30)
    ax1.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    terms = ["A (RDOQ)", "B (CfL)", "C (CABAC)", "A×B", "A×C", "B×C", "A×B×C"]
    x = np.arange(len(terms), dtype=np.float64)
    w = 0.36
    v_mean = [data["factorial_effects_6scene_mean_pct"][t] for t in terms]
    v_main = [data["factorial_effects_image_pct"][t] for t in terms]

    b1 = ax2.bar(x - w / 2, v_mean, width=w, color="#1b9e77", edgecolor="#222222", linewidth=0.65,
                 label="6-Scene Mean (Q = 15–90)")
    b2 = ax2.bar(x + w / 2, v_main, width=w, color="#2b8cbe", edgecolor="#222222", linewidth=0.65, alpha=0.88,
                 label="Synthetic Scene (Q = 10–92)")
    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    ax2.axvline(2.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    ymin = min(min(v_mean), min(v_main)) - 4.5
    ymax = max(max(v_mean), max(v_main), 4.0) + 4.5
    ax2.set_ylim(ymin, ymax)
    ax2.text(1.0, ymax - 1.1, "Main Effects", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#333333")
    ax2.text(4.5, ymax - 1.1, "Linear Yates Interactions", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#333333")
    for bars in (b1, b2):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, hv + (-0.45 if hv < 0 else 0.45), f"{hv:+.1f}%",
                ha="center", va="top" if hv < 0 else "bottom", fontsize=7.2,
                fontweight="bold" if abs(hv) >= 5.0 else "normal",
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(terms, fontsize=8.0, rotation=15)
    ax2.set_ylabel("BD-Rate Contrast Effect (%-pts vs. 000)", fontsize=8.5)
    ax2.set_title("(b) Exact 2³ Factorial Decomposition (Yates Contrasts)", fontsize=9.4, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", alpha=0.30)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    save_fig(fig3, os.path.join(fig_dir, "fig3_rd_and_factorial.png"))

    # =========================================================================
    # Fig 4: Multi-Scene 6x7 BD-Rate Heatmap & Runtime vs. Compression
    # =========================================================================
    non_base = [c for c in COMBO_ORDER if c != "000"]
    fig4 = Figure(figsize=(13.2, 7.0), dpi=100, constrained_layout=True)
    gs = fig4.add_gridspec(2, 6, height_ratios=[0.85, 2.25])

    for i, (sname, gen_fn) in enumerate(EN_SCENES):
        ax_t = fig4.add_subplot(gs[0, i])
        ax_t.imshow(gen_fn(256))
        b_ref = data["multiscene"][i]["q50_bytes"]["000"]
        p_ref = data["multiscene"][i]["q50_psnr_db"]["000"]
        ax_t.set_title(f"{sname}\n000: {b_ref:,} B | {p_ref:.1f} dB", fontsize=7.4, pad=3)
        ax_t.set_xticks([])
        ax_t.set_yticks([])

    ax_hm = fig4.add_subplot(gs[1, :4])
    mat = np.array([[rec["bd_rate_vs_000_pct"][c] for c in non_base] for rec in data["multiscene"]], dtype=np.float64)
    mat_full = np.vstack([mat, mat.mean(axis=0, keepdims=True)])
    im = ax_hm.imshow(mat_full, cmap="YlGn_r", vmin=min(-60.0, float(mat_full.min())), vmax=0.0, aspect="auto")

    row_labels = [s.replace("\n", " ") for s, _ in EN_SCENES] + ["MEAN (6 Scenes)"]
    col_labels = [f"{c}\n{EN_COMBO[c]['short']}" for c in non_base]
    ax_hm.set_xticks(np.arange(len(non_base)))
    ax_hm.set_xticklabels(col_labels, fontsize=7.5, rotation=15, ha="right")
    ax_hm.set_yticks(np.arange(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=8.2)
    ax_hm.axhline(5.5, color="#111111", linewidth=1.8)
    for r_i in range(mat_full.shape[0]):
        best_c = int(np.argmin(mat_full[r_i]))
        for c_i in range(mat_full.shape[1]):
            val = mat_full[r_i, c_i]
            ax_hm.text(
                c_i, r_i, f"{val:+.1f}%", ha="center", va="center", fontsize=7.8,
                fontweight="bold" if (c_i == best_c or r_i == 6) else "normal",
                color="white" if val < -36.0 else "#111111",
            )
    cb = fig4.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02)
    cb.set_label("BD-Rate (%) vs. Baseline 000", fontsize=8.0)
    ax_hm.set_title("(a) Cross-Scene BD-Rate (%) Over Q = 15–90 (Bold = Best per Scene)", fontsize=9.2, fontweight="bold", pad=6)

    ax_sp = fig4.add_subplot(gs[1, 4:])
    mean_bd = data["mean_6scene_bd_rate_vs_000_pct"]
    for c in COMBO_ORDER:
        m = COMBO_META[c]
        bd = mean_bd[c]
        enc_t = data["q_main"][c]["encode_ms"]
        dec_t = data["q_main"][c]["decode_ms"]
        ax_sp.scatter(enc_t, -bd, color=m["color"], marker=m["marker"], s=80, edgecolor="#111111", linewidth=0.7, zorder=4)
        ax_sp.scatter(dec_t, -bd, facecolors="none", edgecolors=m["color"], marker=m["marker"], s=80, linewidth=1.5, zorder=4)
        ax_sp.plot([enc_t, dec_t], [-bd, -bd], color=m["color"], linestyle=":", linewidth=1.0, alpha=0.65)
        ax_sp.annotate(
            c, (max(enc_t, dec_t), -bd), xytext=(5, 0), textcoords="offset points",
            va="center", fontsize=7.7, fontweight="bold" if c in ("000", "001", "111") else "normal", color=m["color"],
        )
    max_ms = max(data["q_main"][c]["decode_ms"] for c in COMBO_ORDER)
    ax_sp.set_xlim(12.0, max_ms * 1.15)
    ax_sp.set_xlabel("Pure-Python Runtime at Q = 50 (ms; Filled = Ent. Enc, Open = Full Dec)", fontsize=7.5)
    ax_sp.set_ylabel("Mean BD-Rate Gain vs. 000 (% — Higher = Better)", fontsize=8.0)
    ax_sp.set_title("(b) Runtime vs. Compression Gain", fontsize=9.2, fontweight="bold", pad=6)
    ax_sp.grid(True, linestyle="--", alpha=0.30)
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)
    save_fig(fig4, os.path.join(fig_dir, "fig4_multiscene_heatmap.png"))

    # =========================================================================
    # Fig 5: Exact Bitstream Breakdown (Q = 50) & Quality Scaling (Q = 20/50/85)
    # =========================================================================
    fig5 = Figure(figsize=(12.8, 5.1), dpi=100, constrained_layout=True)
    gs = fig5.add_gridspec(1, 2, width_ratios=[1.48, 1.0])
    ax_bd = fig5.add_subplot(gs[0, 0])
    ax_q = fig5.add_subplot(gs[0, 1])

    hdrs = np.array([res_q50[c].breakdown.header_bytes for c in COMBO_ORDER], dtype=np.float64)
    spls = np.array([res_q50[c].breakdown.split_bytes for c in COMBO_ORDER], dtype=np.float64)
    mods = np.array([res_q50[c].breakdown.mode_cfl_bytes for c in COMBO_ORDER], dtype=np.float64)
    coffs = np.array([res_q50[c].breakdown.coeff_bytes for c in COMBO_ORDER], dtype=np.float64)

    ax_bd.barh(y, hdrs, height=0.60, color="#636363", label="Container / Stream Headers")
    ax_bd.barh(y, spls, left=hdrs, height=0.60, color="#fd8d3c", label="Quadtree Split Flags")
    ax_bd.barh(y, mods, left=hdrs + spls, height=0.60, color="#756bb1", label="MPM + CfL Modes/Alphas")
    ax_bd.barh(y, coffs, left=hdrs + spls + mods, height=0.60, color="#31a354", label="Transform Coeffs (DC+AC)")

    tots = hdrs + spls + mods + coffs
    max_t = float(np.max(tots))
    ax_bd.set_xlim(0.0, max_t * 1.44)
    for i, c in enumerate(COMBO_ORDER):
        r = res_q50[c]
        ax_bd.text(
            tots[i] + max_t * 0.015, y[i],
            f"{r.total_bytes:,} B  (CBF=0: {r.breakdown.zero_block_pct:.0f}%, CfL: {r.breakdown.cfl_block_pct:.0f}%)",
            va="center", ha="left", fontsize=7.4, fontweight="bold" if c in ("000", "111") else "normal",
        )
    ax_bd.set_yticks(y)
    ax_bd.set_yticklabels(labels, fontsize=8.1)
    ax_bd.set_ylim(len(COMBO_ORDER) + 1.15, -0.60)
    ax_bd.set_xlabel("Bitstream Bytes at Q = 50 (Synthetic 256×256)", fontsize=8.3)
    ax_bd.set_title("(a) Exact Bitstream Component Decomposition (Q = 50)", fontsize=9.4, fontweight="bold", pad=6)
    ax_bd.grid(axis="x", linestyle="--", alpha=0.30)
    ax_bd.legend(loc="lower center", fontsize=7.2, framealpha=0.95, ncol=2)
    ax_bd.spines["top"].set_visible(False)
    ax_bd.spines["right"].set_visible(False)

    q_idx = {q: i for i, q in enumerate(data["rd_qualities"])}
    xq = np.arange(len(non_base), dtype=np.float64)
    wq = 0.25
    q_cols = {20: "#2b8cbe", 50: "#1b9e77", 85: "#d95f02"}
    for idx_q, qv in enumerate((20, 50, 85)):
        qi = q_idx[qv]
        b0 = data["rd_bytes"]["000"][qi]
        vals = [(data["rd_bytes"][c][qi] / b0 - 1.0) * 100.0 for c in non_base]
        ax_q.bar(xq + (idx_q - 1) * wq, vals, width=wq, color=q_cols[qv], edgecolor="#222222", linewidth=0.5, label=f"Q = {qv}")
    ax_q.axhline(0.0, color="#222222", linewidth=0.9)
    ax_q.set_xticks(xq)
    ax_q.set_xticklabels(non_base, fontsize=8.0)
    ax_q.set_ylabel("File Size Delta vs. Baseline 000 (%)", fontsize=8.3)
    ax_q.set_title("(b) Compression Scaling Across Low/Med/High Quality", fontsize=9.4, fontweight="bold", pad=6)
    ax_q.grid(axis="y", linestyle="--", alpha=0.30)
    ax_q.legend(loc="lower left", fontsize=7.8, framealpha=0.95)
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)
    save_fig(fig5, os.path.join(fig_dir, "fig5_breakdown_and_scaling.png"))

    print("Generated 5 English 200-DPI IEEE figures + paper_telemetry.json successfully!")


if __name__ == "__main__":
    main()
