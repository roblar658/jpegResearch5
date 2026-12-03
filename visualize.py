"""
Visualiseringer kun for Kvadtre + Intra + Aritmetisk koding og de 3 forbedringene
(A: RDOQ, B: CfL, C: Enhetlig CABAC) over alle 2^3 = 8 kombinasjoner.
"""

from __future__ import annotations

import os
import numpy as np
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from codec import COMBO_META, COMBO_ORDER, CompressionResult


def save_all_figures(figs: dict[str, Figure], out_dir: str, dpi: int = 160) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    saved = []
    for fname, fig in figs.items():
        path = os.path.join(out_dir, fname)
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
        saved.append(path)
    return saved


# =============================================================================
# Figur 1: Oversikt over alle 8 kombinasjoner (BD-Rate + bitrate/PSNR ved Q)
# =============================================================================

def build_combinations_overview_fig(
    main_res: dict[str, CompressionResult],
    main_bd_vs_000: dict[str, float],
    scene_bd_by_combo: dict[str, list[float]] | None = None,
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    fig = Figure(figsize=(13.6, 6.2), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.18])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    y = np.arange(len(COMBO_ORDER), dtype=np.float64)
    labels = [f"{c}  {COMBO_META[c]['short']}" for c in COMBO_ORDER]
    colors = [COMBO_META[c]["color"] for c in COMBO_ORDER]
    r000 = main_res["000"]

    # Venstre: BD-Rate (%) mot Baseline 000 (6-scene snitt hvis tilgjengelig, ellers gjeldende bilde)
    if scene_bd_by_combo is not None:
        means = [float(np.mean(scene_bd_by_combo[c])) for c in COMBO_ORDER]
        mins = [float(np.min(scene_bd_by_combo[c])) for c in COMBO_ORDER]
        maxs = [float(np.max(scene_bd_by_combo[c])) for c in COMBO_ORDER]
        bars1 = ax1.barh(y, means, height=0.62, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.92)
        for i, c in enumerate(COMBO_ORDER):
            if c == "000":
                continue
            ax1.plot([mins[i], maxs[i]], [y[i], y[i]], color="#111111", linewidth=1.4, alpha=0.75)
            ax1.plot([mins[i], mins[i]], [y[i] - 0.14, y[i] + 0.14], color="#111111", linewidth=1.3, alpha=0.75)
            ax1.plot([maxs[i], maxs[i]], [y[i] - 0.14, y[i] + 0.14], color="#111111", linewidth=1.3, alpha=0.75)
        left_lim = min(mins) * 1.24
        ax1.set_xlim(left_lim, 12.0)
        for i, c in enumerate(COMBO_ORDER):
            if c == "000":
                ax1.text(0.8, y[i], "ref (0.0%)", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#333333")
            else:
                ax1.text(
                    min(means[i], mins[i]) - 1.2, y[i], f"{means[i]:+.2f}%",
                    va="center", ha="right", fontsize=8.2,
                    fontweight="bold" if c == "111" else "normal",
                    color="#7a0e1b" if c == "111" else "#114d3a",
                )
        ax1.set_xlabel("Snitt BD-Rate (%) over 6 scener mot Baseline 000 (mer negativ = bedre)", fontsize=8.4)
        ax1.set_title("(a) Multi-scene snitt BD-Rate (Q=15..90) med min–maks spenn", fontsize=9.7, fontweight="bold", pad=6)
    else:
        vals = [main_bd_vs_000[c] for c in COMBO_ORDER]
        ax1.barh(y, vals, height=0.62, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.92)
        min_v = min(vals)
        ax1.set_xlim(min(min_v * 1.28, -5.0), max(max(vals) + 6.0, 10.0))
        for i, c in enumerate(COMBO_ORDER):
            if c == "000":
                ax1.text(0.6, y[i], "ref (0.0%)", va="center", ha="left", fontsize=8.2, fontweight="bold", color="#333333")
            else:
                off = -0.9 if vals[i] <= 0 else 0.9
                ha = "right" if vals[i] <= 0 else "left"
                ax1.text(
                    vals[i] + off, y[i], f"{vals[i]:+.2f}%",
                    va="center", ha=ha, fontsize=8.2,
                    fontweight="bold" if c == "111" else "normal",
                    color="#7a0e1b" if c == "111" else "#114d3a",
                )
        ax1.set_xlabel("BD-Rate (%) på valgt bilde mot Baseline 000 (mer negativ = bedre)", fontsize=8.4)
        ax1.set_title(f"(a) BD-Rate på {image_label} mot Baseline 000", fontsize=9.7, fontweight="bold", pad=6)

    ax1.axvline(0.0, color="#222222", linewidth=1.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.set_ylim(len(COMBO_ORDER) + 0.25, -0.65)
    ax1.grid(axis="x", linestyle="--", alpha=0.30)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Høyre: Valgt bilde ved gjeldende Q — Bitrate (bpp), bytes, CR og PSNR
    bpps = [main_res[c].bpp for c in COMBO_ORDER]
    bars2 = ax2.barh(y, bpps, height=0.62, color=colors, edgecolor="#222222", linewidth=0.7, alpha=0.92)
    ax2.axvline(r000.bpp, color="#525252", linestyle=":", linewidth=1.3,
                label=f"Baseline 000 ({r000.bpp:.3f} bpp | {r000.total_bytes:,} B)")

    max_bpp = max(bpps)
    ax2.set_xlim(0.0, max_bpp * 1.82)
    for i, (bar, c) in enumerate(zip(bars2, COMBO_ORDER)):
        r = main_res[c]
        dpct = (r.total_bytes / r000.total_bytes - 1.0) * 100.0
        txt = (
            f"{r.bpp:.3f} bpp | {r.total_bytes:,} B ({dpct:+.1f}%) | "
            f"{r.compression_ratio:.1f}× | {r.psnr_db:.2f} dB"
        )
        ax2.text(
            bar.get_width() + max_bpp * 0.018, y[i], txt,
            va="center", ha="left", fontsize=7.7,
            fontweight="bold" if c in ("000", "111") else "normal",
            color="#7a0e1b" if c == "111" else "#222222",
        )

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(COMBO_ORDER))
    ax2.set_ylim(len(COMBO_ORDER) + 0.45, -0.65)
    ax2.set_xlabel(f"Bitrate ved Q={r000.quality} (bpp — lavere er bedre)", fontsize=8.4)
    ax2.set_title(
        f"(b) {image_label} ({r000.original_shape[1]}×{r000.original_shape[0]}, Q={r000.quality}) — Bitrate, CR og PSNR",
        fontsize=9.7, fontweight="bold", pad=6,
    )
    ax2.grid(axis="x", linestyle="--", alpha=0.30)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Kvadtre ({r000.min_block_size}–{r000.max_block_size}) + Intra + Adaptiv Aritmetisk: Alle 2³ = 8 kombinasjoner\n"
        "A = MSE-optimal RDOQ  |  B = Chroma-from-Luma (CfL)  |  C = Enhetlig ren-binær CABAC (100 % roundtrip-verifisert)",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 2: RD-kurver + Eksakt 2^3 Faktoriell Yates-analyse
# =============================================================================

def build_rd_and_factorial_fig(
    qualities: list[int],
    rd_by_combo: dict[str, list[CompressionResult]],
    main_bd_vs_000: dict[str, float],
    factorial_main_effects: dict[str, float],
    factorial_mean_effects: dict[str, float] | None = None,
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    fig = Figure(figsize=(13.6, 6.0), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.20, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    for c in COMBO_ORDER:
        m = COMBO_META[c]
        bpps = [r.bpp for r in rd_by_combo[c]]
        psnrs = [r.psnr_db for r in rd_by_combo[c]]
        lw = 2.4 if c in ("000", "111") else 1.45
        ms = 7.0 if c == "111" else 4.8
        bd_s = "ref" if c == "000" else f"{main_bd_vs_000[c]:+.1f}%"
        ax1.plot(
            bpps, psnrs,
            color=m["color"], linestyle=m["linestyle"], marker=m["marker"],
            linewidth=lw, markersize=ms,
            alpha=0.95 if c in ("000", "111", "011", "110") else 0.84,
            label=f"{c} {m['short']} ({bd_s})",
        )

    ax1.set_xlabel("Bitrate (bits per piksel — lavere er bedre)", fontsize=8.8)
    ax1.set_ylabel("PSNR (dB — høyere er bedre)", fontsize=8.8)
    ax1.set_title(f"(a) Rate-Distortion-kurver på {image_label} (Q = {min(qualities)}..{max(qualities)})", fontsize=9.8, fontweight="bold", pad=6)
    ax1.grid(True, linestyle="--", alpha=0.30)
    ax1.legend(loc="lower right", fontsize=7.8, framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    terms = ["A (RDOQ)", "B (CfL)", "C (CABAC)", "A×B", "A×C", "B×C", "A×B×C"]
    x = np.arange(len(terms), dtype=np.float64)
    v_main = [factorial_main_effects[t] for t in terms]

    if factorial_mean_effects is not None:
        w = 0.36
        v_mean = [factorial_mean_effects[t] for t in terms]
        b1 = ax2.bar(x - w / 2, v_mean, width=w, color="#1b9e77", edgecolor="#222222", linewidth=0.65,
                     label="Snitt over 6 scener (Q=15..90)")
        b2 = ax2.bar(x + w / 2, v_main, width=w, color="#2b8cbe", edgecolor="#222222", linewidth=0.65, alpha=0.88,
                     label=f"{image_label} (Q={min(qualities)}..{max(qualities)})")
        bar_groups = (b1, b2)
        all_vals = v_mean + v_main
    else:
        b1 = ax2.bar(x, v_main, width=0.56, color="#2b8cbe", edgecolor="#222222", linewidth=0.65,
                     label=f"{image_label} (Q={min(qualities)}..{max(qualities)})")
        bar_groups = (b1,)
        all_vals = v_main

    ax2.axhline(0.0, color="#222222", linewidth=0.9)
    ax2.axvline(2.5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)

    ymin = min(all_vals) - 4.5
    ymax = max(max(all_vals), 4.0) + 4.5
    ax2.set_ylim(ymin, ymax)
    ax2.text(1.0, ymax - 1.2, "Hovedeffekter", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#333333")
    ax2.text(4.5, ymax - 1.2, "Interaksjoner (Yates-kontrast)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#333333")

    for bars in bar_groups:
        for bar in bars:
            hv = bar.get_height()
            va = "top" if hv < 0 else "bottom"
            off = -0.45 if hv < 0 else 0.45
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0, hv + off, f"{hv:+.1f}%",
                ha="center", va=va, fontsize=7.4, fontweight="bold" if abs(hv) >= 5.0 else "normal",
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(terms, fontsize=8.2, rotation=15)
    ax2.set_ylabel("Faktoreffekt på BD-Rate (%-poeng mot 000)", fontsize=8.8)
    ax2.set_title("(b) Eksakt 2³ faktoriell dekomponering (Yates-kontraster)", fontsize=9.8, fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", alpha=0.30)
    ax2.legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Rate-Distortion-kurver og faktoriell samspillanalyse for A (RDOQ), B (CfL) og C (Enhetlig CABAC)",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 3: Multi-scene 6x7 BD-Rate fargekart + Hastighet vs. Kompresjon
# =============================================================================

def build_multiscene_and_speed_fig(
    scenes: list[tuple[str, np.ndarray]],
    scene_bd_matrix: np.ndarray,
    q50_base_bytes: list[int],
    q50_base_psnr: list[float],
    main_res: dict[str, CompressionResult],
    mean_bd_by_combo: dict[str, float],
) -> Figure:
    non_base = [c for c in COMBO_ORDER if c != "000"]
    fig = Figure(figsize=(13.8, 7.6), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, 6, height_ratios=[0.85, 2.25])

    for i, (sname, simg) in enumerate(scenes):
        ax_t = fig.add_subplot(gs[0, i])
        ax_t.imshow(simg)
        ax_t.set_title(f"{sname}\n000: {q50_base_bytes[i]:,} B | {q50_base_psnr[i]:.1f} dB", fontsize=7.6, pad=3)
        ax_t.set_xticks([])
        ax_t.set_yticks([])

    ax_hm = fig.add_subplot(gs[1, :4])
    mean_row = scene_bd_matrix.mean(axis=0, keepdims=True)
    mat_full = np.vstack([scene_bd_matrix, mean_row])

    vmin = min(-60.0, float(np.min(mat_full)))
    vmax = float(np.max(mat_full))
    if vmax <= 0.0:
        im = ax_hm.imshow(mat_full, cmap="YlGn_r", vmin=vmin, vmax=0.0, aspect="auto")
    else:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=max(5.0, vmax))
        im = ax_hm.imshow(mat_full, cmap="RdYlGn_r", norm=norm, aspect="auto")

    row_labels = [s.replace("\n", " ") for s, _ in scenes] + ["SNITT (6 scener)"]
    col_labels = [f"{c}\n{COMBO_META[c]['short']}" for c in non_base]
    ax_hm.set_xticks(np.arange(len(non_base)))
    ax_hm.set_xticklabels(col_labels, fontsize=7.6, rotation=15, ha="right")
    ax_hm.set_yticks(np.arange(len(row_labels)))
    ax_hm.set_yticklabels(row_labels, fontsize=8.3)
    ax_hm.axhline(5.5, color="#111111", linewidth=1.8)

    for r_i in range(mat_full.shape[0]):
        best_c = int(np.argmin(mat_full[r_i]))
        for c_i in range(mat_full.shape[1]):
            val = mat_full[r_i, c_i]
            txt_col = "white" if val < -36.0 else "#111111"
            ax_hm.text(
                c_i, r_i, f"{val:+.1f}%",
                ha="center", va="center", fontsize=7.9,
                fontweight="bold" if (c_i == best_c or r_i == 6) else "normal",
                color=txt_col,
            )

    cb = fig.colorbar(im, ax=ax_hm, fraction=0.032, pad=0.02)
    cb.set_label("BD-Rate (%) mot Baseline 000", fontsize=8.2)
    ax_hm.set_title("(a) BD-Rate (%) over alle 6 bildeklasser (Q = 15..90) — fet = best per scene", fontsize=9.5, fontweight="bold", pad=6)

    ax_sp = fig.add_subplot(gs[1, 4:])
    for c in COMBO_ORDER:
        r = main_res[c]
        m = COMBO_META[c]
        bd = mean_bd_by_combo[c]
        enc_t = r.breakdown.encode_ms
        dec_t = r.breakdown.decode_ms
        ax_sp.scatter(enc_t, -bd, color=m["color"], marker=m["marker"], s=85, edgecolor="#111111", linewidth=0.7, zorder=4)
        ax_sp.scatter(dec_t, -bd, facecolors="none", edgecolors=m["color"], marker=m["marker"], s=85, linewidth=1.6, zorder=4)
        ax_sp.plot([enc_t, dec_t], [-bd, -bd], color=m["color"], linestyle=":", linewidth=1.0, alpha=0.65)
        ax_sp.annotate(
            c, (max(enc_t, dec_t), -bd), xytext=(5, 0), textcoords="offset points",
            va="center", fontsize=7.8,
            fontweight="bold" if c in ("000", "001", "111") else "normal",
            color=m["color"],
        )

    max_ms = max(max(main_res[c].breakdown.encode_ms, main_res[c].breakdown.decode_ms) for c in COMBO_ORDER)
    ax_sp.set_xlim(max(0.0, min(main_res[c].breakdown.encode_ms for c in COMBO_ORDER) * 0.7), max_ms * 1.15)
    ax_sp.set_xlabel("Tid i ren Python ved Q=50 (ms — fylt = entropi-enc, åpen = full dec)", fontsize=7.8)
    ax_sp.set_ylabel("Snitt BD-Rate-gevinst mot 000 (% — høyere er bedre)", fontsize=8.2)
    ax_sp.set_title("(b) Hastighet vs. kompresjonsgevinst", fontsize=9.5, fontweight="bold", pad=6)
    ax_sp.grid(True, linestyle="--", alpha=0.30)
    ax_sp.spines["top"].set_visible(False)
    ax_sp.spines["right"].set_visible(False)

    fig.suptitle(
        "Generalisering over 6 ulike bildeklasser og kjøretid for alle 2³ = 8 kombinasjoner",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig


# =============================================================================
# Figur 4: Bitstrøm-dekomponering + Kvalitetsskalering + Visuell & CfL-kart
# =============================================================================

def build_breakdown_and_visual_fig(
    orig_rgb: np.ndarray,
    main_res: dict[str, CompressionResult],
    q_delta_map: dict[int, dict[str, float]],
    image_label: str = "Syntetisk testbilde",
) -> Figure:
    fig = Figure(figsize=(13.6, 8.2), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0])

    r000 = main_res["000"]
    r111 = main_res["111"]

    ax_bd = fig.add_subplot(gs[0, :2])
    y = np.arange(len(COMBO_ORDER), dtype=np.float64)
    hdrs = np.array([main_res[c].breakdown.header_bytes for c in COMBO_ORDER], dtype=np.float64)
    spls = np.array([main_res[c].breakdown.split_bytes for c in COMBO_ORDER], dtype=np.float64)
    mods = np.array([main_res[c].breakdown.mode_cfl_bytes for c in COMBO_ORDER], dtype=np.float64)
    coffs = np.array([main_res[c].breakdown.coeff_bytes for c in COMBO_ORDER], dtype=np.float64)

    ax_bd.barh(y, hdrs, height=0.60, color="#636363", label="Container-/strømheader")
    ax_bd.barh(y, spls, left=hdrs, height=0.60, color="#fd8d3c", label="Kvadtre splittflagg")
    ax_bd.barh(y, mods, left=hdrs + spls, height=0.60, color="#756bb1", label="MPM + CfL-moduser/alpha")
    ax_bd.barh(y, coffs, left=hdrs + spls + mods, height=0.60, color="#31a354", label="Transformkoeffisienter (DC+AC)")

    tots = hdrs + spls + mods + coffs
    max_t = float(np.max(tots))
    ax_bd.set_xlim(0.0, max_t * 1.40)
    for i, c in enumerate(COMBO_ORDER):
        r = main_res[c]
        ax_bd.text(
            tots[i] + max_t * 0.015, y[i],
            f"{r.total_bytes:,} B  (CBF=0: {r.breakdown.zero_block_pct:.0f}%, CfL: {r.breakdown.cfl_block_pct:.0f}%)",
            va="center", ha="left", fontsize=7.6,
            fontweight="bold" if c in ("000", "111") else "normal",
        )

    ax_bd.set_yticks(y)
    ax_bd.set_yticklabels([f"{c} {COMBO_META[c]['short']}" for c in COMBO_ORDER], fontsize=8.3)
    ax_bd.set_ylim(len(COMBO_ORDER) + 1.05, -0.60)
    ax_bd.set_xlabel(f"Bytes ved Q={r000.quality} ({image_label})", fontsize=8.5)
    ax_bd.set_title("(a) Eksakt bitstrøm-dekomponering og andel null-blokker / CfL-blokker", fontsize=9.6, fontweight="bold", pad=6)
    ax_bd.grid(axis="x", linestyle="--", alpha=0.30)
    ax_bd.legend(loc="lower center", fontsize=7.5, framealpha=0.95, ncol=4)
    ax_bd.spines["top"].set_visible(False)
    ax_bd.spines["right"].set_visible(False)

    ax_q = fig.add_subplot(gs[0, 2])
    non_base = [c for c in COMBO_ORDER if c != "000"]
    xq = np.arange(len(non_base), dtype=np.float64)
    q_keys = sorted(q_delta_map.keys())
    wq = 0.75 / max(1, len(q_keys))
    palette = ["#2b8cbe", "#1b9e77", "#d95f02"]
    for idx_q, qv in enumerate(q_keys):
        vals = [q_delta_map[qv][c] for c in non_base]
        offset_x = (idx_q - (len(q_keys) - 1) / 2.0) * wq
        ax_q.bar(xq + offset_x, vals, width=wq, color=palette[idx_q % len(palette)], edgecolor="#222222", linewidth=0.5, label=f"Q={qv}")
    ax_q.axhline(0.0, color="#222222", linewidth=0.9)
    ax_q.set_xticks(xq)
    ax_q.set_xticklabels(non_base, fontsize=8.0)
    ax_q.set_ylabel("Filstørrelse vs. Baseline 000 (%)", fontsize=8.3)
    ax_q.set_title(f"(b) Skalering over kvalitet Q={' / '.join(str(k) for k in q_keys)}", fontsize=9.6, fontweight="bold", pad=6)
    ax_q.grid(axis="y", linestyle="--", alpha=0.30)
    ax_q.legend(loc="lower left", fontsize=7.9, framealpha=0.95)
    ax_q.spines["top"].set_visible(False)
    ax_q.spines["right"].set_visible(False)

    ax_v1 = fig.add_subplot(gs[1, 0])
    ax_v1.imshow(r000.reconstructed)
    ax_v1.set_title(
        f"(c) Baseline 000 (Q={r000.quality})\n{r000.total_bytes:,} B ({r000.bpp:.3f} bpp) | PSNR = {r000.psnr_db:.2f} dB",
        fontsize=8.6, fontweight="bold",
    )
    ax_v1.set_xticks([])
    ax_v1.set_yticks([])

    ax_v2 = fig.add_subplot(gs[1, 1])
    ax_v2.imshow(r111.reconstructed)
    diff_b = (r111.total_bytes / r000.total_bytes - 1.0) * 100.0
    diff_p = r111.psnr_db - r000.psnr_db
    ax_v2.set_title(
        f"(d) +A+B+C: RDOQ + CfL + CABAC (Q={r111.quality})\n{r111.total_bytes:,} B ({diff_b:+.1f}%) | PSNR = {r111.psnr_db:.2f} dB ({diff_p:+.2f} dB)",
        fontsize=8.6, fontweight="bold", color="#7a0e1b",
    )
    ax_v2.set_xticks([])
    ax_v2.set_yticks([])

    ax_v3 = fig.add_subplot(gs[1, 2])
    cb_m = r111.cb_mode_map
    cr_m = r111.cr_mode_map
    if cb_m is not None and cr_m is not None:
        vis_map = (cb_m == 8).astype(np.int32) + 2 * (cr_m == 8).astype(np.int32)
        cmap_cfl = ListedColormap(["#e8ecf1", "#2b8cbe", "#31a354", "#b2182b"])
        ax_v3.imshow(vis_map, cmap=cmap_cfl, vmin=0, vmax=3, interpolation="nearest")
        handles = [
            Patch(facecolor="#e8ecf1", edgecolor="#555555", label="Romlig (0–7)"),
            Patch(facecolor="#2b8cbe", edgecolor="#555555", label="CfL kun Cb"),
            Patch(facecolor="#31a354", edgecolor="#555555", label="CfL kun Cr"),
            Patch(facecolor="#b2182b", edgecolor="#555555", label="CfL Cb + Cr"),
        ]
        ax_v3.legend(handles=handles, loc="lower right", fontsize=7.0, framealpha=0.92)
    else:
        ax_v3.imshow(orig_rgb)
    ax_v3.set_title(
        f"(e) CfL-aktivitet i krominans (111, Q={r111.quality})\n{r111.cfl_block_count}/{r111.chroma_block_count} blokker ({r111.breakdown.cfl_block_pct:.1f}%) valgte CfL",
        fontsize=8.6, fontweight="bold",
    )
    ax_v3.set_xticks([])
    ax_v3.set_yticks([])

    fig.suptitle(
        "Bitstrøm-dekomponering, kvalitetsskalering og visuell effekt av RDOQ + CfL + Enhetlig CABAC",
        fontsize=10.6,
        fontweight="bold",
    )
    return fig
