"""
Hovedprogram (CLI + GUI) for Kvadtre + Intra + Adaptiv Aritmetisk koding
med 3 forbedringer (A: RDOQ, B: CfL, C: Enhetlig CABAC) og full 2^3 = 8 evaluering.

Eksempler:
    python main.py                        # Start interaktivt GUI
    python main.py --no-gui               # Full 2^3 CLI-benchmark + 6 scener + 4 PNG + CSV/JSON
    python main.py --no-gui --image x.jpg # Kjør på eget bilde
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import time
import numpy as np

from codec import (
    COMBO_META,
    COMBO_ORDER,
    COMBO_SPECS,
    CompressionResult,
    compress_all_8_combinations,
    compute_bd_rate,
    compute_factorial_effects,
    compute_multiplicative_synergy,
)
from constants import ALL_BLOCK_SIZES
from predictors import warmup_predictor_cache
from test_images import generate_multiscene_suite, load_image
from visualize import (
    build_breakdown_and_visual_fig,
    build_combinations_overview_fig,
    build_multiscene_and_speed_fig,
    build_rd_and_factorial_fig,
    save_all_figures,
)


def run_benchmark(
    image_path: str | None = None,
    quality: int = 50,
    min_block_size: int = 4,
    max_block_size: int = 32,
    max_size: int = 384,
    out_dir: str | None = None,
    timing_repeats: int = 5,
    scene_size: int = 256,
    skip_multiscene: bool = False,
) -> dict:
    warmup_predictor_cache()
    save_dir = out_dir or os.path.dirname(os.path.abspath(__file__))
    os.makedirs(save_dir, exist_ok=True)

    img = load_image(image_path, max_size=max_size)
    label = os.path.basename(image_path) if image_path else "Syntetisk testbilde"
    t0 = time.perf_counter()

    print(
        f"Kjører 2^3 = 8 faktoriell benchmark på {label} ({img.shape[1]}x{img.shape[0]}) | "
        f"Kvadtre {min_block_size}..{max_block_size} + Intra + Aritmetisk | Q={quality}"
    )

    # 1. Hovedbilde ved valgt Q (timing + full roundtrip + moduskart)
    main_res = compress_all_8_combinations(
        img,
        quality=quality,
        min_block_size=min_block_size,
        max_block_size=max_block_size,
        verify_roundtrip=True,
        measure_decode_time=True,
        timing_repeats=timing_repeats,
        need_maps=True,
    )
    for c, r in main_res.items():
        if not r.roundtrip_verified:
            raise RuntimeError(f"Roundtrip-verifisering feilet for {c} ved Q={quality}!")

    # 2. Full RD-kurve på hovedbildet over 9 kvaliteter
    qualities = sorted({10, 20, 30, 40, 50, 65, 75, 85, 92, int(quality)})
    rd_by_combo: dict[str, list[CompressionResult]] = {c: [] for c in COMBO_ORDER}
    q_delta_map: dict[int, dict[str, float]] = {}

    for q in qualities:
        if q == quality:
            res_q = main_res
        else:
            res_q = compress_all_8_combinations(
                img,
                quality=q,
                min_block_size=min_block_size,
                max_block_size=max_block_size,
                verify_roundtrip=(q in (20, 85)),
                measure_decode_time=False,
                need_maps=False,
            )
        for c in COMBO_ORDER:
            assert res_q[c].roundtrip_verified
            rd_by_combo[c].append(res_q[c])
        if q in (20, quality, 85):
            b0 = res_q["000"].total_bytes
            q_delta_map[q] = {c: (res_q[c].total_bytes / b0 - 1.0) * 100.0 for c in COMBO_ORDER}

    base_bpp = [r.bpp for r in rd_by_combo["000"]]
    base_psnr = [r.psnr_db for r in rd_by_combo["000"]]
    main_bd_vs_000 = {
        c: (0.0 if c == "000" else compute_bd_rate(base_bpp, base_psnr, [r.bpp for r in rd_by_combo[c]], [r.psnr_db for r in rd_by_combo[c]]))
        for c in COMBO_ORDER
    }
    factorial_main = compute_factorial_effects(main_bd_vs_000)

    # 3. Multi-scene evaluering (6 scener x 5 kvaliteter x 8 kombinasjoner)
    scene_bd_by_combo: dict[str, list[float]] | None = None
    mean_bd_vs_000: dict[str, float] | None = None
    factorial_mean: dict[str, float] | None = None
    synergy_mean: dict[str, dict[str, float]] | None = None
    multiscene_records: list[dict] = []
    scenes = []
    q50_base_bytes: list[int] = []
    q50_base_psnr: list[float] = []

    if not skip_multiscene:
        print(f"Kjører multi-scene evaluering (6 scener, {scene_size}x{scene_size}, Q=[15, 30, 50, 75, 90]) ...")
        scenes = generate_multiscene_suite(scene_size)
        ms_qs = [15, 30, 50, 75, 90]
        scene_bd_by_combo = {c: [] for c in COMBO_ORDER}

        for sname, simg in scenes:
            clean_name = sname.replace("\n", " ")
            s_rd: dict[str, list[CompressionResult]] = {c: [] for c in COMBO_ORDER}
            q50_res_s = None
            for mq in ms_qs:
                r8 = compress_all_8_combinations(
                    simg,
                    quality=mq,
                    min_block_size=min_block_size,
                    max_block_size=max_block_size,
                    verify_roundtrip=(mq == 50),
                    measure_decode_time=False,
                    need_maps=False,
                )
                for c in COMBO_ORDER:
                    assert r8[c].roundtrip_verified
                    s_rd[c].append(r8[c])
                if mq == 50:
                    q50_res_s = r8

            sb0 = [r.bpp for r in s_rd["000"]]
            sp0 = [r.psnr_db for r in s_rd["000"]]
            s_bd = {
                c: (0.0 if c == "000" else compute_bd_rate(sb0, sp0, [r.bpp for r in s_rd[c]], [r.psnr_db for r in s_rd[c]]))
                for c in COMBO_ORDER
            }
            for c in COMBO_ORDER:
                scene_bd_by_combo[c].append(s_bd[c])

            q50_base_bytes.append(q50_res_s["000"].total_bytes)
            q50_base_psnr.append(q50_res_s["000"].psnr_db)
            multiscene_records.append({
                "scene": clean_name,
                "q50_bytes": {c: q50_res_s[c].total_bytes for c in COMBO_ORDER},
                "q50_psnr_db": {c: round(q50_res_s[c].psnr_db, 4) for c in COMBO_ORDER},
                "bd_rate_vs_000_pct": {c: round(s_bd[c], 3) for c in COMBO_ORDER},
                "factorial_effects_pct": {k: round(v, 3) for k, v in compute_factorial_effects(s_bd).items()},
            })

        mean_bd_vs_000 = {c: float(np.mean(scene_bd_by_combo[c])) for c in COMBO_ORDER}
        factorial_mean = compute_factorial_effects(mean_bd_vs_000)
        synergy_mean = compute_multiplicative_synergy(mean_bd_vs_000)

    # 4. Skriv konsise resultattabeller til stdout
    hdr = (
        f"{'Kombo':<5} | {'Konfigurasjon':<28} | {'Bytes':>6} | {'BPP':>6} | {'CR':>6} | "
        f"{'PSNR':>6} | {'Bilde BD%':>9} | {'6-sc BD%':>8} | {'Enc ms':>6} | {'Dec ms':>6} | {'OK'}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for c in COMBO_ORDER:
        r = main_res[c]
        bd = r.breakdown
        s_bd = "ref" if c == "000" else f"{main_bd_vs_000[c]:+.2f}%"
        m_bd = "-" if mean_bd_vs_000 is None else ("ref" if c == "000" else f"{mean_bd_vs_000[c]:+.2f}%")
        print(
            f"{c:<5} | {COMBO_META[c]['label']:<28} | {r.total_bytes:>6,} | "
            f"{r.bpp:>6.3f} | {r.compression_ratio:>5.1f}x | {r.psnr_db:>6.2f} | "
            f"{s_bd:>9} | {m_bd:>8} | {bd.encode_ms:>6.1f} | {bd.decode_ms:>6.1f} | "
            f"{'OK' if r.roundtrip_verified else 'FEIL'}"
        )

    non_base = [c for c in COMBO_ORDER if c != "000"]
    if multiscene_records and mean_bd_vs_000 is not None:
        print("\n--- Multi-scene BD-Rate (%) mot Baseline 000 (Q = 15..90) ---")
        ms_hdr = f"{'Scene':<22} | " + " | ".join(f"{c:>7}" for c in non_base)
        print(ms_hdr)
        print("-" * len(ms_hdr))
        for rec in multiscene_records:
            vals = " | ".join(f"{rec['bd_rate_vs_000_pct'][c]:>+6.2f}%" for c in non_base)
            print(f"{rec['scene']:<22} | {vals}")
        print("-" * len(ms_hdr))
        print(f"{'SNITT (6 scener)':<22} | " + " | ".join(f"{mean_bd_vs_000[c]:>+6.2f}%" for c in non_base))

    print("\n--- Eksakt 2^3 Faktoriell Analyse (Yates-kontraster på BD-Rate % mot 000) ---")
    for term in ("A (RDOQ)", "B (CfL)", "C (CABAC)", "A×B", "A×C", "B×C", "A×B×C"):
        if factorial_mean is not None:
            print(f"  {term:<10}: 6-scene snitt = {factorial_mean[term]:+6.2f}%-p  |  {label} = {factorial_main[term]:+6.2f}%-p")
        else:
            print(f"  {term:<10}: {label} = {factorial_main[term]:+6.2f}%-p")

    if synergy_mean is not None:
        print("\n--- Multiplikativ synergi (observert vs. uavhengig produkt over 6 scener) ---")
        for k, d in synergy_mean.items():
            print(f"  {k:<12}: observert {d['observed_pct']:+6.2f}%  vs. uavhengig {d['expected_indep_pct']:+6.2f}%  (synergi {d['synergy_pct']:+5.2f}%-p)")

    # 5. Generer og lagre figurer
    figs = {
        "fig1_combinations_overview.png": build_combinations_overview_fig(
            main_res=main_res,
            main_bd_vs_000=main_bd_vs_000,
            scene_bd_by_combo=scene_bd_by_combo,
            image_label=label,
        ),
        "fig2_rd_curves_and_factorial.png": build_rd_and_factorial_fig(
            qualities=qualities,
            rd_by_combo=rd_by_combo,
            main_bd_vs_000=main_bd_vs_000,
            factorial_main_effects=factorial_main,
            factorial_mean_effects=factorial_mean,
            image_label=label,
        ),
        "fig4_breakdown_and_visual.png": build_breakdown_and_visual_fig(
            orig_rgb=img,
            main_res=main_res,
            q_delta_map=q_delta_map,
            image_label=label,
        ),
    }
    if multiscene_records and mean_bd_vs_000 is not None:
        scene_bd_matrix = np.array(
            [[rec["bd_rate_vs_000_pct"][c] for c in non_base] for rec in multiscene_records],
            dtype=np.float64,
        )
        figs["fig3_multiscene_heatmap.png"] = build_multiscene_and_speed_fig(
            scenes=scenes,
            scene_bd_matrix=scene_bd_matrix,
            q50_base_bytes=q50_base_bytes,
            q50_base_psnr=q50_base_psnr,
            main_res=main_res,
            mean_bd_by_combo=mean_bd_vs_000,
        )
    saved_figs = save_all_figures(figs, save_dir)

    # 6. Lagre CSV + JSON
    csv_path = os.path.join(save_dir, "benchmark_summary.csv")
    b0 = main_res["000"].total_bytes
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([
            "combo", "use_rdoq", "use_cfl", "use_cabac", "label", "quality",
            "total_bytes", "bpp", "compression_ratio", "psnr_db",
            "delta_bytes_vs_000_pct", "image_bd_rate_vs_000_pct", "mean_6scene_bd_rate_vs_000_pct",
            "header_bytes", "split_bytes", "mode_cfl_bytes", "coeff_bytes",
            "zero_block_pct", "cfl_block_pct", "encode_ms", "decode_ms", "roundtrip_ok",
        ])
        for code, u_r, u_f, u_c in COMBO_SPECS:
            r = main_res[code]
            bd = r.breakdown
            m6 = f"{mean_bd_vs_000[code]:.4f}" if mean_bd_vs_000 is not None else ""
            w.writerow([
                code, u_r, u_f, u_c, COMBO_META[code]["label"], r.quality,
                r.total_bytes, f"{r.bpp:.6f}", f"{r.compression_ratio:.4f}", f"{r.psnr_db:.4f}",
                f"{(r.total_bytes / b0 - 1.0) * 100.0:.4f}", f"{main_bd_vs_000[code]:.4f}", m6,
                bd.header_bytes, f"{bd.split_bytes:.2f}", f"{bd.mode_cfl_bytes:.2f}", f"{bd.coeff_bytes:.2f}",
                f"{bd.zero_block_pct:.2f}", f"{bd.cfl_block_pct:.2f}",
                f"{bd.encode_ms:.3f}", f"{bd.decode_ms:.3f}", r.roundtrip_verified,
            ])

    json_payload = {
        "image": label,
        "shape": list(img.shape),
        "quality": quality,
        "quadtree": [min_block_size, max_block_size],
        "improvements": {
            "A": "RDOQ (MSE-optimal trellis quantization + exact EOB truncation)",
            "B": "CfL (Chroma-from-Luma cross-component intra prediction, 32 quantized alphas)",
            "C": "Unified CABAC (single pure-binary context-adaptive arithmetic bitstream)",
        },
        "q_main": {
            c: {
                "bytes": main_res[c].total_bytes,
                "bpp": round(main_res[c].bpp, 5),
                "cr": round(main_res[c].compression_ratio, 3),
                "psnr_db": round(main_res[c].psnr_db, 4),
                "delta_bytes_vs_000_pct": round((main_res[c].total_bytes / b0 - 1.0) * 100.0, 3),
                "header_bytes": main_res[c].breakdown.header_bytes,
                "split_bytes": round(main_res[c].breakdown.split_bytes, 2),
                "mode_cfl_bytes": round(main_res[c].breakdown.mode_cfl_bytes, 2),
                "coeff_bytes": round(main_res[c].breakdown.coeff_bytes, 2),
                "zero_block_pct": round(main_res[c].breakdown.zero_block_pct, 2),
                "cfl_block_pct": round(main_res[c].breakdown.cfl_block_pct, 2),
                "encode_ms": round(main_res[c].breakdown.encode_ms, 3),
                "decode_ms": round(main_res[c].breakdown.decode_ms, 3),
                "roundtrip_ok": main_res[c].roundtrip_verified,
            }
            for c in COMBO_ORDER
        },
        "rd_qualities": qualities,
        "rd_bytes": {c: [r.total_bytes for r in rd_by_combo[c]] for c in COMBO_ORDER},
        "rd_bpp": {c: [round(r.bpp, 5) for r in rd_by_combo[c]] for c in COMBO_ORDER},
        "rd_psnr_db": {c: [round(r.psnr_db, 4) for r in rd_by_combo[c]] for c in COMBO_ORDER},
        "image_bd_rate_vs_000_pct": {c: round(main_bd_vs_000[c], 4) for c in COMBO_ORDER},
        "mean_6scene_bd_rate_vs_000_pct": ({c: round(mean_bd_vs_000[c], 4) for c in COMBO_ORDER} if mean_bd_vs_000 else None),
        "factorial_effects_image_pct": {k: round(v, 4) for k, v in factorial_main.items()},
        "factorial_effects_6scene_mean_pct": ({k: round(v, 4) for k, v in factorial_mean.items()} if factorial_mean else None),
        "multiplicative_synergy_6scene": synergy_mean,
        "multiscene": multiscene_records,
    }
    json_path = os.path.join(save_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(json_payload, fh, indent=2, ensure_ascii=False)

    elapsed = time.perf_counter() - t0
    print(f"\nFerdig på {elapsed:.2f} s! Lagret {len(saved_figs)} PNG-figurer + CSV/JSON i {save_dir}:")
    for p in sorted(saved_figs):
        print(f"  - {os.path.basename(p)}")
    print(f"  - {os.path.basename(csv_path)}")
    print(f"  - {os.path.basename(json_path)}")
    return json_payload


def main():
    parser = argparse.ArgumentParser(
        description="Kvadtre + Intra + Aritmetisk koding: 3 forbedringer (RDOQ, CfL, CABAC) og alle 2^3 = 8 kombinasjoner."
    )
    parser.add_argument("file", nargs="?", default=None, help="Valgfri bildefil.")
    parser.add_argument("--image", type=str, default=None, help="Sti til eget bilde.")
    parser.add_argument("--quality", type=int, default=50, help="Kvalitet 1..100 (standard: 50).")
    parser.add_argument("--min-block", type=int, choices=ALL_BLOCK_SIZES, default=4, help="Minste blokkstørrelse.")
    parser.add_argument("--max-block", type=int, choices=ALL_BLOCK_SIZES, default=32, help="Største blokkstørrelse.")
    parser.add_argument("--max-size", type=int, default=384, help="Maks bildebredde/-høyde i px.")
    parser.add_argument("--out-dir", type=str, default=None, help="Mappe for PNG/CSV/JSON.")
    parser.add_argument("--timing-repeats", type=int, default=5, help="Repetisjoner for tidsmåling.")
    parser.add_argument("--skip-multiscene", action="store_true", help="Hopp over 6-scene evaluering.")
    parser.add_argument("--no-gui", action="store_true", help="Kjør CLI-benchmark uten GUI.")
    args = parser.parse_args()

    img_arg = args.image or args.file
    mn, mx = min(args.min_block, args.max_block), max(args.min_block, args.max_block)
    if args.no_gui:
        run_benchmark(
            image_path=img_arg,
            quality=args.quality,
            min_block_size=mn,
            max_block_size=mx,
            max_size=args.max_size,
            out_dir=args.out_dir,
            timing_repeats=args.timing_repeats,
            skip_multiscene=args.skip_multiscene,
        )
    else:
        from gui import launch_gui

        launch_gui(image_path=img_arg, quality=args.quality, min_block_size=mn, max_block_size=mx)


if __name__ == "__main__":
    main()
