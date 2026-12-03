"""
Interaktivt GUI for å utforske alle 2^3 = 8 kombinasjoner av de 3 forbedringene
(A: RDOQ, B: CfL, C: Enhetlig CABAC) på Kvadtre + Intra + Aritmetisk koding.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from codec import (
    COMBO_META,
    COMBO_ORDER,
    EncodeCancelled,
    compress_all_8_combinations,
    compute_bd_rate,
    compute_factorial_effects,
)
from constants import ALL_BLOCK_SIZES
from predictors import warmup_predictor_cache
from test_images import clean_file_path, generate_multiscene_suite, list_sibling_images, load_image
from visualize import (
    build_breakdown_and_visual_fig,
    build_combinations_overview_fig,
    build_multiscene_and_speed_fig,
    build_rd_and_factorial_fig,
    save_all_figures,
)

_BS_DISPLAY_TO_INT = {f"{n}×{n}": n for n in ALL_BLOCK_SIZES}


class ImprovementsGUI(tk.Tk):
    """Interaktivt GUI for 2^3 = 8 kombinasjoner av RDOQ + CfL + Enhetlig CABAC."""

    def __init__(
        self,
        initial_image: str | None = None,
        initial_quality: int = 50,
        initial_min_bs: int = 4,
        initial_max_bs: int = 32,
    ):
        super().__init__()
        self.title("Kvadtre + Intra + Aritmetisk — 3 forbedringer (RDOQ · CfL · CABAC) & 2³ kombinasjoner")
        self.geometry("1300x810")
        self.minsize(1020, 680)

        self.image_path: str | None = clean_file_path(initial_image) if initial_image else None
        self.folder_images: list[str] = list_sibling_images(self.image_path) if self.image_path else []
        self.current_figs: dict = {}
        self.canvas_widgets: dict[str, tuple[FigureCanvasTkAgg, NavigationToolbar2Tk]] = {}
        self._cancel_event = threading.Event()
        self._run_id = 0
        self._last_main_res: dict | None = None

        self.quality_var = tk.IntVar(value=int(initial_quality))
        self.max_size_var = tk.IntVar(value=384)
        self.min_bs_str = tk.StringVar(value=f"{initial_min_bs}×{initial_min_bs}")
        self.max_bs_str = tk.StringVar(value=f"{initial_max_bs}×{initial_max_bs}")
        self.path_entry_var = tk.StringVar(value=self.image_path or "")
        self.status_var = tk.StringVar(value="Forbereder transform- og prediksjonstabeller...")

        self._build_layout()
        self._update_nav_buttons()
        self.after(40, self._startup)

    def _startup(self):
        warmup_predictor_cache()
        self.start_analysis()

    def _build_layout(self):
        top = ttk.Frame(self, padding=(10, 8, 10, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="Last opp bilde...", command=self._choose_image).pack(side=tk.LEFT, padx=(0, 4))
        self.btn_prev = ttk.Button(top, text="◀ Forrige", width=9, command=self._prev_image, state=tk.DISABLED)
        self.btn_prev.pack(side=tk.LEFT, padx=(0, 3))
        self.btn_next = ttk.Button(top, text="Neste ▶", width=9, command=self._next_image, state=tk.DISABLED)
        self.btn_next.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(top, text="Syntetisk", command=self._use_synthetic).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(top, text="Fil:").pack(side=tk.LEFT, padx=(0, 4))
        entry = ttk.Entry(top, textvariable=self.path_entry_var)
        entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))
        entry.bind("<Return>", lambda _e: self._load_from_entry())
        ttk.Button(top, text="Åpne", width=6, command=self._load_from_entry).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(top, text="Maks px:").pack(side=tk.LEFT, padx=(0, 4))
        cb_sz = ttk.Combobox(top, values=[256, 384, 512], width=5, textvariable=self.max_size_var, state="readonly")
        cb_sz.pack(side=tk.LEFT)
        cb_sz.bind("<<ComboboxSelected>>", lambda _e: self.start_analysis())

        ctrl = ttk.Frame(self, padding=(10, 2, 10, 6))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Kvalitet (Q):").pack(side=tk.LEFT)
        self.q_lbl = ttk.Label(ctrl, text=str(self.quality_var.get()), width=3, font=("Segoe UI", 9, "bold"))
        self.q_lbl.pack(side=tk.LEFT, padx=(4, 4))
        scl = ttk.Scale(ctrl, from_=10, to=95, orient=tk.HORIZONTAL, length=180, command=self._on_q_slide)
        scl.set(self.quality_var.get())
        scl.pack(side=tk.LEFT, padx=(0, 12))

        bs_vals = [f"{n}×{n}" for n in ALL_BLOCK_SIZES]
        ttk.Label(ctrl, text="Kvadtre:").pack(side=tk.LEFT)
        ttk.Combobox(ctrl, values=bs_vals, width=6, textvariable=self.min_bs_str, state="readonly").pack(side=tk.LEFT, padx=3)
        ttk.Label(ctrl, text="–").pack(side=tk.LEFT)
        ttk.Combobox(ctrl, values=bs_vals, width=6, textvariable=self.max_bs_str, state="readonly").pack(side=tk.LEFT, padx=(3, 12))

        ttk.Button(ctrl, text="Kjør 8-kombo analyse", command=self.start_analysis).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(ctrl, text="Kjør 6-scene test", command=self.run_multiscene_async).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(ctrl, text="Lagre PNG-er...", command=self._save_pngs).pack(side=tk.LEFT)

        self.nb = ttk.Notebook(self)
        self.nb.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(2, 4))

        self.tab_frames: dict[str, ttk.Frame] = {}
        tabs = [
            ("fig1", "1. Alle 8 kombinasjoner"),
            ("fig2", "2. RD-kurver & 2³ faktoriell"),
            ("fig4", "3. Bitstrøm & CfL-visuell"),
            ("fig3", "4. Multi-scene (6 bilder)"),
            ("table", "5. Tabell & Yates-effekter"),
        ]
        for key, title in tabs:
            fr = ttk.Frame(self.nb)
            self.nb.add(fr, text=title)
            self.tab_frames[key] = fr

        # Tabell-fane: øverst 8 kombinasjoner, nederst Yates faktoreffekter
        tbl_fr = self.tab_frames["table"]
        cols = ("combo", "label", "bytes", "bpp", "cr", "delta", "psnr", "bd", "zero_pct", "cfl_pct", "enc", "dec", "ok")
        self.tree = ttk.Treeview(tbl_fr, columns=cols, show="headings", height=9)
        headings = {
            "combo": "Kombo",
            "label": "Konfigurasjon",
            "bytes": "Bytes",
            "bpp": "BPP",
            "cr": "CR",
            "delta": "Δ Bytes",
            "psnr": "PSNR (dB)",
            "bd": "BD-Rate",
            "zero_pct": "CBF=0",
            "cfl_pct": "CfL %",
            "enc": "Enc (ms)",
            "dec": "Dec (ms)",
            "ok": "OK",
        }
        for c, h in headings.items():
            self.tree.heading(c, text=h)
            w_col = 205 if c == "label" else (60 if c in ("combo", "ok") else 80)
            self.tree.column(c, width=w_col, anchor=tk.W if c in ("combo", "label") else tk.E)
        self.tree.pack(fill=tk.BOTH, expand=True, padx=10, pady=(10, 6))

        ttk.Label(tbl_fr, text="Eksakt 2³ faktoriell dekomponering (Yates-kontraster på BD-Rate % mot Baseline 000):",
                  font=("Segoe UI", 9, "bold")).pack(anchor=tk.W, padx=12, pady=(4, 2))
        ycols = ("term", "effect", "meaning")
        self.yates_tree = ttk.Treeview(tbl_fr, columns=ycols, show="headings", height=7)
        self.yates_tree.heading("term", text="Faktor / Interaksjon")
        self.yates_tree.heading("effect", text="Effekt (%-poeng BD-Rate)")
        self.yates_tree.heading("meaning", text="Tolkning")
        self.yates_tree.column("term", width=160, anchor=tk.W)
        self.yates_tree.column("effect", width=170, anchor=tk.E)
        self.yates_tree.column("meaning", width=520, anchor=tk.W)
        self.yates_tree.pack(fill=tk.X, padx=10, pady=(0, 10))

        status_bar = ttk.Label(self, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _on_q_slide(self, val):
        q = int(round(float(val)))
        self.quality_var.set(q)
        self.q_lbl.config(text=str(q))

    def _update_nav_buttons(self):
        has_nav = len(self.folder_images) > 1
        self.btn_prev.config(state=tk.NORMAL if has_nav else tk.DISABLED)
        self.btn_next.config(state=tk.NORMAL if has_nav else tk.DISABLED)

    def _choose_image(self):
        path = filedialog.askopenfilename(
            title="Velg bilde",
            filetypes=[("Bilder", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.webp"), ("Alle filer", "*.*")],
        )
        if path:
            self.image_path = clean_file_path(path)
            self.path_entry_var.set(self.image_path)
            self.folder_images = list_sibling_images(self.image_path)
            self._update_nav_buttons()
            self.start_analysis()

    def _load_from_entry(self):
        raw = self.path_entry_var.get().strip()
        if not raw:
            self._use_synthetic()
            return
        self.image_path = clean_file_path(raw)
        self.folder_images = list_sibling_images(self.image_path)
        self._update_nav_buttons()
        self.start_analysis()

    def _use_synthetic(self):
        self.image_path = None
        self.path_entry_var.set("")
        self.folder_images = []
        self._update_nav_buttons()
        self.start_analysis()

    def _prev_image(self):
        if not self.folder_images or self.image_path not in self.folder_images:
            return
        idx = (self.folder_images.index(self.image_path) - 1) % len(self.folder_images)
        self.image_path = self.folder_images[idx]
        self.path_entry_var.set(self.image_path)
        self.start_analysis()

    def _next_image(self):
        if not self.folder_images or self.image_path not in self.folder_images:
            return
        idx = (self.folder_images.index(self.image_path) + 1) % len(self.folder_images)
        self.image_path = self.folder_images[idx]
        self.path_entry_var.set(self.image_path)
        self.start_analysis()

    def _render_fig(self, tab_key: str, filename: str, fig):
        self.current_figs[filename] = fig
        fr = self.tab_frames[tab_key]
        for child in fr.winfo_children():
            child.destroy()
        canvas = FigureCanvasTkAgg(fig, master=fr)
        canvas.draw()
        toolbar = NavigationToolbar2Tk(canvas, fr, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas_widgets[tab_key] = (canvas, toolbar)

    def _populate_tables(self, main_res: dict, bd_map: dict[str, float], yates: dict[str, float]):
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        b0 = main_res["000"].total_bytes
        for c in COMBO_ORDER:
            r = main_res[c]
            bd = r.breakdown
            d_s = "ref" if c == "000" else f"{(r.total_bytes / b0 - 1.0) * 100.0:+.1f}%"
            bd_s = "ref" if c == "000" else f"{bd_map[c]:+.2f}%"
            self.tree.insert("", tk.END, values=(
                c, COMBO_META[c]["label"], f"{r.total_bytes:,}", f"{r.bpp:.3f}",
                f"{r.compression_ratio:.1f}×", d_s, f"{r.psnr_db:.2f}", bd_s,
                f"{bd.zero_block_pct:.0f}%", f"{bd.cfl_block_pct:.0f}%",
                f"{bd.encode_ms:.1f}", f"{bd.decode_ms:.1f}",
                "OK" if r.roundtrip_verified else "FEIL",
            ))

        for iid in self.yates_tree.get_children():
            self.yates_tree.delete(iid)
        desc = {
            "A (RDOQ)": "Hovedeffekt av MSE-optimal trellis-kvantisering + EOB-avkorting",
            "B (CfL)": "Hovedeffekt av Chroma-from-Luma krysskomponent intra-prediksjon",
            "C (CABAC)": "Hovedeffekt av enhetlig ren-binær kontekst-adaptiv aritmetisk koder",
            "A×B": "Samspill mellom RDOQ og CfL",
            "A×C": "Samspill mellom RDOQ og Enhetlig CABAC",
            "B×C": "Samspill mellom CfL og Enhetlig CABAC",
            "A×B×C": "3-veis høyereordens samspill mellom alle tre forbedringene",
        }
        for term in ("A (RDOQ)", "B (CfL)", "C (CABAC)", "A×B", "A×C", "B×C", "A×B×C"):
            self.yates_tree.insert("", tk.END, values=(term, f"{yates[term]:+.2f}%-p", desc[term]))

    def start_analysis(self):
        self._cancel_event.set()
        self._cancel_event = threading.Event()
        cancel = self._cancel_event
        self._run_id += 1
        rid = self._run_id

        q = self.quality_var.get()
        mx_px = self.max_size_var.get()
        b0 = _BS_DISPLAY_TO_INT[self.min_bs_str.get()]
        b1 = _BS_DISPLAY_TO_INT[self.max_bs_str.get()]
        mn, mx = min(b0, b1), max(b0, b1)
        path = self.image_path
        label = os.path.basename(path) if path else "Syntetisk testbilde"
        self.status_var.set(f"Analyserer alle 8 kombinasjoner på {label} ved Q={q} (kvadtre {mn}–{mx})...")

        def _worker():
            try:
                t0 = time.perf_counter()
                img = load_image(path, max_size=mx_px)
                main_res = compress_all_8_combinations(
                    img, quality=q, min_block_size=mn, max_block_size=mx,
                    verify_roundtrip=True, measure_decode_time=True, timing_repeats=3,
                    need_maps=True, cancel_event=cancel,
                )
                self._last_main_res = main_res

                qs = sorted({15, 20, 35, 50, 70, 85, 92, q})
                rd_by_combo = {c: [] for c in COMBO_ORDER}
                q_delta_map = {}
                for qq in qs:
                    res_q = main_res if qq == q else compress_all_8_combinations(
                        img, quality=qq, min_block_size=mn, max_block_size=mx,
                        verify_roundtrip=False, measure_decode_time=False, need_maps=False, cancel_event=cancel,
                    )
                    for c in COMBO_ORDER:
                        rd_by_combo[c].append(res_q[c])
                    if qq in (20, q, 85):
                        bb0 = res_q["000"].total_bytes
                        q_delta_map[qq] = {c: (res_q[c].total_bytes / bb0 - 1.0) * 100.0 for c in COMBO_ORDER}

                base_bpp = [r.bpp for r in rd_by_combo["000"]]
                base_psnr = [r.psnr_db for r in rd_by_combo["000"]]
                bd_map = {
                    c: (0.0 if c == "000" else compute_bd_rate(base_bpp, base_psnr, [r.bpp for r in rd_by_combo[c]], [r.psnr_db for r in rd_by_combo[c]]))
                    for c in COMBO_ORDER
                }
                yates = compute_factorial_effects(bd_map)

                f1 = build_combinations_overview_fig(main_res, bd_map, scene_bd_by_combo=None, image_label=label)
                f2 = build_rd_and_factorial_fig(qs, rd_by_combo, bd_map, yates, factorial_mean_effects=None, image_label=label)
                f4 = build_breakdown_and_visual_fig(img, main_res, q_delta_map, image_label=label)
                dt = time.perf_counter() - t0

                def _apply():
                    if rid != self._run_id:
                        return
                    self._render_fig("fig1", "fig1_combinations_overview.png", f1)
                    self._render_fig("fig2", "fig2_rd_curves_and_factorial.png", f2)
                    self._render_fig("fig4", "fig4_breakdown_and_visual.png", f4)
                    self._populate_tables(main_res, bd_map, yates)
                    r111 = main_res["111"]
                    r000 = main_res["000"]
                    self.status_var.set(
                        f"Ferdig på {dt:.2f} s | {label} ({img.shape[1]}×{img.shape[0]}, Q={q}) | "
                        f"000: {r000.total_bytes:,} B → 111: {r111.total_bytes:,} B (BD-Rate {bd_map['111']:+.2f}%)"
                    )

                self.after(0, _apply)
            except EncodeCancelled:
                pass
            except Exception as exc:
                self.after(0, lambda: messagebox.showerror("Feil under analyse", str(exc)))

        threading.Thread(target=_worker, daemon=True).start()

    def run_multiscene_async(self):
        b0 = _BS_DISPLAY_TO_INT[self.min_bs_str.get()]
        b1 = _BS_DISPLAY_TO_INT[self.max_bs_str.get()]
        mn, mx = min(b0, b1), max(b0, b1)
        self.status_var.set("Kjører 6-scene multi-scene benchmark for alle 8 kombinasjoner (Q=15..90)...")

        def _worker():
            t0 = time.perf_counter()
            scenes = generate_multiscene_suite(256)
            ms_qs = [15, 30, 50, 75, 90]
            non_base = [c for c in COMBO_ORDER if c != "000"]
            bd_rows = []
            q50_b, q50_p = [], []
            main_q50_ref = self._last_main_res

            for idx_s, (_, simg) in enumerate(scenes):
                s_rd = {c: [] for c in COMBO_ORDER}
                for mq in ms_qs:
                    r8 = compress_all_8_combinations(
                        simg, quality=mq, min_block_size=mn, max_block_size=mx,
                        verify_roundtrip=(mq == 50), measure_decode_time=(idx_s == 0 and mq == 50 and main_q50_ref is None),
                        need_maps=False,
                    )
                    for c in COMBO_ORDER:
                        s_rd[c].append(r8[c])
                    if mq == 50:
                        q50_b.append(r8["000"].total_bytes)
                        q50_p.append(r8["000"].psnr_db)
                        if idx_s == 0 and main_q50_ref is None:
                            main_q50_ref = r8
                sb0 = [r.bpp for r in s_rd["000"]]
                sp0 = [r.psnr_db for r in s_rd["000"]]
                bd_rows.append([
                    compute_bd_rate(sb0, sp0, [r.bpp for r in s_rd[c]], [r.psnr_db for r in s_rd[c]])
                    for c in non_base
                ])

            mat = np.array(bd_rows, dtype=np.float64)
            mean_bd = {"000": 0.0}
            for i_c, c in enumerate(non_base):
                mean_bd[c] = float(mat[:, i_c].mean())
            f3 = build_multiscene_and_speed_fig(scenes, mat, q50_b, q50_p, main_q50_ref, mean_bd)
            dt = time.perf_counter() - t0
            self.after(0, lambda: (
                self._render_fig("fig3", "fig3_multiscene_heatmap.png", f3),
                self.nb.select(self.tab_frames["fig3"]),
                self.status_var.set(f"Multi-scene (6 bilder × 8 kombo) ferdig på {dt:.2f} s | Snitt 111: {mean_bd['111']:+.2f}% BD-Rate."),
            ))

        threading.Thread(target=_worker, daemon=True).start()

    def _save_pngs(self):
        if not self.current_figs:
            return
        folder = filedialog.askdirectory(title="Velg mappe for PNG-diagrammer")
        if not folder:
            return
        saved = save_all_figures(self.current_figs, folder)
        messagebox.showinfo("Lagret", f"Lagret {len(saved)} diagrammer i:\n{folder}")


def launch_gui(image_path: str | None = None, quality: int = 50, min_block_size: int = 4, max_block_size: int = 32):
    app = ImprovementsGUI(
        initial_image=image_path,
        initial_quality=quality,
        initial_min_bs=min_block_size,
        initial_max_bs=max_block_size,
    )
    app.mainloop()
