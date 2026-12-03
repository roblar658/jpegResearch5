# jpegResearch5 — Kvadtre + Intra + Aritmetisk koding (RDOQ · CfL · Enhetlig CABAC)

Selvstendig program som bygger videre på **Kvadtre (4×4–32×32) + 8-modus Intra-prediksjon + Adaptiv Aritmetisk koding** (`JQ3!`-format) og evaluerer **3 ortogonale forbedringer** samt **alle $2^3 = 8$ kombinasjoner**:

1. **A — MSE-optimal RDOQ (`use_rdoq`)**: Vektorisert Parseval-MSE trellis-kvantisering + eksakt $O(L)$ EOB-avkorting i den lukkede kvadtre-RDO-sløyfen (0 B ekstra bitstrømoverhead).
2. **B — Chroma-from-Luma / CfL (`use_cfl`)**: AV1/VVC-stil krysskomponent intra-prediksjon (modus 8) for `Cb`/`Cr` fra allerede rekonstruert 2×2-nedsamplet luminans ($\hat{C} = \mu_C^{\text{kausal}} + \alpha \cdot Y_{\text{ac}}$, 32 kvantiserte $\alpha \in [-2, +2]$).
3. **C — Enhetlig ren-binær CABAC (`use_cabac`)**: Samler hele bildet i én 32-bits kontekst-adaptiv aritmetisk bitstrøm (`19 B` header) med kontekstkodede splittflagg, kontekstkodede MPM/CfL-moduser, Coded Block Flag (`CBF`), `LastNZ`, revers zigzag **2D høyfrekvens-nabo signifikanskart**, `gt1`/`gt2` og adaptiv Golomb-Rice/Exp-Golomb bypass.

## Resultater (alle $2^3 = 8$ kombinasjoner, 100 % roundtrip-verifisert)

| Kombo | Konfigurasjon | Q=50 Bytes | BPP | CR | PSNR (dB) | Syntetisk BD-Rate (vs. `000`) | 6-scene snitt BD-Rate (vs. `000`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `000` | Baseline (QT+Intra+Arith.) | 3 014 | 0.368 | 65.2× | 27.09 | ref | ref |
| `100` | +A: RDOQ | 2 716 | 0.332 | 72.4× | 26.92 | −6.73 % | −8.01 % |
| `010` | +B: Chroma-from-Luma (CfL) | 2 873 | 0.351 | 68.4× | 27.54 | −15.93 % | −21.65 % |
| `001` | +C: Enhetlig CABAC | 2 523 | 0.308 | 77.9× | 27.09 | −18.03 % | −16.81 % |
| `110` | +A+B: RDOQ + CfL | 2 574 | 0.314 | 76.4× | 27.43 | −19.34 % | −27.81 % |
| `101` | +A+C: RDOQ + CABAC | 2 271 | 0.277 | 86.6× | 26.92 | −24.02 % | −23.89 % |
| `011` | +B+C: CfL + CABAC | 2 425 | 0.296 | 81.1× | 27.54 | −31.48 % | −35.26 % |
| **`111`** | **+A+B+C: RDOQ + CfL + CABAC** | **2 149** | **0.262** | **91.5×** | **27.43** | **−35.02 %** | **−40.99 %** |

### Visualiseringer

<img width="948" height="530" alt="image" src="https://github.com/user-attachments/assets/4339259a-d22c-4da4-8976-c9a8d9aa7517" />
<img width="946" height="545" alt="image" src="https://github.com/user-attachments/assets/88c9f91a-e784-486e-8089-6ba20233de9b" />
<img width="948" height="529" alt="image" src="https://github.com/user-attachments/assets/b89271e7-8504-41ce-bce5-0225c2312149" />
<img width="950" height="535" alt="image" src="https://github.com/user-attachments/assets/d815c0b0-fb38-4d66-8c4b-37a43a3ebc1d" />
<img width="949" height="536" alt="image" src="https://github.com/user-attachments/assets/8b39e54f-91c9-413d-8811-91459f66a045" />

![Oversikt over alle 8 kombinasjoner](fig1_combinations_overview.png)
![RD-kurver og 2^3 faktoriell analyse](fig2_rd_curves_and_factorial.png)
![Multi-scene fargekart og hastighet](fig3_multiscene_heatmap.png)
![Bitstrøm-dekomponering og visuell CfL-effekt](fig4_breakdown_and_visual.png)

## Kjøring

```powershell
# Installer avhengigheter ved behov
pip install -r requirements.txt

# Start interaktivt GUI (last opp egne bilder, dra kvalitetsslider, utforsk alle 8 kombo)
python main.py

# Kjør full 2^3 = 8 CLI-benchmark over alle 6 scener (genererer 4 PNG + CSV + JSON)
python main.py --no-gui --quality 50

# Kjør på eget bilde
python main.py --no-gui --image sti\til\bilde.jpg --quality 50

# Kjør full bit-eksakt roundtrip-verifisering for alle 8 kombinasjoner
python tests_verify.py
```

## Genererte filer

- `fig1_combinations_overview.png` — Alle 8 kombinasjoner: 6-scene snitt BD-Rate + Q=50 bitrate/CR/PSNR
- `fig2_rd_curves_and_factorial.png` — RD-kurver (`Q=10..92`) og eksakt $2^3$ Yates faktoriell dekomponering
- `fig3_multiscene_heatmap.png` — 6×7 multi-scene BD-Rate fargekart og kjøretid vs. kompresjonsgevinst
- `fig4_breakdown_and_visual.png` — Bitstrøm-dekomponering, kvalitetsskalering (`Q=20/50/85`) og visuell rekonstruksjon med CfL-kart
- `benchmark_summary.csv` & `benchmark_results.json` — Eksakte tall fra siste kjøring

## IEEE-artikkel

- **PDF (9 sider, 2 kolonner, forfatter: Gemini, AI made by Google):** [IEEE Research Paper - RDOQ, CfL, and Unified CABAC for Quadtree-Intra Arithmetic JPEG.pdf](IEEE%20Research%20Paper%20-%20RDOQ,%20CfL,%20and%20Unified%20CABAC%20for%20Quadtree-Intra%20Arithmetic%20JPEG.pdf)
- **Typst-kildekode og publikasjonsfigurer:** [`paper/IEEE_RDOQ_CfL_CABAC_Quadtree_Intra_JPEG.typ`](paper/IEEE_RDOQ_CfL_CABAC_Quadtree_Intra_JPEG.typ) & [`paper/build_paper_assets.py`](paper/build_paper_assets.py)
