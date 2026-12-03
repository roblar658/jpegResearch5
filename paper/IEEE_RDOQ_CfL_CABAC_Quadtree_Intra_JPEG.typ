// =============================================================================
// IEEE Transactions Two-Column Manuscript (Tables & Figures After References)
// =============================================================================

#set document(
  title: "Advancing Quadtree-Intra Adaptive Arithmetic JPEG: A 2^3 Factorial Study of MSE-Optimal RDOQ, Chroma-from-Luma Prediction, and Unified Pure-Binary CABAC",
  author: "Gemini, AI made by Google",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.72in, bottom: 0.74in, left: 0.62in, right: 0.62in),
  header-ascent: 24%,
  header: context {
    let cur = counter(page).get().first()
    let tot = counter(page).final().first()
    set text(font: "Times New Roman", size: 7.4pt, fill: luma(80))
    stack(
      spacing: 3pt,
      grid(
        columns: (1fr, auto),
        align: (left, right),
        [IEEE TRANSACTIONS MANUSCRIPT — IMAGE CODING, QUANTIZATION, INTRA PREDICTION & CABAC],
        [Page #cur of #tot],
      ),
      line(length: 100%, stroke: 0.45pt + luma(140)),
    )
  },
  footer: context {
    set text(font: "Times New Roman", size: 7.4pt, fill: luma(100))
    align(center)[Gemini, AI made by Google — Quadtree–Intra Adaptive Arithmetic JPEG: 2³ Factorial Study (RDOQ · CfL · CABAC)]
  },
)

#set text(
  font: "Times New Roman",
  size: 9.4pt,
  lang: "en",
  hyphenate: true,
)

#set par(
  justify: true,
  leading: 0.52em,
  spacing: 0.52em,
  first-line-indent: (amount: 1.2em, all: false),
)

#set math.equation(numbering: "(1)")
#show math.equation: set text(font: "Cambria Math", size: 9.3pt)

// IEEE Roman Section & Lettered Subsection Styling
#set heading(numbering: (..nums) => {
  let vals = nums.pos()
  if vals.len() == 1 {
    numbering("I.", vals.at(0))
  } else if vals.len() == 2 {
    numbering("A.", vals.at(1))
  } else {
    numbering("1)", vals.at(2))
  }
})

#show heading.where(level: 1): it => {
  set align(center)
  set text(size: 9.8pt, weight: "regular")
  block(above: 1.05em, below: 0.55em, sticky: true)[
    #if it.numbering != none {
      [#counter(heading).display(it.numbering) ]
    }
    #smallcaps(it.body)
  ]
}

#show heading.where(level: 2): it => {
  set align(left)
  set text(size: 9.4pt, style: "italic", weight: "regular")
  block(above: 0.80em, below: 0.40em, sticky: true)[
    #if it.numbering != none {
      [#counter(heading).display(it.numbering) ]
    }
    #it.body
  ]
}

#let ieee-table(num, title, body, note: none) = {
  block(breakable: false, width: 100%, above: 0.8em, below: 1.1em)[
    #align(center)[
      #text(size: 8.6pt, weight: "bold")[TABLE #num]
      #v(-3pt)
      #text(size: 8.4pt)[#smallcaps(title)]
    ]
    #v(2pt)
    #set text(size: 8.0pt)
    #set par(justify: false, first-line-indent: 0pt)
    #body
    #if note != none {
      v(2pt)
      text(size: 7.4pt, style: "italic", fill: luma(60))[#note]
    }
  ]
}

#let ieee-fig(num, img-path, caption, width: 100%) = {
  block(breakable: false, width: 100%, above: 0.7em, below: 1.15em)[
    #align(center)[#image(img-path, width: width)]
    #v(2pt)
    #set par(justify: true, first-line-indent: 0pt, leading: 0.48em)
    #text(size: 8.2pt)[*Fig. #num.* #caption]
  ]
}

// =============================================================================
// FULL-WIDTH IEEE TITLE & AUTHOR BLOCK
// =============================================================================

#align(center)[
  #text(size: 16.2pt, weight: "bold")[
    Advancing Quadtree–Intra Adaptive Arithmetic JPEG:\
    A 2#super[3] Factorial Study of MSE-Optimal RDOQ, Chroma-from-Luma\
    Prediction, and Unified Pure-Binary CABAC
  ]
  #v(7pt)
  #text(size: 10.6pt, weight: "bold")[Gemini, AI made by Google]
  #v(1pt)
  #text(size: 8.8pt, style: "italic", fill: luma(65))[
    Visual Coding, Rate-Distortion Optimization, and Statistical Signal Processing\
    Repository: https://github.com/roblar658/jpegResearch5
  ]
  #v(8pt)
  #line(length: 100%, stroke: 0.5pt + luma(160))
]

#v(6pt)

// =============================================================================
// TWO-COLUMN MANUSCRIPT BODY (SECTIONS I–VII + REFERENCES)
// =============================================================================

#columns(2, gutter: 0.24in)[

  // --- Abstract & Index Terms ---
  #block(below: 0.65em)[
    #set par(first-line-indent: 0pt)
    #text(weight: "bold", style: "italic")[Abstract—]#text(weight: "bold")[Replacing canonical Huffman coding with 32-bit adaptive arithmetic coding inside a Quadtree ($4 times 4$–$32 times 32$) + 8-mode Intra-Prediction JPEG codec eliminates static codebook serialization and recovers $-10.23%$ mean Bjøntegaard Delta Rate (BD-Rate) across six image classes. Yet detailed bitstream and distortion diagnostics expose three major remaining inefficiencies spanning all three stages of the pipeline: (i) naive nearest-integer scalar quantization wastes rate on marginal high-frequency AC spikes that prevent early End-of-Block (`EOB`) termination, (ii) 4:2:0 chroma channels ($C_b, C_r$) are predicted independently of already-reconstructed luma despite exhibiting $68%$–$94%$ linear cross-component correlation on structured scenes, and (iii) the baseline arithmetic coder fragments each image into 13 separate 0th-order escape (`ESC`) streams with raw uncompressed quadtree split flags, $135$ B of per-stream framing, and no Coded Block Flag (`CBF`) or spectral context modeling. We design three orthogonal, fully bit-exact roundtrip-verified improvements—*A*: Parseval MSE-optimal Rate-Distortion Optimized Quantization (*RDOQ*) with exact $O(L)$ EOB truncation (0 B decoder overhead); *B*: AV1/VVC-style *Chroma-from-Luma (CfL)* cross-component intra prediction with 32 quantized slopes; and *C*: *Unified Pure-Binary CABAC* folding split flags, MPM/CfL modes, `CBF`, `LastNZ`, reverse-zigzag 2D neighborhood significance maps, `gt1`/`gt2`, and adaptive Golomb-Rice/Exp-Golomb bypass into a single $O(1)$-context bitstream—and evaluate all $2^3 = 8$ combinations inside a self-contained `JQ3!` container. Every improvement wins individually on all 6/6 test scenes ($Q = 15$–$90$): RDOQ achieves $-8.01%$ mean BD-Rate, CfL achieves $-21.65%$, and Unified CABAC achieves $-16.81%$ losslessly at identical PSNR. Combined (`111`), they achieve *$-40.99%$ mean BD-Rate* ($-35.02%$ on the standard synthetic benchmark, shrinking Q = 50 file size by $-28.7%$ from $3,014$ B to $2,149$ B while simultaneously raising PSNR by $+0.34$ dB to $27.43$ dB). Exact $2^3$ Yates factorial and multiplicative log-rate analyses reveal genuine positive synergy ($-0.95$ percentage points beyond independent multiplicative scaling, $-40.99%$ observed vs. $-40.03%$ expected), driven by tighter CABAC compression of RDOQ-sparsified blocks and spatially correlated CfL syntax.]
  ]

  #block(below: 0.9em)[
    #set par(first-line-indent: 0pt)
    #text(weight: "bold", style: "italic")[Index Terms—]#text(weight: "bold")[Image compression, quadtree partitioning, intra prediction, adaptive arithmetic coding, RDOQ, Chroma-from-Luma (CfL), CABAC, $2^3$ factorial ablation, BD-Rate.]
  ]

  = Introduction

  Modern still-image and intra-frame video codecs—including HEVC/H.265 [4], AV1 [6], VVC/H.266 [5], and JPEG XL [14]—achieve dramatic rate-distortion gains over Baseline $8 times 8$ JPEG (ITU-T T.81) [1] by combining recursive variable-block-size partitioning, directional causal intra prediction, and fractional-bit arithmetic entropy coding. In our preceding study of Quadtree–Intra JPEG (`JQIP`), pairing $4 times 4$–$32 times 32$ Rate-Distortion Optimal (RDO) quadtree partitioning with 8-mode spatial intra prediction, 2-candidate Most Probable Mode (MPM) indexing, $[1, 2, 1]\/4$ reference smoothing for $n >= 16$, and $4 times 4$ luma DST-VII reduced compressed size by over $50%$ while improving PSNR by $+2.58$ dB over Baseline $8 times 8$ JPEG. Replacing per-scale canonical Huffman codebooks with 32-bit adaptive arithmetic coding (`ESC`) then delivered an additional $-10.23%$ mean BD-Rate reduction across six diverse image classes by removing $14%$–$22%$ table overhead and breaking the 1-bit/symbol integer prefix floor.

  Although Quadtree + Intra + Adaptive Arithmetic coding (`000`) is a strong foundation, systematic profiling of its bitstream and distortion reveals three distinct bottlenecks—one in each core pillar of the codec:
  1. _Quantization bottleneck (Quadtree / Transform stage):_ Every candidate block applies naive nearest-integer rounding (`rint(t / q)`). Rounding a marginal AC coefficient at $|t_i| approx 0.55 q_i$ to $plus.minus 1$ reduces squared error by only $0.10 q_i^2$ while consuming $4$–$8$ entropy bits—and up to $10+$ bits if it lies near the high-frequency tail and delays `EOB`.
  2. _Cross-component prediction bottleneck (Intra-Prediction stage):_ The $4:2:0$ chroma planes ($C_b, C_r$) are predicted strictly from their own causal chroma boundaries, ignoring the already-reconstructed luma plane $Y_"rec"$. Because color transitions in synthetic graphics, landscapes, UI, and patterns align closely with luma edges, independent chroma prediction leaves $68%$–$94%$ linear variance unexplained; furthermore, BT.601 YCbCr-to-RGB conversion amplifies $C_b$ and $C_r$ squared errors by $1.772^2 = 3.14 times$ and $1.402^2 = 1.97 times$, respectively.
  3. _Fragmented 0th-order entropy bottleneck (Arithmetic Coding stage):_ The baseline arithmetic coder packs each image into up to 13 independent arithmetic streams ($3$ MPM lists $+$ up to $10$ `(channel, block_size)` streams), paying $135$ B in container/stream headers ($8.6%$ of a smooth image), storing quadtree split flags completely uncompressed ($64$–$173$ B), incurring repeated cold-start `ESC` penalties on small sub-streams, omitting a Coded Block Flag (`CBF`) even though $37%$–$64%$ of blocks are all-zero, and relying on a flat 0th-order 226-symbol `(run, cat)` model blind to spectral position and 2D neighbor significance.

  In this paper, we move directly forward from the Quadtree + Intra + Adaptive Arithmetic baseline by designing *three orthogonal, standards-grounded improvements* targeting each pillar directly:
  - *Improvement A (RDOQ):* Vectorized Parseval MSE-optimal Rate-Distortion Optimized Quantization [8], [9] with exact $O(L)$ prefix-sum EOB truncation inside the closed-loop quadtree RDO search (zero decoder syntax change).
  - *Improvement B (CfL):* AV1/VVC-inspired Chroma-from-Luma cross-component intra prediction [6], [7] (Mode 8) predicting chroma AC texture linearly from causal downsampled reconstructed luma with 32 quantized slopes.
  - *Improvement C (Unified CABAC):* A single-bitstream, pure-binary Context-Adaptive Binary Arithmetic Coder [3], [4] eliminating Fenwick trees and per-scale framing via $O(1)$ binary probability contexts over split flags, MPM/CfL syntax, `CBF`, `LastNZ`, reverse-zigzag 2D neighborhood significance, `gt1`/`gt2`, and adaptive Golomb-Rice/Exp-Golomb bypass.

  Rather than evaluating features only sequentially—which conflates marginal gains with ordering effects—we implement all three toggles inside a unified self-contained binary container (`JQ3!`) and execute a complete *$2^3 = 8$ full factorial study* (`000`, `100`, `010`, `001`, `110`, `101`, `011`, `111`) across nine quality levels and six image classes, verified 100% bit-exact end-to-end.

  = Baseline Quadtree–Intra Adaptive Arithmetic Codec

  == Signal Processing and Closed-Loop Quadtree RDO

  An input RGB image of dimensions $H times W$ is edge-padded to multiples of $32$, transformed to full-range BT.601 $Y C_b C_r$, and $4:2:0$ chroma-subsampled via $2 times 2$ box averaging. Each channel is encoded in causal Z-order by recursive closed-loop RDO over square block sizes $n in {4, 8, 16, 32}$ for luma $Y$ and $n in {4, 8, 16}$ for $C_b, C_r$. At each candidate node $(r, c, n)$, the causal reconstructed boundary vector $bold(b) in RR^(3n+1)$ feeds eight linear intra-prediction modes (`0: DC`, `1: H`, `2: V`, `3: Planar`, `4: DDR 135°`, `5: DDL 45°`, `6: VR 117°`, `7: HD 153°`) with $[1, 2, 1]\/4$ reference smoothing for $n >= 16$. Orthonormal 2D DCT-II is applied to residuals (with 2D DST-VII for $4 times 4$ luma), followed by quantization using bilinearly resampled ITU-T T.81 matrices scaled by quality $Q in [1, 100]$. Branch-and-bound pruning selects the mode and quadtree split minimizing
  $ J = D + lambda R, quad lambda = 0.134 dot overline(q)_(4 times 4)^2, $ <eq_rdo>
  where $D = ||bold(t) - bold(q) dot.o bold(s)||_2^2$ is exact Parseval transform-domain squared error, $bold(s)$ is the zigzag-ordered quantization step vector, and $R$ is an analytical block rate estimate plus 2-candidate MPM mode cost.

  == Baseline 0th-Order Arithmetic Bitstream (`000`)

  In baseline configuration `000`, each channel serializes raw 1-bit/node quadtree split flags, an 8-symbol adaptive `ESC` arithmetic stream for MPM indices, and separate `(DC cat, AC run-cat)` 32-bit Witten–Neal–Cleary [2] arithmetic streams for each allowed block size using binary-lifted Fenwick trees ($O(log |cal(A)|)$) with zero-frequency escape and periodic rescaling at $T_"max" = 2^14$. On the standard $256 times 256$ synthetic scene at $Q = 50$ (`PSNR = 27.09 dB`), baseline `000` requires $3,014$ bytes ($0.368$ bpp, $65.2 times$ CR): $135$ B of container/stream length headers, $75$ B of raw split flags, $252$ B of MPM syntax, and $2,552$ B of DC/AC tokens, while $37.0%$ of all leaf blocks quantize completely to zero.

  = Three Orthogonal Codec Improvements

  Table I summarizes the structural properties and target stages of the three proposed improvements, each engineered to compose cleanly in all eight binary subsets `(use_rdoq, use_cfl, use_cabac)` $in {0, 1}^3$.

  == Improvement A: Parseval MSE-Optimal RDOQ (`use_rdoq`)

  Standard scalar quantization maps each zigzag transform coefficient $t_i$ independently to $q_i = "rint"(t_i \/ s_i)$, ignoring both the variable bit cost of nonzero symbols and the joint cost of extending the trailing nonzero scan position. We replace `np.rint` inside the closed-loop candidate evaluator with vectorized per-block *Rate-Distortion Optimized Quantization (RDOQ)* [8], [9].

  A critical subtlety in JPEG with non-uniform perceptual quantization matrices $Q[u, v]$ (where $s_0 = 16$ at DC vs. $s_"high" = 100$ at high frequency, and chroma $overline(q)_(4 times 4) = 42.3$ vs. $s_0 = 17$) is calibrating the RDOQ Lagrange multiplier so low-frequency components are never over-zeroed while high-frequency noise spikes are pruned accurately. Anchoring the Parseval MSE multiplier to the channel's DC quantization step $q_("DC",8)$ gives
  $ lambda_"RDOQ" = 0.15 dot q_("DC",8)^2, $ <eq_lam_rdoq>
  closely matching the theoretical high-rate uniform quantizer slope $(ln 2 \/ 6) q^2 approx 0.1155 q^2$ and the codec's own RDO constant $0.134$.

  For every AC index $i in {1, dots, L-1}$, let $q_"lo" = floor(|t_i| \/ s_i)$ and $q_"hi" = q_"lo" + 1$ (clamped to $16383$). Using exact Parseval squared errors $D_0(i) = t_i^2$ and $D(i, v) = (|t_i| - v s_i)^2$ alongside the AC rate model $R_"AC" (v) = 2.50 + 1.65 dot "bit_length"(v)$ for $v >= 1$, we select the optimal nonzero candidate
  $ v_i^* = arg min_(v in {q_"lo", q_"hi"} without {0}) [ D(i, v) + lambda_"RDOQ" R_"AC" (v) ], $ <eq_rdoq_lvl>
  with Lagrangian cost $J_"nz" (i)$, and compare it against keeping an interior zero (cost $J_"zero" (i) = D_0(i) + 0.45 lambda_"RDOQ"$ for run extension), yielding the optimal interior level $u_i^* in {0, v_i^*}$ with cost $J_"int" (i)$.

  Because all trailing zeros after the last nonzero AC index $k$ incur *zero* rate (terminated by `EOB` or `LastNZ`), the exact RD-optimal last nonzero position $k^* in {0, 1, dots, L-1}$ ($k = 0$ denoting an AC-free block) minimizes the prefix-sum objective
  $ k^* = arg min_(k in {0, dots, L-1}) &[ sum_(i=1)^(k-1) (J_"int" (i) - D_0(i)) \
    &quad + bb(1)_(k > 0) (J_"nz" (k) - D_0(k)) ], $ <eq_rdoq_eob>
  evaluated across all 8 candidate modes simultaneously in vectorized $O(M L)$ time via `np.cumsum`. Coefficients beyond $k^*$ are set to zero, while DC ($i = 0$) retains nearest-integer rounding `rint(t_0 / s_0)` to prevent closed-loop DC drift across causal intra-prediction boundaries. Because `q_all` is RDOQ-quantized _prior_ to mode and quadtree cost evaluation, quadtree splitting automatically adapts to the post-RDOQ distortion and sparsity, requiring *0 B* of extra syntax and zero decoder changes.

  == Improvement B: Chroma-from-Luma Intra Prediction (`use_cfl`)

  Because $Y$ is decoded completely before $C_b$ and $C_r$, the decoder possesses exact reconstructed luma $Y_"rec"$ at zero transmission cost. Downsampling $Y_"rec"$ via the same $2 times 2$ box filter (`downsample_420`) produces a causally available $4:2:0$-aligned reference plane $Y_arrow.b$.

  For each chroma block $(r, c, n)$ whose zero-mean luma AC patch $Y_"ac" = Y_arrow.b - overline(Y)_arrow.b$ has nonzero AC energy $E_Y = ||cal(T)(Y_"ac")||_("AC")^2 > 4.0$, we introduce *Mode 8 (CfL)* [6], [7]:
  $ hat(C)(y, x) = mu_C^"causal" + alpha_q dot Y_"ac" (y, x), $ <eq_cfl_pred>
  where $mu_C^"causal"$ is the standard causal DC chroma prediction from reconstructed top/left chroma neighbors (costing 0 bits). Since $Y_"ac"$ is strictly zero-mean and orthogonal to the constant DC basis under orthonormal 2D DCT-II, Parseval's theorem yields the exact least-squares slope directly in the precomputed transform domain:
  $ alpha^* = (chevron.l cal(T)(C - mu_C^"causal"), cal(T)(Y_"ac") chevron.r_"AC") / E_Y. $ <eq_cfl_alpha>
  Following AV1's design [6], $alpha^*$ is quantized onto a uniform $1\/8$-step grid $alpha_q in {-2.000, -1.875, dots, -0.125, +0.125, dots, +2.000}$ (32 nonzero values indexed $0..31$; blocks with $|alpha^*| < 0.0625$ skip CfL cleanly). The transform residual $cal(T)(C - hat(C))$ passes through the exact active quantizer (standard rounding or RDOQ) and competes against the eight spatial intra modes in closed-loop RDO with a signaling penalty of $7.5$ bits ($approx$ mode selection $+$ quantized $alpha_q$). When Mode 8 wins, spatial MPM neighbor tracking records DC (`0`) so subsequent blocks retain valid spatial MPM candidates `0..7`.

  In non-CABAC configurations (`010`, `110`), chroma MPM symbols expand from alphabet $8$ to $9$ (symbol `8` $=$ CfL), and whenever symbol `8` occurs, $alpha_q$'s index ($0..31$) is coded inline via a 32-symbol adaptive `ESC` model within the same chroma mode stream.

  == Improvement C: Unified Pure-Binary CABAC (`use_cabac`)

  Improvement C replaces all 13 fragmented 0th-order `ESC` streams, $116$ B of per-channel/per-scale length headers, and raw uncompressed split flags with a *single unified 32-bit pure-binary Context-Adaptive Binary Arithmetic Coder* (`CABAC`) [3], [4] directly following the 19-byte `JQ3!` file header. Every adaptive probability state is represented by a lightweight two-integer binary counter $(c_0, c_1)$ (`BinCtx`) updated in *$O(1)$ time* with step $+3$ and periodic halving at $c_0 + c_1 >= 512$—eliminating all $O(log A)$ Fenwick tree traversals and `ESC` scans. Context banks are maintained separately for luma ($Y$) and shared across chroma ($C_b, C_r$) to double adaptation speed on smaller $4:2:0$ channels.

  Each channel emits three structured syntax phases into the single arithmetic stream:
  1. _Context-Coded Quadtree Split Flags:_ During recursive traversal at depth $d in {0, 1, 2}$ and node size $n$, each split bit is conditioned on `ctx = min(2, d) * 4 + n_small`, where `n_small` $in {0, 1, 2}$ counts already-decoded left/top neighbors split strictly smaller than $n$ (capturing spatial clustering of fine texture/edges).
  2. _Context-Coded MPM & Spatial CfL Syntax:_ On chroma with CfL enabled, a binary flag `is_cfl` conditioned on `(size_class, left_cfl + top_cfl)` exploits strong spatial coherence of color regions. When `is_cfl = 1`, `alpha_sign` is conditioned on the causal left/top CfL block's sign (`3` contexts) and `|alpha| - 1` ($0..15$) is coded via a 15-node adaptive 4-bit binary tree. For spatial modes, `is_mpm0` is conditioned on `(m_left == m_top, size_class)`, `is_mpm1` on `size_class`, and the 6 remaining modes via a 7-node adaptive binary tree.
  3. _CBF & Reverse-Zigzag 2D-Context Coefficient Coding:_ Leaf blocks are coded in causal Z-order so left/top Coded Block Flags are available. First, binary `CBF` conditioned on `(size_class, left_cbf + top_cbf)` skips all-zero blocks in $< 0.5$ bits. When `CBF = 1`:
     - `last_nz` (last nonzero zigzag index) is binarized as `bl = bit_length(last_nz)` using truncated unary CABAC contexts (`size_class`-indexed) plus `bl - 1` equiprobable bypass bits.
     - Scanning in _reverse zigzag order_ from `last_nz` down to $0$, every position $p < "last_nz"$ codes binary `sig_flag` conditioned on `(size_class, freq_band, nbr_sig)`, where `freq_band` $in {0..5}$ bins diagonal frequency $u + v$ and
       $ "nbr_sig"(u, v) = min(2,& "sig"_(u, v+1) + "sig"_(u+1, v) \
         &+ "sig"_(u+1, v+1)) $ <eq_2d_sig>
       counts already-decoded higher-frequency 2D neighbors [4], [5].
     - Every nonzero coefficient codes `gt1_flag` ($|v| > 1$) and `gt2_flag` ($|v| > 2$) conditioned on `(g_band, min(3, gt1_cnt))`; magnitudes $|v| >= 3$ code $|v| - 3$ via HEVC-style adaptive truncated Golomb-Rice ($q < 4$, Rice parameter $k in [0, 3]$ incremented whenever $|v| > 3 dot 2^k$) with an order-$(k+1)$ Exp-Golomb bypass suffix, followed by 1 equiprobable sign bypass bit.

  == Unified `JQ3!` Container and Exact Lossless Separation

  All eight combinations share a single 19-byte header (`magic = "JQ3!"`, original and padded dimensions, $Q$, luma/chroma block bounds, prediction flag, and 3-bit feature bitmask `(RDOQ | CfL | CABAC)`). Crucially, because `CABAC` (`C = 1`) does not alter encoder quantization or mode selection, every `(xx0, xx1)` pair produces *strictly bit-for-bit identical reconstructed RGB pixels and identical PSNR*, isolating pure lossless entropy coding gains cleanly from RDOQ and CfL rate-distortion shifts.

  = Experimental Methodology and $2^3$ Factorial Design

  All code was developed as a standalone Python 3.13 / NumPy package (`jpegResearch5_rdoq_cfl_cabac`) containing exclusively the Quadtree + Intra + Arithmetic codec and the three improvements. To ensure rigorous scientific evaluation:
  - _Complete $2^3$ Factorial Design:_ For every image and quality setting, we quantize the four unique `(use_rdoq, use_cfl)` states once each and entropy-code each state with both baseline arithmetic (`C = 0`) and Unified CABAC (`C = 1`), producing all eight combinations `000`–`111`.
  - _Test Suite and RD Grids:_ Primary RD curves are measured on the standard $256 times 256$ synthetic benchmark over 9 qualities $Q in {10, 20, 30, 40, 50, 65, 75, 85, 92}$. Cross-scene generalization is evaluated over all six deterministic $256 times 256$ scenes (`Synthetic`, `Smooth Landscape`, `Sharp Edges / UI`, `Natural fBm Texture`, `High-Frequency Pattern`, and `Complex Shaded Composite` with $sigma = 3.0$ noise) across $Q in {15, 30, 50, 75, 90}$ ($6 times 5 times 8 = 240$ full codec runs).
  - _Exact Yates Contrasts and Multiplicative Synergy:_ Letting $y_(a b c)$ denote BD-Rate (%) [15] relative to baseline `000` (negative $=$ fewer bits at equal PSNR), the standard $2^3$ Yates main effect of factor $A$ is
    $ E_A = 1/4 sum_(b, c in {0, 1}) (y_(1 b c) - y_(0 b c)), $ <eq_yates_main>
    with analogous formulas for $E_B, E_C$, pairwise linear interactions $I_(A B), I_(A C), I_(B C)$, and three-way interaction $I_(A B C)$. Because bitrate reductions compose _multiplicatively_ rather than additively (a $-20%$ cut followed by an independent $-15%$ cut yields $0.80 times 0.85 - 1 = -32.0%$, not $-35.0%$), we additionally compute exact multiplicative synergy:
    $ S_(A B C) = y_(111) - &[ (1 + y_(100)/100)(1 + y_(010)/100) \
      &quad times (1 + y_(001)/100) - 1 ] dot 100%, $ <eq_mult_syn>
    where $S < 0$ indicates genuine super-multiplicative synergy beyond independent factor composition.
  - _100% Bit-Exact Verification:_ Automated tests (`tests_verify.py`) verify bit-exact `decode_payload()` roundtrip across all 8 combinations on $Q in {1, 15, 50, 85, 98}$, non-square odd dimensions ($137 times 193$), flat and high-contrast checkerboard edge cases, Rice/EG bypass values up to $32,764$, pixel identity across every `(xx0, xx1)` pair, and all six scenes.

  = Experimental Results and Analysis

  == Primary Benchmark at Q = 50 and Rate-Distortion Curves

  Table II, Fig. 1, Fig. 2, and Fig. 3(a) present the primary evaluation on the standard $256 times 256$ synthetic benchmark (`Q = 50` and RD curves across `Q = 10`–`92`). Every individual improvement and every multi-feature combination substantially outperforms Baseline Adaptive Arithmetic (`000`: $3,014$ B, $0.368$ bpp, $65.2 times$, $27.09$ dB):
  - *`100` (+A: RDOQ):* Cuts Q = 50 file size by $-9.9%$ ($2,716$ B, $72.4 times$) at a modest $-0.17$ dB PSNR shift ($26.92$ dB), yielding *$-6.73%$ BD-Rate* on Synthetic and *$-8.01%$* across all 6 scenes with 0 B extra syntax.
  - *`010` (+B: CfL):* Simultaneously reduces file size by $-4.7%$ ($2,873$ B) _and_ raises PSNR by *$+0.45$ dB* ($27.54$ dB) as $34.6%$ of chroma blocks adopt Mode 8, yielding *$-15.93%$ BD-Rate* on Synthetic and *$-21.65%$* across 6 scenes.
  - *`001` (+C: Unified CABAC):* Slashes file size by *$-16.3%$* ($2,523$ B, $77.9 times$) at *strictly identical $27.09$ dB PSNR*—breaking well below the baseline 0th-order Shannon lower bound $H_0 = 2,746$ B—for *$-18.03%$ BD-Rate* on Synthetic (*$-16.81%$* across 6 scenes).
  - *Pairwise Combinations (`110`, `101`, `011`):* Every pair strictly dominates both of its individual parents: `110` (RDOQ + CfL) reaches $-19.34%$ Synthetic ($-27.81%$ 6-scene), `101` (RDOQ + CABAC) reaches $-24.02%$ ($-23.89%$ 6-scene), and `011` (CfL + CABAC) reaches $-31.48%$ ($-35.26%$ 6-scene) while preserving CfL's full $+0.45$ dB PSNR boost.
  - *Full Combination `111` (+A+B+C):* Dominates the entire RD frontier across every quality point from $Q = 10$ to $Q = 92$ (Fig. 3(a)), achieving *$-35.02%$ BD-Rate* on Synthetic and *$-40.99%$ mean BD-Rate* across all 6 scenes. At $Q = 50$, `111` shrinks the file by *$-28.7%$* ($3,014$ B $arrow.r$ *$2,149$ B*, $0.262$ bpp, *$91.5 times$ CR*) while simultaneously improving PSNR by *$+0.34$ dB* ($27.09 arrow.r 27.43$ dB). Relative to the preceding Canonical Huffman Quadtree–Intra codec ($3,392$ B at Q = 50), `111` represents a *$-46.80%$ mean 6-scene BD-Rate reduction*.

  == Exact $2^3$ Factorial Analysis and Multiplicative Synergy

  Fig. 3(b) and Table V quantify the exact Yates contrasts and multiplicative independence checks across both the 6-scene mean and the primary synthetic scene:
  - _Dominant Main Effects:_ Over the 6-scene suite, all three factors exert large negative (beneficial) main effects: $E_B = -19.25$ %-p (CfL), $E_C = -14.87$ %-p (CABAC), and $E_A = -6.75$ %-p (RDOQ). On the Synthetic scene, CABAC leads slightly ($E_C = -16.64$ %-p) ahead of CfL ($E_B = -13.25$ %-p) and RDOQ ($E_A = -4.92$ %-p).
  - _Resolving Linear Contrasts vs. True Multiplicative Synergy:_ At first glance, the linear Yates 2-way interactions appear slightly positive ($I_(A B) = +0.80$ %-p, $I_(A C) = +0.34$ %-p, $I_(B C) = +1.47$ %-p). However, linear percentage-point differences automatically appear positive whenever two percentage reductions compose multiplicatively! Checking exact multiplicative independence via (9) in Table V uncovers the true physical coupling:
    1. *`A+B` (`110`):* Observed $-27.81%$ vs. independent product $-27.92%$ ($+0.11$ %-p)—virtually exact multiplicative orthogonality.
    2. *`A+C` (`101`):* Observed *$-23.89%$* vs. independent $-23.47%$ (*$-0.42$ %-p positive synergy*)—RDOQ increases all-zero blocks (`CBF=0`) from $37.0%$ to $38.8%$ ($41.4% arrow.r 47.8%$ at $Q = 20$) and truncates `LastNZ`, directly amplifying CABAC's context efficiency.
    3. *`B+C` (`011`):* Observed *$-35.26%$* vs. independent $-34.81%$ (*$-0.45$ %-p positive synergy*)—CABAC's spatial `is_cfl` and neighbor-sign $alpha$ contexts compress CfL side-information far more compactly than baseline 0th-order `ESC` coding.
    4. *`A+B+C` (`111`):* Observed *$-40.99%$* vs. independent product $-40.03%$ (*$-0.95$ %-p total super-multiplicative synergy*!).

  == Multi-Scene Generalization Across Six Image Classes

  Table IV and Fig. 4(a) reveal strong *regime complementarity* across the six image classes ($Q = 15$–$90$), explaining why combining all three improvements delivers universally strong compression:
  1. _Color-Correlated & Structured Scenes (`Scenes 1, 2, 3, 5`):_ On _High-Frequency Pattern_ (strong color waves and rotated checkboards), CfL alone achieves an extraordinary *$-54.17%$ BD-Rate* ($+1.06$ dB at Q = 50), driving `111` to *$-63.26%$* ($10,863 arrow.r 8,007$ B while boosting PSNR from $18.64$ to $19.70$ dB). On _Smooth Landscape_, CfL ($-31.37%$, $+1.44$ dB) and CABAC ($-23.16%$) propel `111` to *$-52.42%$* ($1,573 arrow.r 909$ B, $216 times$ compression!). On _Sharp Edges / UI_, CfL boosts Q = 50 PSNR by *$+2.53$ dB* ($32.82 arrow.r 35.35$ dB) and `111` achieves *$-46.49%$* ($2,510 arrow.r 1,559$ B).
  2. _Uncorrelated & Noisy Natural Imagery (`Scenes 4, 6`):_ On _Natural fBm Texture_, chroma and luma are synthesized from independent random seeds, so CfL naturally stays nearly inactive ($-0.22%$ BD-Rate—proving RDO gating prevents any degradation!). Here, *RDOQ* ($-6.67%$) and *CABAC* ($-12.55%$) carry the workload cleanly, giving `101` ($-17.34%$) and `111` ($-17.24%$, $4,489 arrow.r 2,460$ B at Q = 50). On _Complex Shaded Composite_ with $sigma = 3.0$ sensor noise, *RDOQ* achieves its single strongest scene gain (*$-13.38%$*) by pruning noisy high-frequency transform tails, combining with CABAC ($-15.26%$) and CfL ($-5.50%$) for *$-32.10%$* in `111`.

  Crucially, *every single individual improvement (`100`, `010`, `001`) beats baseline `000` on 6 out of 6 scenes*, and `111` achieves the best BD-Rate on 5/6 scenes (and ties within $0.09$ %-p on uncorrelated fBm).

  == Bitstream Component Breakdown, Quality Scaling, and Runtime

  Table III and Fig. 5 dissect exact bitstream bytes across low ($Q = 20$), medium ($Q = 50$), and high ($Q = 85$) quality on the synthetic scene:
  - _Container & Split-Flag Compression:_ Switching from `000` to `001` (CABAC) immediately eliminates $116$ B of per-stream length headers ($135 arrow.r 19$ B, constant across all $Q$) and compresses quadtree split flags by $20%$–$31%$ ($64 arrow.r 44.3$ B at Q = 20; $75 arrow.r 57.5$ B at Q = 50; $96 arrow.r 76.5$ B at Q = 85).
  - _Transform Coefficient Reduction:_ At $Q = 50$, transform coefficient bytes drop progressively from $2,552$ B (`000`) to $2,266$ B (`+RDOQ`), $2,403$ B (`+CfL`), $2,205$ B (`+CABAC`), and down to *$1,837$ B* (`111`, $-28.0%$ on coefficients alone), while mode/CfL overhead in `111` ($246.1$ B) actually stays _below_ baseline `000`'s spatial-only MPM cost ($252.0$ B) thanks to CABAC's context modeling!
  - _Quality Scaling (Fig. 5(b)):_ `111` achieves massive file-size reductions across the entire quality range: *$-36.8%$* at $Q = 20$ ($1,830 arrow.r 1,157$ B), *$-28.7%$* at $Q = 50$ ($3,014 arrow.r 2,149$ B), and *$-21.9%$* at $Q = 85$ ($5,152 arrow.r 4,026$ B, $+0.17$ dB PSNR).
  - _Runtime Trade-off (Fig. 4(b)):_ Pure-Python entropy encoding + full decoding times at $Q = 50$ remain tightly bounded: `000` takes $20.7$ ms enc / $39.1$ ms dec, whereas `111` takes just *$24.7$ ms enc / $47.8$ ms dec*—only $+19%$ encode and $+22%$ decode overhead in pure Python (because RDOQ reduces token count, offsetting CABAC's per-bin arithmetic steps!) in exchange for *$-40.99%$ mean BD-Rate*.

  = Discussion and Design Guidelines

  Our $2^3$ factorial results yield concrete engineering guidelines depending on deployment constraints:
  - _Maximum universal rate-distortion efficiency (`111`):_ Enable all three features (`RDOQ + CfL + Unified CABAC`). It delivers $-40.99%$ mean BD-Rate ($-17.2%$ to $-63.3%$ across all 6 scenes) at only $+19%$ pure-Python entropy runtime.
  - _Strict zero-distortion-change lossless bitstream upgrade (`001`):_ Enable *Unified CABAC* alone when quantization and reconstructed pixels must remain 100% unchanged ($-16.81%$ mean BD-Rate at identical PSNR, zero visual change).
  - _Maximum high-fidelity PSNR with zero quantization pruning (`011`):_ Enable *CfL + Unified CABAC* when preserving exact nearest-integer AC detail is desired while capturing both cross-component chroma fidelity ($+0.45$ to $+2.53$ dB) and CABAC efficiency ($-35.26%$ mean BD-Rate).
  - _Zero decoder modification (`100`):_ Enable *RDOQ* alone on legacy decoders ($-8.01%$ mean BD-Rate, $-13.4%$ on noisy natural imagery, 0 B syntax change).

  Looking ahead, two promising extensions build naturally on `JQ3!`: (i) VVC-style classified Wiener Adaptive Loop Filtering (ALF) for post-reconstruction de-ringing/deblocking (which preliminary screening showed adds another $approx -6%$ BD-Rate orthogonally across textures), and (ii) compiling the $O(1)$ `BinCtx` CABAC core to Cython/SIMD or multi-lane rANS to achieve sub-millisecond decoding while preserving exact `JQ3!` bitstreams.

  = Conclusion

  We advanced the Quadtree ($4 times 4$–$32 times 32$) + Intra-Prediction + Adaptive Arithmetic JPEG codec by addressing one fundamental bottleneck in each core coding stage: Parseval MSE-optimal RDOQ with exact $O(L)$ EOB truncation (*A*), AV1/VVC-style Chroma-from-Luma cross-component prediction (*B*), and a single-stream pure-binary Unified CABAC coder (*C*). Evaluated across all $2^3 = 8$ combinations inside a bit-exact verified `JQ3!` codec over six diverse image classes, every improvement won individually on all 6/6 scenes ($-8.01%$, $-21.65%$, and $-16.81%$ mean BD-Rate, respectively). Combined (`111`), they achieved *$-40.99%$ mean BD-Rate* relative to the adaptive arithmetic baseline (and $-46.80%$ relative to canonical Huffman), exhibiting genuine super-multiplicative synergy ($-0.95$ %-p beyond independent scaling) while simultaneously cutting Q = 50 file size by $-28.7%$ and increasing PSNR by $+0.34$ dB on the primary benchmark.

  // --- References ---
  #heading(level: 1, numbering: none)[References]
  #set text(size: 8.1pt)
  #set par(first-line-indent: 0pt, hanging-indent: 1.5em, leading: 0.45em, spacing: 0.36em)

  #let refitem(id, body) = [
    #text(id) #body #parbreak()
  ]

  #refitem([[1]], [G. K. Wallace, "The JPEG still picture compression standard," _IEEE Trans. Consum. Electron._, vol. 38, no. 1, pp. xviii–xxxiv, Feb. 1992 (ITU-T Rec. T.81).])
  #refitem([[2]], [I. H. Witten, R. M. Neal, and J. G. Cleary, "Arithmetic coding for data compression," _Commun. ACM_, vol. 30, no. 6, pp. 520–540, June 1987.])
  #refitem([[3]], [D. Marpe, H. Schwarz, and T. Wiegand, "Context-based adaptive binary arithmetic coding in the H.264/AVC video compression standard," _IEEE Trans. Circuits Syst. Video Technol._, vol. 13, no. 7, pp. 620–636, July 2003.])
  #refitem([[4]], [G. J. Sullivan, J.-R. Ohm, W.-J. Han, and T. Wiegand, "Overview of the High Efficiency Video Coding (HEVC) standard," _IEEE Trans. Circuits Syst. Video Technol._, vol. 22, no. 12, pp. 1649–1668, Dec. 2012.])
  #refitem([[5]], [B. Bross _et al._, "Overview of the Versatile Video Coding (VVC) standard and its applications," _IEEE Trans. Circuits Syst. Video Technol._, vol. 31, no. 10, pp. 3736–3764, Oct. 2021.])
  #refitem([[6]], [J. Han _et al._, "A technical overview of AV1," _Proc. IEEE_, vol. 109, no. 9, pp. 1435–1462, Sept. 2021.])
  #colbreak()
  #refitem([[7]], [L. N. Trudeau, N. E. Egge, and D. Barr, "Predicting chroma from luma in AV1," in _Proc. Data Compression Conf. (DCC)_, Snowbird, UT, USA, Mar. 2018, pp. 374–382.])
  #refitem([[8]], [M. Karczewicz, Y. Ye, and I. Chong, "Rate distortion optimized quantization," ITU-T SG16/Q.6 Doc. VCEG-AH21, Antalya, Turkey, Jan. 2008.])
  #refitem([[9]], [E.-H. Yang and L. Wang, "Joint optimization of run-length coding, Huffman coding, and quantization table with complete baseline JPEG decoder compatibility," _IEEE Trans. Image Process._, vol. 18, no. 1, pp. 63–74, Jan. 2009.])
  #refitem([[10]], [C. E. Shannon, "A mathematical theory of communication," _Bell Syst. Tech. J._, vol. 27, no. 3, pp. 379–423, July 1948.])
  #refitem([[11]], [A. Saxena and F. C. Fernandes, "DCT/DST-based transform coding for intra prediction in image/video coding," _IEEE Trans. Image Process._, vol. 22, no. 10, pp. 3974–3981, Oct. 2013.])
  #refitem([[12]], [J. Lainema, F. Bossen, W.-J. Han, J. Min, and K. Ugur, "Intra coding of the HEVC standard," _IEEE Trans. Circuits Syst. Video Technol._, vol. 22, no. 12, pp. 1792–1801, Dec. 2012.])
  #refitem([[13]], [V. Sze and M. Budagavi, "High throughput CABAC entropy coding in HEVC," _IEEE Trans. Circuits Syst. Video Technol._, vol. 22, no. 12, pp. 1778–1791, Dec. 2012.])
  #refitem([[14]], [J. Alakuijala _et al._, "JPEG XL next-generation image compression architecture and coding tools," in _Proc. SPIE Appl. Digital Image Process. XLII_, vol. 11137, Sept. 2019.])
  #refitem([[15]], [G. Bjøntegaard, "Calculation of average PSNR differences between RD-curves," ITU-T SG16/Q.6 Doc. VCEG-M33, Apr. 2001.])
  #refitem([[16]], [D. C. Montgomery, _Design and Analysis of Experiments_, 9th ed. Hoboken, NJ, USA: Wiley, 2017.])
]

// =============================================================================
// TABLES AND FIGURES SECTION (STRICTLY AFTER REFERENCES)
// =============================================================================

#pagebreak()

#align(center)[
  #text(size: 11.2pt, weight: "bold")[#smallcaps[Tables and Figures]]
  #v(-2pt)
  #text(size: 8.3pt, style: "italic", fill: luma(80))[
    (Standard IEEE manuscript placement: all tables and figures appear sequentially after References.)
  ]
]

#v(4pt)

// --- TABLE I ---
#ieee-table(
  "I",
  "Architectural Summary of the Baseline Codec and the Three Orthogonal Improvements",
  table(
    columns: (0.95fr, 1.35fr, 1.45fr, 1.05fr, 1.15fr, 1.25fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 2 { 0.5pt } else { none },
      bottom: if y == 5 { 1.0pt } else { none },
    ),
    inset: (x: 4pt, y: 3.4pt),
    align: (left, left, left, center, left, left),
    [*Factor*], [*Pipeline Stage*], [*Core Mechanism*], [*Extra Syntax*], [*PSNR Effect*], [*Codec Precedent*],
    [`000` (Base)], [All 3 stages], [QT 4–32 + 8-mode Intra + 13 ESC Arith. streams], [135 B hdrs + raw flags], [Reference], [JPEG + QT + WNC [2]],
    [*A: RDOQ*], [Quantization / RDO], [Parseval MSE level trellis + exact $O(L)$ EOB truncation], [*0 B* (encoder-only)], [RD-optimal trade-off], [HEVC / VVC / mozjpeg [8]],
    [*B: CfL*], [Chroma Intra Pred.], [Mode 8: $hat(C) = mu_C + alpha_q Y_"ac"$ ($32$ slopes)], [Mode 8 + $alpha_q$ index], [$+0.3$ to $+2.5$ dB], [AV1 CfL / VVC CCLM [7]],
    [*C: CABAC*], [Entropy Coding], [Single pure-binary stream: ctx split/MPM, CBF, LastNZ, 2D-sig, Rice/EG], [*19 B* total header], [*Strict $+0.00$ dB* (lossless)], [H.264 / HEVC / VVC [3]–[5]],
  ),
  note: "All 8 combinations (000–111) are signaled by a 3-bit feature mask in the 19-byte JQ3! header and pass 100% bit-exact roundtrip decoding.",
)

// --- TABLE II ---
#ieee-table(
  "II",
  "Full 2³ Factorial Evaluation: Primary Synthetic Benchmark (256×256, Q = 50 and Q = 10–92) and 6-Scene Mean BD-Rate (Q = 15–90)",
  table(
    columns: (0.50fr, 2.08fr, 0.70fr, 0.58fr, 0.58fr, 0.64fr, 0.80fr, 0.80fr, 0.64fr, 0.64fr, 0.44fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 2 or y == 5 or y == 8 { 0.5pt } else { none },
      bottom: if y == 9 { 1.0pt } else { none },
    ),
    inset: (x: 3.6pt, y: 3.0pt),
    align: (center, left, right, right, right, right, right, right, right, right, center),
    [*Code*], [*Configuration*], [*Q50 B*], [*BPP*], [*CR*], [*PSNR*], [*Synth. BD*], [*6-Sc. BD*], [*Enc ms*], [*Dec ms*], [*RT*],
    [`000`], [Baseline (QT + Intra + Arith.)], [3,014], [0.368], [65.2×], [27.09], [ref], [ref], [20.7], [39.1], [OK],
    [`100`], [+A: RDOQ], [2,716], [0.332], [72.4×], [26.92], [−6.73%], [−8.01%], [19.2], [35.4], [OK],
    [`010`], [+B: Chroma-from-Luma (CfL)], [2,873], [0.351], [68.4×], [27.54], [−15.93%], [−21.65%], [22.4], [39.5], [OK],
    [`001`], [+C: Unified CABAC], [2,523], [0.308], [77.9×], [27.09], [−18.03%], [−16.81%], [28.8], [52.5], [OK],
    [`110`], [+A+B: RDOQ + CfL], [2,574], [0.314], [76.4×], [27.43], [−19.34%], [−27.81%], [17.4], [34.7], [OK],
    [`101`], [+A+C: RDOQ + CABAC], [2,271], [0.277], [86.6×], [26.92], [−24.02%], [−23.89%], [23.8], [46.3], [OK],
    [`011`], [+B+C: CfL + CABAC], [2,425], [0.296], [81.1×], [27.54], [−31.48%], [−35.26%], [28.5], [49.4], [OK],
    [*`111`*], [*+A+B+C: RDOQ + CfL + CABAC*], [*2,149*], [*0.262*], [*91.5×*], [*27.43*], [*−35.02%*], [*−40.99%*], [24.7], [47.8], [*OK*],
  ),
  note: "PSNR (dB), Bytes, BPP, CR, and Enc/Dec runtime (5-run pure-Python average: entropy encode vs. full image decode) are reported at Q = 50 on the standard 256×256 Synthetic scene. BD-Rate (%) is relative to Baseline 000 (negative = smaller file at equal PSNR). Every (xx0, xx1) pair has strictly identical reconstructed pixels and PSNR.",
)

// --- TABLE III ---
#ieee-table(
  "III",
  "Exact Bitstream Byte Decomposition Across Low (Q = 20), Medium (Q = 50), and High (Q = 85) Quality on Synthetic 256×256",
  table(
    columns: (0.42fr, 0.55fr, 1.38fr, 0.58fr, 0.65fr, 0.72fr, 0.78fr, 0.68fr, 0.65fr, 0.65fr, 0.62fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 5 or y == 13 { 0.5pt } else { none },
      bottom: if y == 17 { 1.0pt } else { none },
    ),
    inset: (x: 3.5pt, y: 2.6pt),
    align: (center, center, left, right, right, right, right, right, right, right, right),
    [*Q*], [*Code*], [*Configuration*], [*Hdr*], [*Split*], [*MPM/CfL*], [*Coeffs*], [*Total*], [*PSNR*], [*CBF=0*], [*CfL%*],
    [20], [`000`], [Baseline (Arith.)], [135], [64.0], [198.0], [1,433.0], [1,830], [24.84], [41.4%], [0.0%],
    [20], [`001`], [+C: Unified CABAC], [19], [44.3], [189.4], [1,201.3], [1,454], [24.84], [41.4%], [0.0%],
    [20], [`011`], [+B+C: CfL + CABAC], [19], [43.3], [207.3], [1,131.4], [1,401], [25.46], [42.1%], [30.1%],
    [20], [*`111`*], [*+A+B+C (All 3)*], [*19*], [*42.0*], [*190.1*], [*905.8*], [*1,157*], [24.80], [49.0%], [15.4%],
    [50], [`000`], [Baseline (Arith.)], [135], [75.0], [252.0], [2,552.0], [3,014], [27.09], [37.0%], [0.0%],
    [50], [`100`], [+A: RDOQ], [135], [72.0], [243.0], [2,266.0], [2,716], [26.92], [38.8%], [0.0%],
    [50], [`010`], [+B: CfL], [135], [71.0], [264.0], [2,403.0], [2,873], [27.54], [35.6%], [34.6%],
    [50], [`001`], [+C: Unified CABAC], [19], [57.5], [241.6], [2,204.9], [2,523], [27.09], [37.0%], [0.0%],
    [50], [`110`], [+A+B: RDOQ + CfL], [135], [68.0], [252.0], [2,119.0], [2,574], [27.43], [39.3%], [36.6%],
    [50], [`101`], [+A+C: RDOQ + CABAC], [19], [52.0], [232.2], [1,967.8], [2,271], [26.92], [38.8%], [0.0%],
    [50], [`011`], [+B+C: CfL + CABAC], [19], [51.4], [262.2], [2,092.4], [2,425], [27.54], [35.6%], [34.6%],
    [50], [*`111`*], [*+A+B+C (All 3)*], [*19*], [*47.3*], [*246.1*], [*1,836.6*], [*2,149*], [*27.43*], [39.3%], [36.6%],
    [85], [`000`], [Baseline (Arith.)], [135], [96.0], [341.0], [4,580.0], [5,152], [28.63], [37.9%], [0.0%],
    [85], [`001`], [+C: Unified CABAC], [19], [76.5], [321.0], [4,128.5], [4,545], [28.63], [37.9%], [0.0%],
    [85], [`011`], [+B+C: CfL + CABAC], [19], [73.4], [361.4], [3,769.2], [4,223], [28.85], [37.5%], [38.1%],
    [85], [*`111`*], [*+A+B+C (All 3)*], [*19*], [*71.4*], [*342.7*], [*3,593.0*], [*4,026*], [28.80], [36.7%], [36.4%],
  ),
  note: "All 8 combinations are shown in full at Q = 50 alongside key configurations at Q = 20 and Q = 85. CABAC component byte shares are normalized from exact arithmetic bit-rate checkpoints to sum to total payload length.",
)

#pagebreak()

// --- TABLE IV ---
#ieee-table(
  "IV",
  "Cross-Scene Generalization Across Six 256×256 Image Classes (BD-Rate % vs. Baseline 000 Over Q = 15–90)",
  table(
    columns: (1.55fr, 0.68fr, 0.65fr, 0.78fr, 0.78fr, 0.78fr, 0.78fr, 0.78fr, 0.78fr, 0.85fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 7 { 0.5pt } else { none },
      bottom: if y == 8 { 1.0pt } else { none },
    ),
    inset: (x: 3.6pt, y: 3.4pt),
    align: (left, right, right, right, right, right, right, right, right, right),
    [*Test Scene*], [*000 B*], [*PSNR*], [*`100` (+A)*], [*`010` (+B)*], [*`001` (+C)*], [*`110` (AB)*], [*`101` (AC)*], [*`011` (BC)*], [*`111` (ABC)*],
    [1. Synthetic (Std.)], [3,014], [27.09], [−5.55%], [−15.70%], [−17.09%], [−19.51%], [−22.09%], [−30.49%], [*−34.42%*],
    [2. Smooth Landscape], [1,573], [36.75], [−7.69%], [−31.37%], [−23.16%], [−35.18%], [−29.67%], [−48.36%], [*−52.42%*],
    [3. Sharp Edges / UI], [2,510], [32.82], [−7.47%], [−22.93%], [−22.82%], [−27.57%], [−30.79%], [−41.16%], [*−46.49%*],
    [4. Natural Texture (fBm)], [4,489], [35.73], [−6.67%], [−0.22%], [−12.55%], [−6.57%], [*−17.34%*], [−12.64%], [−17.24%],
    [5. High-Freq. Pattern], [10,863], [18.64], [−7.30%], [−54.17%], [−9.96%], [−59.45%], [−15.88%], [−58.92%], [*−63.26%*],
    [6. Complex Composite], [3,420], [32.76], [−13.38%], [−5.50%], [−15.26%], [−18.60%], [−27.56%], [−20.00%], [*−32.10%*],
    [*Mean Across 6 Scenes*], [—], [—], [*−8.01%*], [*−21.65%*], [*−16.81%*], [*−27.81%*], [*−23.89%*], [*−35.26%*], [*−40.99%*],
  ),
  note: "Baseline 000 Bytes and PSNR (dB) are reported at Q = 50. Every single individual improvement (100, 010, 001) beats Baseline 000 on 6/6 scenes; bold marks the winning combination per scene.",
)

// --- TABLE V ---
#ieee-table(
  "V",
  "Exact 2³ Yates Factorial Decomposition and Multiplicative Independence / Synergy Analysis (BD-Rate % vs. 000)",
  table(
    columns: (1.42fr, 0.96fr, 0.92fr, 0.16fr, 1.68fr, 0.88fr, 0.96fr, 0.88fr),
    stroke: (x, y) => (
      top: if y == 0 { 1.0pt } else if y == 1 or y == 4 { 0.5pt } else { none },
      bottom: if y == 8 { 1.0pt } else { none },
    ),
    inset: (x: 3.8pt, y: 3.1pt),
    align: (left, right, right, center, left, right, right, right),
    [*Part A: Yates Term*], [*6-Scene Mean*], [*Synthetic*], [], [*Part B: Combination*], [*Observed*], [*Indep. Prod.*], [*Synergy $S$*],
    [*A (RDOQ)* (main)], [*−6.75 %-p*], [−4.92 %-p], [], [`A+B` (`110`, RDOQ+CfL)], [−27.81%], [−27.92%], [+0.11 %-p],
    [*B (CfL)* (main)], [*−19.25 %-p*], [−13.25 %-p], [], [`A+C` (`101`, RDOQ+CABAC)], [−23.89%], [−23.47%], [*−0.42 %-p*],
    [*C (CABAC)* (main)], [*−14.87 %-p*], [−16.64 %-p], [], [`B+C` (`011`, CfL+CABAC)], [−35.26%], [−34.81%], [*−0.45 %-p*],
    [`A×B` (linear int.)], [+0.80 %-p], [+1.44 %-p], [], [*`A+B+C` (`111`, All 3)*], [*−40.99%*], [*−40.03%*], [*−0.95 %-p*],
    [`A×C` (linear int.)], [+0.34 %-p], [+0.15 %-p], [], [], [], [], [],
    [`B×C` (linear int.)], [+1.47 %-p], [+1.03 %-p], [], [], [], [], [],
    [`A×B×C` (3-way)], [−0.12 %-p], [−0.21 %-p], [], [], [], [], [],
  ),
  note: "Part A lists linear Yates contrasts (in percentage points of BD-Rate). Part B evaluates exact multiplicative composition across the 6-scene mean: negative Synergy S = Observed − Independent Product proves super-multiplicative bitrate savings when combining RDOQ, CfL, and Unified CABAC.",
)

#v(6pt)

// --- FIG. 1 ---
#ieee-fig(
  "1",
  "figures/fig1_visual_cfl_overview.png",
  "Visual overview on the standard 256×256 Synthetic benchmark at Q = 50: (a) uncompressed RGB original (196,608 B), (b) Baseline 000 adaptive arithmetic reconstruction (3,014 B, 0.368 bpp, 27.09 dB), (c) full combination 111 (+RDOQ +CfL +Unified CABAC: 2,149 B, −28.7% smaller file, and +0.34 dB higher PSNR at 27.43 dB), and (d) chroma CfL Mode-8 activity map showing 60/164 chroma leaf blocks (36.6%) selecting cross-component luma prediction along color gradients, stripes, and ring boundaries.",
  width: 99%,
)

#pagebreak()

// --- FIG. 2 ---
#ieee-fig(
  "2",
  "figures/fig2_combinations_overview.png",
  "Complete 2³ = 8 combination overview: (a) cross-scene mean BD-Rate (%) over six 256×256 image classes (Q = 15–90) relative to Baseline 000 with min–max scene range whiskers, confirming that every single improvement and combination achieves strictly negative BD-Rate across all six scenes; and (b) Q = 50 bitrate (bpp), total bytes, compression ratio (CR), and PSNR (dB) on the standard Synthetic benchmark.",
  width: 99%,
)

// --- FIG. 3 ---
#ieee-fig(
  "3",
  "figures/fig3_rd_and_factorial.png",
  "Rate-Distortion curves and exact 2³ factorial decomposition: (a) PSNR (dB) vs. bitrate (bpp) over nine quality levels (Q = 10, 20, 30, 40, 50, 65, 75, 85, 92) on the Synthetic benchmark, showing 111 dominating the entire RD frontier (−35.0% BD-Rate); and (b) Yates main effects and linear interaction contrasts across both the 6-scene mean and the Synthetic scene.",
  width: 99%,
)

#pagebreak()

// --- FIG. 4 ---
#ieee-fig(
  "4",
  "figures/fig4_multiscene_heatmap.png",
  "Cross-scene generalization and runtime frontier across all six deterministic 256×256 image classes (top strip: thumbnails annotated with Baseline 000 Q = 50 bytes and PSNR): (a) 6×7 BD-Rate (%) heatmap over Q = 15–90 (bold = best per scene), highlighting regime complementarity between CfL (up to −54.2% on color patterns), RDOQ (−13.4% on noisy composite), and CABAC (−10.0% to −23.2% universally); and (b) pure-Python Q = 50 entropy encode (filled) and full image decode (open) runtime vs. cross-scene mean BD-Rate gain.",
  width: 99%,
)

// --- FIG. 5 ---
#ieee-fig(
  "5",
  "figures/fig5_breakdown_and_scaling.png",
  "Bitstream decomposition and quality scaling on Synthetic 256×256: (a) exact Q = 50 byte breakdown into container/stream headers, quadtree split flags, MPM/CfL modes and slopes, and transform coefficients annotated with all-zero block percentage (CBF = 0) and CfL utilization; and (b) percentage file-size reduction relative to Baseline 000 across low (Q = 20), medium (Q = 50), and high (Q = 85) quality, peaking at −36.8% bytes for 111 at Q = 20.",
  width: 99%,
)
