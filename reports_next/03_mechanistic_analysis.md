# Deliverable 3: First-Principles Mechanistic Analysis

**Branch**: `research/controlled-study`  
**Evidence Base**: `results_next/wave1/*`, `results_next/wave2/wave2_deep_audit.json`, `results_next/wave3/{e22_semantic_interventions,e22b_pure_c_controls,e5_localization_baselines_and_faithfulness}.json`, `results_next/wave5/{e61b_cleanvul_confirmatory,e63_clustered_stats_and_clone_audit}.json`.  
**Guiding Principle**: Every claim below distinguishes **correlational observations** from **controlled interventions**, explicitly reports counterexamples and falsified hypotheses, and prefers the simplest mechanism that accounts for the data.

---

## 1. Input Truncation: Partial Ceiling, Not the Cause of Patch Reversal (`E1.2`)

Under the shared `unixcoder-base` tokenizer on `PrimeVul-v0.1 Test Paired` (`n=435` pairs):

| Context Budget | Code Token Cap | Identical Input Pairs | Edit Fully Visible | Edit Completely Invisible | Both Fit & Visible (`BV`) | Mean Code Coverage | Theoretical Max `P-C` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `256` single | 254 | 47.82% | 34.71% | 47.59% | 59 (13.56%) | 41.04% | 52.18% |
| `512` single (`B0/B1/B2`) | 510 | **30.34%** (132) | 54.02% | 30.34% | **134 (30.80%)** | 60.68% | 69.66% |
| `1024` single | 1,022 | 16.09% | 77.47% | 16.09% | 241 (55.40%) | 78.57% | 83.91% |
| `2048` single (`Q2`) | 2,046 | 7.13% | 88.97% | 7.13% | 334 (76.78%) | 89.90% | 92.87% |
| `512×6` (`G1` GCB) | 2,430 | 5.98% | 90.80% | 5.98% | 355 (81.61%) | 91.85% | 94.02% |
| `1024×5` / `4096` (`H5/V1/C3–C11`) | 4,094 | **3.22%** (14) | **94.94%** | 3.22% | **392 (90.11%)** | 95.64% | 96.78% |

**Mechanistic Verdict on Truncation**:
1. At `512` tokens, **30.34%** of pairs are mathematically indistinguishable (identical token prefixes), capping any 512-token model's `P-C` at `69.66%` and inflating `P-Tie` (`30.34%` in FP32 on `B0_s43`, `35.40%` in BF16).
2. **Truncation Masks Rather Than Causes Reversal**: On `B0_s42`, restricting to the strict **zero-truncation subset** (`BV512`, `n=134`, where *both* $f_{\text{vul}}$ and $f_{\text{fix}}$ fit completely inside 510 code tokens) drops `P-RankHalf` from `43.79%` down to **`38.06%`** (`P-RevRank = 55.22%`, `mean dZ = -0.198`), whereas truncated pairs (`n=301`) sit at `46.35%` purely because ties receive `0.5` credit!
3. **Expanding Context Alone Worsens Global BCE Reversal**: Moving from `B0` (`512×1`) to `T1` (`1024×3`, identical global BCE objective) slashes `P-Tie` (`35.63% -> 11.72%`, `5.75%` in FP32), **but explodes `P-RevRank` (`38.39% -> 55.40%`), lowering `P-RankHalf` from `43.79%` to `38.74%`** (`CVE-clustered McNemar p=0.017`, `Holm p=0.034`). The exact same drop reproduces on the strictly disjoint `CleanVul-Score4` confirmatory set (`n=1,615`): `B0 = 44.27% -> T1 = 36.66%` (`post2023 = 33.9%`).
4. **Conversely, Long Context Amplifies Paired Models—Including Their Shortcuts**: On `train_paired` plain BCE (`D2` `512×1` vs. `C3` `1024×5`), removing truncation cuts ties (`32.18% -> 8.97%`) and boosts headline `P-RankHalf` (`64.37% -> 73.45%`), **but also sharpens the negative length shortcut** (`rLen: -0.861 -> -0.896`, `d<-5: 44.3% -> 32.9%`, `ROC-AUC: 21.52% -> 19.88%`).

---

## 2. Function Length, Surface Complexity, and Beyond-Length Signal (`E1.3`)

How much of standard vulnerability detectors' `>80%` global ROC-AUC is explained by length and surface structure alone?

| Model (`PrimeVul-v0.1 Test`, `n=24,788`) | Params / Input | Global `ROC-AUC` | `AP` | `VD-S@ROC0.5%` | **20-Bin Within-Length `ROC-AUC`** | Raw `r(z, len)` | **Partial `r(z, len \| proj+6 complex)`** | `P-RankHalf` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`L0_char_len_LR`** | 2 params (`log(char_len)` only) | **82.38%** | 11.02% | 94.35% | 53.46% | +1.000 | — | **12.41%** (`Rev 85.98%`) |
| `L0_tok_len_LR` | 2 params (`log(n_tok)` only) | **82.83%** | 11.14% | 94.54% | 57.26% | +0.99 | — | 16.55% |
| `L3_surface_RF` | 29 regex counts (0 LM) | 82.61% | **13.93%** | **90.16%** | 61.65% | — | — | 41.61% |
| **`L3_surface_HGBT`** | 29 regex counts (0 LM) | **83.39%** | 12.05% | 92.90% | 61.88% | — | — | 37.24% |
| `B0_s42` (UniXcoder 512 BCE) | 125M LM | 83.00% | 14.21% | 89.44% | **68.11%** | +0.654 | **+0.266** ($p=0$) | 43.79% |
| `T1_s42` (UniXcoder 1024×3 BCE) | 125M LM | **85.05%** | **15.89%** | 90.53% | **70.33%** | +0.762 | **+0.456** ($p=0$) | 38.74% |
| `H5_s42` (UniXcoder WADE) | 125M LM | **26.30%** | 1.36% | 100.00% | **44.01%** | **-0.656** | **-0.460** ($p=0$) | 66.21% |
| `V1_s42` (Hard-Neg WADE) | 125M LM | 58.78% | 3.30% | 98.00% | 52.71% | +0.202 | **+0.096** | 60.69% |

**Four Critical Mechanistic Takeaways**:
1. **Length Alone Accounts for Virtually All Headline Global `ROC-AUC`**: A 2-parameter logistic regression on `log(char_len)` (`L0`) achieves **`82.38%` ROC-AUC** and reproduces extreme patch reversal (`P-RevRank = 85.98%`). A 29-feature regex `HistGBT` (`L3`) reaches **`83.39%` ROC-AUC**, statistically indistinguishable from 125M-parameter `B0` (`B0 - L3 ΔROC = -0.41 [-1.76, +0.92]`, $p=0.594$).
2. **Yet Deep LMs DO Learn Real Beyond-Length Signal**: Within 20 length-matched quantile bins (`within_len_bin_ROC`), `L0` drops to `53.46%` and `L3_HGBT` to `61.88%`, whereas **`B0` achieves `68.11%–68.80%`** and **`T1` achieves `70.33%`** (`+6.5` to `+8.5` pts above 29 surface features at fixed length!). `T1` also significantly outperforms `L3_HGBT` globally (`ΔROC = +1.68`, $p=0.006$; `ΔAP = +3.85`, $p<0.001$).
3. **Length Coupling Survives Project & Complexity Controls**: Even after controlling for top-30 project indicators and 6 syntactic complexity counts (`if/loop/ptr/calls/mem_api/brace_depth`), partial length correlation remains strongly positive for all global models (`B0 +0.266`, `B2 +0.430`, `T1 +0.456`, all $p < 10^{-50}$), **strongly negative for pure paired models (`H5 -0.460`)**, and near-neutralized for hard-benign-anchored **`V1 (+0.096)`**.
4. **Removing Length Shift in Training Directly Costs `-13.4` Global ROC Points (`D3` vs. `D4`)**: Matching unpaired negative lengths and CWEs to `f_vul` (`D4`) drops `rLen` from `+0.614` (`D3`) to **`+0.065`** and drops global ROC-AUC from `82.27%` to **`68.92%`** (while within-length ROC-AUC remains `60.62%`).

---

## 3. Security Patch Reversal & Controlled Semantic-Preserving Interventions (`E2.1`, `E2.2`, `E2.2b`)

### 3.1 Preliminary Semantic Taxonomy (`E2.1`, Automated Rule-Based — NOT Human Expert Annotation)
- Only **`68 / 165` (`41.21%`)** of `add_only` test pairs are classified as guard introductions (`add_only != guard`).
- On `BV512` (`n=134`), automated guard introductions show significantly higher reversal on `B0` than non-guard patches (`76.0% vs. 50.5%`, Fisher $p=0.0256$; `mean dZ -0.578 vs. -0.111`, Mann-Whitney $p=0.0112$).
- **Crucial Confounding Check (`OLS: dZ ~ is_guard + d_bpe` on `BV512`)**: Once token length change `d_bpe` is controlled, `beta_guard` vanishes for `B0/B1/B2` ($p = 0.836 / 0.664 / 0.738$) while `beta_dBPE` is strongly negative ($p < 10^{-6}$). Only `T1` retains a residual guard penalty (`beta_guard = -0.186`, $p=0.027$), and `H5_s43` retains a genuine positive guard response (`beta_guard = +1.109`, $p=0.019$) alongside a positive `beta_dBPE = +0.024` ($p=4.4 \times 10^{-5}$).

### 3.2 Controlled Semantic-Preserving Interventions (`E2.2` & `E2.2b`, `n=36` Unbiased `BV512` Pairs)
Because `E2.2` used GNU `__typeof__` expression staging (which caused large shifts on *both* `A->Cv` and `B->Df` for `V1` and `Q2`), we ran **`E2.2b` Pure-C Zero-`__typeof__` Controls** on the exact same 36 unbiased pairs:
- **`P1_cmt`**: Insert neutral C block comments (`/* local step value ... */`, zero security keywords, zero AST change) matching `mean(B - P1) = +0.0` BPE tokens.
- **`P2_do`**: Wrap safe standalone statements in pure ANSI-C `do { stmt; } while (0);` (`n=33` expanded, `mean(B - P2) = -5.8` tok, zero `__typeof__`).

| Model | Orig `A > B` (`dZ/σ`) | `P1` Neutral Comment Drift (`A > P1%`) | **`P1 > B` (Len-Matched!)** | `P2` Pure-C `do-while` Drift (`A > P2%`) | **`P2 > B` (Len-Matched!)** | E2.2 `__typeof__` `A-Cv` / `B-Df` | Mechanistic Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0_s43`** (512 BCE) | 19.4% (-0.241) | +0.290 (72.2%) | **8.3% (-0.531)** | -0.098 (36.4%) | **27.3% (-0.148)** | +0.214 / +0.126 | **Actively penalizes real security patch constructs!** |
| **`T1_s42`** (1024×3 BCE) | 25.0% (-0.193) | **+0.011 (50.0%)** | **19.4% (-0.203)** | **-0.064 (39.4%)** | **33.3% (-0.130)** | +0.217 / +0.167 | **ZERO comment drift**, yet real patches RAISE risk! |
| `M1_s42` (Joint) | 55.6% (+0.679) | -0.029 (38.9%) | **72.2% (+0.708)** | -0.044 (45.5%) | 60.6% (+0.703) | +0.230 / +0.072 | Modest real patch sensitivity, zero comment drift. |
| **`H5_s42`** (UniXcoder WADE) | 94.4% (+0.945) | **-0.032 (47.2%)** | **94.4% (+0.978)** | **-0.036 (45.5%)** | **81.8% (+0.953)** | +0.188 / +0.076 | Genuine non-length patch sensitivity. |
| **`H5_s44`** (UniXcoder WADE) | 75.0% (+0.900) | -0.089 (22.2%) | **97.2% (+0.990)** | -0.075 (36.4%) | **90.9% (+0.884)** | +0.017 / -0.036 | Genuine non-length patch sensitivity. |
| `G1_s42` (GCB WADE) | 72.2% (+0.699) | -0.165 (30.6%) | **83.3% (+0.864)** | -0.107 (42.4%) | **75.8% (+0.732)** | -0.019 / -0.051 | Genuine non-length patch sensitivity. |
| **`V1_s42`** (Hard-Neg WADE) | 61.1% (+0.762) | -0.164 (33.3%) | **77.8% (+0.926)** | -0.353 (42.4%) | **81.8% (+1.053)** | +0.723 / +0.468 | **E2.2 drop was `__typeof__` OOD**, NOT length shortcut! |
| **`Q2_s42`** (Qwen2.5-1.5B WADE) | 83.3% (+0.756) | **+0.443 (88.9%)!!** | **47.2% (+0.313)** | **+0.559 (90.9%)!!** | **45.5% (+0.220)** | +0.776 / +0.657 | **Dual mechanism**: severe verbosity/length shortcut + real patch signal (`CleanVul same=64.2%`). |
| `C3` (`1024×5` Plain BCE) | 91.7% | **+0.195** | 69.4% | +0.125 | 81.8% | — | Noticeable comment/length drift (`rLen=-0.896`). |
| **`C5`** (`1024×5` Plain Rank) | 83.3% | **-0.051** | **80.6%** | **-0.010** | **84.8%** | — | **Zero length drift**, matches WADE without dual heads! |
| `C8` (`1024×5` WADE True Diff) | 83.3% | +0.007 | 86.1% | -0.059 | 90.9% | — | Nearly identical to plain `C5`. |
| `C10` (`1024×5` WADE Shuf Diff) | 83.3% | -0.082 | **91.7%** | -0.117 | 84.8% | — | Shuffled diff beats True Diff on `P1 > B`! |

**Breakthrough Mechanistic Findings from `E2.2` + `E2.2b`**:
1. **Why Global BCE Models Reverse (`B0` & `T1`) — Not Dumb Token Counting!**: Adding exact-length neutral comments (`P1`) or ANSI-C `do-while` blocks (`P2`) causes **near-zero drift on `T1` (`+0.011 / -0.064 σ`)** and actually *lowers* risk on `B0` (`+0.290 σ`), **YET real security patches (`B`) raise risk relative to length-matched `P1` (`B0: P1 > B = 8.3%, dZ = -0.531 σ`; `T1: 19.4%, dZ = -0.203 σ`)**. Global detectors specifically associate **security-patch code constructs** (bounds/null checks, error returns, pointer/size comparisons—which co-occur with complex vulnerable functions in natural corpora) with *higher* vulnerability risk!
2. **Self-Correction on `V1` vs. `Q2`**: Without `E2.2b`, `E2.2` alone would have misclassified `V1` alongside `Q2`. Pure-C controls prove `V1` has **zero negative length drift** (`P1 > B = 77.8%`, `P2 > B = 81.8%`), whereas **`Q2` (`Qwen2.5-Coder-1.5B` causal LoRA 2-ep) drops risk on `88.9%` of vulnerable functions merely from neutral comments (`+0.443 σ`) and `90.9%` from `do-while` (`+0.559 σ`)**, collapsing `P1 > B` to `47.2%` and `P2 > B` to `45.5%`! Combined with `CleanVul` (`same = 64.2%`, `d<-5 = 45.2%`), `Q2` exhibits *both* a heavy verbosity shortcut and genuine same-length patch sensitivity.

---

## 4. The Symmetric Length-Slope Mirror Paradox (`E1.1`, `Wave 2`, `E6.1b CleanVul`)

Stratifying by patch token delta $\Delta L = \text{len}(f_{\text{fix}}) - \text{len}(f_{\text{vul}})$ exposes a **mirror symmetry** reproduced identically on both `PrimeVul Test (n=435)` and strictly disjoint `CleanVul-Score4 (n=1,615)`:

- **Global BCE (`B0`, `T1`, `D1`, `D3`)** learns a **positive length slope** (`rLen = +0.61 to +0.76`):
  - Fails on `d_bpe > 5` (`T1 = 33.8%` PrimeVul / **`24.9%` CleanVul**), succeeds on `d_bpe < -5` (`T1 = 79.4%` CleanVul)!
- **Pure Paired Training (`D2`, `C3`, `C5`, `C8`, `H5`, `G1`, `Q2`)** flips to a **negative length slope** (`rLen = -0.54 to -0.90`, `ROC-AUC = 19.9%–34.2%`):
  - Excels on `d_bpe > 5` (`70%–84%`), **but collapses BELOW 50% CHANCE on `d_bpe < -5` (fix-shorter patches)** on **BOTH** datasets:
    - `CleanVul d<-5 (n=221)`: `C3 = 23.5%`, `C8 = 32.1%`, `H5_s42 = 41.6%`, `C5 = 42.5%`, `H5_s44 = 45.2%`, `G1 = 45.2%`, `Q2 = 45.2%`!
  - Even on `CleanVul` equal-length patches (`|d_bpe| <= 5, n=250`), pure paired encoders sit only modestly above chance (`H5_s42 = 48.8%`, `G1 = 48.0%`, `H5_s44 = 55.6%`, `C5 = 56.0%`, `C8 = 56.4%`; `Q2 = 64.2%`).
- **ONLY Benign-Anchored / Joint Models (`M1`, `V1`, `R5`) Break the Mirror Across All Three Length Regimes**:
  - On `CleanVul (n=1,615)`: **`M1`** achieves **`59.7% / 61.2% / 51.8%`** (`d>5 / same / d<-5`), and **`V1`** achieves **`58.2% / 54.8% / 58.8%`** (virtually flat across all length changes!).

---

## 5. True Source of Paired-Training Gains (`Phase 3` Factorial Attribution)

The 19-model factorial matrix (`D1–D6`, `R1–R5`, `C3–C11`) decomposes the legacy `B0 -> H5` jump (`43.8% -> 65.3%`) into **exact isolated factors**:

1. **Class Balancing (`D0 -> D1/D3`)**: **ZERO benefit** (`43.79% -> 39.43% / 43.91%`, `rLen = +0.70 / +0.61`).
2. **Length + CWE Matched Unpaired Negatives (`D3 -> D4`)**: Neutralizes length correlation (`rLen: +0.614 -> +0.065`) and drops global `ROC` by `-13.4 pts` (`82.27% -> 68.92%`), but leaves `P-RankHalf = 45.52%` (**still < 50%**).
3. **True `f_fix` Negatives Alone (`D4 -> D2/C2/R0`, plain 512 BCE)**: Jumps `P-RankHalf` by **`+18.85 pts` (`45.52% -> 64.37%`)**, **BUT** this jump is almost entirely an **inverted length shortcut** (`rLen = -0.861`, `ROC = 21.53%`, **`same |d|<=5 = 47.92%` = random chance!**).
4. **True Patch-Pair Ranking Objective (`R0 -> R2/R1`, same 512 plain head)**: While `R3` (random pair ranking) stays at `64.60%` (`rLen = -0.835`, `same = 53.5%`), **True Patch-Pair Ranking (`R2 / R1`)** pushes equal-length **`same |d|<=5` from `47.92%` -> `63.19%` (`+15.27 pts` over `R0`, `+9.72 pts` over `R3`!)** and `BV512` to `75.4%–77.2%`! This proves **true patch pairing provides genuine non-length supervision**, specifically on equal-length / in-window edits.
5. **Long Context (`512×1 -> 1024×5`, `R2 -> C5`)**: Cuts ties (`31.3% -> 3.9%`) and boosts `P-C@0.5` (`8.28% -> 11.03%`) and `P-Net@0.5` (`+7.13% -> +8.51%`).
6. **Dual-Evidence WADE Architecture (`C5 -> C7/C8`) & Token-Diff Supervision (`C7 -> C8/C9/C10`)**:
   - **ZERO net gain for classification or paired ranking!** Simple plain-head **`C5` (`65.17%`, `P-C@0.5 = 11.03%`, CleanVul `64.67%`, `post23 = 61.9%`)** matches Full WADE **`C8` (`65.06%`, `P-C@0.5 = 11.03%`, CleanVul `66.22%`, `post23 = 60.9%`)**; **No-Diff `C7` (`66.21%`, `P-Net = +11.03%`)** and **Shuffled-Diff `C10` (`66.21%`, `P-Net = +10.11%`, CleanVul `66.41% / Net +11.70%`)** both outperform True-Diff `C8`!

---

## 6. Low-FPR False Positive Clustering of Patched Functions (`E2.3`)

In `PrimeVul-v0.1 Test All` (`24,788` funcs, `24,239` benign), patched functions `f_fix` represent just **`1.78%` (`432 / 24,239`)** of benign functions, yet dominate the extreme low-FPR false positive budget:
- At **FPR = 0.5%** (`k = 121` FPs): `f_fix` accounts for **`28.1%` (`B0_s42`, 15.8×)**, **`33.1%` (`B0_s43` & `B1`, 18.6×)**, **`31.4%` (`B3`, 17.6×)**, and **`33.9%` (`T1`, 19.0×)** of all FPs (rising to **`45.8%` / 25.7×** at FPR = 0.1% on `B1`).
- **Oracle Counterfactual Separation (Beyond Length!)**: Ideally demoting `f_fix` (Oracle A) cuts `VD-S@0.5%` by **`-3.28` (`B0_s42`), `-3.10` (`B0_s43`), `-3.46` (`B2`), and `-4.01` (`T1`)**, far exceeding both random benign removal (Oracle B: `-0.07` to `-0.75`) **and length-matched benign removal (Oracle C: `-0.23` to `-1.50`)**!
- **Why Practical Deployment Still Struggles (`E4.3` / `E6.2`)**: Although Oracle A proves `f_fix` is a genuine, length-independent FP bottleneck (`3–4` VD-S points of headroom), real-world imperfect verifiers (`V1`) suppress TPs alongside FPs (`FP:TP` suppression ratio only `1.78–1.92:1` at fixed VD-S threshold!), yielding zero net gain on strictly disjoint DiverseVul (`E6.2`).

---

## 7. True Value of Dual-Evidence Heads & Localization Faithfulness (`Phase 5` + `C8/C9/C10`)

| Method (Exact Window Offsets, Patch-Derived Weak Labels) | `TokHaz AUROC` | `TokGrd AUROC` | `TokGrd Top-5% Rec` | `LineGrd AUROC` *(Rand=57.7%)* | Guard Occl. $\Delta z$ (`Win% vs Rand`) | Hazard Occl. $\Delta z$ (`Win% vs Rand`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Ranking | 50.31% | 50.87% | 6.07% | 57.70% | — | — |
| Position Center Prior | 50.83% | 54.69% | 5.47% | 57.02% | — | — |
| Guard Keyword Heuristic | 51.41% | 56.38% | 8.21% | 61.52% | — | — |
| `B0` Gradient × Input | 47.66% | 47.53% | 4.72% | 54.07% | — | — |
| `H5_s42` (UniXcoder WADE) | 61.50% | 67.81% | 15.45% | **69.88%** | **+1.491 (100.0%)** | -0.522 (**47.5% — INERT!**) |
| `G1_s42` (GCB WADE) | 60.04% | **70.65%** | **17.39%** | **69.20%** | **+2.546 (99.2%)** | -0.599 (**74.2%**) |
| **`C8`** (WADE + **True Diff**) | 52.47% | **67.90%** | — | **69.92%** | +0.858 (97.5%) | +0.022 (59.2%) |
| **`C9`** (WADE + **Random Diff**) | 48.95% | **63.62%** | — | **69.14%** | **+1.681 (93.3%)** | **-0.935 (75.8%)** |
| **`C10`** (WADE + **Shuffled Diff**) | 52.86% | **62.55%** | — | 66.79% | **+2.048 (100.0%)** | -0.159 (63.3%) |

**Three Mechanistic Conclusions on Dual-Evidence Localization**:
1. **Cross-Tokenizer Fairness**: On the common source-line coordinate, `UniXcoder H5` (`69.88%`) and `GraphCodeBERT G1` (`69.20%`) perform virtually identically (both `+12 pts` over line-random `57.70%` and `+8 pts` over guard-keyword `61.52%`, while `B0 Grad×Input` sits below random at `47.53% / 54.07%`).
2. **Guard-vs-Hazard Asymmetry**: Across all UniXcoder WADE models (`H5`, `C8`, `C10`), the Guard head is strongly causally faithful (`97.5%–100.0%` win rate over random masking), whereas the **Hazard head is weak in localization (`52.5%–61.5%`) and causally inert/unfaithful on UniXcoder (`47.5%–59.2%`)** (only `G1` GraphCodeBERT exhibits meaningful Hazard faithfulness at `74.2%`).
3. **MIL Emergence Without Diff Labels (`C9` / `C10`)**: Training with **pure random or shuffled diff spans** still produces `62.6%–63.6%` Token Guard AUROC, `66.8%–69.1%` Line Guard AUROC, and `93.3%–100.0%` Guard causal faithfulness—proving the Top-k MIL pooling + pairwise margin (`G_x - G_v`) self-discovers guard tokens from function-level pairs alone; true token-diff supervision adds only `+4.3 to +5.4` pts on Token Guard AUROC and `+0.8 to +3.1` pts on Line Guard AUROC.

---

## 8. Illustrative Real-World Code Case Studies (`e11_case_studies.json`)

1. **Classic Zero-Truncation Guard Reversal (`pair_id=77`, `CVE-2022-24793`, `pjproject`, CWE-787, `BV512`, `add_only`)**:
   - Added lines: `/* Check the size can accomodate next few fields. */ if (p + 4 > max) return PJLIB_UTIL_EDNSINSIZE;`
   - Model responses: `B0 Δz = -1.0625` (WRONG — raises risk by >1 logit after adding explicit bounds check), `H5_s43 Δz = +6.3117`, `Q2 Δz = +0.8964`.
2. **Integer Overflow Guard Reversal (`pair_id=394`, `CVE-2016-6296`, `php-src`, CWE-119, `BV512`)**:
   - Added lines: `if ((SIZE_MAX - add_len) < target->len || (SIZE_MAX - add_len - 1) < target->len)`
   - Model responses: `B0 Δz = -2.3438` (WRONG), `H5_s43 Δz = +7.6561`, `Q2 Δz = +4.0305`.
3. **Failure of ALL Models on Pure Short-Circuit Evaluation-Order Fix (`pair_id=265`, `CVE-2022-3170`, `linux`, CWE-125, `BV512`, `d_bpe = -1`)**:
   - Before: `for (i = 0; id->name[i] && i < SNDRV_CTL_ELEM_ID_NAME_MAXLEN; i++)`
   - After: `for (i = 0; i < SNDRV_CTL_ELEM_ID_NAME_MAXLEN && id->name[i]; i++)`
   - Identical token multiset, zero added guards -> **ALL models fail**: `B0 Δz = -0.0156`, `H5_s43 Δz = -1.2329`, `Q2 Δz = -0.7111`! Exposes the boundary between lexical/structural guard recognition and true execution-order program semantics.
4. **Contradictory Counterexample (`pair_id=210`, `CVE-2014-0142`, `qemu`, CWE-369, `BV512`, `add_only`)**:
   - Added lines: `if (s->tracks == 0) { error_setg(errp, "Invalid image: Zero sectors per track"); ret = -EINVAL; goto fail; }`
   - Model responses: **`B0 Δz = +0.2070` (CORRECT!)**, while **`H5_s43 Δz = -0.3794` (WRONG!)**—demonstrating that neither baseline reversal nor paired-model success is universal.
