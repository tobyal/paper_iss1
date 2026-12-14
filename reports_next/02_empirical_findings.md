# Deliverable 2: Comprehensive Empirical Research Findings

**Branch**: `research/controlled-study` (Extending `main` commit `b83d40c`)  
**Workspace**: `ubuntuA6000:/mnt/sda/ubuntu/lkx/papers/paper_pvl`  
**Structured Ledger**: `results_next/experiment_ledger.csv` (32 controlled new training runs + 17 preserved checkpoints + 7 non-neural surface baselines)  
**Scope**: Purely objective empirical report covering Phases 0–6 (Waves 0–5), including all null, negative, and contradictory findings. No paper narrative is constructed.

---

## 1. Research Questions, Hypotheses, and Experimental Protocol

### 1.1 Seven Tested Hypotheses
- **H1**: Standard vulnerability detection models may *increase* predicted risk after a real security fix.
- **H2**: Global vulnerability risk ranking and intra-pair vulnerability–patch directional discrimination may be severely misaligned.
- **H3**: Function length, syntactic complexity, and attack-surface cues may aid global screening while interfering with correct patch responses.
- **H4**: Paired discrimination failures of standard code models may partly stem from input truncation, but cannot be fully explained by truncation.
- **H5**: Paired data distribution, pairwise ranking objectives, long context, and explicit dual-evidence architecture may each independently influence patch discrimination.
- **H6**: Improving paired patch discrimination does not necessarily improve real-world imbalanced vulnerability detection.
- **H7**: Patched benign functions ($f_{\text{fix}}$) may be strongly over-represented among high-risk false positives at low FPR, consuming substantial FP budget.

### 1.2 Experimental Discipline & Benchmarks
- **Zero Inference Leakage**: Every model receives **only** standalone C/C++ function source (`func`) at validation and test inference. Training-time pair relationships and token-diff spans are explicitly marked **training-time privileged supervision**.
- **Existing Exploratory Benchmark**: `PrimeVul-v0.1` (`175,797` train / `23,948` valid / `24,788` test unpaired; `3,789` / `480` / `435` paired). All new hyperparameters, fusion weights, and thresholds were calibrated strictly on `valid`.
- **Independent Confirmatory Benchmarks (Strictly Zero-Shot, Frozen Models & Thresholds)**:
  1. **`CleanVul-Score4 C/C++` (`E6.1b`, frozen SHA-256 `82c56ae12b45153e`)**: `3,067` raw non-test C/C++ pairs filtered against *all* of `PrimeVul (train+valid+test)` by commit SHA (`-1,186`), comment-stripped token-norm (`-135`), 5-gram Jaccard $\ge 0.85$ near-clones (`-121`), comment-only diffs (`-8`), and internal dups (`-2`) $\to$ **`1,615` strictly disjoint pairs across `810` unique commits**, including **`307` strictly post-cutoff (`year >= 2023`) pairs**, `790` `BV512`, `250` equal-length (`|d_bpe| <= 5`), and `221` fix-shorter (`d_bpe < -5`) pairs.
  2. **`SVEN C/C++` (`E6.1`)**: `417` unique pairs $\to$ `390` (93.5%) overlapped PrimeVul (`383` commits), leaving **`27` strictly disjoint pairs** (reported transparently as low-power).
  3. **`DiverseVul` Strictly Disjoint Zero-Shot (`E6.2`)**: `33,050` rows filtered against *all* of `PrimeVul (train+valid+test)` by token-norm and commit SHA $\to$ **`13,773` strictly disjoint functions** (`1,023` positives, `7.43%`).

---

## 2. Phase 1 Findings: Failure Anatomy of Standard Vulnerability Detectors (`E1.1`, `E1.2`, `E1.3`)

### 2.1 Comprehensive Paired vs. Global Performance Audit (`PrimeVul-v0.1 Test`, Unified Metrics)
| Model | Context | Global `ROC-AUC` `[95% CI]` | Global `AP` `[95% CI]` | `VD-S@ROC0.5%` `[95% CI]` | `P-RankHalf` `[CVE 95% CI]` | `P-RevRank` | `P-Tie` | `P-C@0.5` | `P-Net@0.5` | `BV512` `P-RankHalf` | `STRICT_CLEAN(343)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_char_len_LR` (2 params) | Full | **82.38%** | 11.02% | 94.35% | **12.41%** | **85.98%** | 3.22% | 0.00% | 0.00% | — | — |
| `L3_surface_RF` (29 regex) | Full | 82.61% | 13.93% | **90.16%** | 41.61% | 55.17% | 6.44% | 0.00% | 0.00% | — | — |
| `L3_surface_HGBT` (29 regex) | Full | **83.39%** | 12.05% | 92.90% | 37.24% | 46.44% | 32.64% | 0.00% | 0.00% | — | — |
| `B0` UniXcoder BCE (`s42`) | `512×1` | 83.00% `[81.19,84.56]` | 14.21% `[12.03,17.02]` | **89.44%** `[86.70,92.17]` | **43.79%** `[39.93,47.66]` | 38.39% | 35.63% | 0.23% | 0.00% | **38.06%** | **43.44%** |
| `B0` UniXcoder BCE (`s43`) | `512×1` | 83.16% `[81.48,84.73]` | 14.27% `[12.25,17.11]` | **89.25%** `[84.88,91.63]` | **44.71%** `[40.86,48.59]` | 37.70% | 35.17% | 0.00% | -0.23% | — | **43.15%** |
| `B1` Weighted BCE (`pos=30`) | `512×1` | 83.53% | 14.07% | 90.35% | **42.76%** | 41.84% | 30.80% | 0.69% | -0.92% | — | — |
| `B2` CA-CLR (`s42`) | `512×1` | 84.16% `[82.57,85.64]` | 13.32% `[11.50,16.05]` | 92.17% `[89.07,94.35]` | **45.17%** `[41.46,49.19]` | 39.54% | 30.57% | 1.38% | -1.15% | — | **44.02%** |
| `B3` GraphCodeBERT BCE | `512×1` | 84.44% `[82.82,85.83]` | 14.59% `[12.28,17.55]` | 90.71% `[87.97,93.08]` | **45.06%** `[41.31,48.85]` | 34.71% | 40.46% | 0.46% | +0.46% | — | **43.88%** |
| `T1` Long-Context BCE | `1024×3` | **85.05%** `[83.25,86.63]` | **15.89%** `[13.70,18.88]` | 90.53% `[86.89,93.08]` | **38.74%** `[34.30,43.58]` | **55.40%** | 11.72% | 0.46% | -0.92% | **38.81%** | **37.32%** |
| `Q_D1` Qwen2.5-1.5B Bal. BCE | `2048` | — | — | — | **29.54%** | **65.29%** | 10.34% | 0.46% | -1.61% | **21.64%** | — |
| `M1` Joint Full+Pair+Diff | `1024×3` | 83.94% `[82.25,85.55]` | 13.41% `[11.69,15.78]` | 93.08% `[90.71,95.26]` | 49.31% `[45.15,53.51]` | 44.14% | 13.10% | 1.15% | +0.00% | — | 48.40% |
| `H5` WADE UniXcoder (3-seed) | `1024×5` | **26.30%** `[24.47,28.32]` | 1.36% `[1.34,1.40]` | 100.00% | **65.29% ± 2.65** | ~32% | 3.22% | **11.34% ± 1.53** | **+8.97% ± 0.61** | ~72.4% | **67.10% ± 3.21** |
| `G1` WADE GraphCodeBERT | `512×6` | 31.4% | 1.48% | 100.00% | **62.41%** `[58.03,66.43]` | 33.10% | 8.51% | **11.72%** | **+10.34%** | — | **64.43%** |
| `Q2` WADE Qwen2.5-1.5B | `2048` | — | — | — | **70.11%** | 24.37% | 11.03% | 9.66% | +8.05% | — | — |
| `V1` Hard-Neg WADE | `1024×5` | 58.78% `[56.27,61.41]` | 3.30% `[2.91,3.94]` | 98.00% `[96.72,99.09]` | **60.69%** `[56.15,65.19]` | 36.09% | 3.22% | 2.76% | +1.38% | — | **60.79%** |

### 2.2 Key Statistical Tests (`E6.3`, CVE-Clustered $B=2000$ / Stratified Global $B=1000$ / Exact McNemar + Holm)
- **Every standard global detector sits significantly BELOW 50% `P-RankHalf`**: Upper bounds of 95% CVE-clustered CIs are strictly $<50\%$ for `B0_s42` (`[39.93, 47.66]`), `B0_s43` (`[40.86, 48.59]`), `B2` (`[41.46, 49.19]`), `B3` (`[41.31, 48.85]`), and `T1` (`[34.30, 43.58]`).
- **Expanding context on Global BCE significantly worsens paired direction**: `T1` vs. `B0_s42` strict direction McNemar $p=0.0168$ (Holm $p=0.0337$), while significantly raising global `ROC-AUC` by `+2.09 [+1.15, +3.10]` ($p < 0.001$).
- **Statistical vs. Practical Significance vs. Surface Baselines**: `B0_s42` vs. 29-feature `L3_surface_HGBT` is **not statistically distinguishable** on global `ROC-AUC` (`-0.41 [-1.76, +0.92]`, $p=0.594$) or `AP` (`+2.13`, $p=0.108$); only long-context `T1` significantly surpasses `L3_HGBT` globally (`ΔROC = +1.68 [+0.46, +2.84]`, $p=0.006$; `ΔAP = +3.85`, $p < 0.001$). Yet within 20 length-matched bins (`E1.3`), both `B0` (`68.1%–68.8%`) and `T1` (`70.3%`) strongly outperform `L3_HGBT` (`61.9%`).
- **Project & Near-Clone Robustness**: Leave-top-3-projects-out (`n=268`, excluding `tensorflow/linux/vim`), per-project macro-averaging (`143` projects), and strictly clean clone/CVE-free evaluation (`n=343`) all preserve every directional result (`T1`: `37.32%` clean / `39.68%` macro; `H5_s42`: `68.66%` clean / `62.98%` macro).

---

## 3. Phase 2 & Phase 5 Findings: Interventions, FP Clustering, and Faithfulness

1. **Controlled Semantic-Preserving Interventions (`E2.2` & `E2.2b`, `n=36` unbiased `BV512` pairs)**:
   - Adding exact-length neutral C comments (`P1`) or ANSI-C `do { ... } while (0);` blocks (`P2`) causes near-zero shift on `T1` (`+0.011 / -0.064 σ`) and `Q_D1` (`-0.027 σ`), yet real patches still raise risk (`P1 > B`: `B0 = 8.3%`, `Q_D1 = 16.7%`, `T1 = 19.4%`).
   - Bidirectional encoders with paired ranking (`H5_s42/s44`, `G1`, `V1`, `C5`, `C8`) show near-zero comment/do-while drift (`-0.01` to `-0.17 σ`) and retain **`75.8%–97.2%` length-matched direction accuracy**.
   - **Negative/Diagnostic Finding on `Q2` vs. `Q_C5`**: Full WADE `Q2` suffers large verbosity drift (`P1_drift = +0.443 σ` in `88.9%` of cases; `P2_drift = +0.559 σ` in `90.9%`), dropping `P1 > B` to `47.2%` and `P2 > B` to `45.5%`. Remarkably, **plain-head `Q_C5` (same Qwen2.5-1.5B LoRA `r=16`, BCE + True Pair Ranking, NO WADE/Diff)** slashes comment drift by `10×` (`+0.047 σ`) and lifts `P1 > B` to **`83.3%`** and `P2 > B` to **`87.9%`**!
2. **Low-FPR False Positive Budget (`E2.3`)**:
   - Patched functions $f_{\text{fix}}$ make up `1.78%` of benigns yet `28.1%–33.9%` (`15.8×–19.0×`) of Top-0.5% FPs across `B0/B1/B3/T1`.
   - Idealized Oracle A (demoting $f_{\text{fix}}$) cuts `VD-S@0.5%` by `-2.37` to **`-4.01` pts**, vastly exceeding random Oracle B (`-0.00` to `-0.75`) and length-matched Oracle C (`-0.23` to `-1.50`).
3. **Localization & Causal Occlusion Faithfulness (`Phase 5`)**:
   - On common source-line coordinates, `H5` (`69.88%`) and `G1` (`69.20%`) match each other and beat line-random (`57.70%`), guard-keyword (`61.52%`), and `B0 Grad×Input` (`54.07%`).
   - **Asymmetric Faithfulness**: Guard-head Top-10% occlusion raises risk on `97.5%–100.0%` of pairs (`+0.86` to `+2.55` logits), whereas UniXcoder Hazard-head occlusion is near random (`47.5%–59.2%`; only GraphCodeBERT `G1` reaches `74.2%`).
   - **Random/Shuffled Diff Control (`C9` / `C10`)**: Training WADE with pure random or shuffled diff masks still achieves `62.6%–63.6%` Token Guard AUROC, `66.8%–69.1%` Line Guard AUROC, and `93.3%–100.0%` Guard faithfulness—limiting true token-diff's unique value to `+4.3 to +5.4` Token Guard AUROC pts (`+0.8 to +3.1` Line pts).

---

## 4. Phase 3 & Phase 4 Findings: Factorial Attribution & Global–Local Trade-Off

1. **Phase 3 Attribution Summary (`Wave 2`, 19 UniXcoder runs + 3 Qwen runs)**:
   - Class balancing (`D1 = 39.43%`, `D3 = 43.91%`) and length+CWE-matched unpaired negatives (`D4 = 45.52%`) **do not** solve patch reversal.
   - True `f_fix` negatives alone (`D2 = 64.37%`, `C3 = 73.45%`) invert global ROC-AUC (`21.5% / 19.9%`) via a strong negative length slope (`rLen = -0.86 / -0.90`), leaving equal-length `D2 same = 47.92%` at chance and `C3 d<-5 = 23.5%–32.9%`.
   - True patch-pair ranking (`R2 / R1` vs. random-pair `R3` and length-matched unpaired `R4`) adds genuine equal-length patch signal (`same`: `R0 47.9% -> R3 53.5% -> R2 63.2%`).
   - **Simple Plain-Head `C5` Matches or Beats Full WADE (`C8` / `H5`)**: Across 3 seeds on UniXcoder (`C5` 3-seed mean **`68.27% ± 3.29`** `P-RankHalf` [`65.17% / 71.72% / 67.93%`], `P-Net@0.5 = +8.66% ± 0.48`, `CleanVul 64.67%`, `post23 = 61.9%` vs. Full WADE `H5` 3-seed mean `65.29% ± 2.65`, `P-Net@0.5 = +8.97% ± 0.61`; `C8` `65.06%`, `CleanVul 66.22%`, `post23 = 60.9%`) and on Qwen2.5-1.5B (`Q_C5` `65.06% / Net +10.80%`, `E2.2b P1 > B = 83.3%` vs. `Q2` `47.2%`), **dual-evidence heads and token-diff supervision yield zero classification/ranking advantage**.
2. **Phase 4 Joint Objective Sweep (`E4.1`) vs. Shared Encoder Two-Head (`E4.2 J2`)**:
   - **Single Head (`E4.1`, $\lambda \in \{0, 0.1, 0.25, 0.5, 1, 2, 4\}$)**: Strict monotonic trade-off—`P-RankHalf` rises `40.34% -> 60.00%` while global `ROC-AUC` falls `84.77% -> 74.62%`, `AP` falls `14.58% -> 7.92%`, and `VD-S` worsens `90.53% -> 95.81%`.
   - **Shared Encoder Two-Head (`E4.2 J2`)**: Resolves the representation bottleneck in **1 single encoder forward pass** (`Global Head ROC = 84.95%, AP = 13.23%, VD-S = 91.99%` **simultaneously with** `Pair Head P-RankHalf = 65.63%, P-C@val = 9.43%, P-Net@val = +7.82%`), demonstrating that separate models (`CAS-WADE`) are unnecessary to preserve both capabilities.
3. **Negative Results on `CAS-WADE` (`E4.3` & `E6.2`)**:
   - At fixed scanner VD-S threshold on PrimeVul, `CAS-WADE` suppresses FPs and TPs at only `1.78–1.92:1` (increasing FNR); at fixed F1 threshold, FP:TP ratio is `6.68–14.6:1`.
   - On **strictly disjoint `DiverseVul` (`n=13,773`, `E6.2`)**, frozen `CAS-WADE` gives **zero practical improvement** over `B0` (`ROC +0.05`, `AP +0.12`, `F1@val -0.14`) or `T1` (`ROC +0.01`, `VDS 0.00 to +0.19 worse`, **`F1@val -3.19 to -3.68 pts worse`**), whereas long-context `T1` alone delivers real zero-shot gains over `B0` (`ROC +3.48`, `AP +1.88`, `F1@val +4.74`).

---

## 5. Phase 6 Independent Confirmatory External Validation (`CleanVul-Score4`, `n=1,615`, `810` Commits)

| Frozen Model (Zero-Shot) | ALL (`n=1,615`) `[Commit 95% CI]` | `P-Net@0.5` | `post2023` (`n=307`) | `BV512` (`n=790`) | `d>5` (`n=1,144`) | `same` (`n=250`) | `d<-5` (`n=221`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_char_len` | 17.59% `[14.91,20.42]` | 0.00% | 11.7% | 17.0% | 0.2% | 25.2% | 99.1% |
| `Q_D1` Qwen2.5-1.5B Bal. BCE | **30.62%** `[27.76,33.54]` | -3.65% | **28.8%** | — | **15.4%** | 50.6% | 86.7% |
| `T1` UniXcoder `1024×3` BCE | **36.66%** `[33.58,39.87]` | -0.43% | **33.9%** | 36.1% | **24.9%** | 52.8% | 79.4% |
| `B0` UniXcoder `512` BCE | **44.27%** `[41.98,46.77]` | +0.06% | **40.5%** | 42.1% | 39.6% | 52.8% | 58.6% |
| `V1` Hard-Neg WADE | 57.74% `[54.85,60.51]` | +1.61% | 53.4% | 60.6% | **58.2%** | **54.8%** | **58.8%** |
| `M1` Joint Full+Pair+Diff | 58.82% `[55.98,61.79]` | +2.11% | 60.6% | 63.7% | **59.7%** | **61.2%** | **51.8%** |
| `G1` GraphCodeBERT WADE | 63.53% `[60.63,66.38]` | +9.29% | 61.1% | 66.0% | 70.5% | **48.0%** | **45.2%** |
| `H5` UniXcoder WADE (`s42/s44`) | 64.49% / 64.43% | +11.64 / +10.22% | 62.2 / 66.5% | 69.0 / 67.1% | 72.3 / 70.1% | 48.8 / 55.6% | **41.6 / 45.2%** |
| **`C5` UniXcoder Plain Rank** | **64.67%** `[61.54,67.73]` | **+9.47%** | **61.9%** | — | 70.8% | 56.0% | **42.5%** |
| `C8` UniXcoder WADE True Diff | 66.22% `[62.89,69.52]` | +9.66% | 60.9% | — | 75.0% | 56.4% | **32.1%** |
| `C10` UniXcoder WADE Shuf Diff | **66.41%** `[63.38,69.18]` | **+11.70%** | 61.9% | — | 72.7% | 58.0% | **43.4%** |
| **`Q_C5` Qwen Plain Rank** | **66.97%** `[64.02,69.80]` | +9.16% | 64.8% | — | 75.6% | 52.0% | **39.1%** |
| `Q_C3` Qwen Plain BCE | 67.28% `[64.35,70.10]` | +11.33% | 66.3% | — | 75.0% | 55.2% | **41.2%** |
| `Q2` Qwen Full WADE | **70.77%** `[67.88,73.34]` | +9.16% | **72.0%** | 72.0% | 77.1% | **64.2%** | **45.2%** |
| `C3` UniXcoder Plain BCE | 71.70% `[68.82,74.38]` | +5.02% | 70.7% | — | **84.0%** | 58.2% | **23.5%** |

---

## 6. Uncertainties, Negative Findings, and Open Scientific Questions

1. **Fix-Shorter & Equal-Length Vulnerability Patches Remain Unsolved**: On strictly unseen `CleanVul`, *every* pure paired model (`C3`, `C5`, `C8`, `H5`, `G1`, `Q_C3`, `Q_C5`, `Q2`) drops below 50% on fix-shorter patches (`d<-5`: `23.5%–45.2%`), and even the best anchored/joint models (`M1`, `V1`) reach only `52%–61%` on equal-length and fix-shorter edits. True program-semantic bugs without lexical guard additions (e.g., `CVE-2022-3170` short-circuit order swap) defeat every model tested.
2. **Two-Head Shared Encoder (`J2`) at Long Context & Multi-Seed**: `E42_J2_twohead_512` was evaluated at `512×1` (seed 42); scaling `J2` to `1024×5` + hard-benign anchoring + multi-seed and testing whether a learned calibrator combining `J2`'s two heads can realize Oracle A's `3–4` VD-S point headroom remains an open research direction.
3. **Human Expert Verification**: Automated semantic categories (`E2.1`) and patch-derived token diffs (`Phase 5`) were not audited by two independent human security experts; root-cause vs. patch-edit distinction remains an open evaluation need.
4. **Qwen Global Imbalanced Evaluation**: Due to shared-GPU constraints, `Q_D1 / Q_C3 / Q_C5` were evaluated on `PrimeVul` paired (`435`), `E2.2b`, and `CleanVul` (`1,615`), not on the full `24,788` unpaired `PrimeVul Test` set.
