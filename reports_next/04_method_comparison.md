# Deliverable 4: Complete Controlled Method Comparison

**Branch**: `research/controlled-study`  
**Unified Evaluation Protocol**: `src/unified_metrics.py` (`TIE_TOL=1e-9`, frozen `valid`-calibrated thresholds, zero test-set threshold refitting, zero inference leakage).  
**Primary Sources**: `results_next/experiment_ledger.csv`, `results_next/wave1/*`, `results_next/wave2/wave2_deep_audit.json`, `results_next/wave4/e43_e44_cas_wade_and_budgets.json`, `results_next/wave5/*`.

---

## 1. Non-Neural Surface Baselines vs. Pretrained Code LMs (`E1.3` & `E1.1`)

| Method | Type / Params | Context | `TEST ROC-AUC` | `wLen ROC` (20-bin) | `TEST AP` | `VD-S@ROC0.5%` | `F1@val` | `P-RankHalf` | `P-Net@0.5` | `r(z, len)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L0_char_len_LR` | 2 params (len only) | Full | 82.38% | 53.46% | 11.02% | 94.35% | 18.32% | 12.41% | 0.00% | +1.000 |
| `L0_tok_len_LR` | 2 params (tok only) | Full | 82.83% | 57.26% | 11.14% | 94.54% | 18.64% | 16.55% | 0.00% | +0.99 |
| `L1_scale_LR` | 8 scale features | Full | 82.69% | 56.68% | 11.27% | 94.17% | 18.75% | 22.99% | 0.00% | — |
| `L3_surface_RF` | 29 regex features | Full | 82.61% | 61.65% | 13.93% | **90.16%** | 19.63% | 41.61% | 0.00% | — |
| `L3_surface_HGBT` | 29 regex features | Full | 83.39% | 61.88% | 12.05% | 92.90% | 19.52% | 37.24% | 0.00% | — |
| `B0` UniXcoder BCE (`s42/s43`) | 125M LM | `512×1` | 83.00 / 83.16% | 68.11 / 68.80% | 14.21 / 14.27% | **89.44 / 89.25%** | 21.66% | 43.79 / 44.71% | 0.00 / -0.23% | +0.654 |
| `B1` Weighted BCE (`pos=30`) | 125M LM | `512×1` | 83.53% | 67.89% | 14.07% | 90.35% | — | 42.76% | -0.92% | — |
| `B2` UniXcoder CA-CLR | 125M LM | `512×1` | 84.16% | 68.48% | 13.32% | 92.17% | — | 45.17% | -1.15% | +0.704 |
| `B3` GraphCodeBERT BCE | 125M LM | `512×1` | 84.44% | 68.68% | 14.59% | 90.71% | — | 45.06% | +0.46% | — |
| **`T1` Long-Context BCE** | 125M LM | `1024×3` | **85.05%** | **70.33%** | **15.89%** | 90.53% | **24.80%** | **38.74%** | -0.92% | +0.762 |

**Significance Notes (`E6.3`)**: `B0_s42` vs. `L3_HGBT`: `ΔROC = -0.41 [-1.76, +0.92]` ($p=0.594$, not significant); `T1` vs. `L3_HGBT`: `ΔROC = +1.68 [+0.46, +2.84]` ($p=0.006$), `ΔAP = +3.85` ($p<0.001$); `T1` vs. `B0_s42`: `ΔROC = +2.09 [+1.15, +3.10]` ($p<0.001$).

---

## 2. Phase 3 Complete Factorial Ablation Matrix (`UniXcoder-Base`, Controlled `lr=2e-5, wd=0.01, seed=42`)

### 2.1 E3.1 Data Distribution (`512×1`, Plain `[CLS]` Head, Standard BCE Only)
| ID | Training Data | `TEST ROC` | `wLen ROC` | `rLen` | `TEST AP` | `VD-S` | `P-RankHalf` | `BV512` | `d>5` | `same` | `d<-5` | `P-C@0.5` | `P-Net@0.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D0` (`B0`) | Full Imbalanced (175k) | 83.00% | 68.11% | +0.654 | 14.21% | 89.44% | 43.79% | 38.06% | 41.8% | 46.5% | 57.1% | 0.23% | +0.00% |
| `D1` | Balanced Full (1:1/ep) | **84.90%** | **70.36%** | +0.702 | 13.49% | 90.71% | **39.43%** | 32.09% | 34.5% | 56.2% | 51.4% | 0.92% | -1.61% |
| `D3` | Fixed Random Sub (7,578) | 82.27% | 66.84% | +0.614 | 10.26% | 94.90% | 43.91% | 44.40% | 41.8% | 45.1% | 61.4% | 0.46% | -4.14% |
| `D4` | Len+CWE Matched Unpaired | **68.92%** | 60.62% | **+0.065** | 4.93% | 97.81% | **45.52%** | 47.39% | 44.2% | 47.2% | 54.3% | 2.07% | -0.23% |
| `D5` | Paired + 4× Rand Benign | 83.77% | 67.89% | +0.699 | 11.33% | 93.81% | 42.30% | 39.93% | 38.3% | 53.5% | 57.1% | 0.69% | -0.46% |
| `D6` | Paired + 4× Hard Benign | 80.06% | 66.81% | +0.668 | 11.11% | **90.71%** | 47.93% | 42.54% | 46.8% | 45.8% | **62.9%** | 0.00% | +0.00% |
| `D2/C2/R0` | Paired Indep (`f_vul/f_fix`) | **21.53%** | 42.44% | **-0.861** | 1.29% | 100.00% | **64.37%** | **73.13%** | 70.1% | **47.9%** | **44.3%** | **8.28%** | **+7.59%** |

### 2.2 E3.2 Pairwise Ranking Objectives (`512×1`, Plain `[CLS]` Head, Same `train_paired`)
| ID | Objective | `TEST ROC` | `rLen` | `P-RankHalf` | `BV512` | `d>5` | **`same` (`\|d\|≤5`)** | `d<-5` | `P-C@0.5` | `P-Net@0.5` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R0` (`D2`) | BCE Only | 21.53% | -0.861 | 64.37% | 73.1% | 70.1% | **47.9%** | 44.3% | 8.28% | +7.59% |
| `R3` | BCE + Random Pair Rank | 23.56% | **-0.835** | 64.60% | 69.4% | 69.0% | **53.5%** | 45.7% | 9.20% | +8.28% |
| `R4` | BCE + Len-Match Unpaired Rank | **60.81%** | -0.200 | 52.53% | 59.0% | 50.6% | 57.6% | **60.0%** | 1.38% | -0.92% |
| `R5` | BCE + CA-CLR (Paired) | 30.18% | -0.623 | 59.43% | 68.7% | 60.5% | 56.2% | **55.7%** | **11.72%** | **+9.20%** |
| **`R2/C4`** | **BCE + True Patch Pair Rank** | 28.02% | -0.657 | **66.44%** | **75.4%** | 69.5% | **63.2%** | 44.3% | 8.28% | +7.13% |
| **`R1`** | **True Patch Pair Rank Only** | 25.42% | -0.656 | **67.82%** | **77.2%** | 71.8% | **61.8%** | 42.9% | 8.05% | +7.59% |

### 2.3 E3.3 Context, Architecture, and Diff-Supervision Controls (`1024×5`, Same `train_paired`)
| ID | Architecture / Objective / Diff | `TEST ROC` | `rLen` | `P-RankHalf` | `P-C@0.5` | `P-Net@0.5` | `P-C@val` | `CleanVul (n=1,615)` | `CV post23` | `CV d<-5` | `E2.2b P1>B` | `TokGrd / LineGrd` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C3` | Plain Head, BCE Only | **19.88%** | **-0.896** | **73.45%** | 5.52% | +4.14% | 4.37% | 71.70% | 70.7% | **23.5%** | 69.4% | — |
| **`C5` (s42)** | **Plain Head, BCE + True Rank** | 31.35% | -0.540 | **65.17%** | **11.03%** | +8.51% | 9.89% | **64.67%** (`Net +9.47`) | **61.9%** | **42.5%** | **80.6%** | — |
| **`C5` (s43)** | **Plain Head, BCE + True Rank** | 24.45% | — | **71.72%** | 10.34% | **+9.20%** | **10.80%** | — | — | — | — | — |
| **`C5` (s44)** | **Plain Head, BCE + True Rank** | 24.03% | — | **67.93%** | 9.43% | +8.28% | 9.43% | — | — | — | — | — |
| **`C5` (3-seed mean±SD)** | **Plain Head, BCE + True Rank** | 26.61% ± 4.11 | -0.540 | **68.27% ± 3.29** | 10.27% ± 0.80 | +8.66% ± 0.48 | **10.04% ± 0.70** | 64.67% (`s42`) | 61.9% | 42.5% | 80.6% | — |
| `C6` | Hazard-Only + Rank + HazDiff | 24.88% | -0.720 | 68.05% | 8.28% | +7.36% | 9.43% | 68.82% (`Net +9.10`) | 67.1% | 34.8% | **100.0%** | `Haz 57.2 / 52.4` |
| **`C7`** | **Dual-Ev + Rank, NO Diff** | 29.01% | -0.598 | **66.21%** | **12.41%** | **+11.03%** | **12.18%** | — | — | — | — | — |
| `C8` | Full WADE + Rank + **True Diff** | 23.93% | -0.750 | 65.06% | 11.03% | +9.66% | 9.66% | 66.22% (`Net +9.66`) | 60.9% | **32.1%** | 86.1% | **67.90 / 69.92%** |
| `C9` | Full WADE + Rank + **Random Diff** | 34.17% | -0.333 | 63.68% | 10.11% | +7.59% | 10.34% | 65.05% (`Net +9.47`) | 61.9% | **47.1%** | 88.9% | 63.62 / 69.14% |
| **`C10`** | Full WADE + Rank + **Shuffled Diff** | 25.95% | -0.625 | **66.21%** | 11.03% | **+10.11%** | **10.80%** | **66.41%** (`Net +11.70`) | **61.9%** | **43.4%** | **91.7%** | 62.55 / 66.79% |
| `C11` | Full WADE + True Diff, **NO Rank** | 37.46% | — | **57.47%** | **14.48%** | +10.80% | **12.64%** | — | — | — | — | — |
| `H5` (3-seed) | Legacy WADE (`s42/43/44`) | 26.30% | -0.656 | **65.29% ± 2.65** | 11.34% ± 1.53 | +8.97% ± 0.61 | — | 64.49 / 64.43% | 62.2 / 66.5% | 41.6 / 45.2% | 94.4 / 97.2% | 67.81 / 69.88% |

**Summary Verdict on Phase 3**: Simple plain-head **`C5`** (long context + `train_paired` + BCE + true patch-pair ranking) matches or exceeds Full WADE (`C8` / `H5`), while No-Diff `C7` and Shuffled-Diff `C10` both beat True-Diff `C8`. Under Occam's razor, **plain-head pairwise ranking (`C5`) is the minimal sufficient method** for patch discrimination; WADE's dual heads add only modest localization (`+4.3 to +5.4` Token Guard AUROC over random/shuffled diff).

---

## 3. E3.4 Cross-Backbone Controlled Verification (`UniXcoder`, `GraphCodeBERT`, `Qwen2.5-Coder-1.5B`)

| Backbone (Controlled LoRA `r=16`, `2048` for Qwen) | Variant | PrimeVul `P-RankHalf` | `P-C@0.5` | `P-Net@0.5` | `E2.2b P1_drift` | `E2.2b P1>B` | `E2.2b P2>B` | `CleanVul (n=1,615)` | `CV post23` | `CV same` | `CV d<-5` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `UniXcoder-base` | `B0` (512 Global BCE) | 43.79% | 0.23% | 0.00% | +0.290 | 8.3% | 27.3% | 44.27% | 40.5% | 52.8% | 58.6% |
| `UniXcoder-base` | **`C5`** (`1024×5` Plain Rank, 3-seed) | **68.27% ± 3.29** | 10.27% ± 0.80 | +8.66% ± 0.48 | **-0.051** | **80.6%** | **84.8%** | 64.67% | 61.9% | 56.0% | 42.5% |
| `UniXcoder-base` | `H5/C8` (`1024×5` Full WADE) | 65.29 / 65.06% | 11.34 / 11.03% | +8.97 / +9.66% | -0.03 / +0.01 | 86.1–97.2% | 81.8–90.9% | 64.5–66.2% | 60.9–66.5% | 48.8–56.4% | 32.1–45.2% |
| `GraphCodeBERT` | `B3` (512 Global BCE) | 45.06% | 0.46% | +0.46% | — | — | — | — | — | — | — |
| `GraphCodeBERT` | `G1` (`512×6` Full WADE) | 62.41% | 11.72% | +10.34% | -0.165 | 83.3% | 75.8% | 63.53% | 61.1% | 48.0% | 45.2% |
| `Qwen2.5-Coder-1.5B` | **`Q_D1`** (`2048` Plain Bal. BCE) | **29.54%** | 0.46% | -1.61% | **-0.027** | **16.7%** | 51.5% | **30.62%** | **28.8%** | 50.6% | 86.7% |
| `Qwen2.5-Coder-1.5B` | **`Q_C3`** (`2048` Plain Paired BCE) | 63.79% | 11.26% | +9.89% | +0.234 | 47.2% | 63.6% | 67.28% (`Net +11.33`) | 66.3% | 55.2% | 41.2% |
| `Qwen2.5-Coder-1.5B` | **`Q_C5`** (`2048` **Plain BCE+Rank**) | **65.06%** | **11.72%** | **+10.80%** | **+0.047** | **83.3%** | **87.9%** | **66.97%** (`Net +9.16`) | 64.8% | 52.0% | 39.1% |
| `Qwen2.5-Coder-1.5B` | `Q2` (`2048` Full WADE) | **70.11%** | 9.66% | +8.05% | **+0.443!!** | **47.2%** | **45.5%** | **70.77%** (`Net +9.16`) | **72.0%** | **64.2%** | 45.2% |

**Key Cross-Backbone Insight**: On **Qwen2.5-Coder-1.5B**, plain-head **`Q_C5` (BCE + True Pair Ranking, zero WADE/Diff)** achieves higher `P-C@0.5` (`11.72% vs 9.66%`) and `P-Net@0.5` (`+10.80% vs +8.05%`) than Full WADE `Q2`, matches `Q2`'s CleanVul `Net05` (`+9.16%`), and **cuts neutral comment/do-while length drift by `9×–10×`**, lifting length-matched `E2.2b` accuracy from `47.2% / 45.5%` (`Q2`) to **`83.3% / 87.9%` (`Q_C5`)**!

---

## 4. Phase 4 Comparison: Joint Sweep (`E4.1`), Shared Two-Head (`J2`), Fusion (`J5–J8`), and Inference Budgets (`E4.4`)

### 4.1 Single-Head Joint Objective Sweep (`E4.1`) vs. Shared Encoder Two-Head (`E4.2 J2`) (`512×1` UniXcoder)
| Method | `TEST ROC-AUC` | `TEST AP` | `pAUC@0.5%` | `VD-S@ROC0.5%` | `F1@val` | `P-RankHalf` | `P-C@val` | `P-Net@val` | Encoder Passes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E4.1` ($\lambda=0.0$, Global BCE) | 84.77% | **14.58%** | **5.59%** | **90.53%** | 21.17% | 40.34% | 0.69% | — | 1× |
| `E4.1` ($\lambda=0.1$) | 84.72% | 13.64% | 5.06% | **90.53%** | **21.33%** | 42.30% | 0.69% | — | 1× |
| `E4.1` ($\lambda=0.25$) | 84.68% | 12.97% | 3.70% | 91.62% | 19.95% | 42.18% | 1.15% | — | 1× |
| `E4.1` ($\lambda=0.5$) | 84.28% | 12.05% | 3.45% | 93.26% | 19.22% | 47.01% | 1.38% | — | 1× |
| `E4.1` ($\lambda=1.0$) | 80.97% | 9.65% | 3.16% | 94.35% | 15.79% | 56.21% | 4.37% | — | 1× |
| `E4.1` ($\lambda=2.0$) | 78.39% | 8.79% | 2.61% | 95.63% | 14.36% | 56.90% | 5.52% | — | 1× |
| `E4.1` ($\lambda=4.0$) | 74.62% | 7.92% | 2.54% | 95.81% | 13.84% | **60.00%** | 5.06% | — | 1× |
| **`E4.2 J2` Two-Head (Global Branch)** | **84.95%** | 13.23% | 4.21% | 91.99% | 19.92% | 40.46% | 0.46% | -1.61% | **1× (Shared!)** |
| **`E4.2 J2` Two-Head (Pair Branch)** | *(31.10%)* | *(1.44%)* | *(0.00%)* | *(100%)* | *(4.32%)* | **65.63%** | **9.43%** | **+7.82%** | **0× extra!** |

### 4.2 Two-Model Fusion, Formal `CAS-WADE` Audit, and Real Inference Budgets (`E4.2 J5–J8`, `E4.3`, `E4.4`, `E6.2`)
| System | PrimeVul `ROC` / `AP` / `VD-S` / `F1@val` | PrimeVul `P-RankHalf` | Disjoint `DiverseVul` `ROC` / `AP` / `VD-S` / `F1@val` | Stage-2 Coverage | Avg Forward Passes | Throughput (funcs/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `J0` `B0` Scanner Alone (`512×1`) | 83.00 / 14.21 / **89.44** / 21.66% | 43.79% | 69.56 / 17.90 / 96.48 / 16.75% | 0% | 1.00× | **136.9** (1.06 GB) |
| `J0` `T1` Scanner Alone (`1024×3`) | **85.05 / 15.89** / 90.53 / **24.80%** | 38.74% | **73.04 / 19.78 / 96.29 / 21.49%** | 0% | 1.00× | **62.8** (2.35 GB) |
| `J5` Linear Fusion (`T1+V1, a=0.35`) | 84.65 / 14.45 / 93.26 / 23.20% | **53.33%** | — | 100% | 2.00× | ~29.0 |
| `J6` Gated 2-Sided (`T1+V1, a=0.15`) | 85.06 / 15.44 / 91.44 / 24.47% | 41.61% | — | 100% | 2.00× | ~29.0 |
| `J7` Soft `CAS-WADE` (`B0+V1, a=0.15`) | 83.04 / 14.39 / 89.44 / 22.02% | 46.90% | 69.61 / 18.02 / 96.38 / 16.61% | 100% | 2.00× | ~38.6 |
| `J7` Soft `CAS-WADE` (`T1+V1, a=0.15`) | 85.07 / 15.78 / 90.71 / 24.89% | 41.61% | 73.05 / 19.84 / 96.29 / **18.30%** (-3.2) | 100% | 2.00× | ~29.0 |
| `E4.4` Hard Top-10% (`T1+V1, a=0.15`) | 85.05 / 15.76 / 90.89 / 24.88% | 40.69% | — | **10.3%** | **1.10×** | **~56.1** (90% S2 saved) |
| `J8` `L3_HGBT + V1 (a=0.15)` | 83.34 / 11.96 / 92.90 / — | — | — | 100% | 1.00× LM | ~53.8 |

**Measured Standalone GPU Latency (`n=1,000` test functions, GPU 1)**: `B0 (512×1)`: `136.9 funcs/s` (`7.31 ms/func` batched, `38.3 ms` single mean, `53.4 ms` P95, `1.06 GB` VRAM); `T1 (1024×3)`: `62.8 funcs/s` (`15.91 ms` batched, `47.4 ms` single, `61.8 ms` P95, `2.35 GB`); `V1 (1024×5)`: `53.8 funcs/s` (`18.59 ms` batched, `36.5 ms` single, `48.0 ms` P95, `2.77 GB`).

**Honest Practical Recommendation**:
- **Do NOT deploy `CAS-WADE` (`T1 + V1`)**: It doubles model footprint, adds zero practical zero-shot gain on strictly disjoint `DiverseVul` (degrading `F1@val` by `-3.2` pts), and suppresses TPs alongside FPs (`1.78–1.92:1` at low-FPR threshold).
- **For Global Imbalanced Screening**: Use long-context standard BCE (`T1`, `85.05%` PrimeVul / `73.04%` DiverseVul).
- **For Patch-Direction Verification**: Use simple plain-head pairwise ranking (`C5` / `Q_C5`), or if both global and paired outputs are needed in a single forward pass, use **Shared-Encoder Two-Head (`J2`)**.
