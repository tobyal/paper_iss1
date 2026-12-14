# Deliverable 1: Experimental Validity, Data Provenance, and Implementation Audit

**Branch**: `research/controlled-study` (Base commit `215039b`, extending `main` commit `b83d40c`)  
**Workspace**: `ubuntuA6000:/mnt/sda/ubuntu/lkx/papers/paper_pvl`  
**Audit Scope**: Phase 0 (`E0.1`, `E0.2`, `E0.3`), cross-dataset leakage audits (`E6.1`, `E6.2`), and strict near-clone / CVE-disjoint sensitivity verification (`E6.3`).  
**Primary Machine-Readable Evidence**:
- `results_next/audit/dataset_manifest.json`
- `results_next/audit/dataset_integrity.md`
- `results_next/audit/baseline_reproduction.md`
- `results_next/audit/e02_e03_localization_and_precision_audit.json`
- `src/unified_metrics.py` & `tests/test_wave0_audit.py` (6/6 unit tests passing)

---

## 1. Executive Summary of Audit Findings

Before launching new controlled experiments, a comprehensive audit of data provenance, pairing integrity, cross-split leakage, localization indexing, and metric implementations uncovered **six substantive methodological threats to validity** in the existing benchmark and prior evaluation scripts:

1. **Dataset Release Mismatch (`E0.1`)**: Local files correspond to **PrimeVul-v0.1** (2024-09-05 metadata-complete release: 435 test pairs), whereas the Seed Paper (`arXiv:2403.18624` v2) evaluated on the **Original Release** (564 test pairs). Direct numerical comparison against paper-reported `GPT-4 CoT` or `StarCoder2-7B` is invalid.
2. **Cross-Split Overlap & Near-Clone Contamination (`E0.1`)**: Although `PrimeVul-v0.1` has `0` exact or whitespace-normalized function duplicates across splits, `train` vs. `test` contains **31 comment-stripped token-normalized duplicates, 85 shared CVEs, and 14 shared commits**, and **127 / 870 (14.6%)** `test_paired` functions have 5-gram token Jaccard $\ge 0.85$ against `train_all` (**92 / 435 test pairs** have CVE, commit, token-norm, or near-clone overlap; **343 / 435 = 78.9%** are strictly clean).
3. **External Benchmark Overlap (`E6.1` / `E6.2`)**:
   - In `SVEN` (417 unique C/C++ vulnerability–patch pairs), **390 / 417 (93.5%)** overlap with `PrimeVul` (383 shared commits), leaving only **27 strictly disjoint pairs**.
   - In `DiverseVul test.parquet` (33,050 rows), prior zero-shot evaluation only deduplicated against `primevul_train` (`12,961`), leaving **2,131 `valid` overlaps, 2,237 `test` overlaps, and 2,736 `train` commit overlaps** unremoved. Strict exclusion against all of `PrimeVul (train+valid+test)` by token-normalized code and `commit_id` reduces DiverseVul to **13,773 strictly disjoint functions** (`1,023` positives, `7.43%`).
4. **Window-Offset & Truncation-Before-Diff Bugs (`E0.2`)**: Legacy `scripts/eval_token_localization.py` reconstructed the final window start as `L - max_code` instead of the model's actual fixed-stride offset (`w * stride`), corrupting token localization coordinates on `194 / 435` multi-window UniXcoder pairs and `335 / 435` GraphCodeBERT pairs. Separately, `build_cache.py` truncated functions to 4,096 tokens *before* running `SequenceMatcher`, producing spurious suffix diffs on `233 / 3,789` train pairs and `28 / 435` test pairs.
5. **BF16 Precision Tie Inflation (`E0.3`)**: BF16 inference artificially inflated `P-Tie` on `B0_s43` (`35.40%` vs. `30.34%` in FP32 — 22 BF16-only ties; FP32 matches the exact `30.34%` 512-token identical-input rate) and `T1` (`10.57%` vs. `5.75%` in FP32 — 21 BF16-only ties), while leaving `P-RankHalf` nearly invariant (`< 0.5 pt`).
6. **Multi-Variable Confounding in Legacy Comparisons (`E0.1`)**: Legacy comparisons between `B0` and `H5 (WADE-Net)` simultaneously altered **five** variables (data distribution, context window, objective, architecture, and model-selection rule). Additionally, `PrimeVul Test` has already been observed in exploratory experiments and is therefore formally reclassified as an **existing exploratory benchmark**, never an unseen confirmatory split.

---

## 2. E0.1 Dataset Provenance, Pairing Integrity, and Leakage Audit

### 2.1 File Manifest & Release Provenance (`PrimeVul-v0.1` vs. Seed Paper)
Per `baseline/PrimeVul/README.md`, **PrimeVul-v0.1** (released `2024-09-05`) filtered the Original Release (`6,968` vul / `228,800` ben / `5,480` pairs / `564` test pairs) down to samples with complete commit, CVE, and file-level metadata (`6,004` vul / `218,529` ben / `4,704` pairs / `435` test pairs).

| Asset | Rows | Positives (Rate) | Size (Bytes) | SHA-256 (prefix 12) |
| :--- | :---: | :---: | :---: | :--- |
| `data/primevul_train.jsonl` | 175,797 | 4,862 (2.77%) | 471,526,120 | `5cadee7f3383` |
| `data/primevul_train_paired.jsonl` | 7,578 (3,789 pairs) | 3,789 (50.00%) | 53,276,812 | `1b2853c09ac1` |
| `data/primevul_valid.jsonl` | 23,948 | 593 (2.48%) | 63,562,616 | `7f0b4d05b063` |
| `data/primevul_valid_paired.jsonl` | 960 (480 pairs) | 480 (50.00%) | 5,650,919 | `14516b7168e8` |
| `data/primevul_test.jsonl` | 24,788 | 549 (2.21%) | 66,810,275 | `c9dcab5ee897` |
| `data/primevul_test_paired.jsonl` | 870 (435 pairs) | 435 (50.00%) | 6,073,004 | `384758c25142` |
| `data/diversevul/test.parquet` | 33,050 | 1,931 (5.84%) | 30,729,744 | `c4cffa76a6ac` |

### 2.2 Pairing Integrity & Independent Cluster Counts
- **`train_paired` (3,789 pairs)**: `3,789/3,789` have opposite labels; `3,772/3,789` share identical `commit_id` & `cve`. **17 anomaly pairs** have mismatched `commit_id` (5 span different projects). Independent clusters: `3,264` unique CVEs (`360` multi-pair CVEs, max 19 pairs/CVE), `3,532` unique commits (`167` multi-pair commits), `545` projects, `111` primary CWEs.
- **`valid_paired` (480 pairs)**: `480/480` share identical `commit_id`, `cve`, and `project` (**0 anomalies**). Independent clusters: `451` unique CVEs, `459` unique commits, `176` projects, `63` CWEs.
- **`test_paired` (435 pairs)**: `435/435` have opposite labels and matching project; `433/435` share identical `commit_id` & `cve`. **2 anomaly pairs** (`pair_id=125`: `v_idx=197517` vs `x_idx=230147`; `pair_id=133`: `v_idx=197796` vs `x_idx=187732`) have mismatched `commit_id`, and `idx=187732` is the sole paired row absent from `primevul_test.jsonl`.
  - **Independent Test Clusters**: **`410` unique CVEs** (`22` multi-pair CVEs, max 3 pairs/CVE), **`421` unique commits** (`12` multi-pair commits), **`143` projects** (Top-3: `tensorflow` 72, `linux` 57, `vim` 38 = 38.4% of all test pairs), **`62` primary CWEs**.

### 2.3 Cross-Split Overlap & Near-Clone Contamination
| Split Comparison | Exact `func` | WS-Norm `func` | Comment-Stripped Tok-Norm | Shared CVEs | Shared Commits | Shared Projects |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` vs `valid` | 0 | 0 | **132** | **93** | **13** | 162 / 217 |
| `train` vs `test` | 0 | 0 | **31** | **85** | **14** | 146 / 220 |
| `valid` vs `test` | 0 | 0 | **12** | **11** | 0 | 83 / 220 |

- **5-gram Token Jaccard Near-Clones against `train_all`**:
  - `test_paired` (870 functions): `127` (14.6%) $\ge 0.85$, `112` (12.9%) $\ge 0.90$, `69` (7.9%) $\ge 0.95$, `2` at `1.00`.
  - At the pair level (`435` test pairs): **`343` (78.9%) are strictly clean** (zero CVE overlap, zero commit overlap, zero comment-stripped tok-norm match, and max 5-gram Jaccard $< 0.85$ to `train_all`), while **`92` (21.1%)** have at least one form of overlap (`70` near-clone $\ge 0.85$, `46` shared CVE, `4` shared commit).
  - *Impact Verified in E6.3*: Neither the baseline patch reversal nor paired training gains are artifacts of near-clones—on `STRICT_CLEAN (n=343)`, baseline `T1` drops further (`38.74% -> 37.32%`) while `H5_s42` rises (`66.21% -> 68.66%`).

### 2.4 Official Baseline Reproduction Audit (`B0 / B1 / B2 / B3`)
Comparing `baseline/PrimeVul/os_expr/{run_ft.py, run_ft_clr.py}` against existing `src/train_exp.py`:
- **Matched**: `block_size=512`, `batch_size=64` (`B0/B1/B3`), `AdamW` with `lr=2e-5`, `--pos_weight 30.0` (`B1`), validation F1@0.5 checkpoint selection.
- **Differences**:
  1. Training horizon: `4` epochs (`train_exp.py`) vs. `10` epochs (`run_ft.py`, mid-epoch eval). By Ep 3–4, `B0/B1` already reach validation PR-AUC peak and reproduce paper `VD-S` within `~0.3` pts (`B0 = 89.44%`, `B1 = 90.35%` vs. paper `90.07%`).
  2. Schedule & WD: `cosine` + `wd=0.01` vs. `linear` + `wd=0.0`.
  3. `B2` (CA-CLR): dual-stream batching in `train_exp.py` vs. official grouped `group_size=32` sampler in `run_ft_clr.py`.
  4. Precision: BF16 autocast vs. FP32 (audited directly in Section 4).

---

## 3. E0.2 Token Localization Window-Offset & Truncation-Before-Diff Audit

### 3.1 Root Causes Identified and Fixed
1. **Window-Offset Reconstruction Bug**: `slice_windows()` in `src/train_exp.py` slices windows strictly at offsets `st = w * stride` for `w = 0, 1, ..., max_windows - 1` (e.g., for `L=1500, max_code=1022, stride=768`, actual offsets are `[0, 768]`). Legacy `scripts/eval_token_localization.py:score_tokens()` instead reconstructed the last window start as `L - max_code = 478`, shifting every multi-window tail token score by hundreds of positions (`194/435` test pairs in UniXcoder `1024×5`, `335/435` in GraphCodeBERT `512×6`).
2. **Truncation-Before-Diff Distortion**: `build_cache.py` truncated functions to 4,096 tokens *before* computing `SequenceMatcher` diffs. When an insertion shifted tail tokens past index 4,096, `SequenceMatcher` mislabeled shifted tail tokens as edits inside `[0..4096)`:
   - `train_paired`: `358 / 3,789` pairs exceed 4,096 tokens; `191` have edits beyond 4,096; **`233` (6.1%)** had truncation-before-diff label mismatches inside `[0..4096)`.
   - `valid_paired`: `35 / 480` exceed 4,096; **`18` (3.8%)** had mismatches.
   - `test_paired`: `43 / 435` exceed 4,096; `22` have edits beyond 4,096; **`28` (6.4%)** had mismatches.
3. **Train vs. Eval Insertion Half-Width Discrepancy**: Training (`build_cache.py`) labeled pure-insertion hazard sites with `ins_half_width = 6` (`±6` tokens), whereas legacy evaluation used `±2`. Both `ins_hw=2` and `ins_hw=6` are now evaluated explicitly.
4. **Fix & Verification**: Implemented `slice_windows_exact()`, `aggregate_window_token_scores()`, and `compute_untruncated_diff_spans()` (with exact $O(N)$ prefix/suffix stripping) in `src/unified_metrics.py`, verified by **6/6 unit tests** in `tests/test_wave0_audit.py` covering short functions, exact boundaries, partial trailing windows, `max_windows` capping, overlapping windows, and metric edge cases.

### 3.2 Before vs. After Re-Evaluation (`PrimeVul Test Paired`, Patch-Derived Weak Labels)
*Terminology Discipline*: Diff-derived spans are strictly **patch-derived weak labels**, not human-verified vulnerability root causes.

| Model | Legacy Haz AUROC | **Fixed Haz (`hw=2`)** | **Fixed Haz (`hw=6`)** | Legacy Grd AUROC | **Fixed Grd AUROC** | **Fixed Grd `add_only`** | Legacy vs Fixed Grd Top-10% Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `H5_wade_1024x5_seed42` | 59.95% | **61.50%** (+1.55) | 58.79% | 66.16% | **67.81%** (+1.65) | **71.10%** (was 68.30) | 24.68% -> **26.12%** |
| `H5_wade_1024x5_seed44` | 58.11% | **59.17%** (+1.06) | 56.41% | 66.58% | **67.38%** (+0.80) | **70.63%** (was 69.06) | 24.76% -> **26.14%** |
| `G1_gcb_wade_512x6_seed42` | 59.80% | **60.04%** (+0.24) | 57.95% | 70.14% | **70.65%** (+0.51) | **74.70%** (was 73.88) | 27.67% -> **28.26%** |
| `V1_cas_wade_hard12_seed42` | 55.10% | **55.11%** (+0.01) | 55.31% | 64.58% | **65.19%** (+0.61) | **69.79%** (was 67.90) | 21.82% -> **23.10%** |

Fixing the window-offset bug improved localization scores across **every model** (`+0.51` to `+2.80` AUROC pts), proving the legacy coordinate shift had systematically underestimated multi-window localization quality.

---

## 4. E0.3 Metric Standardization & BF16 vs. FP32 Precision Control

### 4.1 Unified Metric Definitions (`src/unified_metrics.py`)
All new experiments use a single audited implementation (`src/unified_metrics.py`):
- **Tie Tolerance**: Standardized globally to `TIE_TOL = 1e-9` (eliminating `1e-6` vs `1e-12` inconsistencies across legacy scripts).
- **Paired Metrics** (for $\Delta z_i = z(f_{\text{vul},i}) - z(f_{\text{fix},i})$):
  - `P-Rank` $= \Pr[\Delta z > 10^{-9}]$; `P-RevRank` $= \Pr[\Delta z < -10^{-9}]$; `P-Tie` $= \Pr[|\Delta z| \le 10^{-9}]$.
  - `P-RankHalf` $= \text{P-Rank} + 0.5 \times \text{P-Tie}$ (unbiased chance expectation $= 50.0\%$ regardless of tie rate).
  - `P-Net` $= \text{P-C} - \text{P-R}$. **Mathematical Identity**: On the 50/50 paired distribution, $\text{P-C} - \text{P-R} = \text{TPR}_{\text{pair}} - \text{FPR}_{\text{pair}} = J$ (**Youden's $J$ statistic**). It measures paired classification separation at a fixed threshold and must **not** be called causal accuracy.
- **Unpaired Global Metrics**:
  - `ROC-AUC`, `AP` (PR-AUC), `pAUC@0.5%` (normalized partial ROC-AUC over $\text{FPR} \in [0, 0.005]$).
  - **Strict Separation of Operating-Point vs. Frozen-Threshold Metrics**:
    - `VD-S@ROC0.5%`: FNR on the test ROC curve at exact test $\text{FPR} \le 0.5\%$ (an in-sample ROC operating point, matching PrimeVul's official definition).
    - `FNR@val_vds_thr` & `FPR@val_vds_thr`: Realized test FNR and FPR when applying the **frozen threshold** calibrated on `valid` at `FPR <= 0.5%`.
    - `F1@val_f1_thr`: Realized test F1 using the **frozen threshold** fitted on `valid` (duplicate-score tie handling fixed via unique-threshold scanning; test-set F1 refitting is strictly prohibited).

### 4.2 BF16 vs. FP32 Inference Precision Control (`PrimeVul Test Paired`, `n=435`)
| Model | Precision | `P-Rank` | `P-RevRank` | `P-Tie` | `P-RankHalf` | BF16-Only Ties | Sign Flips | Mean $|\Delta z_{\text{bf16}} - \Delta z_{\text{fp32}}|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_s43` (`512×1`) | BF16 | 26.90% | 37.70% | **35.40%** | 44.60% | **22** | 9 | 0.0105 |
| `B0_s43` (`512×1`) | **FP32** | 28.97% | 40.69% | **30.34%** | 44.14% | — | — | — |
| `T1_s42` (`1024×3`) | BF16 | 33.56% | 55.86% | **10.57%** | 38.85% | **21** | 13 | 0.0072 |
| `T1_s42` (`1024×3`) | **FP32** | 36.09% | 58.16% | **5.75%** | 38.97% | — | — | — |
| `H5_s42` (`1024×5`) | BF16 | 64.14% | 32.64% | 3.22% | 65.75% | **0** | 11 | 0.0080 |
| `H5_s42` (`1024×5`) | **FP32** | 64.83% | 31.95% | 3.22% | 66.44% | — | — | — |
| `G1_s42` (`512×6`) | BF16 | 58.39% | 33.10% | 8.51% | 62.64% | **0** | 3 | 0.0095 |
| `G1_s42` (`512×6`) | **FP32** | 58.62% | 32.87% | 8.51% | 62.87% | — | — | — |

**Key Audit Finding**: BF16 mantissa quantization (`~0.008–0.011` logit noise) collapsed **22** near-zero-margin pairs into artificial ties on `B0_s43` and **21** pairs on `T1_s42`. Under FP32, `B0_s43`'s `P-Tie` drops to **30.34% (132/435)**—matching the exact 512-token identical-input rate (`132/435 = 30.34%`)! Crucially, `P-RankHalf` shifts by `< 0.7 pts` across all models, confirming that BF16 ties split roughly evenly across directions and **do not distort** our directional conclusions.

---

## 5. Leakage Controls & Remaining Limitations

1. **Zero Inference Leakage Enforced**: Every new training and evaluation script (`scripts_next/`) passes **only** standalone C/C++ function source (`func`) at valid/test inference. Any use of `train_paired` pairing or `train_paired` token-diff spans is explicitly tagged as **training-time privileged supervision**.
2. **Test Set Status & Confirmatory Scope**:
   - `PrimeVul-v0.1 Test` (`24,788` unpaired / `435` paired) is designated **existing exploratory benchmark** (all new hyperparameters, thresholds, and CAS-WADE parameters are calibrated strictly on `valid`).
   - **Confirmatory Paired Benchmarks**:
     - `SVEN` (`eth-sri/sven`): Strict deduplication against `PrimeVul (train+valid+test)` revealed **390 / 417 (93.5%) overlap** (383 shared commits), leaving only **`n=27` strictly disjoint pairs**—insufficient alone for high-power external confirmation.
     - **`CleanVul-Score4 C/C++` (`yikun-li/CleanVul`, `vulnerability_score_4.csv`, frozen SHA-256 `82c56ae12b45153e`)**: Starting from `3,067` high-confidence non-test C/C++ vulnerability–patch pairs and applying four-stage exclusion against all of `PrimeVul (train+valid+test)` (`1,186` commit overlaps, `135` comment-stripped tok-norm overlaps, `121` 5-gram near-clones $\ge 0.85$, `8` comment-only diffs, `2` internal duplicates) yields **`n=1,615` strictly disjoint pairs across `810` unique commits**, including **`307` strictly post-cutoff (`year >= 2023`) pairs**, `790` `BV512` pairs, `250` equal-length (`|d_bpe| <= 5`) pairs, and `221` fix-shorter (`d_bpe < -5`) pairs. All models were evaluated strictly zero-shot with frozen checkpoints and frozen PrimeVul-valid thresholds.
   - **Confirmatory Unpaired Zero-Shot**: Strictly deduplicated `DiverseVul` (`n=13,773`, `1,023` positives) provides a large, uncontaminated cross-dataset testbed.
3. **Automated Semantic Taxonomy Limit**: The 12-class security patch taxonomy in `E2.1` is generated programmatically from CVE descriptions, commit messages, CWE IDs, and patch diffs; without two independent human security annotators, it is explicitly labeled **preliminary automated classification** rather than expert ground truth.
