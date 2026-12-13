# E0.1 Dataset Integrity & Provenance Audit (`PrimeVul-v0.1` & `DiverseVul`)

## 1. Release Version & Discrepancy vs. Seed Paper (arXiv v2)
- **Observed Local Dataset**: **PrimeVul-v0.1** (released `2024-09-05` via official Google Drive link in `baseline/PrimeVul/README.md`).
- **Exact Reason for Sample-Count Discrepancy**: Per the PrimeVul authors' explicit `[!NOTE]` in `baseline/PrimeVul/README.md`, **PrimeVul-v0.1** retains only vulnerability samples for which full commit, CVE, and file-level metadata could be retrieved. The Seed Paper (`arXiv:2403.18624`, released `2024-03-27`) reported results on the **Original Release** (`6,968` vul, `228,800` ben, `5,480` total pairs, `564` test pairs), whereas PrimeVul-v0.1 contains `6,004` vul, `218,529` ben, `4,704` total pairs, and `435` test pairs.
- **Validity Rule**: Paper-reported numbers for `StarCoder2-7B`, `CodeGen2.5-7B`, and `GPT-4 CoT` (evaluated on the 564-pair Original Release) **cannot be treated as apples-to-apples comparisons** against models evaluated on the 435-pair PrimeVul-v0.1 split.

## 2. File Inventory & SHA-256 Manifest (Full Details in `dataset_manifest.json`)
| File | Rows | Positives (Rate) | Bytes | SHA-256 (prefix 12) |
| :--- | :---: | :---: | :---: | :--- |
| `primevul_train.jsonl` | 175,797 | 4,862 (2.77%) | 471,526,120 | `5cadee7f3383` |
| `primevul_train_paired.jsonl` | 7,578 (3,789 pairs) | 3,789 (50.00%) | 53,276,812 | `1b2853c09ac1` |
| `primevul_valid.jsonl` | 23,948 | 593 (2.48%) | 63,562,616 | `7f0b4d05b063` |
| `primevul_valid_paired.jsonl` | 960 (480 pairs) | 480 (50.00%) | 5,650,919 | `14516b7168e8` |
| `primevul_test.jsonl` | 24,788 | 549 (2.21%) | 66,810,275 | `c9dcab5ee897` |
| `primevul_test_paired.jsonl` | 870 (435 pairs) | 435 (50.00%) | 6,073,004 | `384758c25142` |
| `diversevul/test.parquet` | 33,050 | 1,931 (5.84%) | 30,729,744 | `c4cffa76a6ac` |

## 3. Pairing Integrity & Cluster Structure
- **`train_paired` (3,789 pairs)**: `3,789/3,789` opposite target; `3,772/3,789` share identical `commit_id` & `cve` (**17 anomaly pairs** have mismatched `commit_id`, 5 have different `project`); `3,264` unique CVEs (`360` multi-pair CVEs, max 19 pairs/CVE), `3,532` unique commits (`167` multi-pair commits), `545` projects, `111` primary CWEs; `0` missing from `primevul_train.jsonl`.
- **`valid_paired` (480 pairs)**: `480/480` share identical `commit_id`, `cve`, and `project` (**0 anomalies**); `451` unique CVEs (`19` multi-pair CVEs), `459` unique commits, `176` projects, `63` CWEs; `0` missing from `primevul_valid.jsonl`.
- **`test_paired` (435 pairs)**: `435/435` opposite target & same project; `433/435` share identical `commit_id` & `cve`. **2 anomaly pairs** (`pair_id=125`: `v_idx=197517` vs `x_idx=230147`; `pair_id=133`: `v_idx=197796` vs `x_idx=187732`) have mismatched `commit_id`, and `idx=187732` is the exact `1` row absent from `primevul_test.jsonl`.
  - **Independent Cluster Counts in `test_paired`**: **`410` unique CVEs** (`22` multi-pair CVEs, max 3 pairs/CVE), **`421` unique commits** (`12` multi-pair commits, max 3 pairs/commit), **`143` unique projects**, **`62` primary CWEs**. Consequently, paired evaluation must verify sensitivity with CVE-level and commit-level clustered bootstrap.

## 4. Cross-Split Overlap & Near-Clone Contamination Audit
| Split Pair | Exact `func` | WS-Norm `func` | Comment-Stripped Token-Norm | Shared CVEs | Shared Commits | Shared Projects |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` vs `valid` | 0 | 0 | **132** | **93** | **13** | 162 / 217 |
| `train` vs `test` | 0 | 0 | **31** | **85** | **14** | 146 / 220 |
| `valid` vs `test` | 0 | 0 | **12** | **11** | 0 | 83 / 220 |

- **Near-Clone Check (5-gram Token Jaccard via MinHash + Exact Verification)**:
  - `test_paired` (870 funcs) vs `train_all`: **`127` (14.6%)** have Jaccard $\ge 0.85$, **`112` (12.9%)** have Jaccard $\ge 0.90$, **`69` (7.9%)** have Jaccard $\ge 0.95$, **`2`** have exact token-set match (`1.00`).
  - `valid_paired` (960 funcs) vs `train_all`: **`136` (14.2%)** $\ge 0.85$, **`112` (11.7%)** $\ge 0.90$, **`73` (7.6%)** $\ge 0.95$.
- **`DiverseVul test.parquet` Contamination Audit**:
  - Out of `33,050` rows, `12,961` overlap `primevul_train` (ws-norm), **`2,131` overlap `primevul_valid`**, and **`2,237` overlap `primevul_test`** (`17,329` ws-norm / `17,616` comment-stripped tok-norm overlaps with `primevul_all`, plus **`2,736` train commit overlaps**, `424` valid commit overlaps, `405` test commit overlaps).
  - **Audit Conclusion**: Prior `eval_diversevul_suite.py` only deduplicated against `primevul_train`, leaving valid/test code and commit leakage intact. Wave 5 (`E6.2`) must deduplicate strictly against **all of PrimeVul (`train + valid + test`) by both token-norm code AND `commit_id`**.
