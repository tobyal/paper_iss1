# Deliverable 5: Structured Evidence & Hypothesis Inventory

**Branch**: `research/controlled-study`  
**Classification Scale**: `Strongly Supported` | `Partially Supported` | `Contradicted` | `Inconclusive` | `Not Yet Tested`  
**Scientific Standard**: Every verdict cites **both** supporting evidence and contradicting/limiting evidence, plus exact file paths in `results_next/`.

---

## Summary Verdict Table

| ID | Core Research Hypothesis | Final Classification | One-Line Scientific Verdict |
| :---: | :--- | :---: | :--- |
| **H1** | Standard vulnerability detectors increase predicted risk after real security fixes. | **Strongly Supported** | Verified across 3 backbones (`UniXcoder`, `GraphCodeBERT`, `Qwen2.5-1.5B`), `BV512`, pure-C controls, and 1,615 unseen `CleanVul` pairs (`307` post-2023), though not universal on fix-shorter edits. |
| **H2** | Global risk ranking and intra-pair vulnerability–patch discrimination are severely misaligned. | **Strongly Supported** | Confirmed both correlationally (`ROC >83%` with `P-RankHalf <45%`, and vice-versa `ROC 20–31%` with `P-RankHalf 65–73%`) and causally via `E4.1` single-head Pareto sweep; **crucially, `E4.2 J2` proves the conflict lives in the scalar readout head, not the shared encoder**. |
| **H3** | Length, complexity, and attack-surface cues aid global screening yet interfere with patch response. | **Strongly Supported** | `L0` (2-param length) hits `82.38%` ROC with `86.0%` reversal; `D4` length-matching drops ROC by `-13.4 pts`; **nuance**: `E2.2b` shows global LMs penalize *security-patch constructs* specifically, not merely raw tokens, and deep LMs retain `+6.5 to +8.5 pts` within-length-bin ROC beyond 29 surface features. |
| **H4** | Paired discrimination failure partly stems from input truncation, but cannot be fully explained by truncation. | **Strongly Supported** | `512` makes `30.34%` of pairs identical (`P-Tie=30.34%` FP32), yet zero-truncation `BV512` reversal is *worse* (`38.06%`), and long-context `T1` (`38.74%` / CleanVul `36.66%`) and `Q_D1` (`29.54%` / CleanVul `30.62%`) worsen reversal significantly. |
| **H5** | Paired data, pairwise ranking, long context, and explicit dual-evidence heads each independently improve patch discrimination. | **Partially Supported (Dual-Evidence & Diff Claims Contradicted for Classification)** | **Paired data** (`D2/C3`) flips the length slope (`+18.9 pts` headline, mostly length shortcut); **true pair ranking** (`R2/R1` vs `R3/R4`) adds genuine equal-length signal (`+15.3 pts` on `same`); **long context** cuts ties & raises `P-C`; **HOWEVER, explicit dual-evidence heads & true token-diff add ZERO classification/ranking gain over plain `C5` / `Q_C5` and No-Diff `C7` / Shuffled-Diff `C10`!** |
| **H6** | Improving paired patch discrimination does not necessarily improve real-world imbalanced detection. | **Strongly Supported** | Pure paired models collapse global ROC to `19.9%–37.5%` (PrimeVul) and `36.9%` (`DiverseVul`); `E4.1` shows strict monotonic global degradation as $\lambda$ increases; frozen `CAS-WADE` yields zero practical zero-shot gain on strictly disjoint `DiverseVul` (`F1@val -3.2 to -3.7 pts`). |
| **H7** | Patched benign functions ($f_{\text{fix}}$) are strongly over-represented among low-FPR false positives and consume substantial FP budget. | **Strongly Supported (with Practical Realization Gap)** | `f_fix` is `1.78%` of benigns yet `28.1%–33.9%` (`15.8×–19.0×`) of Top-0.5% FPs; Oracle A cuts `VD-S` by `-2.4 to -4.0 pts`, beating both random Oracle B (`-0.0 to -0.8`) and length-matched Oracle C (`-0.2 to -1.5`). However, real verifiers (`V1`) currently fail to realize this headroom without suppressing TPs (`1.8–1.9:1` at fixed VD-S thr). |

---

## Detailed Evidence Breakdown by Hypothesis

### H1: Standard Models Increase Risk After Real Security Fixes — **Strongly Supported**
- **Supporting Evidence**:
  - `PrimeVul-v0.1 Test Paired (n=435)`: Every standard global detector scores significantly below 50% `P-RankHalf` with upper 95% CVE-clustered CI $<50\%$: `B0_s42` `43.79% [39.93,47.66]`, `B0_s43` `44.71% [40.86,48.59]`, `B1` `42.76%`, `B2` `45.17% [41.46,49.19]`, `B3` `45.06% [41.31,48.85]`, `T1` `38.74% [34.30,43.58]` (`P-RevRank = 55.40%`), `D1` `39.43%`, `Q_D1` (`Qwen2.5-Coder-1.5B` 2048 Bal. BCE) **`29.54%` (`P-RevRank = 65.29%`)**.
  - `STRICT_CLEAN (n=343)` & Project Robustness: Reversal is *stronger* without near-clones/CVEs (`T1 = 37.32%`, `B0 = 43.15%–43.44%`) and persists under project macro-averaging and leave-top-3-projects-out.
  - **External Confirmatory `CleanVul-Score4 (n=1,615, 810 commits, 307 post-2023)`**: `B0 = 44.27% [41.98,46.77]` (`post23 = 40.5%`), `T1 = 36.66% [33.58,39.87]` (`post23 = 33.9%`, `add_only = 24.4%`), `Q_D1 = 30.62% [27.76,33.54]` (`post23 = 28.8%`, `d>5 = 15.4%`).
  - **Controlled Pure-C Interventions (`E2.2b`)**: Even with zero neutral-comment drift (`T1 +0.011 σ`, `Q_D1 -0.027 σ`), real security patches raise predicted risk relative to length-matched `P1` (`B0: 91.7%` wrong, `Q_D1: 83.3%` wrong, `T1: 80.6%` wrong).
- **Contradicting / Limiting Evidence**:
  - Not universal across patch length signs: on **fix-shorter patches (`d_bpe < -5`)**, global models succeed strongly (`CleanVul d<-5`: `B0 = 58.6%`, `T1 = 79.4%`, `Q_D1 = 86.7%`).
  - On tiny disjoint `SVEN (n=27)`, `B0_s43` scored `61.11%` (though `T1` still reversed to `25.93%`).
  - Individual counterexamples exist even on `add_only` guard patches (e.g., `pair_id=210`, `CVE-2014-0142`, `B0 Δz = +0.207`).
- **Evidence Files**: `results_next/wave1/e11_paired_direction_audit.json`, `results_next/wave1/e11_case_studies.json`, `results_next/wave3/e22b_pure_c_controls.json`, `results_next/wave5/e61b_cleanvul_confirmatory.json`, `results_next/wave5/e63_clustered_stats_and_clone_audit.json`.

### H2: Global–Local Misalignment — **Strongly Supported (with Crucial Architectural Refinement)**
- **Supporting Evidence**:
  - Every high-global model (`ROC 82%–85%`: `B0/B1/B2/B3/T1/D1/D3/D5/E4.1 λ=0`) has `P-RankHalf < 46%`.
  - Every pure paired model (`P-RankHalf 64%–73%`: `D2/R1/R2/C3/C5/C6/C7/C8/C9/C10/H5/G1`) has inverted global `ROC = 19.9%–34.2%` on PrimeVul and `36.86%` (`H5`) on disjoint `DiverseVul`.
  - `E4.1` single-head sweep (`λ: 0.0 -> 4.0`) traces a strictly monotonic Pareto trade-off (`ROC 84.77% -> 74.62%`, `AP 14.58% -> 7.92%` vs. `P-RankHalf 40.34% -> 60.00%`).
- **Critical Refinement / Partial Counter-Evidence (`E4.2 J2`)**:
  - The misalignment is **NOT an inherent representational conflict inside the Transformer encoder**: `E42_J2_twohead_512` (1 shared UniXcoder encoder + 2 linear heads) simultaneously achieves **`ROC = 84.95%` on its Global Head** and **`P-RankHalf = 65.63%` (`P-C@val = 9.43%`, `P-Net@val = +7.82%`) on its Pair Head** in one forward pass!
- **Evidence Files**: `results_next/experiment_ledger.csv`, `results_next/wave2/E42_J2_twohead_512_seed42.json`, `results_next/wave2/wave2_deep_audit.json`, `results_next/wave5/e61_e62_external_generalization.json`.

### H3: Length, Complexity, and Surface Cues Aid Global Screening Yet Interfere with Patch Response — **Strongly Supported**
- **Supporting Evidence**:
  - `L0_char_len_LR` (2 params) reaches `82.38%` global ROC-AUC (`L3_HGBT` `83.39%`, indistinguishable from `B0` $p=0.594$) while producing `85.98%` patch reversal (`L0`).
  - Partial Spearman length correlation controlling for top-30 projects + 6 complexity features remains `+0.266` (`B0`), `+0.430` (`B2`), `+0.456` (`T1`, all $p \approx 0$).
  - Removing length shift during training (`D3 -> D4`) drops `rLen` (`+0.614 -> +0.065`) and drops global ROC by `-13.35 pts` (`82.27% -> 68.92%`).
  - Conversely, pure paired models flip to `rLen = -0.54 to -0.90`, collapsing on `d<-5` (`23.5%–45.2%` on CleanVul).
- **Nuance / Qualifying Evidence**:
  - Deep LMs DO learn substantial beyond-length global signal (`within-length-bin ROC`: `B0 68.1%–68.8%`, `T1 70.3%` vs. `L0 53.5%`, `L3_HGBT 61.9%`).
  - `E2.2b` proves `B0`, `T1`, and `Q_D1` do **not** merely count arbitrary tokens (neutral comments cause `~0` drift on `T1`/`Q_D1`), but specifically penalize **security-patch constructs** (bounds/null checks, error-handling branches) that correlate with complex vulnerable code in global corpora.
- **Evidence Files**: `results_next/wave1/e13_length_surface_baselines.json`, `results_next/wave1/e21_patch_semantic_taxonomy.json`, `results_next/wave3/e22b_pure_c_controls.json`, `results_next/wave2/wave2_deep_audit.json`.

### H4: Truncation Contributes to Failure, But Cannot Fully Explain It — **Strongly Supported**
- **Supporting Evidence**:
  - `512` single-window makes `30.34%` of `PrimeVul Test` pairs identical (`both-visible = 30.80%`, theoretical max `P-C = 69.66%`); FP32 `P-Tie` on `B0_s43` is exactly `30.34%`.
  - Removing truncation (`BV512`, `n=134`) **worsens** `B0_s42` (`43.79% -> 38.06%`, `P-RevRank = 55.22%`).
  - Expanding context on global BCE (`B0 512 -> T1 1024×3 -> Q_D1 2048`) cuts ties (`35.6% -> 11.7% -> 10.3%`) while systematically **worsening** `P-RankHalf` (`43.79% -> 38.74% -> 29.54%` on PrimeVul; `44.27% -> 36.66% -> 30.62%` on CleanVul).
- **Evidence Files**: `results_next/wave1/e12_truncation_visibility.json`, `results_next/audit/e02_e03_localization_and_precision_audit.json`, `results_next/wave5/e61b_cleanvul_confirmatory.json`.

### H5: Independent Contributions of Paired Data, Ranking, Context, and Dual-Evidence — **Partially Supported (Dual-Evidence & Diff Claims Contradicted for Classification)**
- **Supported Components**:
  1. **Paired Data (`D2/C3` vs. `D1/D3/D4`)**: Necessary to break global reversal (`+18.9 pts` over length-matched unpaired `D4`), though without ranking it relies heavily on an inverted length shortcut (`D2 same = 47.9%`, `C3 d<-5 = 23.5%`).
  2. **True Patch-Pair Ranking (`R2/R1` vs. `R0/R3/R4`)**: Independently drives equal-length patch discrimination (`same`: `R0 47.9% -> R3 rand 53.5% -> R2 true 63.2%`), and on Qwen (`Q_C5` vs. `Q_C3`) lifts length-matched `E2.2b P1 > B` from `47.2% -> 83.3%`. Removing ranking inside WADE (`C8 -> C11`) drops `P-RankHalf` from `65.06% -> 57.47%`.
  3. **Long Context (`R2 512 -> C5 1024×5`)**: Cuts ties (`31.3% -> 3.9%`) and boosts `P-C@0.5` (`8.28% -> 11.03%`).
- **Contradicted Components**:
  4. **Explicit Dual-Evidence Architecture (`C5` vs. `C6/C7/C8/H5`; `Q_C5` vs. `Q2`)**: **Contradicted for classification/ranking.** Simple plain-head `C5` (**3-seed mean `68.27% ± 3.29`** [`65.17% / 71.72% / 67.93%`], `P-Net = +8.66% ± 0.48`, CleanVul `64.67%`) exceeds Full WADE `H5` (`65.29% ± 2.65`, `P-Net = +8.97% ± 0.61`) and `C8` (`65.06%`, CleanVul `66.22%`); `Q_C5` beats `Q2` on `P-Net@0.5` (`+10.80% vs +8.05%`) and `E2.2b` (`83.3% vs 47.2%`).
  5. **Token-Diff Supervision (`C7` No-Diff & `C9/C10` Random/Shuffled Diff vs. `C8` True Diff)**: **Contradicted for classification/ranking and even for Guard faithfulness.** `C7` (`66.21% / Net +11.03%`) and `C10` (`66.21% / Net +10.11%`, CleanVul `66.41% / Net +11.70%`, Guard faithfulness `100.0%`) both match or beat `C8` (`65.06% / Net +9.66%`). True diff adds only `+4.3 to +5.4` Token Guard AUROC pts (`+0.8 to +3.1` Line pts) over random/shuffled diff, and UniXcoder's Hazard head is causally unfaithful (`47.5%–59.2%`).
- **Evidence Files**: `results_next/experiment_ledger.csv`, `results_next/wave2/wave2_deep_audit.json`, `results_next/wave3/e5_localization_baselines_and_faithfulness.json`.

### H6: Better Paired Discrimination Does Not Necessarily Improve Imbalanced Detection — **Strongly Supported**
- **Supporting Evidence**:
  - Every pure paired model (`C3–C11`, `R1–R5`, `H5`, `G1`) collapses global `VD-S@0.5%` to `99.3%–100.0%` and `AP` to `1.26%–1.68%` (below the `2.21%` random base rate!).
  - `E4.1` sweep shows monotonic `VD-S` (`90.53% -> 95.81%`) and `AP` (`14.58% -> 7.92%`) degradation as paired weight $\lambda$ increases.
  - `CAS-WADE` (`E4.3` & `E6.2`) produces zero practical gain on strictly disjoint `DiverseVul` (`CAS(T1,V1)`: `ROC +0.01`, `VDS 0.00 to +0.19 worse`, `F1@val -3.2 to -3.7 pts`).
  - `J8` (`L3_HGBT + V1`) also fails to improve over `L3_HGBT` alone (`AP 12.05% -> 11.96%`).
- **Nuance**: Hard-benign anchoring (`D6`) preserves global `VD-S = 90.71%` while improving `P-RankHalf` modestly over `D5` (`47.93% vs 42.30%`), and `E4.2 J2` preserves global `ROC = 84.95%` alongside a `65.63%` Pair Head without degrading the global head significantly (`VD-S 91.99%` vs `90.53%`).
- **Evidence Files**: `results_next/experiment_ledger.csv`, `results_next/wave4/e43_e44_cas_wade_and_budgets.json`, `results_next/wave5/e61_e62_external_generalization.json`.

### H7: Patched Benign Functions Are Strongly Over-Represented Among Low-FPR False Positives — **Strongly Supported**
- **Supporting Evidence**:
  - Across `B0_s42`, `B0_s43`, `B1`, `B3`, and `T1`, $f_{\text{fix}}$ (`1.78%` base rate) accounts for **`28.1%–33.9%` (`15.8×–19.0×`)** of Top-0.5% FPs and up to **`45.8%` (`25.7×`)** of Top-0.1% FPs.
  - Idealized Oracle A (demoting $f_{\text{fix}}$) improves `VD-S@0.5%` by `-2.37` to `-4.01` pts (`B0_s42 -3.28`, `B2 -3.46`, `T1 -4.01`), strictly outperforming both random Oracle B (`-0.00` to `-0.75`) and **length-matched Oracle C (`-0.23` to `-1.50`)**.
- **Limiting Evidence**:
  - Oracle A uses ground-truth offline labels (non-deployable upper bound); real-world verifier `V1` suppresses TPs along with FPs (`FP:TP = 1.78–1.92:1` at fixed VD-S threshold) and fails to capture this headroom in zero-shot deployment (`E6.2`).
- **Evidence Files**: `results_next/wave1/e23_fp_oracle_analysis.json`, `results_next/wave4/e43_e44_cas_wade_and_budgets.json`, `results_next/wave5/e61_e62_external_generalization.json`.
