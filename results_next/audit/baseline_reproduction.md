# E0.1 Baseline Reproduction & Official Configuration Audit

## 1. Official PrimeVul Code (`baseline/PrimeVul/os_expr/`) vs. Existing `B0 / B1 / B2 / B3`

| Configuration Dimension | Official `run_ft.py` / `run_ft_clr.py` | Existing `B0 / B1 / B2 / B3` (`src/train_exp.py`) | Impact / Confounding Assessment |
| :--- | :--- | :--- | :--- |
| **Dataset Release** | PrimeVul Original Release (564 test pairs) | PrimeVul-v0.1 (435 test pairs) | Different test subsets; paper numbers are reference only, not direct comparisons. |
| **Max Context (`block_size`)** | `512` | `512` | Matched. |
| **Batch Size** | `64` (`run_ft.py`); `group_size=32` (`run_ft_clr.py`) | `64` (`B0/B1/B3`); dual-stream (`B2`) | Matched for `B0/B1/B3`; `B2` differs from official grouped CA-CLR sampler. |
| **Epochs** | `10` (with mid-epoch `evaluate_during_training`) | `4` (end-of-epoch eval) | Shorter training horizon in `B0/B1/B2/B3` (though `B0/B1` already match paper `VD-S` within 0.3 pts and begin overfitting val PR-AUC by Ep 3–4). |
| **Optimizer / LR / WD** | `AdamW`, `lr=2e-5`, `weight_decay=0.0`, linear schedule, `warmup_steps=1000` | `AdamW`, `lr=2e-5`, `weight_decay=0.01`, cosine schedule, `warmup_ratio=0.08` (~879 steps) | Minor regularization/schedule differences; documented transparently. |
| **Precision & Batching** | FP32, random `DataLoader` | BF16 autocast, length-bucketed megabatching (`mega_mult=32`) | Length-bucketed megabatching is mathematically unbiased; BF16 tie impact audited directly in E0.3. |
| **Random Seed** | `123456` | `42` (and `43` for `B0`) | Multi-seed checks (`42, 43`) confirm low variance (`B0` test `VD-S = 89.44% / 89.25%`, `P-RankHalf = 43.79% / 44.71%`). |
| **Class Weight (`B1`)** | `--class_weight --vul_weight 30` | `--pos_weight 30.0` | Matched (`test VD-S = 90.35%` vs paper `90.07%`). |
| **Model Selection** | Best valid F1 | Best valid F1@0.5 | Matched. |

## 2. Key Confounders Between Previous `B0` and `H5 (WADE-Net)`
Prior comparisons between `B0` and `H5` simultaneously altered **five distinct variables**:
1. **Training data distribution**: 175,797 imbalanced functions (2.77% pos) vs. 7,578 paired functions (50.0% pos).
2. **Input context**: `512×1` vs. `1024×5` (4,094 code tokens).
3. **Training objective**: BCE vs. BCE + pairwise ranking (`m=2.5`) + token-level diff supervision.
4. **Architecture**: Plain `[CLS]` head vs. multi-window LogSumExp + Dual Hazard/Guard token heads.
5. **Validation selection rule**: Global F1@0.5 vs. paired composite (`P-Rank + 0.5*P-Net + 0.5*P-C@cal`).

Wave 2 (`scripts_next/train_controlled_factorial.py`) isolates each of these five variables independently in a strict factorial matrix (`D0–D6`, `R0–R5`, `C0–C11`).
