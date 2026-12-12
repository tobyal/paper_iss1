"""
Immutable, Zero-Leakage Evaluation Harness for PrimeVul (ICSE 2025).
Implements exact official metrics (VD-S @ FPR<=0.5%, F1, Acc, P-C/P-V/P-B/P-R)
plus rigorous diagnostic metrics (P-Rank, P-Tie, P-Net, PR-AUC, ROC-AUC, pAUC@0.5%,
and frozen valid-calibrated thresholds for strict zero-leakage test reporting).
"""
import json
import os
import math
import numpy as np
from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    matthews_corrcoef,
)

DATA_ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/data"


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def calculate_vul_det_score(probs, labels, target_fpr=0.005):
    """Exact official PrimeVul calc_vd_score.py implementation."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    fpr, tpr, thresholds = roc_curve(labels, probs)
    valid_indices = np.where(fpr <= target_fpr)[0]
    if len(valid_indices) > 0:
        idx = valid_indices[-1]
    else:
        idx = int(np.abs(fpr - target_fpr).argmin())
    chosen_threshold = float(thresholds[idx])
    preds = (probs >= chosen_threshold).astype(np.int64)
    pos_mask = labels == 1
    fn = int(np.sum(pos_mask & (preds == 0)))
    tp = int(np.sum(pos_mask & (preds == 1)))
    neg_mask = labels == 0
    fp = int(np.sum(neg_mask & (preds == 1)))
    actual_fpr = float(fp / max(1, int(np.sum(neg_mask))))
    vds = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return vds * 100.0, chosen_threshold, actual_fpr * 100.0


def calc_partial_roc_auc(probs, labels, max_fpr=0.005):
    """Normalized partial ROC-AUC in FPR in [0, max_fpr], in [0, 100]."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    fpr, tpr, _ = roc_curve(labels, probs)
    # Interpolate exact endpoint at max_fpr
    mask = fpr <= max_fpr
    xs = fpr[mask]
    ys = tpr[mask]
    if len(xs) == 0:
        return 0.0
    if xs[-1] < max_fpr:
        y_end = float(np.interp(max_fpr, fpr, tpr))
        xs = np.append(xs, max_fpr)
        ys = np.append(ys, y_end)
    area = float(np.trapz(ys, xs))
    return (area / max_fpr) * 100.0


def eval_unpaired(idx_to_logit, jsonl_path, fixed_thr_f1=None, fixed_thr_vds=None):
    rows = load_jsonl(jsonl_path)
    labels = np.array([int(r["target"]) for r in rows], dtype=np.int64)
    logits = np.array([float(idx_to_logit[int(r["idx"])]) for r in rows], dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    # Default threshold 0.5 (logit >= 0.0)
    preds_05 = (probs >= 0.5).astype(np.int64)
    acc_05 = accuracy_score(labels, preds_05) * 100.0
    prec_05 = precision_score(labels, preds_05, zero_division=0) * 100.0
    rec_05 = recall_score(labels, preds_05, zero_division=0) * 100.0
    f1_05 = f1_score(labels, preds_05, zero_division=0) * 100.0
    mcc_05 = matthews_corrcoef(labels, preds_05) * 100.0

    # Official VD-S at 0.5% and 1.0% FPR
    vds_05, thr_vds_05, actual_fpr_05 = calculate_vul_det_score(probs, labels, target_fpr=0.005)
    vds_10, thr_vds_10, _ = calculate_vul_det_score(probs, labels, target_fpr=0.01)

    pr_auc = average_precision_score(labels, probs) * 100.0
    roc_auc = roc_auc_score(labels, probs) * 100.0
    pauc_05 = calc_partial_roc_auc(probs, labels, max_fpr=0.005)

    # Best F1 threshold on this split (only used on valid to fit thr_f1!)
    if fixed_thr_f1 is None:
        # Search over unique quantiles / sorted scores efficiently
        order = np.argsort(-probs)
        sorted_l = labels[order]
        sorted_p = probs[order]
        tp_cum = np.cumsum(sorted_l)
        fp_cum = np.cumsum(1 - sorted_l)
        total_pos = int(np.sum(labels))
        f1s = (2.0 * tp_cum) / np.maximum(1, 2 * tp_cum + fp_cum + (total_pos - tp_cum))
        best_i = int(np.argmax(f1s))
        best_thr_f1 = float(sorted_p[best_i])
        best_f1 = float(f1s[best_i]) * 100.0
    else:
        best_thr_f1 = float(fixed_thr_f1)
        preds_cal = (probs >= best_thr_f1).astype(np.int64)
        best_f1 = f1_score(labels, preds_cal, zero_division=0) * 100.0

    res = {
        "n": int(len(labels)),
        "n_pos": int(np.sum(labels)),
        "Acc@0.5": round(acc_05, 4),
        "Prec@0.5": round(prec_05, 4),
        "Rec@0.5": round(rec_05, 4),
        "F1@0.5": round(f1_05, 4),
        "MCC@0.5": round(mcc_05, 4),
        "F1@cal": round(best_f1, 4),
        "thr_f1": round(best_thr_f1, 6),
        "VD-S": round(vds_05, 4),
        "VD-S@1%": round(vds_10, 4),
        "thr_vds": round(thr_vds_05, 6),
        "PR-AUC": round(pr_auc, 4),
        "ROC-AUC": round(roc_auc, 4),
        "pAUC@0.5%": round(pauc_05, 4),
    }

    if fixed_thr_vds is not None:
        preds_fv = (probs >= float(fixed_thr_vds)).astype(np.int64)
        pos_mask = labels == 1
        neg_mask = labels == 0
        fn = int(np.sum(pos_mask & (preds_fv == 0)))
        fp = int(np.sum(neg_mask & (preds_fv == 1)))
        res["VD-S@val_thr"] = round(fn / max(1, int(np.sum(pos_mask))) * 100.0, 4)
        res["FPR@val_thr"] = round(fp / max(1, int(np.sum(neg_mask))) * 100.0, 4)

    return res


def eval_paired(idx_to_logit, jsonl_path, fixed_thr_pair=None, extra_thr=None):
    rows = load_jsonl(jsonl_path)
    assert len(rows) % 2 == 0
    v_logits, x_logits = [], []
    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        vul, fix = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        assert int(vul["target"]) == 1 and int(fix["target"]) == 0
        v_logits.append(float(idx_to_logit[int(vul["idx"])]))
        x_logits.append(float(idx_to_logit[int(fix["idx"])]))

    v_logits = np.array(v_logits, dtype=np.float64)
    x_logits = np.array(x_logits, dtype=np.float64)
    v_probs = 1.0 / (1.0 + np.exp(-np.clip(v_logits, -40.0, 40.0)))
    x_probs = 1.0 / (1.0 + np.exp(-np.clip(x_logits, -40.0, 40.0)))
    n_pairs = len(v_logits)

    def pair_breakdown(thr_prob):
        vp = v_probs >= thr_prob
        xp = x_probs >= thr_prob
        pc = float(np.mean(vp & (~xp))) * 100.0
        pv = float(np.mean(vp & xp)) * 100.0
        pb = float(np.mean((~vp) & (~xp))) * 100.0
        pr = float(np.mean((~vp) & xp)) * 100.0
        return pc, pv, pb, pr

    pc_05, pv_05, pb_05, pr_05 = pair_breakdown(0.5)

    # Threshold-free causal pairwise metrics
    diff = v_logits - x_logits
    p_rank = float(np.mean(diff > 1e-12)) * 100.0
    p_tie = float(np.mean(np.abs(diff) <= 1e-12)) * 100.0
    p_rev_rank = float(np.mean(diff < -1e-12)) * 100.0
    p_rank_half = p_rank + 0.5 * p_tie

    # Best P-C threshold (on valid_paired) or frozen valid threshold (on test_paired)
    if fixed_thr_pair is None:
        cands = np.unique(np.concatenate([v_probs, x_probs]))
        best_pc = -1.0
        best_thr = 0.5
        best_tuple = (pc_05, pv_05, pb_05, pr_05)
        for c in cands:
            pc, pv, pb, pr = pair_breakdown(float(c))
            if pc > best_pc:
                best_pc = pc
                best_thr = float(c)
                best_tuple = (pc, pv, pb, pr)
        pc_cal, pv_cal, pb_cal, pr_cal = best_tuple
        thr_pair = best_thr
    else:
        thr_pair = float(fixed_thr_pair)
        pc_cal, pv_cal, pb_cal, pr_cal = pair_breakdown(thr_pair)

    res = {
        "n_pairs": int(n_pairs),
        "P-C@0.5": round(pc_05, 4),
        "P-V@0.5": round(pv_05, 4),
        "P-B@0.5": round(pb_05, 4),
        "P-R@0.5": round(pr_05, 4),
        "P-Net@0.5": round(pc_05 - pr_05, 4),
        "P-Rank": round(p_rank, 4),
        "P-Tie": round(p_tie, 4),
        "P-RankHalf": round(p_rank_half, 4),
        "P-Margin": round(float(np.mean(diff)), 5),
        "P-C@cal": round(pc_cal, 4),
        "P-R@cal": round(pr_cal, 4),
        "P-Net@cal": round(pc_cal - pr_cal, 4),
        "thr_pair": round(thr_pair, 6),
    }

    if extra_thr is not None:
        pc_e, pv_e, pb_e, pr_e = pair_breakdown(float(extra_thr))
        res["P-C@f1thr"] = round(pc_e, 4)
        res["P-V@f1thr"] = round(pv_e, 4)
        res["P-B@f1thr"] = round(pb_e, 4)
        res["P-R@f1thr"] = round(pr_e, 4)
        res["P-Net@f1thr"] = round(pc_e - pr_e, 4)

    return res


def evaluate_predictions(idx_to_logit, split="valid", cal_thresholds=None):
    """
    Evaluate a single-function prediction dict {idx: logit} on both full imbalanced
    and paired splits. For split='test', cal_thresholds MUST come from split='valid'.
    """
    assert split in ("valid", "test"), f"Invalid split: {split}"
    all_path = os.path.join(DATA_ROOT, f"primevul_{split}.jsonl")
    pair_path = os.path.join(DATA_ROOT, f"primevul_{split}_paired.jsonl")

    fixed_f1 = cal_thresholds.get("thr_f1") if cal_thresholds else None
    fixed_vds = cal_thresholds.get("thr_vds") if cal_thresholds else None
    fixed_pair = cal_thresholds.get("thr_pair") if cal_thresholds else None

    unpaired_res = eval_unpaired(
        idx_to_logit, all_path, fixed_thr_f1=fixed_f1, fixed_thr_vds=fixed_vds
    )
    f1_thr_use = fixed_f1 if fixed_f1 is not None else unpaired_res["thr_f1"]
    paired_res = eval_paired(
        idx_to_logit, pair_path, fixed_thr_pair=fixed_pair, extra_thr=f1_thr_use
    )

    out = {"split": split, "unpaired": unpaired_res, "paired": paired_res}
    if split == "valid":
        out["cal_thresholds"] = {
            "thr_f1": unpaired_res["thr_f1"],
            "thr_vds": unpaired_res["thr_vds"],
            "thr_pair": paired_res["thr_pair"],
        }
    return out


def format_summary(eval_out):
    u = eval_out["unpaired"]
    p = eval_out["paired"]
    s = eval_out["split"].upper()
    return (
        f"[{s}] "
        f"VD-S={u['VD-S']:.2f}% (pAUC={u['pAUC@0.5%']:.2f}%) | "
        f"F1@0.5={u['F1@0.5']:.2f}% F1@cal={u['F1@cal']:.2f}% | "
        f"PR-AUC={u['PR-AUC']:.2f}% ROC-AUC={u['ROC-AUC']:.2f}% | "
        f"P-C@0.5={p['P-C@0.5']:.2f}% (P-V={p['P-V@0.5']:.1f}% P-B={p['P-B@0.5']:.1f}% P-R={p['P-R@0.5']:.2f}% Net={p['P-Net@0.5']:+.2f}%) | "
        f"P-C@f1={p.get('P-C@f1thr', 0):.2f}% P-C@cal={p['P-C@cal']:.2f}% | "
        f"P-Rank={p['P-Rank']:.2f}% (Tie={p['P-Tie']:.2f}%)"
    )
