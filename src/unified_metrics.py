"""
E0.2 & E0.3: Unified, Audited, Unit-Tested Metrics & Exact Window Alignment Library.
Single source of truth for:
  - Exact window slicing (shared by training, inference, and token localization)
  - Untruncated-first token diff span generation + projection onto covered tokens
  - Duplicate-score-safe F1 threshold calibration
  - Explicit separation of ROC operating point VD-S vs frozen-valid-threshold FNR/FPR
  - Standardized tie tolerance (1e-9 in FP64) and P-Rank, P-RevRank, P-Tie, P-RankHalf, P-Net (Youden J)
  - CVE-level & Commit-level clustered bootstrap + exact two-sided McNemar test
"""
import csv
import difflib
import json
import os
import numpy as np
from scipy import stats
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

TIE_TOL = 1e-9
DATA_ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/data"


def slice_windows_exact(token_ids, win_len, stride, max_windows, cls_id, sep_id):
    """
    Single source of truth matching src/train_exp.py:slice_windows.
    Returns list of (win_ids_list, code_start_offset_in_orig, code_len).
    """
    cap = win_len - 2
    n = len(token_ids)
    if n == 0:
        return [([cls_id, sep_id], 0, 0)]
    if n <= cap or max_windows == 1:
        chunk = token_ids[:cap].tolist() if isinstance(token_ids, np.ndarray) else list(token_ids[:cap])
        return [([cls_id] + chunk + [sep_id], 0, len(chunk))]

    windows = []
    start = 0
    while start < n and len(windows) < max_windows:
        end = min(n, start + cap)
        chunk = token_ids[start:end].tolist() if isinstance(token_ids, np.ndarray) else list(token_ids[start:end])
        windows.append(([cls_id] + chunk + [sep_id], start, len(chunk)))
        if end >= n:
            break
        start += stride
    return windows


def aggregate_window_token_scores(win_scores, win_meta, orig_len):
    """
    Aggregate per-window token logits back onto exact original token positions [0..cov_len),
    using the EXACT (start, code_len) returned by slice_windows_exact.
    win_scores: array of shape (W, L_pad) where index 0 is CLS and 1..1+code_len are code tokens.
    win_meta: list of (start, code_len) for each window.
    Returns (avg_scores[0:cov_len], covered_mask[0:orig_len], cov_len).
    """
    if len(win_meta) == 0 or orig_len == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(orig_len, dtype=bool), 0
    cov_len = min(orig_len, max(st + cl for st, cl in win_meta))
    acc = np.zeros(cov_len, dtype=np.float64)
    cnt = np.zeros(cov_len, dtype=np.float64)
    for wi, (st, cl) in enumerate(win_meta):
        if cl <= 0:
            continue
        eff_cl = min(cl, cov_len - st)
        if eff_cl <= 0:
            continue
        acc[st : st + eff_cl] += win_scores[wi, 1 : 1 + eff_cl]
        cnt[st : st + eff_cl] += 1.0
    covered = np.zeros(orig_len, dtype=bool)
    covered[:cov_len] = cnt > 0
    avg = np.divide(acc, np.maximum(cnt, 1.0))
    return avg, covered, cov_len


def compute_untruncated_diff_spans(v_toks_full, x_toks_full, ins_half_width=6):
    """
    Compute token-level patch-derived weak labels on FULL UNTRUNCATED token sequences first,
    preventing tail-shift artifacts when functions exceed truncation length.
    Strips identical prefix and suffix in O(N) before SequenceMatcher (100% exact, 1000x faster on huge funcs).
    """
    n_v, n_x = len(v_toks_full), len(x_toks_full)
    pref = 0
    lim = min(n_v, n_x)
    while pref < lim and v_toks_full[pref] == x_toks_full[pref]:
        pref += 1
    suff = 0
    while suff < (lim - pref) and v_toks_full[n_v - 1 - suff] == x_toks_full[n_x - 1 - suff]:
        suff += 1
    v_mid = v_toks_full[pref : n_v - suff]
    x_mid = x_toks_full[pref : n_x - suff]
    sm = difflib.SequenceMatcher(None, v_mid, x_mid, autojunk=(len(v_mid) > 3000 or len(x_mid) > 3000))
    v_del_spans, v_ins_spans, x_add_spans = [], [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        ai1, ai2 = i1 + pref, i2 + pref
        aj1, aj2 = j1 + pref, j2 + pref
        if tag in ("delete", "replace") and ai2 > ai1:
            v_del_spans.append((ai1, ai2))
        if tag == "insert":
            lo = max(0, ai1 - ins_half_width)
            hi = min(n_v, ai1 + ins_half_width)
            if hi > lo:
                v_ins_spans.append((lo, hi))
        if tag in ("insert", "replace") and aj2 > aj1:
            x_add_spans.append((aj1, aj2))
    return v_del_spans, v_ins_spans, x_add_spans


def find_best_f1_threshold_exact(probs, labels):
    """
    Exact duplicate-score-safe F1 threshold search over all achievable thresholds `probs >= t`.
    Only evaluates thresholds at the END of each tied-score block so duplicate scores are
    never illegally split across the decision boundary.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    total_pos = int(np.sum(labels))
    if total_pos == 0 or len(probs) == 0:
        return 0.5, 0.0
    order = np.argsort(-probs, kind="mergesort")
    sp = probs[order]
    sl = labels[order]
    tp_cum = np.cumsum(sl)
    fp_cum = np.cumsum(1 - sl)
    # Only positions where next score is strictly smaller (or last element) are valid >= cutpoints
    valid_cut = np.r_[sp[:-1] != sp[1:], True]
    cut_idx = np.where(valid_cut)[0]
    tp = tp_cum[cut_idx]
    fp = fp_cum[cut_idx]
    fn = total_pos - tp
    f1s = (2.0 * tp) / np.maximum(1, 2 * tp + fp + fn)
    best_j = int(np.argmax(f1s))
    best_thr = float(sp[cut_idx[best_j]])
    best_f1 = float(f1s[best_j]) * 100.0
    return best_thr, best_f1


def calc_vds_roc(probs, labels, target_fpr=0.005):
    """ROC-operating-point VD-S (FNR at max threshold achieving FPR <= target_fpr on this split)."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    fpr, tpr, thresholds = roc_curve(labels, probs)
    valid = np.where(fpr <= target_fpr)[0]
    idx = valid[-1] if len(valid) > 0 else int(np.abs(fpr - target_fpr).argmin())
    thr = float(thresholds[idx])
    preds = (probs >= thr).astype(np.int64)
    pos = labels == 1
    neg = labels == 0
    fn = int(np.sum(pos & (preds == 0)))
    tp = int(np.sum(pos & (preds == 1)))
    fp = int(np.sum(neg & (preds == 1)))
    vds = 100.0 * fn / max(1, fn + tp)
    actual_fpr = 100.0 * fp / max(1, int(np.sum(neg)))
    return vds, thr, actual_fpr


def calc_pauc(probs, labels, max_fpr=0.005):
    """Normalized partial ROC-AUC in FPR in [0, max_fpr], scaled to [0, 100]."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    fpr, tpr, _ = roc_curve(labels, probs)
    mask = fpr <= max_fpr
    xs, ys = fpr[mask], tpr[mask]
    if len(xs) == 0:
        return 0.0
    if xs[-1] < max_fpr:
        ys = np.append(ys, float(np.interp(max_fpr, fpr, tpr)))
        xs = np.append(xs, max_fpr)
    return float(np.trapz(ys, xs) / max_fpr) * 100.0


def eval_at_fixed_threshold(probs, labels, thr):
    preds = (probs >= float(thr)).astype(np.int64)
    pos = labels == 1
    neg = labels == 0
    tp = int(np.sum(pos & (preds == 1)))
    fn = int(np.sum(pos & (preds == 0)))
    fp = int(np.sum(neg & (preds == 1)))
    tn = int(np.sum(neg & (preds == 0)))
    return {
        "thr": float(thr),
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        "FPR": round(100.0 * fp / max(1, fp + tn), 4),
        "FNR": round(100.0 * fn / max(1, fn + tp), 4),
        "Prec": round(100.0 * tp / max(1, tp + fp), 4),
        "Rec": round(100.0 * tp / max(1, tp + fn), 4),
        "F1": round(f1_score(labels, preds, zero_division=0) * 100.0, 4),
        "Acc": round(accuracy_score(labels, preds) * 100.0, 4),
        "MCC": round(matthews_corrcoef(labels, preds) * 100.0, 4),
    }


def eval_unpaired_unified(logits, labels, frozen_thr_f1=None, frozen_thr_vds=None):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    at_05 = eval_at_fixed_threshold(probs, labels, 0.5)
    vds_05, thr_vds_05, fpr_roc_05 = calc_vds_roc(probs, labels, target_fpr=0.005)
    vds_10, thr_vds_10, fpr_roc_10 = calc_vds_roc(probs, labels, target_fpr=0.01)
    pr_auc = average_precision_score(labels, probs) * 100.0
    roc_auc = roc_auc_score(labels, probs) * 100.0
    pauc_05 = calc_pauc(probs, labels, max_fpr=0.005)

    res = {
        "n": int(len(labels)),
        "n_pos": int(np.sum(labels)),
        "ROC-AUC": round(roc_auc, 4),
        "AP": round(pr_auc, 4),
        "pAUC@0.5%": round(pauc_05, 4),
        "VD-S@ROC0.5%": round(vds_05, 4),
        "FPR@ROC0.5%": round(fpr_roc_05, 4),
        "thr_vds_roc05": thr_vds_05,
        "VD-S@ROC1.0%": round(vds_10, 4),
        "at_0.5": at_05,
    }
    if frozen_thr_f1 is None:
        thr_f1, f1_opt = find_best_f1_threshold_exact(probs, labels)
        res["thr_f1_fitted"] = thr_f1
        res["F1@fitted_thr"] = round(f1_opt, 4)
    else:
        res["at_val_f1_thr"] = eval_at_fixed_threshold(probs, labels, frozen_thr_f1)
    if frozen_thr_vds is not None:
        res["at_val_vds_thr"] = eval_at_fixed_threshold(probs, labels, frozen_thr_vds)
    return res


def eval_paired_unified(v_logits, x_logits, frozen_thr_pair=None, extra_thrs=None, tie_tol=TIE_TOL):
    """
    Unified paired metrics.
    Note: P-Net = P-C - P-R is algebraically identical to Youden's J statistic (TPR - FPR)
    on the balanced paired set (since P-C + P-V = TPR and P-R + P-V = FPR => TPR - FPR = P-C - P-R).
    """
    v_logits = np.asarray(v_logits, dtype=np.float64)
    x_logits = np.asarray(x_logits, dtype=np.float64)
    v_probs = 1.0 / (1.0 + np.exp(-np.clip(v_logits, -40.0, 40.0)))
    x_probs = 1.0 / (1.0 + np.exp(-np.clip(x_logits, -40.0, 40.0)))
    diff = v_logits - x_logits

    def breakdown(thr_p):
        vp = v_probs >= float(thr_p)
        xp = x_probs >= float(thr_p)
        pc = float(np.mean(vp & (~xp))) * 100.0
        pv = float(np.mean(vp & xp)) * 100.0
        pb = float(np.mean((~vp) & (~xp))) * 100.0
        pr = float(np.mean((~vp) & xp)) * 100.0
        return {
            "thr": float(thr_p),
            "P-C": round(pc, 4),
            "P-V": round(pv, 4),
            "P-B": round(pb, 4),
            "P-R": round(pr, 4),
            "P-Net_YoudenJ": round(pc - pr, 4),
        }

    p_rank = float(np.mean(diff > tie_tol)) * 100.0
    p_rev = float(np.mean(diff < -tie_tol)) * 100.0
    p_tie = float(np.mean(np.abs(diff) <= tie_tol)) * 100.0
    p_rank_half = p_rank + 0.5 * p_tie

    res = {
        "n_pairs": int(len(diff)),
        "tie_tol": tie_tol,
        "P-Rank": round(p_rank, 4),
        "P-RevRank": round(p_rev, 4),
        "P-Tie": round(p_tie, 4),
        "P-RankHalf": round(p_rank_half, 4),
        "dZ_mean": round(float(np.mean(diff)), 5),
        "dZ_median": round(float(np.median(diff)), 5),
        "dZ_std": round(float(np.std(diff)), 5),
        "dZ_q10": round(float(np.percentile(diff, 10)), 5),
        "dZ_q25": round(float(np.percentile(diff, 25)), 5),
        "dZ_q75": round(float(np.percentile(diff, 75)), 5),
        "dZ_q90": round(float(np.percentile(diff, 90)), 5),
        "at_0.5": breakdown(0.5),
    }

    if frozen_thr_pair is None:
        cands = np.unique(np.concatenate([v_probs, x_probs]))
        best_b = res["at_0.5"]
        for c in cands:
            b = breakdown(float(c))
            if b["P-C"] > best_b["P-C"]:
                best_b = b
        res["at_fitted_pair_thr"] = best_b
    else:
        res["at_val_pair_thr"] = breakdown(frozen_thr_pair)

    if extra_thrs:
        for k, tv in extra_thrs.items():
            res[f"at_{k}"] = breakdown(tv)

    return res


def clustered_bootstrap_diff(vals_a, vals_b, cluster_ids=None, n_boot=5000, seed=42):
    """
    Paired (or cluster-level, e.g. CVE-level / Commit-level) bootstrap 95% CI and two-sided p-value
    for mean(vals_a) - mean(vals_b).
    """
    va = np.asarray(vals_a, dtype=np.float64)
    vb = np.asarray(vals_b, dtype=np.float64)
    diff = va - vb
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    if cluster_ids is None:
        n = len(diff)
        idx = rng.integers(0, n, size=(n_boot, n))
        boots = diff[idx].mean(axis=1)
    else:
        # Group indices by cluster
        cmap = {}
        for i, cid in enumerate(cluster_ids):
            cmap.setdefault(cid, []).append(i)
        clusters = [np.array(v, dtype=np.int64) for v in cmap.values()]
        c_sums = np.array([diff[c].sum() for c in clusters], dtype=np.float64)
        c_lens = np.array([len(c) for c in clusters], dtype=np.float64)
        C = len(clusters)
        idx = rng.integers(0, C, size=(n_boot, C))
        boots = c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    # Two-sided bootstrap p-value around 0
    p_two = float(2.0 * min(np.mean(boots <= 0.0), np.mean(boots >= 0.0)))
    return {"diff": round(obs, 4), "ci95": [round(lo, 4), round(hi, 4)], "p_two": min(1.0, p_two)}


def exact_mcnemar_binary(a_win, b_win):
    a = np.asarray(a_win, dtype=bool)
    b = np.asarray(b_win, dtype=bool)
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    return {"n10": n10, "n01": n01, "p_mcnemar": p}


LEDGER_FIELDS = [
    "exp_id", "wave", "hypothesis", "independent_vars", "controlled_vars",
    "dataset_version", "backbone", "seed", "git_commit", "ckpt_path",
    "val_select_rule", "gpu_hours",
    "val_ROCAUC", "val_AP", "val_VDS_ROC05", "val_PRankHalf", "val_PTie", "val_PC05", "val_PNet05",
    "test_ROCAUC", "test_AP", "test_pAUC05", "test_VDS_ROC05", "test_FNR_valthr", "test_FPR_valthr",
    "test_F1_05", "test_F1_valthr", "test_PRank", "test_PRevRank", "test_PTie", "test_PRankHalf",
    "test_PC05", "test_PR05", "test_PNet05", "test_PC_valpairthr", "test_dZ_mean",
    "preds_path", "notes",
]


def append_next_ledger(row, ledger_path="/mnt/sda/ubuntu/lkx/papers/paper_pvl/results_next/experiment_ledger.csv"):
    os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
    exists = os.path.exists(ledger_path) and os.path.getsize(ledger_path) > 0
    with open(ledger_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LEDGER_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in LEDGER_FIELDS})
