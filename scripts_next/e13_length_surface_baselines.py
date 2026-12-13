"""
E1.3: Length-Only and Surface-Feature Statistical Baselines (Zero Pretrained LM).
Strict single-function features computed ONLY from standalone C/C++ source code:
  - L0: Function character length (and token length variant)
  - L1: Scale features (chars, lines, non-empty lines, tokens, avg line len, max line len)
  - L2/L3: Full surface/structural features (if/else, loops, switches, pointers/derefs,
           function calls, parameter count, memory/string APIs, guard-pattern indicators,
           nesting depth, operator counts) with LogisticRegression, RandomForest, and HistGBT.
Evaluates on BOTH full imbalanced PrimeVul Test AND Paired Test (plus both-visible@512,
length-matched evaluation, and CWE/Project-controlled partial correlations).
"""
import json
import os
import re
import sys
import time
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import eval_unpaired_unified, eval_paired_unified

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
OUT_DIR = os.path.join(ROOT, "results_next", "wave1")
os.makedirs(OUT_DIR, exist_ok=True)

RE_IF = re.compile(r"\bif\s*\(")
RE_ELSE = re.compile(r"\belse\b")
RE_LOOP = re.compile(r"\b(for|while|do)\b")
RE_SWITCH = re.compile(r"\b(switch|case)\b")
RE_RETURN = re.compile(r"\breturn\b")
RE_GOTO = re.compile(r"\bgoto\b")
RE_PTR = re.compile(r"(->|\*[A-Za-z_])")
RE_ARRAY = re.compile(r"\[[^\]]+\]")
RE_CALL = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(")
RE_MEM_API = re.compile(r"\b(malloc|calloc|realloc|free|memcpy|memmove|memset|strcpy|strncpy|strcat|strncat|sprintf|snprintf|vsprintf|sscanf|gets|strlen|strnlen|copy_from_user|copy_to_user|kmalloc|kfree|kzalloc|vmalloc|alloca)\b")
RE_GUARD_KW = re.compile(r"\b(NULL|nullptr|EINVAL|ENOMEM|EFAULT|ERANGE|ENOSPC|EOVERFLOW|INT_MAX|SIZE_MAX|UINT_MAX|ULONG_MAX|sizeof|unlikely|BUG_ON|WARN_ON|assert)\b")
RE_CMP = re.compile(r"(==|!=|<=|>=|<|>)")
RE_LOGIC = re.compile(r"(&&|\|\|)")
RE_CAST = re.compile(r"\(\s*(?:unsigned|signed|const|struct|void|char|short|int|long|size_t|ssize_t|uint\d+_t|int\d+_t)\b[^)]*\)")
RE_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s\w]")

FEAT_NAMES = [
    "char_len", "log_char_len", "n_lines", "n_nonempty_lines", "n_tokens", "log_tokens",
    "avg_line_len", "max_line_len",
    "n_if", "n_else", "n_loop", "n_switch", "n_return", "n_goto",
    "n_ptr", "n_array", "n_calls", "n_params", "n_mem_api", "n_guard_kw",
    "n_cmp", "n_logic", "n_cast", "max_brace_depth",
    "guard_per_if", "if_per_line", "ptr_per_tok", "mem_api_per_tok", "return_per_if",
]


def extract_features(func):
    chars = len(func)
    lines = func.splitlines()
    n_lines = len(lines)
    ne_lines = [ln for ln in lines if ln.strip()]
    n_ne = len(ne_lines)
    toks = RE_TOK.findall(func)
    n_tok = len(toks)
    avg_ll = chars / max(1, n_lines)
    max_ll = max((len(ln) for ln in lines), default=0)

    n_if = len(RE_IF.findall(func))
    n_else = len(RE_ELSE.findall(func))
    n_loop = len(RE_LOOP.findall(func))
    n_switch = len(RE_SWITCH.findall(func))
    n_ret = len(RE_RETURN.findall(func))
    n_goto = len(RE_GOTO.findall(func))
    n_ptr = len(RE_PTR.findall(func))
    n_arr = len(RE_ARRAY.findall(func))
    n_calls = max(0, len(RE_CALL.findall(func)) - n_if - n_loop - n_switch)
    # Parameter count from first signature (...)
    m_sig = re.search(r"\(([^)]*)\)", func[:500])
    if m_sig:
        p_txt = m_sig.group(1).strip()
        n_params = 0 if (not p_txt or p_txt == "void") else (p_txt.count(",") + 1)
    else:
        n_params = 0
    n_mem = len(RE_MEM_API.findall(func))
    n_grd = len(RE_GUARD_KW.findall(func))
    n_cmp = len(RE_CMP.findall(func))
    n_log = len(RE_LOGIC.findall(func))
    n_cast = len(RE_CAST.findall(func))

    # Max brace nesting depth
    depth = 0
    max_d = 0
    for ch in func:
        if ch == "{":
            depth += 1
            if depth > max_d:
                max_d = depth
        elif ch == "}":
            depth = max(0, depth - 1)

    return [
        float(chars), np.log1p(chars), float(n_lines), float(n_ne), float(n_tok), np.log1p(n_tok),
        avg_ll, float(max_ll),
        float(n_if), float(n_else), float(n_loop), float(n_switch), float(n_ret), float(n_goto),
        float(n_ptr), float(n_arr), float(n_calls), float(n_params), float(n_mem), float(n_grd),
        float(n_cmp), float(n_log), float(n_cast), float(max_d),
        n_grd / max(1.0, n_if), n_if / max(1.0, n_ne), n_ptr / max(1.0, n_tok),
        n_mem / max(1.0, n_tok), (n_ret + n_goto) / max(1.0, n_if),
    ]


def load_split(path):
    rows = [json.loads(l) for l in open(path, "r", encoding="utf-8")]
    X = np.array([extract_features(r["func"]) for r in rows], dtype=np.float64)
    y = np.array([int(r["target"]) for r in rows], dtype=np.int64)
    idxs = np.array([int(r["idx"]) for r in rows], dtype=np.int64)
    return rows, X, y, idxs


def logit_from_prob(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def eval_surface_model(name, val_logits, test_logits, y_val, y_test, idx_val, idx_test, vp_rows, tp_rows, extra_tp_logits):
    # Fit frozen thresholds on valid
    uv = eval_unpaired_unified(val_logits, y_val)
    ut = eval_unpaired_unified(test_logits, y_test, frozen_thr_f1=uv["thr_f1_fitted"], frozen_thr_vds=uv["thr_vds_roc05"])

    v_map = dict(zip(idx_val.tolist(), val_logits.tolist()))
    t_map = dict(zip(idx_test.tolist(), test_logits.tolist()))
    t_map.update(extra_tp_logits)

    def get_pair_logits(prows, mp):
        vl, xl = [], []
        for i in range(0, len(prows), 2):
            r0, r1 = prows[i], prows[i + 1]
            v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
            vl.append(mp[int(v["idx"])]); xl.append(mp[int(x["idx"])])
        return np.array(vl), np.array(xl)

    vp_v, vp_x = get_pair_logits(vp_rows, v_map)
    tp_v, tp_x = get_pair_logits(tp_rows, t_map)
    pv = eval_paired_unified(vp_v, vp_x)
    pt = eval_paired_unified(tp_v, tp_x, frozen_thr_pair=pv["at_fitted_pair_thr"]["thr"], extra_thrs={"val_f1": uv["thr_f1_fitted"]})

    print(
        f"  {name:26s} | TEST ROC={ut['ROC-AUC']:5.2f} AP={ut['AP']:5.2f} VDS={ut['VD-S@ROC0.5%']:6.2f} F1@val={ut['at_val_f1_thr']['F1']:5.2f} | "
        f"PRank={pt['P-Rank']:5.2f} PRev={pt['P-RevRank']:5.2f} PTie={pt['P-Tie']:4.2f} PRankHalf={pt['P-RankHalf']:5.2f} dZ={pt['dZ_mean']:+.4f} PC05={pt['at_0.5']['P-C']:5.2f} PNet={pt['at_0.5']['P-Net_YoudenJ']:+6.2f}",
        flush=True,
    )
    return {"valid_unpaired": uv, "test_unpaired": ut, "valid_paired": pv, "test_paired": pt}


def length_matched_roc_auc(scores, labels, lengths, n_bins=20):
    """Compute within-length-bin average ROC-AUC (controlling strictly for function length)."""
    qs = np.quantile(lengths, np.linspace(0, 1, n_bins + 1))
    aucs, weights = [], []
    from sklearn.metrics import roc_auc_score
    for b in range(n_bins):
        lo, hi = qs[b], qs[b + 1]
        m = (lengths >= lo) & (lengths <= hi if b == n_bins - 1 else lengths < hi)
        if m.sum() >= 10 and labels[m].sum() >= 3 and (len(labels[m]) - labels[m].sum()) >= 3:
            aucs.append(roc_auc_score(labels[m], scores[m]) * 100.0)
            weights.append(int(labels[m].sum()))
    return round(float(np.average(aucs, weights=weights)), 4) if aucs else 0.0


def main():
    t0 = time.time()
    print("Extracting single-function surface features for train/valid/test...", flush=True)
    _, X_tr, y_tr, _ = load_split(os.path.join(DATA_ROOT, "primevul_train.jsonl"))
    _, X_va, y_va, idx_va = load_split(os.path.join(DATA_ROOT, "primevul_valid.jsonl"))
    te_rows, X_te, y_te, idx_te = load_split(os.path.join(DATA_ROOT, "primevul_test.jsonl"))
    vp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
    tp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]

    # Extra test_paired row absent from test_all
    te_seen = set(idx_te.tolist())
    extra_rows = [r for r in tp_rows if int(r["idx"]) not in te_seen]
    X_ex = np.array([extract_features(r["func"]) for r in extra_rows], dtype=np.float64) if extra_rows else np.zeros((0, X_tr.shape[1]))
    idx_ex = [int(r["idx"]) for r in extra_rows]

    print(f"Features extracted in {time.time()-t0:.1f}s: X_tr={X_tr.shape}, X_te={X_te.shape}", flush=True)

    # Feature sets
    idx_L0_char = [1]              # log_char_len only
    idx_L0_tok = [5]               # log_tokens only
    idx_L1 = list(range(8))        # scale features only
    idx_L2 = list(range(len(FEAT_NAMES)))  # all 29 surface/structural features

    specs = [
        ("L0_char_len_LR", idx_L0_char, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("L0_tok_len_LR", idx_L0_tok, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("L1_scale_LR", idx_L1, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("L2_surface_LR", idx_L2, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))),
        ("L3_surface_LR_bal", idx_L2, make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))),
        ("L3_surface_RF", idx_L2, RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=10, n_jobs=16, random_state=42)),
        ("L3_surface_HGBT", idx_L2, HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42)),
    ]

    results = {"feature_names": FEAT_NAMES, "models": {}, "length_matched_roc_auc": {}, "cwe_project_length_check": {}}
    saved_test_logits = {}
    for name, cols, clf in specs:
        clf.fit(X_tr[:, cols], y_tr)
        va_lg = logit_from_prob(clf.predict_proba(X_va[:, cols])[:, 1])
        te_lg = logit_from_prob(clf.predict_proba(X_te[:, cols])[:, 1])
        ex_lg = dict(zip(idx_ex, logit_from_prob(clf.predict_proba(X_ex[:, cols])[:, 1]).tolist())) if len(idx_ex) else {}
        results["models"][name] = eval_surface_model(name, va_lg, te_lg, y_va, y_te, idx_va, idx_te, vp_rows, tp_rows, ex_lg)
        results["length_matched_roc_auc"][name] = length_matched_roc_auc(te_lg, y_te, X_te[:, 0])
        saved_test_logits[name] = te_lg

    # Compare within-length-bin ROC-AUC against deep models B0, B1, B2, B3, T1, M1, H5!
    print("\n=== WITHIN-LENGTH-BIN ROC-AUC (CONTROLLING FOR FUNCTION LENGTH, 20 QUANTILE BINS) ===")
    for k, v in results["length_matched_roc_auc"].items():
        print(f"  {k:32s}: within-len ROC-AUC = {v:.2f}%")
    res_old = os.path.join(ROOT, "results")
    for tag in ["B0_unixcoder_official_seed42", "B0_unixcoder_official_seed43", "B1_unixcoder_weighted30_seed42",
                "B2_unixcoder_caclr_seed42", "B3_graphcodebert_official_seed42", "T1_surf_1024x3_seed42",
                "M1_unixcoder_1024_full_auxdiff_pair_seed42", "H5_wade_1024x5_seed42", "V1_cas_wade_hard12_seed42"]:
        p = os.path.join(res_old, f"{tag}_preds.npz")
        if os.path.exists(p):
            d = np.load(p)
            mp = dict(zip(d["test_idx"].tolist(), d["test_logit"].tolist()))
            sc = np.array([mp[int(i)] for i in idx_te], dtype=np.float64)
            w_auc = length_matched_roc_auc(sc, y_te, X_te[:, 0])
            results["length_matched_roc_auc"][tag] = w_auc
            print(f"  {tag:32s}: within-len ROC-AUC = {w_auc:.2f}%")

    # Partial Spearman correlation of B0 / T1 / H5 score with log_char_len controlling for project & complexity (OLS residualization)
    print("\n=== PARTIAL CORRELATION WITH LENGTH CONTROLLING FOR PROJECT + COMPLEXITY (BENIGN TEST) ===")
    ben = y_te == 0
    projs = [str(r.get("project", "UNK")) for r in te_rows]
    # Top 30 projects one-hot + n_if + n_loop + n_calls + n_ptr + max_brace_depth
    top_p = [k for k, _ in __import__("collections").Counter(projs).most_common(30)]
    p_map = {k: i for i, k in enumerate(top_p)}
    Z_ctrl = np.zeros((len(te_rows), 30 + 6), dtype=np.float64)
    for i, pr in enumerate(projs):
        if pr in p_map:
            Z_ctrl[i, p_map[pr]] = 1.0
    Z_ctrl[:, 30:] = X_te[:, [8, 10, 14, 16, 18, 23]]  # if, loop, ptr, calls, mem_api, brace_depth
    Z_b = np.column_stack([np.ones(ben.sum()), Z_ctrl[ben]])
    len_b = X_te[ben, 1]  # log_char_len
    coef_len, _, _, _ = np.linalg.lstsq(Z_b, len_b, rcond=None)
    len_resid = len_b - Z_b @ coef_len

    for tag in ["B0_unixcoder_official_seed42", "B2_unixcoder_caclr_seed42", "T1_surf_1024x3_seed42", "M1_unixcoder_1024_full_auxdiff_pair_seed42", "H5_wade_1024x5_seed42", "V1_cas_wade_hard12_seed42"]:
        p = os.path.join(res_old, f"{tag}_preds.npz")
        if os.path.exists(p):
            d = np.load(p)
            mp = dict(zip(d["test_idx"].tolist(), d["test_logit"].tolist()))
            sc_b = np.array([mp[int(idx_te[i])] for i in np.where(ben)[0]], dtype=np.float64)
            raw_rho, _ = stats.spearmanr(sc_b, len_b)
            coef_s, _, _, _ = np.linalg.lstsq(Z_b, sc_b, rcond=None)
            sc_resid = sc_b - Z_b @ coef_s
            part_rho, part_p = stats.spearmanr(sc_resid, len_resid)
            results["cwe_project_length_check"][tag] = {
                "raw_spearman_len": round(float(raw_rho), 4),
                "partial_spearman_len_given_proj_and_complexity": round(float(part_rho), 4),
                "partial_p": float(part_p),
            }
            print(f"  {tag:42s}: raw_rho={raw_rho:+.4f} -> partial_rho(given proj+complexity)={part_rho:+.4f} (p={part_p:.2e})")

    # Save predictions of L0 and L3_HGBT for Wave 4 (J8: surface triage + pair verifier!)
    np.savez_compressed(
        os.path.join(OUT_DIR, "e13_surface_test_logits.npz"),
        test_idx=idx_te,
        L0_char_len_LR=saved_test_logits["L0_char_len_LR"],
        L2_surface_LR=saved_test_logits["L2_surface_LR"],
        L3_surface_HGBT=saved_test_logits["L3_surface_HGBT"],
        char_len=X_te[:, 0],
    )
    out_json = os.path.join(OUT_DIR, "e13_length_surface_baselines.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {out_json} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
