"""
Wave 1 Comprehensive Low-Cost Mechanistic Analysis Suite (CPU-only, reuses saved predictions):
  - E1.1: Full Paired Risk Direction Audit (all 17 saved models, stratified by CWE, Project, Length,
          Patch Size, Patch Type, Similarity, Edit Position, Truncation) + Per-Pair CSV + Case Studies.
  - E1.2: Exact Truncation & Edit Visibility Audit across {256, 512, 1024, 2048, 4096, 1024x5, 512x6}
          under same UniXcoder tokenizer + strict both-visible@512 evaluation.
  - E2.1: Preliminary Rule-Based Security Patch Semantic Taxonomy (12 categories using CVE desc +
          commit msg + exact diff lines + CWE, explicitly labeled automated/preliminary with raw
          evidence & uncertainty flags) + Guard vs Non-Guard reversal test controlling for truncation & dLen.
  - E2.3: High-Risk Benign FP Composition at FPR = {0.1%, 0.5%, 1%, 2%, 5%} + Oracle Counterfactual
          Analysis (Oracle A: remove f_fix, Oracle B: remove random high-risk benign, Oracle C: length-matched).
"""
import csv
import difflib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
import numpy as np
from scipy import stats
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import (
    eval_unpaired_unified,
    eval_paired_unified,
    compute_untruncated_diff_spans,
    calc_vds_roc,
    calc_pauc,
    TIE_TOL,
)

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
RES_OLD = os.path.join(ROOT, "results")
OUT_DIR = os.path.join(ROOT, "results_next", "wave1")
os.makedirs(OUT_DIR, exist_ok=True)


def load_preds(name):
    for suf in ["_preds.npz", "_paired_preds.npz"]:
        p = os.path.join(RES_OLD, f"{name}{suf}")
        if os.path.exists(p):
            d = np.load(p)
            return {k: d[k] for k in d.files}
    return None


def classify_patch_semantics(v_row, x_row, added_lines, deleted_lines):
    """
    Automated preliminary rule-based semantic taxonomy using exact diff lines + CVE desc + commit msg + CWE.
    Explicitly NOT human expert annotation; returns (category, is_guard_intro, confidence, evidence_list).
    """
    add_txt = "\n".join(added_lines)
    del_txt = "\n".join(deleted_lines)
    meta_txt = f"{v_row.get('cve_desc') or ''} {v_row.get('commit_message') or ''}".lower()
    cwe_l = v_row.get("cwe") or []
    if isinstance(cwe_l, str):
        cwe_l = [cwe_l]
    cwe_str = ",".join(cwe_l)

    add_low = add_txt.lower()
    del_low = del_txt.lower()
    has_if_add = bool(re.search(r"\bif\s*\(", add_txt))
    has_ret_goto_add = bool(re.search(r"\b(return|goto|break|continue|abort|BUG|WARN|error|err)\b", add_txt))

    hits = []

    # 1. Null-pointer check
    if re.search(r"(==\s*NULL|!=\s*NULL|!\s*[A-Za-z_][A-Za-z0-9_>.\[\]]*\s*\)|nullptr|IS_ERR|IS_ERR_OR_NULL)", add_txt) and has_if_add:
        hits.append(("null_ptr_check", "added NULL/IS_ERR conditional"))
    elif "CWE-476" in cwe_str and has_if_add:
        hits.append(("null_ptr_check", "CWE-476 + added conditional"))

    # 2. Integer overflow prevention
    if re.search(r"(INT_MAX|UINT_MAX|SIZE_MAX|ULONG_MAX|LONG_MAX|SHRT_MAX|overflow|check_mul|check_add|__builtin_.*_overflow|>\s*INT_MAX|<\s*0\s*\|\|)", add_txt) or (
        ("CWE-190" in cwe_str or "integer overflow" in meta_txt) and (has_if_add or re.search(r"\b(uint64_t|size_t|u64|u32|unsigned)\b", add_txt))
    ):
        hits.append(("integer_overflow", "overflow bound/type check"))

    # 3. Boundary / bounds check
    if (re.search(r"(>=|<=|>|<)\s*([A-Za-z0-9_]*?(len|size|max|limit|end|bound|count|cnt|num|cap|buf|n_|MAX|SIZE|LEN)|sizeof\s*\()", add_txt, re.I) and has_if_add) or (
        any(c in cwe_str for c in ["CWE-119", "CWE-125", "CWE-787", "CWE-120", "CWE-121", "CWE-122"]) and has_if_add and re.search(r"(>=|<=|>|<)", add_txt)
    ):
        hits.append(("bounds_check", "added length/size/index bound check"))

    # 4. Concurrency / locking
    if re.search(r"\b(mutex|spin_lock|spin_unlock|rcu_read|rwlock|pthread_mutex|atomic_|lock\(|unlock\(|semaphore|down_write|up_write)\b", add_txt + " " + del_txt) or "CWE-362" in cwe_str or "race condition" in meta_txt:
        hits.append(("concurrency", "lock/atomic/race pattern"))

    # 5. Resource lifecycle (UAF, double-free, leak, refcount)
    if re.search(r"\b(free|kfree|vfree|fclose|close|put_|refcount|kref|unref|release|=\s*NULL)\b", add_txt) and (
        any(c in cwe_str for c in ["CWE-416", "CWE-415", "CWE-401"]) or "use-after-free" in meta_txt or "double free" in meta_txt or "leak" in meta_txt or re.search(r"=\s*NULL\s*;", add_txt)
    ):
        hits.append(("resource_lifecycle", "free/nullify/refcount lifecycle fix"))

    # 6. Memory management (safe copy/alloc replacement, zero-init)
    if re.search(r"\b(memset|calloc|kzalloc|strncpy|strlcpy|snprintf|memcpy|memmove|sizeof)\b", add_txt) and (
        len(deleted_lines) > 0 or "uninitialized" in meta_txt or "CWE-908" in cwe_str or "CWE-665" in cwe_str
    ):
        hits.append(("memory_mgmt", "safe mem API or zero-initialization"))

    # 7. Input validation (non-bounds conditional rejecting bad format/flags/enum/range)
    if has_if_add and has_ret_goto_add and not any(h[0] in ("null_ptr_check", "bounds_check", "integer_overflow") for h in hits):
        if re.search(r"(EINVAL|EPERM|EACCES|EBADF|EFAULT|ERANGE|invalid|valid|check|format|type|flag|mode|status|state)", add_low + " " + meta_txt):
            hits.append(("input_validation", "added validation conditional with error exit"))
        else:
            hits.append(("error_handling", "added conditional error/early-exit branch"))

    # 8. Error handling (checking return value of call without other category)
    if not hits and has_if_add and has_ret_goto_add:
        hits.append(("error_handling", "added if + return/goto error path"))

    # 9. State transition / logic correction
    if not hits:
        if re.search(r"\b(state|status|flag|phase|mode|ready|closed|active)\b", add_low + " " + del_low):
            hits.append(("state_transition", "modified state/flag variable"))
        elif len(added_lines) > 0 or len(deleted_lines) > 0:
            hits.append(("logic_correction", "general code/logic modification"))
        else:
            hits.append(("uncertain", "no non-whitespace diff lines"))

    cats = [h[0] for h in hits]
    ev = [h[1] for h in hits]
    guard_cats = {"bounds_check", "null_ptr_check", "input_validation", "integer_overflow", "error_handling"}
    is_guard_intro = bool(has_if_add and has_ret_goto_add and any(c in guard_cats for c in cats))

    if len(cats) == 1:
        primary = cats[0]
        conf = "medium_auto" if primary not in ("logic_correction", "uncertain") else "low_auto"
    else:
        # Priority ordering when multiple signals fire; mark mixed if >=2 distinct non-guard + guard or >=3 signals
        if len(cats) >= 3:
            primary = "mixed_or_context_dependent"
            conf = "low_auto"
        else:
            primary = cats[0]
            conf = "medium_auto"

    return primary, is_guard_intro, conf, ev


def main():
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained("/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")

    test_all_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test.jsonl"))]
    test_pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    val_all_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid.jsonl"))]
    val_pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]

    # Load all saved models
    model_names = [
        "B0_unixcoder_official_seed42",
        "B0_unixcoder_official_seed43",
        "B1_unixcoder_weighted30_seed42",
        "B2_unixcoder_caclr_seed42",
        "B3_graphcodebert_official_seed42",
        "T1_surf_1024x3_seed42",
        "M1_unixcoder_1024_full_auxdiff_pair_seed42",
        "A2_wade_512x1_seed42",
        "A1_wade_no_diff_1024x5_seed42",
        "A3_wade_no_guard_1024x5_seed42",
        "H5_wade_1024x5_seed42",
        "H5_wade_1024x5_seed43",
        "H5_wade_1024x5_seed44",
        "G1_gcb_wade_512x6_seed42",
        "G1_gcb_wade_512x6_seed43",
        "Q2_qwen15b_wade_causal_2048_seed42",
        "V1_cas_wade_hard12_seed42",
    ]
    models = {}
    for m in model_names:
        d = load_preds(m)
        if d is not None:
            models[m] = d

    # =========================================================================
    # Build rich per-pair metadata for all 435 test pairs (E1.1, E1.2, E2.1)
    # =========================================================================
    print("Tokenizing & dissecting all 435 test_paired pairs (untruncated)...", flush=True)
    pairs_meta = []
    for pi in range(0, len(test_pair_rows), 2):
        r0, r1 = test_pair_rows[pi], test_pair_rows[pi + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vt = tok.encode(v["func"], add_special_tokens=False)
        xt = tok.encode(x["func"], add_special_tokens=False)
        vl_lines = [ln.strip() for ln in v["func"].splitlines() if ln.strip()]
        xl_lines = [ln.strip() for ln in x["func"].splitlines() if ln.strip()]

        sm_l = difflib.SequenceMatcher(None, vl_lines, xl_lines)
        added_lines, deleted_lines = [], []
        n_del_l, n_add_l = 0, 0
        for tag, i1, i2, j1, j2 in sm_l.get_opcodes():
            if tag in ("delete", "replace"):
                n_del_l += (i2 - i1)
                deleted_lines.extend(vl_lines[i1:i2])
            if tag in ("insert", "replace"):
                n_add_l += (j2 - j1)
                added_lines.extend(xl_lines[j1:j2])
        patch_type = "add_only" if (n_del_l == 0 and n_add_l > 0) else ("del_only" if (n_add_l == 0 and n_del_l > 0) else "mod_del")

        # Token-level untruncated diff
        sm_t = difflib.SequenceMatcher(None, vt, xt, autojunk=False)
        edit_v_starts, edit_v_ends, edit_x_starts, edit_x_ends = [], [], [], []
        n_tok_changed = 0
        for tag, i1, i2, j1, j2 in sm_t.get_opcodes():
            if tag == "equal":
                continue
            edit_v_starts.append(i1); edit_v_ends.append(max(i2, i1 + 1))
            edit_x_starts.append(j1); edit_x_ends.append(max(j2, j1 + 1))
            n_tok_changed += (i2 - i1) + (j2 - j1)
        first_edit_tok = min(edit_v_starts + edit_x_starts) if (edit_v_starts or edit_x_starts) else 0
        last_edit_tok = max(edit_v_ends + edit_x_ends) if (edit_v_ends or edit_x_ends) else 0
        sim_ratio = sm_t.ratio()

        sem_cat, is_guard_intro, sem_conf, sem_ev = classify_patch_semantics(v, x, added_lines, deleted_lines)
        cwe_l = v.get("cwe") or []
        if isinstance(cwe_l, str):
            cwe_l = [cwe_l]
        cwe_prim = cwe_l[0] if cwe_l else "NONE"

        pairs_meta.append({
            "pair_id": pi // 2,
            "v_idx": int(v["idx"]),
            "x_idx": int(x["idx"]),
            "cve": str(v.get("cve") or "NONE"),
            "commit_id": str(v.get("commit_id") or "NONE"),
            "project": str(v.get("project") or "NONE"),
            "cwe": cwe_prim,
            "v_bpe": len(vt),
            "x_bpe": len(xt),
            "max_bpe": max(len(vt), len(xt)),
            "d_bpe": len(xt) - len(vt),  # positive when fix is longer
            "d_chars": len(x["func"]) - len(v["func"]),
            "n_add_lines": n_add_l,
            "n_del_lines": n_del_l,
            "patch_lines_tot": n_add_l + n_del_l,
            "n_tok_changed": n_tok_changed,
            "tok_similarity": round(float(sim_ratio), 4),
            "first_edit_tok": int(first_edit_tok),
            "last_edit_tok": int(last_edit_tok),
            "patch_type": patch_type,
            "sem_category": sem_cat,
            "is_guard_intro_auto": bool(is_guard_intro),
            "sem_confidence": sem_conf,
            "sem_evidence": "; ".join(sem_ev),
            "vt": vt,
            "xt": xt,
            "added_preview": " | ".join(added_lines[:4])[:220],
            "deleted_preview": " | ".join(deleted_lines[:4])[:220],
            "cve_desc_preview": str(v.get("cve_desc") or "")[:180],
        })

    # =========================================================================
    # E1.2: Truncation & Edit Identifiability across Context Budgets
    # =========================================================================
    budgets = [
        ("256_single", 254),
        ("512_single", 510),
        ("1024_single", 1022),
        ("2048_single", 2046),
        ("4096_single", 4094),
        ("512x6_gcb_multiwin", 5 * 384 + 510),     # 2430
        ("1024x5_ux_multiwin", 4 * 768 + 1022),    # 4094
    ]
    e12_report = {"tokenizer": "unixcoder-base", "n_pairs": len(pairs_meta), "budgets": {}}
    print("\n=== E1.2: TRUNCATION & EDIT VISIBILITY (SAME UNIXCODER TOKENIZER, 435 TEST PAIRS) ===")
    for bname, cap in budgets:
        n_ident = 0
        n_both_fit = 0
        n_both_visible = 0
        n_edit_full = 0
        n_edit_part = 0
        n_edit_invis = 0
        cov_ratios = []
        for pm in pairs_meta:
            vt_c = pm["vt"][:cap]
            xt_c = pm["xt"][:cap]
            ident = (vt_c == xt_c)
            if ident:
                n_ident += 1
            both_fit = (pm["v_bpe"] <= cap and pm["x_bpe"] <= cap)
            if both_fit:
                n_both_fit += 1
            if pm["last_edit_tok"] <= cap:
                n_edit_full += 1
            elif pm["first_edit_tok"] < cap:
                n_edit_part += 1
            else:
                n_edit_invis += 1
            if both_fit and (not ident) and (pm["last_edit_tok"] <= cap):
                n_both_visible += 1
            cov_ratios.append(0.5 * (len(vt_c) / max(1, pm["v_bpe"]) + len(xt_c) / max(1, pm["x_bpe"])))
        N = len(pairs_meta)
        rec = {
            "code_token_cap": cap,
            "identical_input_pct": round(100.0 * n_ident / N, 2),
            "edit_fully_visible_pct": round(100.0 * n_edit_full / N, 2),
            "edit_partially_visible_pct": round(100.0 * n_edit_part / N, 2),
            "edit_completely_invisible_pct": round(100.0 * n_edit_invis / N, 2),
            "both_fit_and_visible_n": n_both_visible,
            "both_fit_and_visible_pct": round(100.0 * n_both_visible / N, 2),
            "mean_code_coverage_pct": round(100.0 * float(np.mean(cov_ratios)), 2),
            "theoretical_max_PC_pct": round(100.0 * (N - n_ident) / N, 2),
        }
        e12_report["budgets"][bname] = rec
        print(f"  {bname:20s} (cap={cap:4d}): ident={rec['identical_input_pct']:5.2f}% | edit_full={rec['edit_fully_visible_pct']:5.2f}% part={rec['edit_partially_visible_pct']:4.2f}% invis={rec['edit_completely_invisible_pct']:5.2f}% | both_vis={rec['both_fit_and_visible_n']:3d} ({rec['both_fit_and_visible_pct']:5.2f}%) | cov={rec['mean_code_coverage_pct']:5.2f}% | maxPC={rec['theoretical_max_PC_pct']:5.2f}%")

    # =========================================================================
    # E1.1: Comprehensive Unified Evaluation & Stratification across ALL models
    # =========================================================================
    print("\n=== E1.1: UNIFIED GLOBAL + PAIRED AUDIT ACROSS ALL 17 SAVED MODELS (LOCKED TEST) ===")
    y_val_all = np.array([int(r["target"]) for r in val_all_rows], dtype=np.int64)
    idx_val_all = [int(r["idx"]) for r in val_all_rows]
    y_test_all = np.array([int(r["target"]) for r in test_all_rows], dtype=np.int64)
    idx_test_all = [int(r["idx"]) for r in test_all_rows]

    def get_pair_arrs(d, prows, prefix):
        ik = f"{prefix}_idx"
        lk = f"{prefix}_logit"
        mp = dict(zip(d[ik].tolist(), d[lk].tolist()))
        vl, xl = [], []
        for i in range(0, len(prows), 2):
            r0, r1 = prows[i], prows[i + 1]
            v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
            vl.append(mp[int(v["idx"])]); xl.append(mp[int(x["idx"])])
        return np.array(vl, dtype=np.float64), np.array(xl, dtype=np.float64)

    e11_summary = {}
    per_pair_model_dz = {}
    for mname, md in models.items():
        has_full = len(md["test_idx"]) >= len(idx_test_all)
        ut, uv = None, None
        extra_thrs = {}
        if has_full:
            vmp = dict(zip(md["valid_idx"].tolist(), md["valid_logit"].tolist()))
            tmp = dict(zip(md["test_idx"].tolist(), md["test_logit"].tolist()))
            vl_all = np.array([vmp[i] for i in idx_val_all], dtype=np.float64)
            tl_all = np.array([tmp[i] for i in idx_test_all], dtype=np.float64)
            uv = eval_unpaired_unified(vl_all, y_val_all)
            ut = eval_unpaired_unified(tl_all, y_test_all, frozen_thr_f1=uv["thr_f1_fitted"], frozen_thr_vds=uv["thr_vds_roc05"])
            extra_thrs = {"val_f1": uv["thr_f1_fitted"], "val_vds": uv["thr_vds_roc05"]}

        vp_v, vp_x = get_pair_arrs(md, val_pair_rows, "valid")
        tp_v, tp_x = get_pair_arrs(md, test_pair_rows, "test")
        pv = eval_paired_unified(vp_v, vp_x)
        pt = eval_paired_unified(tp_v, tp_x, frozen_thr_pair=pv["at_fitted_pair_thr"]["thr"], extra_thrs=extra_thrs)
        per_pair_model_dz[mname] = (tp_v, tp_x, tp_v - tp_x)

        # Strict both-visible@512 subset (cap=510, BOTH vul & fix <= 510 AND edit visible!)
        bv512_mask = np.array([(pm["v_bpe"] <= 510 and pm["x_bpe"] <= 510 and pm["last_edit_tok"] <= 510) for pm in pairs_meta])
        pt_bv512 = eval_paired_unified(tp_v[bv512_mask], tp_x[bv512_mask], frozen_thr_pair=pv["at_fitted_pair_thr"]["thr"])

        # Stratified summaries
        strat = {}
        # By edit position
        for s_lbl, mask in [
            ("both_vis_512", bv512_mask),
            ("trunc_at_512", ~bv512_mask),
            ("edit_in_0_510", np.array([pm["last_edit_tok"] <= 510 for pm in pairs_meta])),
            ("edit_in_511_1022", np.array([pm["last_edit_tok"] > 510 and pm["last_edit_tok"] <= 1022 for pm in pairs_meta])),
            ("edit_gt_1022", np.array([pm["last_edit_tok"] > 1022 for pm in pairs_meta])),
            ("add_only", np.array([pm["patch_type"] == "add_only" for pm in pairs_meta])),
            ("mod_del", np.array([pm["patch_type"] == "mod_del" for pm in pairs_meta])),
            ("guard_intro_auto", np.array([pm["is_guard_intro_auto"] for pm in pairs_meta])),
            ("non_guard_auto", np.array([not pm["is_guard_intro_auto"] for pm in pairs_meta])),
            ("bv512_guard_auto", bv512_mask & np.array([pm["is_guard_intro_auto"] for pm in pairs_meta])),
            ("bv512_nonguard_auto", bv512_mask & np.array([not pm["is_guard_intro_auto"] for pm in pairs_meta])),
            ("small_patch_le3L", np.array([pm["patch_lines_tot"] <= 3 for pm in pairs_meta])),
            ("large_patch_gt10L", np.array([pm["patch_lines_tot"] > 10 for pm in pairs_meta])),
            ("high_sim_ge095", np.array([pm["tok_similarity"] >= 0.95 for pm in pairs_meta])),
            ("low_sim_lt085", np.array([pm["tok_similarity"] < 0.85 for pm in pairs_meta])),
        ]:
            if mask.sum() >= 5:
                sub = eval_paired_unified(tp_v[mask], tp_x[mask], frozen_thr_pair=pv["at_fitted_pair_thr"]["thr"])
                strat[s_lbl] = {
                    "n": int(mask.sum()), "P-Rank": sub["P-Rank"], "P-RevRank": sub["P-RevRank"],
                    "P-Tie": sub["P-Tie"], "P-RankHalf": sub["P-RankHalf"], "dZ_mean": sub["dZ_mean"],
                    "P-C@0.5": sub["at_0.5"]["P-C"], "P-Net@0.5": sub["at_0.5"]["P-Net_YoudenJ"],
                }

        # Top CWEs (>= 10 pairs)
        cwe_counts = Counter(pm["cwe"] for pm in pairs_meta)
        strat["by_top_cwe"] = {}
        for cwe, cnt in cwe_counts.most_common(12):
            if cnt < 10:
                continue
            m_c = np.array([pm["cwe"] == cwe for pm in pairs_meta])
            sub = eval_paired_unified(tp_v[m_c], tp_x[m_c])
            strat["by_top_cwe"][cwe] = {"n": int(cnt), "P-RankHalf": sub["P-RankHalf"], "P-RevRank": sub["P-RevRank"], "dZ_mean": sub["dZ_mean"]}

        # Top Projects (>= 10 pairs)
        proj_counts = Counter(pm["project"] for pm in pairs_meta)
        strat["by_top_project"] = {}
        for prj, cnt in proj_counts.most_common(10):
            if cnt < 10:
                continue
            m_p = np.array([pm["project"] == prj for pm in pairs_meta])
            sub = eval_paired_unified(tp_v[m_p], tp_x[m_p])
            strat["by_top_project"][prj] = {"n": int(cnt), "P-RankHalf": sub["P-RankHalf"], "P-RevRank": sub["P-RevRank"], "dZ_mean": sub["dZ_mean"]}

        e11_summary[mname] = {
            "test_unpaired": ut,
            "test_paired": pt,
            "test_paired_both_visible_512": pt_bv512,
            "stratified": strat,
        }
        g_str = f"ROC={ut['ROC-AUC']:5.2f} AP={ut['AP']:5.2f} VDS={ut['VD-S@ROC0.5%']:6.2f} FNR@v={ut['at_val_vds_thr']['FNR']:6.2f}(FPR={ut['at_val_vds_thr']['FPR']:4.2f})" if ut else "paired-only                                    "
        print(f"  {mname:40s} | {g_str} | PRankHalf={pt['P-RankHalf']:5.2f} (R={pt['P-Rank']:5.2f} Rev={pt['P-RevRank']:5.2f} Tie={pt['P-Tie']:4.2f}) | BV512_RH={pt_bv512['P-RankHalf']:5.2f} | PC05={pt['at_0.5']['P-C']:5.2f} Net={pt['at_0.5']['P-Net_YoudenJ']:+6.2f}", flush=True)

    # Save per-pair CSV with predictions of key models
    key_csv_models = ["B0_unixcoder_official_seed42", "B1_unixcoder_weighted30_seed42", "B2_unixcoder_caclr_seed42",
                      "B3_graphcodebert_official_seed42", "T1_surf_1024x3_seed42", "M1_unixcoder_1024_full_auxdiff_pair_seed42",
                      "H5_wade_1024x5_seed42", "H5_wade_1024x5_seed43", "G1_gcb_wade_512x6_seed42", "Q2_qwen15b_wade_causal_2048_seed42", "V1_cas_wade_hard12_seed42"]
    csv_path = os.path.join(OUT_DIR, "e11_per_pair_predictions.csv")
    base_cols = ["pair_id", "v_idx", "x_idx", "cve", "commit_id", "project", "cwe", "v_bpe", "x_bpe", "d_bpe",
                 "n_add_lines", "n_del_lines", "tok_similarity", "first_edit_tok", "last_edit_tok",
                 "patch_type", "sem_category", "is_guard_intro_auto", "sem_confidence"]
    mod_cols = []
    for m in key_csv_models:
        if m in per_pair_model_dz:
            short = m.split("_")[0] + ("_" + m.split("_")[-1] if m.startswith(("B0", "H5")) else "")
            mod_cols.extend([f"{short}_zv", f"{short}_zx", f"{short}_dz"])
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=base_cols + mod_cols)
        w.writeheader()
        for i, pm in enumerate(pairs_meta):
            row = {k: pm[k] for k in base_cols}
            for m in key_csv_models:
                if m in per_pair_model_dz:
                    short = m.split("_")[0] + ("_" + m.split("_")[-1] if m.startswith(("B0", "H5")) else "")
                    zv, zx, dz = per_pair_model_dz[m]
                    row[f"{short}_zv"] = round(float(zv[i]), 5)
                    row[f"{short}_zx"] = round(float(zx[i]), 5)
                    row[f"{short}_dz"] = round(float(dz[i]), 5)
            w.writerow(row)

    # Extract concrete case studies: (a) B0 strong wrong-direction on BV512 guard patch, (b) H5/Q2 success, (c) H5/Q2 failure, (d) Contradictory case (B0 right, H5 wrong!)
    b0_v, b0_x, b0_dz = per_pair_model_dz["B0_unixcoder_official_seed42"]
    h5_v, h5_x, h5_dz = per_pair_model_dz["H5_wade_1024x5_seed43"]
    q2_v, q2_x, q2_dz = per_pair_model_dz["Q2_qwen15b_wade_causal_2048_seed42"]
    bv512_idx = [i for i, pm in enumerate(pairs_meta) if pm["v_bpe"] <= 510 and pm["x_bpe"] <= 510 and pm["last_edit_tok"] <= 510]

    def pack_case(i, note):
        pm = pairs_meta[i]
        return {
            "note": note, "pair_id": pm["pair_id"], "v_idx": pm["v_idx"], "x_idx": pm["x_idx"],
            "cve": pm["cve"], "commit_id": pm["commit_id"], "project": pm["project"], "cwe": pm["cwe"],
            "v_bpe": pm["v_bpe"], "x_bpe": pm["x_bpe"], "d_bpe": pm["d_bpe"],
            "patch_type": pm["patch_type"], "sem_category": pm["sem_category"],
            "is_guard_intro_auto": pm["is_guard_intro_auto"], "sem_evidence": pm["sem_evidence"],
            "added_preview": pm["added_preview"], "deleted_preview": pm["deleted_preview"],
            "cve_desc_preview": pm["cve_desc_preview"],
            "B0_dz": round(float(b0_dz[i]), 4), "H5_s43_dz": round(float(h5_dz[i]), 4), "Q2_dz": round(float(q2_dz[i]), 4),
        }

    # 1. Strongest B0 reversal on BV512 guard patch
    cand_b0_rev = sorted([i for i in bv512_idx if pairs_meta[i]["is_guard_intro_auto"] and b0_dz[i] < -0.3], key=lambda i: b0_dz[i])
    # 2. H5+Q2 strong failure on BV512 guard patch (contradicts WADE always working!)
    cand_wade_fail = sorted([i for i in bv512_idx if h5_dz[i] < -0.3 and q2_dz[i] < -0.1], key=lambda i: h5_dz[i])
    # 3. Contradictory: B0 correctly ranks vul > fix on BV512 guard patch (contradicts B0 always reversing guards!)
    cand_b0_right_guard = sorted([i for i in bv512_idx if pairs_meta[i]["is_guard_intro_auto"] and b0_dz[i] > 0.3], key=lambda i: -b0_dz[i])
    # 4. Contradictory: B0 right while H5 wrong
    cand_b0_beats_h5 = sorted([i for i in bv512_idx if b0_dz[i] > 0.2 and h5_dz[i] < -0.2], key=lambda i: h5_dz[i] - b0_dz[i])

    cases = {
        "b0_strong_reversal_bv512_guard": [pack_case(i, "B0 wrong direction on zero-truncation guard patch") for i in cand_b0_rev[:5]],
        "wade_failure_bv512": [pack_case(i, "Both H5 and Q2 reversed on zero-truncation pair") for i in cand_wade_fail[:5]],
        "contradictory_b0_correct_on_guard": [pack_case(i, "B0 correctly ranked vul > fix on guard-introduction patch") for i in cand_b0_right_guard[:5]],
        "contradictory_b0_right_h5_wrong": [pack_case(i, "B0 right while H5 wrong on zero-truncation pair") for i in cand_b0_beats_h5[:5]],
    }
    with open(os.path.join(OUT_DIR, "e11_case_studies.json"), "w") as f:
        json.dump(cases, f, indent=2)

    # =========================================================================
    # E2.1: Semantic Taxonomy Breakdown & Controlled Guard vs Non-Guard Test
    # =========================================================================
    print("\n=== E2.1: AUTOMATED PRELIMINARY SECURITY PATCH SEMANTIC TAXONOMY (435 TEST PAIRS) ===")
    cat_counts = Counter(pm["sem_category"] for pm in pairs_meta)
    add_only_pairs = [pm for pm in pairs_meta if pm["patch_type"] == "add_only"]
    add_only_guard_n = sum(1 for pm in add_only_pairs if pm["is_guard_intro_auto"])
    print(f"  add_only total = {len(add_only_pairs)} | classified as guard_intro_auto = {add_only_guard_n} ({100*add_only_guard_n/len(add_only_pairs):.1f}%)")

    e21_report = {
        "disclaimer": "Automated preliminary rule-based classification using CVE description, commit message, CWE, and exact diff lines. NOT independent human expert annotation.",
        "add_only_total": len(add_only_pairs),
        "add_only_guard_intro_auto": add_only_guard_n,
        "add_only_guard_intro_pct": round(100.0 * add_only_guard_n / max(1, len(add_only_pairs)), 2),
        "category_breakdown": {},
        "guard_vs_nonguard_controlled_tests": {},
    }
    for cat, cnt in cat_counts.most_common():
        m = np.array([pm["sem_category"] == cat for pm in pairs_meta])
        b0_sub = eval_paired_unified(b0_v[m], b0_x[m])
        h5_sub = eval_paired_unified(h5_v[m], h5_x[m])
        q2_sub = eval_paired_unified(q2_v[m], q2_x[m])
        e21_report["category_breakdown"][cat] = {
            "n": int(cnt),
            "pct": round(100.0 * cnt / len(pairs_meta), 2),
            "add_only_n": int(sum(1 for pm in pairs_meta if pm["sem_category"] == cat and pm["patch_type"] == "add_only")),
            "mean_d_bpe": round(float(np.mean([pm["d_bpe"] for pm in pairs_meta if pm["sem_category"] == cat])), 1),
            "B0_PRankHalf": b0_sub["P-RankHalf"], "B0_PRevRank": b0_sub["P-RevRank"], "B0_dZ": b0_sub["dZ_mean"],
            "H5_PRankHalf": h5_sub["P-RankHalf"], "Q2_PRankHalf": q2_sub["P-RankHalf"],
        }
        print(f"  {cat:28s}: n={cnt:3d} (add_only={e21_report['category_breakdown'][cat]['add_only_n']:3d}, dBPE={e21_report['category_breakdown'][cat]['mean_d_bpe']:+6.1f}) | B0 RH={b0_sub['P-RankHalf']:5.1f}% Rev={b0_sub['P-RevRank']:5.1f}% dZ={b0_sub['dZ_mean']:+.3f} | H5 RH={h5_sub['P-RankHalf']:5.1f}% | Q2 RH={q2_sub['P-RankHalf']:5.1f}%")

    # Test Guard vs Non-Guard on BV512 BOTH raw AND controlling for d_bpe (OLS regression: dZ ~ is_guard + d_bpe!)
    bv_m = np.array([(pm["v_bpe"] <= 510 and pm["x_bpe"] <= 510 and pm["last_edit_tok"] <= 510) for pm in pairs_meta])
    g_arr = np.array([1.0 if pm["is_guard_intro_auto"] else 0.0 for pm in pairs_meta])
    dbpe_arr = np.array([float(pm["d_bpe"]) for pm in pairs_meta])
    for mtag in ["B0_unixcoder_official_seed42", "B1_unixcoder_weighted30_seed42", "B2_unixcoder_caclr_seed42", "T1_surf_1024x3_seed42", "H5_wade_1024x5_seed43", "Q2_qwen15b_wade_causal_2048_seed42"]:
        _, _, dz = per_pair_model_dz[mtag]
        # On BV512
        dz_bv, g_bv, dl_bv = dz[bv_m], g_arr[bv_m], dbpe_arr[bv_m]
        g1 = dz_bv[g_bv == 1]
        g0 = dz_bv[g_bv == 0]
        # Mann-Whitney U on dZ and Fisher exact on reversal (dZ < 0)
        u_stat, p_mwu = stats.mannwhitneyu(g1, g0, alternative="two-sided")
        rev1, tot1 = int(np.sum(g1 < -TIE_TOL)), len(g1)
        rev0, tot0 = int(np.sum(g0 < -TIE_TOL)), len(g0)
        _, p_fisher = stats.fisher_exact([[rev1, tot1 - rev1], [rev0, tot0 - rev0]])
        # OLS: dz_bv = b0 + b_guard * g_bv + b_dlen * dl_bv (controlling for length delta!)
        X_ols = np.column_stack([np.ones(len(dz_bv)), g_bv, dl_bv])
        beta, _, _, _ = np.linalg.lstsq(X_ols, dz_bv, rcond=None)
        resid = dz_bv - X_ols @ beta
        s2 = float(np.sum(resid ** 2) / max(1, len(dz_bv) - 3))
        cov_b = s2 * np.linalg.pinv(X_ols.T @ X_ols)
        se = np.sqrt(np.maximum(np.diag(cov_b), 1e-12))
        t_vals = beta / se
        p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_vals), df=max(1, len(dz_bv) - 3)))
        e21_report["guard_vs_nonguard_controlled_tests"][mtag] = {
            "bv512_n_guard": tot1, "bv512_n_nonguard": tot0,
            "guard_rev_rate_pct": round(100.0 * rev1 / max(1, tot1), 2),
            "nonguard_rev_rate_pct": round(100.0 * rev0 / max(1, tot0), 2),
            "fisher_p_rev_diff": float(p_fisher),
            "guard_mean_dZ": round(float(np.mean(g1)), 4),
            "nonguard_mean_dZ": round(float(np.mean(g0)), 4),
            "mwu_p_dZ": float(p_mwu),
            "ols_controlling_dBPE": {
                "beta_guard": round(float(beta[1]), 4), "p_guard": float(p_vals[1]),
                "beta_dBPE": round(float(beta[2]), 6), "p_dBPE": float(p_vals[2]),
            },
        }
        print(f"  BV512 Guard vs NonGuard [{mtag:38s}]: rev={100*rev1/tot1:5.1f}% vs {100*rev0/tot0:5.1f}% (Fisher p={p_fisher:.3g}) | OLS(dZ ~ guard + dBPE): b_guard={beta[1]:+.3f} (p={p_vals[1]:.3g}), b_dBPE={beta[2]:+.5f} (p={p_vals[2]:.3g})")

    # =========================================================================
    # E2.3: High-Risk Benign FP Composition & Oracle Counterfactual Analysis
    # =========================================================================
    print("\n=== E2.3: FP COMPOSITION AT FPR={0.1%,0.5%,1%,2%,5%} & ORACLE COUNTERFACTUALS (TEST_ALL) ===")
    fix_idx_set = set(pm["x_idx"] for pm in pairs_meta)
    fix_patch_type = {pm["x_idx"]: pm["patch_type"] for pm in pairs_meta}
    fix_guard_map = {pm["x_idx"]: pm["is_guard_intro_auto"] for pm in pairs_meta}
    test_char_lens = np.array([len(r["func"]) for r in test_all_rows], dtype=np.float64)
    ben_mask = y_test_all == 0
    n_ben = int(ben_mask.sum())
    base_fix_share = 100.0 * sum(1 for r in test_all_rows if int(r["target"]) == 0 and int(r["idx"]) in fix_idx_set) / n_ben

    e23_report = {"n_test_all": len(test_all_rows), "n_benign": n_ben, "base_f_fix_share_of_benign_pct": round(base_fix_share, 4), "models": {}}
    rng = np.random.default_rng(42)

    for mtag in ["B0_unixcoder_official_seed42", "B0_unixcoder_official_seed43", "B1_unixcoder_weighted30_seed42", "B2_unixcoder_caclr_seed42", "B3_graphcodebert_official_seed42", "T1_surf_1024x3_seed42", "M1_unixcoder_1024_full_auxdiff_pair_seed42"]:
        if mtag not in models:
            continue
        tmp = dict(zip(models[mtag]["test_idx"].tolist(), models[mtag]["test_logit"].tolist()))
        sc = np.array([tmp[i] for i in idx_test_all], dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(sc, -40.0, 40.0)))

        fpr_comp = {}
        ben_positions = np.where(ben_mask)[0]
        ben_order = ben_positions[np.argsort(-sc[ben_positions])]

        for fpr_t in [0.001, 0.005, 0.01, 0.02, 0.05]:
            k_fp = max(1, int(np.floor(n_ben * fpr_t)))
            top_pos = ben_order[:k_fp]
            top_ids = [idx_test_all[p] for p in top_pos]
            n_fix = sum(1 for i in top_ids if i in fix_idx_set)
            n_fix_add = sum(1 for i in top_ids if fix_patch_type.get(i) == "add_only")
            n_fix_grd = sum(1 for i in top_ids if fix_guard_map.get(i, False))
            med_len_fix = float(np.median([test_char_lens[p] for p in top_pos if idx_test_all[p] in fix_idx_set])) if n_fix else 0.0
            med_len_oth = float(np.median([test_char_lens[p] for p in top_pos if idx_test_all[p] not in fix_idx_set])) if (k_fp - n_fix) else 0.0
            fpr_comp[f"{fpr_t*100:.1f}%"] = {
                "k_fp": k_fp, "n_f_fix": n_fix,
                "f_fix_pct": round(100.0 * n_fix / k_fp, 2),
                "over_rep_x": round((100.0 * n_fix / k_fp) / max(1e-6, base_fix_share), 2),
                "n_f_fix_add_only": n_fix_add, "n_f_fix_guard_auto": n_fix_grd,
                "med_char_len_f_fix": round(med_len_fix, 1), "med_char_len_other_ben": round(med_len_oth, 1),
            }

        # Oracle Counterfactual Analysis at FPR <= 0.5% (same FP budget k_fp!)
        base_vds, _, _ = calc_vds_roc(probs, y_test_all, target_fpr=0.005)
        base_pauc = calc_pauc(probs, y_test_all, max_fpr=0.005)

        # Oracle A: demote ALL known f_fix scores to -1e6 (idealized perfect patch recognition)
        is_fix_all = np.array([int(r["idx"]) in fix_idx_set and int(r["target"]) == 0 for r in test_all_rows])
        n_fix_total = int(is_fix_all.sum())
        sc_oa = sc.copy(); sc_oa[is_fix_all] = -40.0
        p_oa = 1.0 / (1.0 + np.exp(-np.clip(sc_oa, -40.0, 40.0)))
        vds_oa, _, _ = calc_vds_roc(p_oa, y_test_all, target_fpr=0.005)
        pauc_oa = calc_pauc(p_oa, y_test_all, max_fpr=0.005)

        # Also check Oracle A_top05: demote ONLY the f_fix currently in Top-0.5% vs Oracle B (same count random from Top-0.5%) vs Oracle C (same count length-matched from Top-1% benigns)
        k05 = max(1, int(np.floor(n_ben * 0.005)))
        top05_pos = ben_order[:k05]
        top05_fix_pos = [p for p in top05_pos if is_fix_all[p]]
        m_dem = len(top05_fix_pos)

        # Oracle B (average over 20 random draws of demoting n_fix_total random benigns!)
        vds_ob_list, pauc_ob_list = [], []
        non_fix_ben = np.where(ben_mask & (~is_fix_all))[0]
        # Oracle C: length-matched benign sample (matching length distribution of is_fix_all!)
        fix_lens = test_char_lens[is_fix_all]
        # Bin lengths into 10 quantiles of fix_lens and sample non_fix_ben matching counts
        qs = np.quantile(fix_lens, np.linspace(0, 1, 11))
        vds_oc_list, pauc_oc_list = [], []
        for rep in range(20):
            # Oracle B: random benigns (same total count n_fix_total)
            pick_b = rng.choice(ben_positions, size=n_fix_total, replace=False)
            sc_b = sc.copy(); sc_b[pick_b] = -40.0
            p_b = 1.0 / (1.0 + np.exp(-np.clip(sc_b, -40.0, 40.0)))
            v_b, _, _ = calc_vds_roc(p_b, y_test_all, target_fpr=0.005)
            vds_ob_list.append(v_b); pauc_ob_list.append(calc_pauc(p_b, y_test_all, max_fpr=0.005))

            # Oracle C: length-matched benigns (same total count n_fix_total)
            pick_c = []
            for bi in range(10):
                lo, hi = qs[bi], qs[bi + 1]
                need = int(np.sum((fix_lens >= lo) & (fix_lens <= hi if bi == 9 else fix_lens < hi)))
                pool = non_fix_ben[(test_char_lens[non_fix_ben] >= lo) & (test_char_lens[non_fix_ben] <= hi if bi == 9 else test_char_lens[non_fix_ben] < hi)]
                if len(pool) >= need and need > 0:
                    pick_c.extend(rng.choice(pool, size=need, replace=False).tolist())
                elif len(pool) > 0 and need > 0:
                    pick_c.extend(rng.choice(pool, size=need, replace=True).tolist())
            sc_c = sc.copy(); sc_c[np.array(pick_c, dtype=np.int64)] = -40.0
            p_c = 1.0 / (1.0 + np.exp(-np.clip(sc_c, -40.0, 40.0)))
            v_c, _, _ = calc_vds_roc(p_c, y_test_all, target_fpr=0.005)
            vds_oc_list.append(v_c); pauc_oc_list.append(calc_pauc(p_c, y_test_all, max_fpr=0.005))

        e23_report["models"][mtag] = {
            "fpr_composition": fpr_comp,
            "oracle_at_fpr05": {
                "baseline_VDS": round(base_vds, 2), "baseline_Recall": round(100.0 - base_vds, 2), "baseline_pAUC05": round(base_pauc, 2),
                "n_f_fix_demoted": n_fix_total, "n_f_fix_in_top05": m_dem,
                "oracle_A_remove_all_f_fix": {"VDS": round(vds_oa, 2), "Recall": round(100.0 - vds_oa, 2), "pAUC05": round(pauc_oa, 2), "dVDS": round(vds_oa - base_vds, 2)},
                "oracle_B_remove_random_benign_mean20": {"VDS": round(float(np.mean(vds_ob_list)), 2), "pAUC05": round(float(np.mean(pauc_ob_list)), 2), "dVDS": round(float(np.mean(vds_ob_list)) - base_vds, 2)},
                "oracle_C_remove_lenmatched_benign_mean20": {"VDS": round(float(np.mean(vds_oc_list)), 2), "pAUC05": round(float(np.mean(pauc_oc_list)), 2), "dVDS": round(float(np.mean(vds_oc_list)) - base_vds, 2)},
            },
        }
        oa = e23_report["models"][mtag]["oracle_at_fpr05"]
        print(f"  {mtag:40s} | Top0.5% f_fix={fpr_comp['0.5%']['f_fix_pct']:5.1f}% ({fpr_comp['0.5%']['over_rep_x']:4.1f}x) | Base VDS={base_vds:5.2f}% -> OracleA(f_fix)={oa['oracle_A_remove_all_f_fix']['VDS']:5.2f}% ({oa['oracle_A_remove_all_f_fix']['dVDS']:+5.2f}) | OracleB(rand)={oa['oracle_B_remove_random_benign_mean20']['VDS']:5.2f}% | OracleC(lenMatch)={oa['oracle_C_remove_lenmatched_benign_mean20']['VDS']:5.2f}%")

    # Save all Wave 1 JSONs
    with open(os.path.join(OUT_DIR, "e11_paired_direction_audit.json"), "w") as f:
        json.dump(e11_summary, f, indent=2)
    with open(os.path.join(OUT_DIR, "e12_truncation_visibility.json"), "w") as f:
        json.dump(e12_report, f, indent=2)
    with open(os.path.join(OUT_DIR, "e21_patch_semantic_taxonomy.json"), "w") as f:
        json.dump(e21_report, f, indent=2)
    with open(os.path.join(OUT_DIR, "e23_fp_oracle_analysis.json"), "w") as f:
        json.dump(e23_report, f, indent=2)
    print(f"\nALL WAVE 1 AUDITS COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
