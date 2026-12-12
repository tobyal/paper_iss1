"""
Comprehensive Mechanistic Audit & Statistical Significance Suite on LOCKED PrimeVul TEST.
Evaluates:
1. Stratified Paired Causal Breakdown: add_only vs mod_del patches, <=512 vs >512 BPE lengths.
2. Dual-Evidence (Hazard U vs Guard G) mechanistic verification on unseen TEST pairs.
3. Top-0.5% False Positive audit (f_fix share & benign length-confounder Spearman rho).
4. Exact Paired Bootstrap (10,000 resamples) + McNemar p-values vs B0, B1, B2, A2.
"""
import difflib
import json
import os
import sys
import numpy as np
from scipy import stats

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import evaluate_predictions, DATA_ROOT

RESULTS_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/results"


def load_preds(name):
    for suf in ["_preds.npz", "_paired_preds.npz"]:
        p = os.path.join(RESULTS_DIR, f"{name}{suf}")
        if os.path.exists(p):
            d = np.load(p)
            return {k: d[k] for k in d.files}
    return None


def classify_test_pairs():
    """Classify every unseen PrimeVul test_paired (f_vul, f_fix) pair into add_only vs mod_del and <=512 vs >512 BPE."""
    with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    # Group pairs: consecutive (vul, fix) or by commit_id + target
    # PrimeVul paired files store alternating pairs (2k, 2k+1) or paired by commit_id
    pairs = []
    # Match exact grouping used in eval_harness.py
    assert len(rows) % 2 == 0
    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        if int(r0["target"]) == 1 and int(r1["target"]) == 0:
            v, x = r0, r1
        elif int(r1["target"]) == 1 and int(r0["target"]) == 0:
            v, x = r1, r0
        else:
            continue
        vl = [ln.strip() for ln in v["func"].splitlines() if ln.strip()]
        xl = [ln.strip() for ln in x["func"].splitlines() if ln.strip()]
        sm = difflib.SequenceMatcher(None, vl, xl)
        n_del = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("delete", "replace"))
        n_add = sum(j2 - j1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("insert", "replace"))
        patch_type = "add_only" if (n_del == 0 and n_add > 0) else "mod_del"
        # Approximate char-based / whitespace length AND exact UniXcoder cache length if available
        pairs.append({
            "v_idx": int(v["idx"]),
            "x_idx": int(x["idx"]),
            "patch_type": patch_type,
            "v_chars": len(v["func"]),
            "x_chars": len(x["func"]),
        })
    return pairs


def load_bpe_lengths():
    import torch
    cache = torch.load("/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt", weights_only=False)
    td = cache["test"]
    offs = td["offsets"]
    lens = offs[1:] - offs[:-1]
    return dict(zip(td["idx"].tolist(), lens.tolist()))


def make_veto(s_d, w_d, alpha=0.35, q_pct=90):
    """Frozen-valid One-Sided Causal Guard Veto."""
    v_idxs = s_d["valid_idx"]
    t_idxs = s_d["test_idx"]
    sv = s_d["valid_logit"].astype(np.float64)
    st = s_d["test_logit"].astype(np.float64)

    w_v_mp = dict(zip(w_d["valid_idx"].tolist(), w_d["valid_logit"].tolist()))
    w_t_mp = dict(zip(w_d["test_idx"].tolist(), w_d["test_logit"].tolist()))
    wv = np.array([w_v_mp[int(i)] for i in v_idxs], dtype=np.float64)
    wt = np.array([w_t_mp[int(i)] for i in t_idxs], dtype=np.float64)

    q = float(np.percentile(sv, q_pct))
    c = float(np.percentile(wv[sv >= q], 50))

    def apply(s, w):
        sig = 1.0 / (1.0 + np.exp(-1.5 * (s - q)))
        veto = np.log1p(np.exp(-np.clip(w - c, -30, 30)))
        return s - alpha * sig * veto

    return {
        "valid_idx": v_idxs,
        "valid_logit": apply(sv, wv),
        "test_idx": t_idxs,
        "test_logit": apply(st, wt),
    }


def eval_pair_subset(d, pair_list, label=""):
    mp = dict(zip(d["test_idx"].tolist(), d["test_logit"].tolist()))
    zv = np.array([mp[p["v_idx"]] for p in pair_list], dtype=np.float64)
    zx = np.array([mp[p["x_idx"]] for p in pair_list], dtype=np.float64)
    diff = zv - zx
    n = len(pair_list)
    p_rank = 100.0 * np.mean(diff > 1e-6)
    p_tie = 100.0 * np.mean(np.abs(diff) <= 1e-6)
    p_rev_rank = 100.0 * np.mean(diff < -1e-6)
    p_c = 100.0 * np.mean((zv > 0.0) & (zx <= 0.0))
    p_r = 100.0 * np.mean((zv <= 0.0) & (zx > 0.0))
    out = {
        "n": n, "P-Rank": p_rank, "P-Tie": p_tie, "P-RevRank": p_rev_rank,
        "P-C@0.5": p_c, "P-R@0.5": p_r, "P-Net": p_c - p_r, "dLogit": float(np.mean(diff)),
    }
    if "test_u" in d and "test_g" in d:
        ump = dict(zip(d["test_idx"].tolist(), d["test_u"].tolist()))
        gmp = dict(zip(d["test_idx"].tolist(), d["test_g"].tolist()))
        uv = np.array([ump[p["v_idx"]] for p in pair_list])
        ux = np.array([ump[p["x_idx"]] for p in pair_list])
        gv = np.array([gmp[p["v_idx"]] for p in pair_list])
        gx = np.array([gmp[p["x_idx"]] for p in pair_list])
        out["U_win"] = 100.0 * float(np.mean(uv > ux + 1e-6))
        out["G_win"] = 100.0 * float(np.mean(gx > gv + 1e-6))
        out["dU"] = float(np.mean(uv - ux))
        out["dG"] = float(np.mean(gx - gv))
    return out


def paired_bootstrap_p_rank(d_a, d_b, pairs, n_boot=10000, seed=42):
    """Exact paired bootstrap & McNemar test comparing model A vs model B on P-Rank and P-Net@0.5."""
    mp_a = dict(zip(d_a["test_idx"].tolist(), d_a["test_logit"].tolist()))
    mp_b = dict(zip(d_b["test_idx"].tolist(), d_b["test_logit"].tolist()))
    n = len(pairs)
    a_rank = np.array([1.0 if mp_a[p["v_idx"]] > mp_a[p["x_idx"]] + 1e-6 else 0.0 for p in pairs])
    b_rank = np.array([1.0 if mp_b[p["v_idx"]] > mp_b[p["x_idx"]] + 1e-6 else 0.0 for p in pairs])
    a_net = np.array([(1.0 if (mp_a[p["v_idx"]] > 0 and mp_a[p["x_idx"]] <= 0) else (-1.0 if (mp_a[p["v_idx"]] <= 0 and mp_a[p["x_idx"]] > 0) else 0.0)) for p in pairs])
    b_net = np.array([(1.0 if (mp_b[p["v_idx"]] > 0 and mp_b[p["x_idx"]] <= 0) else (-1.0 if (mp_b[p["v_idx"]] <= 0 and mp_b[p["x_idx"]] > 0) else 0.0)) for p in pairs])

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    dr = 100.0 * (a_rank[idx].mean(axis=1) - b_rank[idx].mean(axis=1))
    dn = 100.0 * (a_net[idx].mean(axis=1) - b_net[idx].mean(axis=1))
    # Exact binomial McNemar on P-Rank discordant pairs
    n10 = int(np.sum((a_rank == 1) & (b_rank == 0)))
    n01 = int(np.sum((a_rank == 0) & (b_rank == 1)))
    p_mcnemar = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    p_boot_r = float(np.mean(dr <= 0.0))
    p_boot_n = float(np.mean(dn <= 0.0))
    return {
        "d_PRank": float(100.0 * (a_rank.mean() - b_rank.mean())),
        "ci_PRank": (float(np.percentile(dr, 2.5)), float(np.percentile(dr, 97.5))),
        "p_mcnemar_PRank": p_mcnemar,
        "p_boot_PRank": p_boot_r,
        "d_PNet": float(100.0 * (a_net.mean() - b_net.mean())),
        "ci_PNet": (float(np.percentile(dn, 2.5)), float(np.percentile(dn, 97.5))),
        "p_boot_PNet": p_boot_n,
        "n10_n01": (n10, n01),
    }


def main():
    pairs = classify_test_pairs()
    bpe_lens = load_bpe_lengths()
    for p in pairs:
        p["v_bpe"] = bpe_lens.get(p["v_idx"], 9999)
        p["x_bpe"] = bpe_lens.get(p["x_idx"], 9999)
        p["max_bpe"] = max(p["v_bpe"], p["x_bpe"])

    add_only = [p for p in pairs if p["patch_type"] == "add_only"]
    mod_del = [p for p in pairs if p["patch_type"] == "mod_del"]
    le512 = [p for p in pairs if p["max_bpe"] <= 510]
    gt512 = [p for p in pairs if p["max_bpe"] > 510]
    print(f"LOCKED TEST PAIRS: total={len(pairs)} | add_only={len(add_only)} ({100*len(add_only)/len(pairs):.1f}%) | mod_del={len(mod_del)} | <=510 BPE={len(le512)} | >510 BPE={len(gt512)}")

    models = {}
    for name in [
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
    ]:
        d = load_preds(name)
        if d is not None:
            models[name] = d

    if "T1_surf_1024x3_seed42" in models and "V1_cas_wade_hard12_seed42" in models:
        models["CAS_WADE_T1_V1_a015"] = make_veto(models["T1_surf_1024x3_seed42"], models["V1_cas_wade_hard12_seed42"], alpha=0.15)
        models["CAS_WADE_T1_V1_a035"] = make_veto(models["T1_surf_1024x3_seed42"], models["V1_cas_wade_hard12_seed42"], alpha=0.35)
    if "B0_unixcoder_official_seed42" in models and "V1_cas_wade_hard12_seed42" in models:
        models["CAS_WADE_B0_V1_a015"] = make_veto(models["B0_unixcoder_official_seed42"], models["V1_cas_wade_hard12_seed42"], alpha=0.15)

    print("\n=== 1. STRATIFIED CAUSAL BREAKDOWN ON LOCKED TEST ===")
    for sub_name, sub_list in [("ALL (435)", pairs), ("add_only", add_only), ("mod_del", mod_del), ("<=510 BPE", le512), (">510 BPE", gt512)]:
        print(f"\n--- Subset: {sub_name} (n={len(sub_list)}) ---")
        for mname, md in models.items():
            r = eval_pair_subset(md, sub_list)
            ug = f" | U_win={r['U_win']:5.1f}% (dU={r['dU']:+.3f}) G_win={r['G_win']:5.1f}% (dG={r['dG']:+.3f})" if "U_win" in r else ""
            print(f"  {mname:34s} | PRank={r['P-Rank']:5.2f}% Tie={r['P-Tie']:5.2f}% | PC={r['P-C@0.5']:5.2f}% PR={r['P-R@0.5']:4.2f}% Net={r['P-Net']:+6.2f}% dZ={r['dLogit']:+.4f}{ug}")

    print("\n=== 2. STATISTICAL SIGNIFICANCE (10,000 PAIRED BOOTSTRAP + EXACT MCNEMAR) ===")
    comparisons = [
        ("H5_wade_1024x5_seed42", "B0_unixcoder_official_seed42"),
        ("H5_wade_1024x5_seed43", "B0_unixcoder_official_seed42"),
        ("H5_wade_1024x5_seed44", "B0_unixcoder_official_seed42"),
        ("H5_wade_1024x5_seed43", "B2_unixcoder_caclr_seed42"),
        ("H5_wade_1024x5_seed43", "A2_wade_512x1_seed42"),
        ("G1_gcb_wade_512x6_seed42", "B3_graphcodebert_official_seed42"),
        ("G1_gcb_wade_512x6_seed43", "B3_graphcodebert_official_seed42"),
        ("Q2_qwen15b_wade_causal_2048_seed42", "B0_unixcoder_official_seed42"),
        ("Q2_qwen15b_wade_causal_2048_seed42", "B2_unixcoder_caclr_seed42"),
        ("M1_unixcoder_1024_full_auxdiff_pair_seed42", "B0_unixcoder_official_seed42"),
        ("M1_unixcoder_1024_full_auxdiff_pair_seed42", "B2_unixcoder_caclr_seed42"),
        ("CAS_WADE_T1_V1_a035", "B0_unixcoder_official_seed42"),
        ("CAS_WADE_B0_V1_a015", "B0_unixcoder_official_seed42"),
    ]
    for a, b in comparisons:
        if a in models and b in models:
            st = paired_bootstrap_p_rank(models[a], models[b], pairs)
            print(f"  {a} vs {b}:")
            print(f"    dP-Rank = {st['d_PRank']:+.2f}% 95%CI=[{st['ci_PRank'][0]:+.2f}, {st['ci_PRank'][1]:+.2f}] McNemar p={st['p_mcnemar_PRank']:.2e} (wins {st['n10_n01'][0]} vs {st['n10_n01'][1]})")
            print(f"    dP-Net  = {st['d_PNet']:+.2f}% 95%CI=[{st['ci_PNet'][0]:+.2f}, {st['ci_PNet'][1]:+.2f}] boot p={st['p_boot_PNet']:.4f}")

    print("\n=== 3. TOP-0.5% FP AUDIT (f_fix SHARE & BENIGN LENGTH CORRELATION ON TEST_ALL) ===")
    with open(os.path.join(DATA_ROOT, "primevul_test.jsonl")) as f:
        test_rows = [json.loads(line) for line in f]
    y_map = {int(r["idx"]): int(r["target"]) for r in test_rows}
    fix_set = set(p["x_idx"] for p in pairs)
    ben_idxs = [int(r["idx"]) for r in test_rows if int(r["target"]) == 0]
    ben_lens = np.array([bpe_lens.get(i, 0) for i in ben_idxs], dtype=np.float64)
    for mname in ["B0_unixcoder_official_seed42", "B2_unixcoder_caclr_seed42", "T1_surf_1024x3_seed42", "CAS_WADE_B0_V1_a015", "CAS_WADE_T1_V1_a015", "CAS_WADE_T1_V1_a035", "H5_wade_1024x5_seed43"]:
        if mname not in models:
            continue
        mp = dict(zip(models[mname]["test_idx"].tolist(), models[mname]["test_logit"].tolist()))
        ben_sc = np.array([mp[i] for i in ben_idxs], dtype=np.float64)
        rho, _ = stats.spearmanr(ben_sc, ben_lens)
        k05 = max(1, int(len(ben_idxs) * 0.005))
        top_ben_pos = np.argsort(-ben_sc)[:k05]
        top_ben_ids = [ben_idxs[i] for i in top_ben_pos]
        n_fix_fp = sum(1 for i in top_ben_ids if i in fix_set)
        med_top_len = float(np.median(ben_lens[top_ben_pos]))
        print(f"  {mname:34s} | benign Spearman(score,len)={rho:+.4f} | Top-0.5% FPs={k05}: f_fix={n_fix_fp} ({100*n_fix_fp/k05:5.1f}%), med_BPE={med_top_len:.0f}")


if __name__ == "__main__":
    main()
