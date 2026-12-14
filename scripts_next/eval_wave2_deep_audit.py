#!/usr/bin/env python3
"""
Post-Wave-2 Deep Audit:
1. Stratifies ALL completed Wave 2 & Wave 4 models on PrimeVul test_paired by:
   - ALL (435), STRICT_CLEAN (343), BV512 (134), d_bpe > 5 (328), |d_bpe| <= 5 (72), d_bpe < -5 (35), add_only (165), guard_auto (129)
   - Global length-matched 20-bin ROC-AUC & partial length correlation!
2. Evaluates saved Wave 2B checkpoints (C3 plain BCE, C5 plain BCE+Rank, C6 hazard-only, C8 WADE true-diff, C9 WADE rand-diff, C10 WADE shuf-diff) on:
   - E2.2b Pure-C Zero-__typeof__ Semantic Controls (P1 neutral comments, P2 ANSI-C do-while)
   - E6.1b CleanVul-Score4 Strictly Disjoint Confirmatory Benchmark (n=1,615, 810 commits, 307 post-2023)
   - Phase 5 Token/Line Localization + Occlusion Faithfulness (C6, C8, C9, C10)
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_ROOT = os.path.join(ROOT, "data")
W2_DIR = os.path.join(ROOT, "results_next", "wave2")
CKPT_NEXT = os.path.join(ROOT, "checkpoints_next")
OUT_P = os.path.join(ROOT, "results_next", "wave2", "wave2_deep_audit.json")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts_next"))

from unified_metrics import TIE_TOL, eval_paired_unified, eval_unpaired_unified
from train_controlled_factorial import PlainMultiWindowClassifier
from train_causal_verifier import WADENet
from train_exp import pack_window_batch
from e22b_pure_c_controls import make_comment_matched, make_pure_c_dowhile_matched, score_texts_encoder
from e61b_cleanvul_confirmatory import eval_strata, score_encoder_pairs
from e5_localization_baselines_and_faithfulness import eval_wade_model_all_signals, eval_occlusion_faithfulness


def main():
    t0 = time.time()
    device = torch.device("cuda")
    mdir_ux = "/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base"
    tok_ux = AutoTokenizer.from_pretrained(mdir_ux)

    df = pd.read_csv(os.path.join(ROOT, "results_next", "wave1", "e11_per_pair_predictions.csv"))
    e63 = json.load(open(os.path.join(ROOT, "results_next", "wave5", "e63_clustered_stats_and_clone_audit.json")))
    # Reconstruct strict_clean mask (use train_all overlap from e11/e63 or compute quickly via test_paired)
    bv512 = ((df["v_bpe"] <= 510) & (df["x_bpe"] <= 510)).values
    m_pos = (df["d_bpe"] > 5).values
    m_same = (df["d_bpe"].abs() <= 5).values
    m_neg = (df["d_bpe"] < -5).values
    m_add = (df["patch_type"] == "add_only").values
    m_grd = (df["is_guard_intro_auto"] == True).values

    # Global test_all length bins for within-length-bin ROC-AUC
    test_all = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test.jsonl"))]
    y_all = np.array([int(r["target"]) for r in test_all], dtype=np.int64)
    lens_all = np.array([len(r["func"]) for r in test_all], dtype=np.float64)
    bins = pd.qcut(lens_all, q=20, labels=False, duplicates="drop")
    from sklearn.metrics import roc_auc_score
    from scipy.stats import spearmanr

    strat_summary = {}
    print("=== PART 1: WAVE 2/4 FULL STRATIFICATION (ALL MODELS IN results_next/wave2) ===", flush=True)
    for fn in sorted(os.listdir(W2_DIR)):
        if not fn.endswith("_preds.npz"):
            continue
        name = fn[:-10]
        d = np.load(os.path.join(W2_DIR, fn))
        tk = "test_logit" if "test_logit" in d else "test_logits"
        tmap = {int(i): float(z) for i, z in zip(d["test_idx"], d[tk])}
        zv = np.array([tmap[int(i)] for i in df["v_idx"]])
        zx = np.array([tmap[int(i)] for i in df["x_idx"]])
        dz = zv - zx

        def rh(m):
            sub = dz[m]
            return round(100.0 * float(np.mean(sub > TIE_TOL) + 0.5 * np.mean(np.abs(sub) <= TIE_TOL)), 2) if len(sub) else 0.0

        # Global metrics + within-length-bin ROC-AUC + spearman(logit, len)
        lg_all = np.array([tmap[int(r["idx"])] for r in test_all], dtype=np.float64)
        bin_aucs = []
        for b in np.unique(bins):
            bm = (bins == b)
            if y_all[bm].sum() > 0 and (y_all[bm] == 0).sum() > 0:
                bin_aucs.append(roc_auc_score(y_all[bm], lg_all[bm]))
        wlen_auc = round(100.0 * float(np.mean(bin_aucs)), 2)
        sp_r = round(float(spearmanr(lg_all, lens_all).statistic), 4)
        p_all = eval_paired_unified(zv, zx)

        strat_summary[name] = {
            "ROC_AUC": round(100.0 * float(roc_auc_score(y_all, lg_all)), 2),
            "within_len_bin_ROC": wlen_auc,
            "spearman_len": sp_r,
            "ALL_PRankHalf": p_all["P-RankHalf"],
            "PTie": p_all["P-Tie"],
            "PC05": p_all["at_0.5"]["P-C"],
            "PNet05": p_all["at_0.5"]["P-Net_YoudenJ"],
            "BV512": rh(bv512),
            "d_gt5": rh(m_pos),
            "d_same": rh(m_same),
            "d_lt_neg5": rh(m_neg),
            "add_only": rh(m_add),
            "guard_auto": rh(m_grd),
        }
        s = strat_summary[name]
        print(
            f"  {name:38s} | ROC={s['ROC_AUC']:5.2f} (wLen={s['within_len_bin_ROC']:5.2f} rLen={s['spearman_len']:+.3f}) | "
            f"RH={s['ALL_PRankHalf']:5.2f} Net={s['PNet05']:+5.2f} | BV={s['BV512']:5.1f} | d>5={s['d_gt5']:5.1f} same={s['d_same']:5.1f} d<-5={s['d_lt_neg5']:5.1f}",
            flush=True,
        )

    # Part 2: Evaluate saved Wave 2B checkpoints on E2.2b (Pure-C), E6.1b (CleanVul 1,615), and Phase 5 (Loc + Occlusion)
    e22 = json.load(open(os.path.join(ROOT, "results_next", "wave3", "e22_semantic_interventions.json")))
    meta22 = e22["verified_cases_meta"]
    pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    idx_to_func = {int(r["idx"]): r["func"] for r in pair_rows}
    A_list, B_list, P1_list, P2_list, p2_ok = [], [], [], [], []
    for m in meta22:
        fa, fb = idx_to_func[m["v_idx"]], idx_to_func[m["x_idx"]]
        d_bpe = max(0, int(m["d_bpe_orig"]))
        p1 = make_comment_matched(fa, d_bpe, tok_ux)
        p2 = make_pure_c_dowhile_matched(fa, d_bpe, tok_ux)
        A_list.append(fa); B_list.append(fb); P1_list.append(p1); P2_list.append(p2)
        p2_ok.append(len(tok_ux.encode(p2, add_special_tokens=False)) > len(tok_ux.encode(fa, add_special_tokens=False)) + 5)
    p2_ok = np.array(p2_ok, dtype=bool)

    cv_jsonl = os.path.join(DATA_ROOT, "external", "cleanvul", "cleanvul_score4_cpp_strict_disjoint.jsonl")
    cv_kept = [json.loads(l) for l in open(cv_jsonl)] if os.path.exists(cv_jsonl) else []

    ckpt_specs = [
        ("C3_paired_1024x5_plain_bce_seed42", "plain", False),
        ("C5_paired_1024x5_plain_rank_seed42", "plain", False),
        ("C6_paired_1024x5_haz_rank_seed42", "hazard_only", True),
        ("C8_paired_1024x5_wade_truediff_seed42", "dual_ev", False),
        ("C9_paired_1024x5_wade_randdiff_seed42", "dual_ev", False),
        ("C10_paired_1024x5_wade_shufdiff_seed42", "dual_ev", False),
    ]
    e22b_w2, cleanvul_w2, loc_w2, faith_w2 = {}, {}, {}, {}

    print("\n=== PART 2: WAVE 2B CHECKPOINTS ON E2.2b (PURE-C), E6.1b (CLEANVUL 1,615), AND PHASE 5 ===", flush=True)
    for cname, htype, nog in ckpt_specs:
        cpath = os.path.join(CKPT_NEXT, f"{cname}_best.pt")
        if not os.path.exists(cpath):
            print(f"  [SKIP missing] {cpath}", flush=True)
            continue
        if htype == "plain":
            model = PlainMultiWindowClassifier(mdir_ux, two_head=False).to(device)
        else:
            model = WADENet(mdir_ux, topk_tokens=8, no_guard=nog).to(device)
        model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
        model.eval()

        # Val logit std for normalization
        pnpz = os.path.join(W2_DIR, f"{cname}_preds.npz")
        v_std = 1.0
        val_thr = 0.0
        if os.path.exists(pnpz):
            pdz = np.load(pnpz)
            vk = "valid_logit" if "valid_logit" in pdz else "valid_logits"
            v_std = max(float(np.std(pdz[vk])), 1e-4)
            vmap = {int(i): float(z) for i, z in zip(pdz["valid_idx"], pdz[vk])}
            vp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
            vv = np.array([vmap[int(vp_rows[i]["idx"])] if int(vp_rows[i]["target"]) == 1 else vmap[int(vp_rows[i+1]["idx"])] for i in range(0, len(vp_rows), 2)])
            vx = np.array([vmap[int(vp_rows[i+1]["idx"])] if int(vp_rows[i]["target"]) == 1 else vmap[int(vp_rows[i]["idx"])] for i in range(0, len(vp_rows), 2)])
            val_thr = eval_paired_unified(vv, vx)["at_fitted_pair_thr"]["thr"]

        # E2.2b Pure-C
        za = score_texts_encoder(model, tok_ux, A_list, 1024, 768, 5, device, is_b0=False)
        zb = score_texts_encoder(model, tok_ux, B_list, 1024, 768, 5, device, is_b0=False)
        zp1 = score_texts_encoder(model, tok_ux, P1_list, 1024, 768, 5, device, is_b0=False)
        zp2 = score_texts_encoder(model, tok_ux, P2_list, 1024, 768, 5, device, is_b0=False)
        e22b_w2[cname] = {
            "orig_AB_acc": round(100.0 * float(np.mean(za > zb)), 2),
            "orig_AB_dZ_std": round(float(np.mean((za - zb) / v_std)), 4),
            "P1_cmt_drift_std": round(float(np.mean((za - zp1) / v_std)), 4),
            "P1_cmt_A_gt_P1_pct": round(100.0 * float(np.mean(za > zp1)), 2),
            "P1_gt_B_acc": round(100.0 * float(np.mean(zp1 > zb)), 2),
            "P2_do_drift_std": round(float(np.mean((za[p2_ok] - zp2[p2_ok]) / v_std)), 4),
            "P2_gt_B_acc": round(100.0 * float(np.mean(zp2[p2_ok] > zb[p2_ok])), 2),
        }
        print(f"  [E2.2b] {cname:38s} | AB={e22b_w2[cname]['orig_AB_acc']:5.1f} | P1_drift={e22b_w2[cname]['P1_cmt_drift_std']:+.3f} P1>B={e22b_w2[cname]['P1_gt_B_acc']:5.1f} | P2_drift={e22b_w2[cname]['P2_do_drift_std']:+.3f} P2>B={e22b_w2[cname]['P2_gt_B_acc']:5.1f}", flush=True)

        # E6.1b CleanVul 1,615
        if cv_kept:
            zv, zx = score_encoder_pairs(model, tok_ux, cv_kept, 1024, 768, 5, device, is_b0=False)
            cvr = eval_strata(zv, zx, cv_kept, val_thr=val_thr)
            cleanvul_w2[cname] = cvr
            a = cvr["all"]
            print(f"  [E6.1b] {cname:38s} | ALL={a['PRankHalf']:5.2f}% [{a['CI95_commit'][0]:5.2f},{a['CI95_commit'][1]:5.2f}] Net05={a['PNet05']:+5.2f} | post23={cvr['post2023']['PRankHalf']:5.1f} | d>5={cvr['d_bpe_gt5']['PRankHalf']:5.1f} same={cvr['d_bpe_same']['PRankHalf']:5.1f} d<-5={cvr['d_bpe_lt_neg5']['PRankHalf']:5.1f}", flush=True)

        del model
        torch.cuda.empty_cache()

        # Phase 5 Localization & Faithfulness for C6, C8, C9, C10
        if htype in ("hazard_only", "dual_ev"):
            lr = eval_wade_model_all_signals(cname, cpath, mdir_ux, 1024, 768, 5, pair_rows, device, no_guard=nog)
            loc_w2[cname] = lr
            gstr = f"TokGrd={lr['tok_guard']['AUROC']:5.2f} LineGrd={lr['line_guard']['AUROC']:5.2f}" if lr["tok_guard"] else "no_guard"
            print(f"  [Loc  ] {cname:38s} | TokHaz={lr['tok_hazard']['AUROC']:5.2f} LineHaz={lr['line_hazard']['AUROC']:5.2f} | {gstr}", flush=True)
            if htype == "dual_ev":
                fr = eval_occlusion_faithfulness(cpath, mdir_ux, 1024, 768, 5, pair_rows, device, n_pairs=120)
                faith_w2[cname] = fr
                print(f"  [Faith] {cname:38s} | GrdTop10_dZ={fr['f_fix_mask_top10pct_guard_mean_dZ']:+.3f} (vsRnd {fr['f_fix_mask_10pct_random_mean_dZ']:+.3f}, win={fr['f_fix_top_guard_raises_risk_more_than_rand_pct']}%) | HazTop10_dZ={fr['f_vul_mask_top10pct_hazard_mean_dZ']:+.3f} (win={fr['f_vul_top_hazard_lowers_risk_more_than_rand_pct']}%)", flush=True)

    out = {
        "wave2_stratification": strat_summary,
        "wave2b_e22b_pure_c": e22b_w2,
        "wave2b_e61b_cleanvul": cleanvul_w2,
        "wave2b_phase5_localization": loc_w2,
        "wave2b_phase5_faithfulness": faith_w2,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(OUT_P, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {OUT_P} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
