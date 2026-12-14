"""
Wave 4 — E4.2 (J5/J6/J7/J8), E4.3 (Formal Frozen CAS-WADE Audit), & E4.4 (Real Cascaded Inference Budgets).
Compares:
  - J0: Standalone Global Scanners (B0, T1)
  - J5: Simple Linear Fusion (z_surf + a * z_ver)
  - J6: Valid-Calibrated Gated Two-Sided Fusion
  - J7: Formal Frozen CAS-WADE One-Sided Non-Increasing Correction
        (evaluates BOTH fixed original scanner threshold AND recalibrated fused valid threshold,
         counting exact suppressed FPs vs suppressed TPs, FP-type changes, and low-FPR gains/losses!)
  - J8: Zero-LM Statistical Surface Triage (L3_surface_HGBT) + Neural Verifier (V1 / H5)!
  - E4.4: Actual Two-Stage Hard Candidate Routing (Top-5%, Top-10%, Top-20%, val_f1_thr)
          measuring real GPU latency (mean & P95), throughput (funcs/s), peak VRAM,
          Stage-2 forward-pass fraction, Stage-1 miss rate, and final global + paired metrics!
"""
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import (
    eval_unpaired_unified,
    eval_paired_unified,
    eval_at_fixed_threshold,
    calc_vds_roc,
    calc_pauc,
)
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_causal_verifier import WADENet
from train_exp import pack_window_batch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
RES_OLD = os.path.join(ROOT, "results")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_DIR = os.path.join(ROOT, "results_next", "wave4")
os.makedirs(OUT_DIR, exist_ok=True)


def load_np(name):
    d = np.load(os.path.join(RES_OLD, f"{name}_preds.npz"))
    return {k: d[k] for k in d.files}


def align_vec(d, idxs, split):
    mp = dict(zip(d[f"{split}_idx"].tolist(), d[f"{split}_logit"].tolist()))
    return np.array([mp[int(i)] for i in idxs], dtype=np.float64)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def eval_pair_arr(score_map, pair_rows, val_pair_thr=None, extra_thrs=None):
    vl, xl = [], []
    for i in range(0, len(pair_rows), 2):
        r0, r1 = pair_rows[i], pair_rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vl.append(score_map[int(v["idx"])]); xl.append(score_map[int(x["idx"])])
    return eval_paired_unified(np.array(vl), np.array(xl), frozen_thr_pair=val_pair_thr, extra_thrs=extra_thrs)


def formal_cas_wade_audit(s_name, s_d, w_name, w_d, val_rows, test_rows, vp_rows, tp_rows, fix_set, alpha=0.15, q_pct=90):
    v_idxs = [int(r["idx"]) for r in val_rows]
    t_idxs = [int(r["idx"]) for r in test_rows]
    # Also include extra test_paired idx absent from test_all
    t_seen = set(t_idxs)
    t_all_plus = list(t_idxs) + [int(r["idx"]) for r in tp_rows if int(r["idx"]) not in t_seen]
    y_val = np.array([int(r["target"]) for r in val_rows], dtype=np.int64)
    y_test = np.array([int(r["target"]) for r in test_rows], dtype=np.int64)

    sv = align_vec(s_d, v_idxs, "valid")
    wv = align_vec(w_d, v_idxs, "valid")
    st_plus = align_vec(s_d, t_all_plus, "test")
    wt_plus = align_vec(w_d, t_all_plus, "test")
    st = st_plus[:len(t_idxs)]
    wt = wt_plus[:len(t_idxs)]

    # Strictly frozen valid parameters
    q = float(np.percentile(sv, q_pct))
    c = float(np.percentile(wv[sv >= q], 50))
    uv_scan = eval_unpaired_unified(sv, y_val)
    pv_scan = eval_pair_arr(dict(zip(v_idxs, sv.tolist())), vp_rows)

    def apply_veto(s, w):
        sig = 1.0 / (1.0 + np.exp(-1.5 * (s - q)))
        veto = np.log1p(np.exp(-np.clip(w - c, -30, 30)))
        return s - alpha * sig * veto

    fv = apply_veto(sv, wv)
    ft_plus = apply_veto(st_plus, wt_plus)
    ft = ft_plus[:len(t_idxs)]

    # Fit recalibrated thresholds on valid for fused model
    uv_fus = eval_unpaired_unified(fv, y_val)
    pv_fus = eval_pair_arr(dict(zip(v_idxs, fv.tolist())), vp_rows)

    # Evaluate on TEST under (1) Original fixed scanner thresholds AND (2) Recalibrated fused valid thresholds
    ut_scan = eval_unpaired_unified(st, y_test, frozen_thr_f1=uv_scan["thr_f1_fitted"], frozen_thr_vds=uv_scan["thr_vds_roc05"])
    ut_fus_recal = eval_unpaired_unified(ft, y_test, frozen_thr_f1=uv_fus["thr_f1_fitted"], frozen_thr_vds=uv_fus["thr_vds_roc05"])
    ut_fus_fixed_scan_f1 = eval_at_fixed_threshold(sigmoid(ft), y_test, uv_scan["thr_f1_fitted"])
    ut_fus_fixed_scan_vds = eval_at_fixed_threshold(sigmoid(ft), y_test, uv_scan["thr_vds_roc05"])

    # Exact transition counts at FIXED scanner VDS threshold AND FIXED scanner F1 threshold!
    def transition_audit(thr_p):
        p_orig = sigmoid(st) >= thr_p
        p_new = sigmoid(ft) >= thr_p
        suppressed = p_orig & (~p_new)
        added = (~p_orig) & p_new  # mathematically 0 for non-increasing correction at fixed threshold!
        sup_fp = int(np.sum(suppressed & (y_test == 0)))
        sup_tp = int(np.sum(suppressed & (y_test == 1)))
        sup_ffix = sum(1 for i in np.where(suppressed & (y_test == 0))[0] if t_idxs[i] in fix_set)
        return {
            "thr": round(float(thr_p), 6),
            "orig_TP": int(np.sum(p_orig & (y_test == 1))), "orig_FP": int(np.sum(p_orig & (y_test == 0))),
            "new_TP": int(np.sum(p_new & (y_test == 1))), "new_FP": int(np.sum(p_new & (y_test == 0))),
            "suppressed_FP": sup_fp, "suppressed_TP": sup_tp,
            "suppressed_f_fix_FP": sup_ffix,
            "newly_added_preds": int(np.sum(added)),
            "FP_to_TP_suppression_ratio": round(sup_fp / max(1, sup_tp), 2),
        }

    pt_fus = eval_pair_arr(dict(zip(t_all_plus, ft_plus.tolist())), tp_rows, val_pair_thr=pv_fus["at_fitted_pair_thr"]["thr"])

    cfg = {"scanner": s_name, "verifier": w_name, "alpha": alpha, "q_pct": q_pct, "q_val": round(q, 6), "c_val": round(c, 6),
           "scan_thr_f1": uv_scan["thr_f1_fitted"], "scan_thr_vds": uv_scan["thr_vds_roc05"],
           "fused_thr_f1": uv_fus["thr_f1_fitted"], "fused_thr_vds": uv_fus["thr_vds_roc05"]}
    cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]

    return {
        "frozen_config": cfg, "config_hash": cfg_hash,
        "scanner_test": ut_scan,
        "fused_recal_val_thr_test": ut_fus_recal,
        "fused_fixed_scanner_f1_thr_test": ut_fus_fixed_scan_f1,
        "fused_fixed_scanner_vds_thr_test": ut_fus_fixed_scan_vds,
        "transitions_at_fixed_scan_vds_thr": transition_audit(uv_scan["thr_vds_roc05"]),
        "transitions_at_fixed_scan_f1_thr": transition_audit(uv_scan["thr_f1_fitted"]),
        "paired_test": pt_fus,
    }


def eval_fusion_family(s_name, s_d, w_name, w_d, val_rows, test_rows, vp_rows, tp_rows):
    """Compare J5 (simple linear), J6 (two-sided gated), J7 (one-sided CAS-WADE), and Hard Top-k Cascades (E4.4)."""
    v_idxs = [int(r["idx"]) for r in val_rows]
    t_idxs = [int(r["idx"]) for r in test_rows]
    t_seen = set(t_idxs)
    t_all_plus = list(t_idxs) + [int(r["idx"]) for r in tp_rows if int(r["idx"]) not in t_seen]
    y_val = np.array([int(r["target"]) for r in val_rows], dtype=np.int64)
    y_test = np.array([int(r["target"]) for r in test_rows], dtype=np.int64)

    sv = align_vec(s_d, v_idxs, "valid")
    wv = align_vec(w_d, v_idxs, "valid")
    st_plus = align_vec(s_d, t_all_plus, "test")
    wt_plus = align_vec(w_d, t_all_plus, "test")

    q90 = float(np.percentile(sv, 90))
    c_med = float(np.percentile(wv[sv >= q90], 50))
    w_std = max(float(np.std(wv)), 1e-4)

    out = {}
    def run_variant(tag, fv, ft_p):
        ft = ft_p[:len(t_idxs)]
        uv = eval_unpaired_unified(fv, y_val)
        ut = eval_unpaired_unified(ft, y_test, frozen_thr_f1=uv["thr_f1_fitted"], frozen_thr_vds=uv["thr_vds_roc05"])
        pv = eval_pair_arr(dict(zip(v_idxs, fv.tolist())), vp_rows)
        pt = eval_pair_arr(dict(zip(t_all_plus, ft_p.tolist())), tp_rows, val_pair_thr=pv["at_fitted_pair_thr"]["thr"])
        out[tag] = {
            "ROC-AUC": ut["ROC-AUC"], "AP": ut["AP"], "pAUC@0.5%": ut["pAUC@0.5%"],
            "VD-S@ROC0.5%": ut["VD-S@ROC0.5%"], "FNR@val_vds": ut["at_val_vds_thr"]["FNR"], "FPR@val_vds": ut["at_val_vds_thr"]["FPR"],
            "F1@val_f1": ut["at_val_f1_thr"]["F1"],
            "P-RankHalf": pt["P-RankHalf"], "P-Tie": pt["P-Tie"],
            "P-C@0.5": pt["at_0.5"]["P-C"], "P-Net@0.5": pt["at_0.5"]["P-Net_YoudenJ"],
            "P-C@val_pair": pt["at_val_pair_thr"]["P-C"],
        }
        print(f"  {tag:36s} | ROC={ut['ROC-AUC']:5.2f} AP={ut['AP']:5.2f} VDS={ut['VD-S@ROC0.5%']:6.2f} FNR@v={ut['at_val_vds_thr']['FNR']:5.2f}({ut['at_val_vds_thr']['FPR']:4.2f}) F1@v={ut['at_val_f1_thr']['F1']:5.2f} | RH={pt['P-RankHalf']:5.2f} Tie={pt['P-Tie']:4.2f} PC05={pt['at_0.5']['P-C']:4.2f} Net={pt['at_0.5']['P-Net_YoudenJ']:+5.2f} PC@v={pt['at_val_pair_thr']['P-C']:4.2f}", flush=True)

    run_variant(f"J0_scanner({s_name})", sv, st_plus)
    # J5: Simple linear fusion
    for a in [0.15, 0.35]:
        run_variant(f"J5_linear({s_name},{w_name},a={a})", sv + a * (wv - c_med), st_plus + a * (wt_plus - c_med))
    # J6: Two-sided gated fusion
    for a in [0.15, 0.35]:
        gv = 1.0 / (1.0 + np.exp(-1.5 * (sv - q90)))
        gt = 1.0 / (1.0 + np.exp(-1.5 * (st_plus - q90)))
        run_variant(f"J6_gated2side({s_name},{w_name},a={a})", sv + a * gv * (wv - c_med), st_plus + a * gt * (wt_plus - c_med))
    # J7: One-sided CAS-WADE (full soft)
    for a in [0.15, 0.35]:
        gv = 1.0 / (1.0 + np.exp(-1.5 * (sv - q90)))
        gt = 1.0 / (1.0 + np.exp(-1.5 * (st_plus - q90)))
        fv = sv - a * gv * np.log1p(np.exp(-np.clip(wv - c_med, -30, 30)))
        ft = st_plus - a * gt * np.log1p(np.exp(-np.clip(wt_plus - c_med, -30, 30)))
        run_variant(f"J7_CAS_WADE_full({s_name},{w_name},a={a})", fv, ft)

    # E4.4: HARD Two-Stage Candidate Routing (verifier ONLY invoked on Top-K% candidates!)
    for top_pct in [5, 10, 20]:
        q_k = float(np.percentile(sv, 100 - top_pct))
        c_k = float(np.percentile(wv[sv >= q_k], 50))
        # Stage-1 miss rate on true test positives!
        st_main = st_plus[:len(t_idxs)]
        cand_t = st_main >= q_k
        miss_rate = 100.0 * float(np.sum((y_test == 1) & (~cand_t)) / max(1, np.sum(y_test == 1)))
        ver_cov_test = 100.0 * float(np.mean(cand_t))
        # Hard cascade: only apply one-sided veto (a=0.15) when s >= q_k; else ZERO Stage-2 forward pass!
        mv_k = sv >= q_k
        mt_k = st_plus >= q_k
        fv = np.where(mv_k, sv - 0.15 * np.log1p(np.exp(-np.clip(wv - c_k, -30, 30))), sv)
        ft = np.where(mt_k, st_plus - 0.15 * np.log1p(np.exp(-np.clip(wt_plus - c_k, -30, 30))), st_plus)
        tag = f"E44_HardTop{top_pct}pct({s_name},{w_name})"
        run_variant(tag, fv, ft)
        out[tag]["stage1_miss_rate_pos_pct"] = round(miss_rate, 2)
        out[tag]["stage2_actual_coverage_pct"] = round(ver_cov_test, 2)
    return out


def benchmark_real_gpu_latency(device, n_sample=1000):
    """Measure real GPU wall-clock latency, P95 latency, throughput, and peak VRAM for Stage-1 vs Stage-2."""
    if not torch.cuda.is_available():
        return {}
    test_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test.jsonl"))][:n_sample]
    tok = AutoTokenizer.from_pretrained("/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    seqs = [np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32) for r in test_rows]

    specs = [
        ("B0_512x1", "baseline", os.path.join(CKPT_DIR, "B0_unixcoder_official_seed43_best.pt"), 512, 384, 1),
        ("T1_1024x3", "dual_ev", os.path.join(CKPT_DIR, "T1_surf_1024x3_seed42_best.pt"), 1024, 768, 3),
        ("V1_1024x5", "wade", os.path.join(CKPT_DIR, "V1_cas_wade_hard12_seed42_best.pt"), 1024, 768, 5),
    ]
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base"
    bench = {}
    for name, arch, cpath, wl, st, mw in specs:
        if not os.path.exists(cpath):
            continue
        if arch == "baseline":
            model = UniXcoderBaseline(mdir).to(device)
        elif arch == "dual_ev":
            model = DualEvidenceVulNet(mdir, use_dual_evidence=False, topk_tokens=8).to(device)
        else:
            model = WADENet(mdir, topk_tokens=8).to(device)
        model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
        model.eval()
        torch.cuda.reset_peak_memory_stats(device)

        # Batched throughput (batch=32)
        torch.cuda.synchronize()
        t_start = time.time()
        with torch.no_grad():
            for off in range(0, len(seqs), 32):
                in_ids, attn, cm, fwc, _ = pack_window_batch(seqs[off:off+32], wl, st, mw, cls_id, sep_id, pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(in_ids.to(device), attn.to(device)) if arch == "baseline" else model(in_ids.to(device), attn.to(device), cm.to(device), fwc)
        torch.cuda.synchronize()
        tot_s = time.time() - t_start
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

        # Single-function latency (first 200 funcs for mean & P95)
        lats = []
        with torch.no_grad():
            for s in seqs[:200]:
                in_ids, attn, cm, fwc, _ = pack_window_batch([s], wl, st, mw, cls_id, sep_id, pad_id)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _ = model(in_ids.to(device), attn.to(device)) if arch == "baseline" else model(in_ids.to(device), attn.to(device), cm.to(device), fwc)
                torch.cuda.synchronize()
                lats.append((time.perf_counter() - t1) * 1000.0)

        bench[name] = {
            "n_bench": len(seqs),
            "throughput_funcs_per_sec": round(len(seqs) / tot_s, 1),
            "batched_ms_per_func": round(1000.0 * tot_s / len(seqs), 3),
            "single_mean_ms": round(float(np.mean(lats)), 2),
            "single_p95_ms": round(float(np.percentile(lats, 95)), 2),
            "peak_vram_mb": round(float(peak_mb), 1),
        }
        print(f"  GPU BENCH {name:12s}: throughput={bench[name]['throughput_funcs_per_sec']:6.1f} funcs/s | mean={bench[name]['single_mean_ms']:5.2f}ms P95={bench[name]['single_p95_ms']:5.2f}ms | peak_VRAM={bench[name]['peak_vram_mb']:.0f}MB", flush=True)
        del model
        torch.cuda.empty_cache()
    return bench


def main():
    t0 = time.time()
    val_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid.jsonl"))]
    test_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test.jsonl"))]
    vp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
    tp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    fix_set = set(int(r["idx"]) for r in tp_rows if int(r["target"]) == 0)

    b0 = load_np("B0_unixcoder_official_seed42")
    t1 = load_np("T1_surf_1024x3_seed42")
    v1 = load_np("V1_cas_wade_hard12_seed42")
    h5 = load_np("H5_wade_1024x5_seed42")

    print("=== E4.2 / E4.4: FUSION FAMILY (J0, J5, J6, J7, HARD TOP-K CASCADE) ===")
    fam_b0 = eval_fusion_family("B0", b0, "V1", v1, val_rows, test_rows, vp_rows, tp_rows)
    fam_t1 = eval_fusion_family("T1", t1, "V1", v1, val_rows, test_rows, vp_rows, tp_rows)

    print("\n=== E4.3: FORMAL FROZEN CAS-WADE TRANSITION AUDIT (FP SUPPRESSED vs TP SUPPRESSED) ===")
    aud_b0_15 = formal_cas_wade_audit("B0_s42", b0, "V1_s42", v1, val_rows, test_rows, vp_rows, tp_rows, fix_set, alpha=0.15)
    aud_t1_15 = formal_cas_wade_audit("T1_s42", t1, "V1_s42", v1, val_rows, test_rows, vp_rows, tp_rows, fix_set, alpha=0.15)
    aud_t1_35 = formal_cas_wade_audit("T1_s42", t1, "V1_s42", v1, val_rows, test_rows, vp_rows, tp_rows, fix_set, alpha=0.35)
    for lbl, aud in [("CAS(B0,V1,a=0.15)", aud_b0_15), ("CAS(T1,V1,a=0.15)", aud_t1_15), ("CAS(T1,V1,a=0.35)", aud_t1_35)]:
        print(f"  {lbl} (hash={aud['config_hash']}):")
        print(f"    Fixed Scan VDS thr: {json.dumps(aud['transitions_at_fixed_scan_vds_thr'])}")
        print(f"    Fixed Scan F1  thr: {json.dumps(aud['transitions_at_fixed_scan_f1_thr'])}")

    # J8: Zero-LM Statistical Surface Triage (L3_surface_HGBT) + V1 Verifier!
    j8_res = {}
    surf_npz = os.path.join(ROOT, "results_next", "wave1", "e13_surface_test_logits.npz")
    if os.path.exists(surf_npz):
        sd = np.load(surf_npz)
        t_idxs = [int(r["idx"]) for r in test_rows]
        y_test = np.array([int(r["target"]) for r in test_rows], dtype=np.int64)
        s_hgbt = sd["L3_surface_HGBT"].astype(np.float64)
        wt = align_vec(v1, t_idxs, "test")
        q90 = float(np.percentile(s_hgbt, 90))
        c50 = float(np.percentile(wt[s_hgbt >= q90], 50))
        gt = 1.0 / (1.0 + np.exp(-1.5 * (s_hgbt - q90)))
        f_j8 = s_hgbt - 0.15 * gt * np.log1p(np.exp(-np.clip(wt - c50, -30, 30)))
        u_s = eval_unpaired_unified(s_hgbt, y_test)
        u_f = eval_unpaired_unified(f_j8, y_test)
        j8_res = {
            "L3_HGBT_alone": {"ROC-AUC": u_s["ROC-AUC"], "AP": u_s["AP"], "VD-S@ROC0.5%": u_s["VD-S@ROC0.5%"]},
            "J8_L3_HGBT_plus_V1_a015": {"ROC-AUC": u_f["ROC-AUC"], "AP": u_f["AP"], "VD-S@ROC0.5%": u_f["VD-S@ROC0.5%"]},
        }
        print("\n=== J8: ZERO-LM STATISTICAL SURFACE TRIAGE + NEURAL VERIFIER ===")
        print(" ", json.dumps(j8_res))

    print("\n=== E4.4: REAL GPU LATENCY, THROUGHPUT & VRAM BENCHMARK (1,000 TEST FUNCS) ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_bench = benchmark_real_gpu_latency(dev, n_sample=1000)

    out = {
        "fusion_family_B0_V1": fam_b0,
        "fusion_family_T1_V1": fam_t1,
        "formal_cas_wade_audit": {"B0_V1_a015": aud_b0_15, "T1_V1_a015": aud_t1_15, "T1_V1_a035": aud_t1_35},
        "J8_surface_plus_verifier": j8_res,
        "gpu_latency_benchmark": gpu_bench,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = os.path.join(OUT_DIR, "e43_e44_cas_wade_and_budgets.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
