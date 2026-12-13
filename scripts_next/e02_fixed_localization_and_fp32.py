"""
E0.2 & E0.3 Audit Script:
1. Exact Fixed Token Localization (reusing exact slice_windows_exact offsets + untruncated-first diff)
   compared side-by-side against Legacy buggy localization (results/token_localization_test.json).
   Also isolates (a) window-offset fix alone (ins_hw=2) vs (b) window-offset + train-aligned ins_hw=6.
2. Audits truncation-before-diff artifacts in train/valid/test paired splits.
3. BF16 vs FP32 precision control on test_paired to verify whether BF16 inflates P-Tie.
"""
import difflib
import json
import math
import os
import sys
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import (
    slice_windows_exact,
    aggregate_window_token_scores,
    compute_untruncated_diff_spans,
    eval_paired_unified,
)
from train_causal_verifier import WADENet
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_exp import pack_window_batch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
OUT_DIR = os.path.join(ROOT, "results_next", "audit")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
RES_OLD = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)


def spans_to_mask(L, spans):
    m = np.zeros(L, dtype=np.int32)
    for a, b in spans:
        lo, hi = max(0, a), min(L, b)
        if hi > lo:
            m[lo:hi] = 1
    return m


def audit_truncation_before_diff(tok):
    report = {}
    for sp in ["train", "valid", "test"]:
        rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, f"primevul_{sp}_paired.jsonl"))]
        n_gt4096 = 0
        n_tail_artifact = 0
        n_missed_edits = 0
        for i in range(0, len(rows), 2):
            r0, r1 = rows[i], rows[i + 1]
            v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
            vt_full = tok.encode(v["func"], add_special_tokens=False)
            xt_full = tok.encode(x["func"], add_special_tokens=False)
            if len(vt_full) > 4096 or len(xt_full) > 4096:
                n_gt4096 += 1
                vd_f, vi_f, xa_f = compute_untruncated_diff_spans(vt_full, xt_full, ins_half_width=6)
                vd_t, vi_t, xa_t = compute_untruncated_diff_spans(vt_full[:4096], xt_full[:4096], ins_half_width=6)
                # Check if edits exist strictly beyond 4096
                if any(b > 4096 for _, b in vd_f + vi_f + xa_f):
                    n_missed_edits += 1
                # Check if truncating before diff created spurious diff tokens in [0..4096)
                m_f = spans_to_mask(min(4096, len(vt_full)), vd_f)
                m_t = spans_to_mask(min(4096, len(vt_full)), vd_t)
                mx_f = spans_to_mask(min(4096, len(xt_full)), xa_f)
                mx_t = spans_to_mask(min(4096, len(xt_full)), xa_t)
                if not (np.array_equal(m_f, m_t) and np.array_equal(mx_f, mx_t)):
                    n_tail_artifact += 1
        report[sp] = {
            "n_pairs": len(rows) // 2,
            "n_gt4096_either": n_gt4096,
            "n_with_edits_beyond_4096": n_missed_edits,
            "n_with_trunc_before_diff_mismatch_in_4096": n_tail_artifact,
        }
    return report


@torch.no_grad()
def score_tokens_exact(model, seq_full, win_len, stride, max_windows, cls_id, sep_id, pad_id, device):
    seq_np = np.asarray(seq_full, dtype=np.int32)
    ws = slice_windows_exact(seq_np, win_len, stride, max_windows, cls_id, sep_id)
    win_meta = [(w[1], w[2]) for w in ws]
    in_ids, attn, cm, fwc, _ = pack_window_batch([seq_np], win_len, stride, max_windows, cls_id, sep_id, pad_id)
    assert len(ws) == in_ids.size(0), f"Window count mismatch: {len(ws)} vs {in_ids.size(0)}"
    in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(in_ids, attn, cm, fwc, return_token_logits=True)
    hl = out["haz_logits"].float().cpu().numpy()
    gl = out["grd_logits"].float().cpu().numpy()
    h_avg, h_cov, h_cov_len = aggregate_window_token_scores(hl, win_meta, len(seq_full))
    g_avg, g_cov, g_cov_len = aggregate_window_token_scores(gl, win_meta, len(seq_full))
    return h_avg, g_avg, h_cov_len, len(ws)


def eval_localization_fixed(tag, device):
    jpath = os.path.join(RES_OLD, f"{tag}.json")
    cpath = os.path.join(CKPT_DIR, f"{tag}_best.pt")
    if not os.path.exists(cpath):
        return None
    with open(jpath) as f:
        meta = json.load(f)
    ma = meta["args"]
    tok = AutoTokenizer.from_pretrained(ma["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    model = WADENet(ma["model_dir"], topk_tokens=ma.get("topk_tokens", 8)).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    results_by_hw = {}
    # Cache token scores once per function for both ins_hw=2 and ins_hw=6
    cached_pairs = []
    n_multiwin_affected = 0
    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vt_full = tok.encode(v["func"], add_special_tokens=False)
        xt_full = tok.encode(x["func"], add_special_tokens=False)
        hv, _, cov_v, wv = score_tokens_exact(model, vt_full, ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id, device)
        _, gx, cov_x, wx = score_tokens_exact(model, xt_full, ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id, device)
        if wv > 1 or wx > 1:
            n_multiwin_affected += 1
        vl = [ln.strip() for ln in v["func"].splitlines() if ln.strip()]
        xl = [ln.strip() for ln in x["func"].splitlines() if ln.strip()]
        sm_l = difflib.SequenceMatcher(None, vl, xl)
        n_del = sum(i2 - i1 for t, i1, i2, j1, j2 in sm_l.get_opcodes() if t in ("delete", "replace"))
        cached_pairs.append((vt_full, xt_full, hv, gx, cov_v, cov_x, wv, wx, n_del == 0))

    for ins_hw in [2, 6]:
        haz_aucs, haz_aps, haz_r5, haz_r10 = [], [], [], []
        grd_aucs, grd_aps, grd_r5, grd_r10 = [], [], [], []
        grd_add_aucs, grd_add_r10 = [], []
        mw_grd_aucs, sw_grd_aucs = [], []
        for vt_full, xt_full, hv, gx, cov_v, cov_x, wv, wx, is_add in cached_pairs:
            vd, vi, xa = compute_untruncated_diff_spans(vt_full, xt_full, ins_half_width=ins_hw)
            mv = spans_to_mask(cov_v, vd + vi)
            if mv.sum() > 0 and mv.sum() < cov_v:
                haz_aucs.append(roc_auc_score(mv, hv))
                haz_aps.append(average_precision_score(mv, hv))
                k5 = max(1, int(math.ceil(0.05 * cov_v)))
                k10 = max(1, int(math.ceil(0.10 * cov_v)))
                haz_r5.append(mv[np.argsort(-hv)[:k5]].sum() / mv.sum())
                haz_r10.append(mv[np.argsort(-hv)[:k10]].sum() / mv.sum())
            mx = spans_to_mask(cov_x, xa)
            if mx.sum() > 0 and mx.sum() < cov_x:
                auc_g = roc_auc_score(mx, gx)
                ap_g = average_precision_score(mx, gx)
                k5 = max(1, int(math.ceil(0.05 * cov_x)))
                k10 = max(1, int(math.ceil(0.10 * cov_x)))
                r5 = mx[np.argsort(-gx)[:k5]].sum() / mx.sum()
                r10 = mx[np.argsort(-gx)[:k10]].sum() / mx.sum()
                grd_aucs.append(auc_g); grd_aps.append(ap_g); grd_r5.append(r5); grd_r10.append(r10)
                if wx > 1:
                    mw_grd_aucs.append(auc_g)
                else:
                    sw_grd_aucs.append(auc_g)
                if is_add:
                    grd_add_aucs.append(auc_g); grd_add_r10.append(r10)
        results_by_hw[f"ins_hw_{ins_hw}"] = {
            "n_multiwin_pairs": n_multiwin_affected,
            "n_haz": len(haz_aucs),
            "haz_tok_AUROC": round(100.0 * float(np.mean(haz_aucs)), 2),
            "haz_tok_AP": round(100.0 * float(np.mean(haz_aps)), 2),
            "haz_top5_recall": round(100.0 * float(np.mean(haz_r5)), 2),
            "haz_top10_recall": round(100.0 * float(np.mean(haz_r10)), 2),
            "n_grd": len(grd_aucs),
            "grd_tok_AUROC": round(100.0 * float(np.mean(grd_aucs)), 2),
            "grd_tok_AP": round(100.0 * float(np.mean(grd_aps)), 2),
            "grd_top5_recall": round(100.0 * float(np.mean(grd_r5)), 2),
            "grd_top10_recall": round(100.0 * float(np.mean(grd_r10)), 2),
            "grd_singlewin_AUROC": round(100.0 * float(np.mean(sw_grd_aucs)), 2) if sw_grd_aucs else 0.0,
            "grd_multiwin_AUROC": round(100.0 * float(np.mean(mw_grd_aucs)), 2) if mw_grd_aucs else 0.0,
            "grd_add_only_AUROC": round(100.0 * float(np.mean(grd_add_aucs)), 2) if grd_add_aucs else 0.0,
            "grd_add_only_top10_recall": round(100.0 * float(np.mean(grd_add_r10)), 2) if grd_add_r10 else 0.0,
        }
    del model
    torch.cuda.empty_cache()
    return results_by_hw


@torch.no_grad()
def bf16_vs_fp32_control(tag, device):
    jpath = os.path.join(RES_OLD, f"{tag}.json")
    cpath = os.path.join(CKPT_DIR, f"{tag}_best.pt")
    if not os.path.exists(cpath):
        return None
    with open(jpath) as f:
        meta = json.load(f)
    ma = meta["args"]
    tok = AutoTokenizer.from_pretrained(ma["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    arch = ma.get("arch", "wade")
    if arch == "baseline":
        model = UniXcoderBaseline(ma["model_dir"]).to(device)
    elif arch == "dual_ev":
        model = DualEvidenceVulNet(
            ma["model_dir"], use_dual_evidence=ma.get("use_dual_evidence", False),
            topk_tokens=ma.get("topk_tokens", 8), aux_diff_only=ma.get("aux_diff_only", False),
        ).to(device)
    else:
        model = WADENet(ma["model_dir"], topk_tokens=ma.get("topk_tokens", 8)).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    seqs = [np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32) for r in rows]

    def run_mode(use_bf16):
        logits = np.zeros(len(seqs), dtype=np.float64)
        bs = 16
        for st in range(0, len(seqs), bs):
            in_ids, attn, cm, fwc, _ = pack_window_batch(
                seqs[st:st + bs], ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id
            )
            in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(in_ids, attn) if arch == "baseline" else model(in_ids, attn, cm, fwc)["logits"]
            else:
                out = model(in_ids, attn) if arch == "baseline" else model(in_ids, attn, cm, fwc)["logits"]
            logits[st:st + len(out)] = out.float().cpu().numpy()
        v_l, x_l = [], []
        for i in range(0, len(rows), 2):
            if int(rows[i]["target"]) == 1:
                v_l.append(logits[i]); x_l.append(logits[i + 1])
            else:
                v_l.append(logits[i + 1]); x_l.append(logits[i])
        return np.array(v_l), np.array(x_l)

    v_bf, x_bf = run_mode(True)
    v_fp, x_fp = run_mode(False)
    ev_bf = eval_paired_unified(v_bf, x_bf)
    ev_fp = eval_paired_unified(v_fp, x_fp)
    d_bf = v_bf - x_bf
    d_fp = v_fp - x_fp
    del model
    torch.cuda.empty_cache()
    return {
        "bf16": {"P-Rank": ev_bf["P-Rank"], "P-RevRank": ev_bf["P-RevRank"], "P-Tie": ev_bf["P-Tie"], "P-RankHalf": ev_bf["P-RankHalf"], "P-C@0.5": ev_bf["at_0.5"]["P-C"]},
        "fp32": {"P-Rank": ev_fp["P-Rank"], "P-RevRank": ev_fp["P-RevRank"], "P-Tie": ev_fp["P-Tie"], "P-RankHalf": ev_fp["P-RankHalf"], "P-C@0.5": ev_fp["at_0.5"]["P-C"]},
        "max_abs_dZ_diff": round(float(np.max(np.abs(d_bf - d_fp))), 6),
        "mean_abs_dZ_diff": round(float(np.mean(np.abs(d_bf - d_fp))), 6),
        "n_bf16_only_ties": int(np.sum((np.abs(d_bf) <= 1e-9) & (np.abs(d_fp) > 1e-9))),
        "n_fp32_only_ties": int(np.sum((np.abs(d_fp) <= 1e-9) & (np.abs(d_bf) > 1e-9))),
        "n_sign_flips": int(np.sum((d_bf > 1e-9) != (d_fp > 1e-9))),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    tok_ux = AutoTokenizer.from_pretrained("/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    trunc_audit = audit_truncation_before_diff(tok_ux)
    print("TRUNCATION-BEFORE-DIFF AUDIT:", json.dumps(trunc_audit, indent=2), flush=True)

    old_loc = json.load(open(os.path.join(RES_OLD, "token_localization_test.json")))
    fixed_loc = {}
    for tag in ["H5_wade_1024x5_seed42", "H5_wade_1024x5_seed44", "G1_gcb_wade_512x6_seed42", "V1_cas_wade_hard12_seed42"]:
        r = eval_localization_fixed(tag, device)
        if r is not None:
            fixed_loc[tag] = r
            print(f"FIXED LOC {tag}: {json.dumps(r)}", flush=True)

    prec_audit = {}
    for tag in ["B0_unixcoder_official_seed43", "T1_surf_1024x3_seed42", "H5_wade_1024x5_seed42", "G1_gcb_wade_512x6_seed42"]:
        r = bf16_vs_fp32_control(tag, device)
        if r is not None:
            prec_audit[tag] = r
            print(f"BF16 vs FP32 {tag}: {json.dumps(r)}", flush=True)

    out = {
        "truncation_before_diff_audit": trunc_audit,
        "legacy_buggy_localization": old_loc,
        "fixed_exact_localization": fixed_loc,
        "bf16_vs_fp32_control": prec_audit,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = os.path.join(OUT_DIR, "e02_e03_localization_and_precision_audit.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
