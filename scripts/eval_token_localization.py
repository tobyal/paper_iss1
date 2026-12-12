"""
Zero-Leakage Unseen-CVE Token-Level Hazard & Guard Localization Benchmark on LOCKED PrimeVul test_paired (435 pairs).
At inference time, WADE-Net receives ONLY the standalone single function (NEVER the diff).
Evaluates:
  1. Hazard Localization AUROC, AP, and Top-5% / Top-10% Recall of haz_logits(f_vul) on actual CVE vulnerable tokens.
  2. Guard Localization AUROC, AP, and Top-5% / Top-10% Recall of grd_logits(f_fix) on actual added safety-guard tokens.
"""
import difflib
import json
import math
import os
import sys
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from train_causal_verifier import WADENet
from train_exp import pack_window_batch

OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/results"
CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints"


def compute_tok_diff_spans(v_toks, x_toks):
    sm = difflib.SequenceMatcher(None, v_toks, x_toks, autojunk=False)
    v_spans, x_spans = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("delete", "replace") and i2 > i1:
            v_spans.append((i1, i2))
        elif tag == "insert":
            # insertion point in vulnerable code (+/- 2 tokens around missing guard site)
            lo = max(0, i1 - 2)
            hi = min(len(v_toks), i1 + 2)
            if hi > lo:
                v_spans.append((lo, hi))
        if tag in ("insert", "replace") and j2 > j1:
            x_spans.append((j1, j2))
    return v_spans, x_spans


def spans_to_mask(L, spans):
    m = np.zeros(L, dtype=np.int32)
    for a, b in spans:
        lo, hi = max(0, a), min(L, b)
        if hi > lo:
            m[lo:hi] = 1
    return m


@torch.no_grad()
def score_tokens(model, seq_np, win_len, stride, max_windows, cls_id, sep_id, pad_id, device):
    """Aggregate overlapping window token logits back onto the original token sequence [0..L_cov)."""
    L = len(seq_np)
    in_ids, attn, cm, fwc, _ = pack_window_batch([seq_np], win_len, stride, max_windows, cls_id, sep_id, pad_id)
    in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = model(in_ids, attn, cm, fwc, return_token_logits=True)
    hl = out["haz_logits"].float().cpu().numpy()  # (W, Wlen)
    gl = out["grd_logits"].float().cpu().numpy()
    cm_np = cm.cpu().numpy()

    # Reconstruct offsets matching pack_window_batch
    max_code = win_len - 2
    if max_windows == 1 or L <= max_code:
        starts = [0]
    else:
        starts = list(range(0, max(1, L - max_code + 1), stride))
        if starts[-1] + max_code < L:
            starts.append(L - max_code)
        if len(starts) > max_windows:
            starts = starts[:max_windows]

    cov_L = min(L, starts[-1] + max_code)
    h_sum = np.zeros(cov_L, dtype=np.float64)
    g_sum = np.zeros(cov_L, dtype=np.float64)
    cnt = np.zeros(cov_L, dtype=np.float64)
    for wi, st in enumerate(starts):
        cl = min(max_code, cov_L - st)
        if cl <= 0:
            continue
        h_sum[st:st + cl] += hl[wi, 1:1 + cl]
        g_sum[st:st + cl] += gl[wi, 1:1 + cl]
        cnt[st:st + cl] += 1.0
    cnt = np.maximum(cnt, 1.0)
    return h_sum / cnt, g_sum / cnt, cov_L


def eval_model_localization(tag, device):
    jpath = os.path.join(OUT_DIR, f"{tag}.json")
    cpath = os.path.join(CKPT_DIR, f"{tag}_best.pt")
    if not os.path.exists(cpath):
        print(f"[SKIP] Missing {cpath}")
        return None
    with open(jpath) as f:
        meta = json.load(f)
    ma = meta["args"]
    tok = AutoTokenizer.from_pretrained(ma["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    model = WADENet(ma["model_dir"], topk_tokens=ma.get("topk_tokens", 8)).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")) as f:
        rows = [json.loads(line) for line in f]

    haz_aucs, haz_r5, haz_r10, haz_base = [], [], [], []
    grd_aucs, grd_r5, grd_r10, grd_base = [], [], [], []
    grd_add_aucs, grd_add_r10 = [], []

    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vt = tok.encode(v["func"], add_special_tokens=False, truncation=True, max_length=4096)
        xt = tok.encode(x["func"], add_special_tokens=False, truncation=True, max_length=4096)
        v_sp, x_sp = compute_tok_diff_spans(vt, xt)

        # Check if add_only
        vl = [ln.strip() for ln in v["func"].splitlines() if ln.strip()]
        xl = [ln.strip() for ln in x["func"].splitlines() if ln.strip()]
        sm_l = difflib.SequenceMatcher(None, vl, xl)
        n_del = sum(i2 - i1 for t, i1, i2, j1, j2 in sm_l.get_opcodes() if t in ("delete", "replace"))
        is_add_only = (n_del == 0)

        hv, _, cov_v = score_tokens(model, np.array(vt, dtype=np.int32), ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id, device)
        mv = spans_to_mask(cov_v, v_sp)
        if mv.sum() > 0 and mv.sum() < cov_v:
            haz_aucs.append(roc_auc_score(mv, hv))
            k5 = max(1, int(math.ceil(0.05 * cov_v)))
            k10 = max(1, int(math.ceil(0.10 * cov_v)))
            top5 = np.argsort(-hv)[:k5]
            top10 = np.argsort(-hv)[:k10]
            haz_r5.append(mv[top5].sum() / mv.sum())
            haz_r10.append(mv[top10].sum() / mv.sum())
            haz_base.append(mv.mean())

        _, gx, cov_x = score_tokens(model, np.array(xt, dtype=np.int32), ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id, device)
        mx = spans_to_mask(cov_x, x_sp)
        if mx.sum() > 0 and mx.sum() < cov_x:
            auc_g = roc_auc_score(mx, gx)
            k5 = max(1, int(math.ceil(0.05 * cov_x)))
            k10 = max(1, int(math.ceil(0.10 * cov_x)))
            r5 = mx[np.argsort(-gx)[:k5]].sum() / mx.sum()
            r10 = mx[np.argsort(-gx)[:k10]].sum() / mx.sum()
            grd_aucs.append(auc_g)
            grd_r5.append(r5)
            grd_r10.append(r10)
            grd_base.append(mx.mean())
            if is_add_only:
                grd_add_aucs.append(auc_g)
                grd_add_r10.append(r10)

    res = {
        "n_haz": len(haz_aucs),
        "haz_tok_AUROC": round(100.0 * float(np.mean(haz_aucs)), 2),
        "haz_top5_recall": round(100.0 * float(np.mean(haz_r5)), 2),
        "haz_top10_recall": round(100.0 * float(np.mean(haz_r10)), 2),
        "haz_pos_rate": round(100.0 * float(np.mean(haz_base)), 2),
        "n_grd": len(grd_aucs),
        "grd_tok_AUROC": round(100.0 * float(np.mean(grd_aucs)), 2),
        "grd_top5_recall": round(100.0 * float(np.mean(grd_r5)), 2),
        "grd_top10_recall": round(100.0 * float(np.mean(grd_r10)), 2),
        "grd_add_only_AUROC": round(100.0 * float(np.mean(grd_add_aucs)), 2) if grd_add_aucs else 0.0,
        "grd_add_only_top10_recall": round(100.0 * float(np.mean(grd_add_r10)), 2) if grd_add_r10 else 0.0,
        "grd_pos_rate": round(100.0 * float(np.mean(grd_base)), 2),
    }
    print(f"LOCALIZATION {tag:30s}: {json.dumps(res)}", flush=True)
    return res


if __name__ == "__main__":
    dev = torch.device("cuda")
    out = {}
    for tag in ["H5_wade_1024x5_seed42", "H5_wade_1024x5_seed44", "G1_gcb_wade_512x6_seed42", "V1_cas_wade_hard12_seed42"]:
        r = eval_model_localization(tag, dev)
        if r is not None:
            out[tag] = r
    with open(os.path.join(OUT_DIR, "token_localization_test.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("DONE token localization!", flush=True)
