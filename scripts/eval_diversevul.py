"""
Strict Zero-Leakage Cross-Dataset Evaluation on Deduplicated DiverseVul Test Set.
Removes all DiverseVul test functions whose whitespace-normalized code appears in
PrimeVul train (39.22% overlap!), leaving 20,089 strictly unseen C/C++ functions.
"""
import argparse, hashlib, json, os, sys
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import calculate_vul_det_score, calc_partial_roc_auc
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_exp import pack_window_batch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def norm(s):
    return " ".join(s.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", choices=["baseline", "dual_ev"], required=True)
    ap.add_argument("--use_dual_evidence", action="store_true")
    ap.add_argument("--topk_tokens", type=int, default=8)
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    ap.add_argument("--win_len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--max_windows", type=int, default=5)
    ap.add_argument("--thr_f1", type=float, default=0.5)
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    # Build PrimeVul train hash set for strict zero-leakage dedup
    pv_tr = set()
    with open("/mnt/sda/ubuntu/lkx/papers/paper_pvl/data/primevul_train.jsonl") as f:
        for line in f:
            pv_tr.add(hashlib.md5(norm(json.loads(line)["func"]).encode("utf-8", "ignore")).hexdigest())

    df = pd.read_parquet("/mnt/sda/ubuntu/lkx/papers/paper_pvl/data/diversevul/test.parquet")
    keep = [hashlib.md5(norm(s).encode("utf-8", "ignore")).hexdigest() not in pv_tr for s in df["func"]]
    df_clean = df[keep].reset_index(drop=True)
    funcs = df_clean["func"].tolist()
    labels = df_clean["target"].astype(int).to_numpy()
    print(f"Deduplicated DiverseVul test: n={len(labels)}, pos={labels.sum()} ({100*labels.mean():.2f}%)", flush=True)

    seqs = tok(funcs, add_special_tokens=False, truncation=True, max_length=4096, return_attention_mask=False)["input_ids"]
    seqs = [np.array(s, dtype=np.int32) for s in seqs]

    if args.arch == "baseline":
        model = UniXcoderBaseline(args.model_dir).to(device)
    else:
        model = DualEvidenceVulNet(args.model_dir, use_dual_evidence=args.use_dual_evidence, topk_tokens=args.topk_tokens).to(device)
    model.load_state_dict(torch.load(args.ckpt, weights_only=True, map_location="cpu"))
    model.eval()

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    logits_out = np.zeros(len(seqs), dtype=np.float64)

    pos = 0
    with torch.no_grad():
        while pos < len(order):
            b_idx = []
            est_w = 0
            while pos < len(order) and len(b_idx) < 128:
                oi = order[pos]
                L = len(seqs[oi])
                wc = 1 if (args.max_windows == 1 or L <= args.win_len - 2) else min(args.max_windows, 1 + max(0, int(np.ceil((L - (args.win_len - 2)) / args.stride))))
                if b_idx and est_w + wc > 128:
                    break
                b_idx.append(oi); est_w += wc; pos += 1
            in_ids, attn, cm, fwc, _ = pack_window_batch([seqs[i] for i in b_idx], args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)
            in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(in_ids, attn) if args.arch == "baseline" else model(in_ids, attn, cm, fwc)["logits"]
            vals = out.float().cpu().numpy()
            for bi, oi in enumerate(b_idx):
                logits_out[oi] = float(vals[bi])

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_out, -40.0, 40.0)))
    vds, _, _ = calculate_vul_det_score(probs, labels, target_fpr=0.005)
    vds1, _, _ = calculate_vul_det_score(probs, labels, target_fpr=0.01)
    pauc = calc_partial_roc_auc(probs, labels, max_fpr=0.005)
    prauc = average_precision_score(labels, probs) * 100.0
    rocauc = roc_auc_score(labels, probs) * 100.0
    f1_05 = f1_score(labels, (probs >= 0.5).astype(int), zero_division=0) * 100.0
    f1_cal = f1_score(labels, (probs >= args.thr_f1).astype(int), zero_division=0) * 100.0

    res = {
        "n": int(len(labels)), "n_pos": int(labels.sum()),
        "VD-S": round(vds, 4), "VD-S@1%": round(vds1, 4), "pAUC@0.5%": round(pauc, 4),
        "PR-AUC": round(prauc, 4), "ROC-AUC": round(rocauc, 4),
        "F1@0.5": round(f1_05, 4), "F1@val_thr": round(f1_cal, 4),
    }
    print("DIVERSEVUL ZERO-SHOT:", json.dumps(res, indent=2), flush=True)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
