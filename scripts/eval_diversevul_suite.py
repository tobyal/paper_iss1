"""
Strict Zero-Leakage Cross-Dataset Benchmark on Deduplicated DiverseVul Test Set (20,089 unseen C/C++ functions).
Evaluates saved PrimeVul-trained checkpoints zero-shot (using frozen PrimeVul VALID thresholds & Veto stats).
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import calculate_vul_det_score, calc_partial_roc_auc
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_causal_verifier import WADENet
from train_exp import pack_window_batch

OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/results"
CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints"


def norm(s):
    return " ".join(s.split())


def load_dedup_diversevul():
    pv_tr = set()
    with open("/mnt/sda/ubuntu/lkx/papers/paper_pvl/data/primevul_train.jsonl") as f:
        for line in f:
            pv_tr.add(hashlib.md5(norm(json.loads(line)["func"]).encode("utf-8", "ignore")).hexdigest())
    df = pd.read_parquet("/mnt/sda/ubuntu/lkx/papers/paper_pvl/data/diversevul/test.parquet")
    keep = [hashlib.md5(norm(s).encode("utf-8", "ignore")).hexdigest() not in pv_tr for s in df["func"]]
    df_clean = df[keep].reset_index(drop=True)
    return df_clean["func"].tolist(), df_clean["target"].astype(int).to_numpy()


def compute_metrics(logits, labels, thr_f1=0.5):
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    vds, _, _ = calculate_vul_det_score(probs, labels, target_fpr=0.005)
    vds1, _, _ = calculate_vul_det_score(probs, labels, target_fpr=0.01)
    pauc = calc_partial_roc_auc(probs, labels, max_fpr=0.005)
    prauc = average_precision_score(labels, probs) * 100.0
    rocauc = roc_auc_score(labels, probs) * 100.0
    f1_05 = f1_score(labels, (probs >= 0.5).astype(int), zero_division=0) * 100.0
    f1_val = f1_score(labels, (probs >= thr_f1).astype(int), zero_division=0) * 100.0
    return {
        "n": int(len(labels)), "n_pos": int(labels.sum()),
        "VD-S": round(float(vds), 4), "VD-S@1%": round(float(vds1), 4),
        "pAUC@0.5%": round(float(pauc), 4),
        "PR-AUC": round(float(prauc), 4), "ROC-AUC": round(float(rocauc), 4),
        "F1@0.5": round(float(f1_05), 4), "F1@val_thr": round(float(f1_val), 4),
    }


@torch.no_grad()
def infer_model(ckpt_path, arch, model_dir, seqs, cls_id, sep_id, pad_id, win_len, stride, max_windows, device,
                use_dual_evidence=False, aux_diff_only=False, topk_tokens=8):
    if arch == "baseline":
        model = UniXcoderBaseline(model_dir).to(device)
    elif arch == "dual_ev":
        model = DualEvidenceVulNet(
            model_dir, use_dual_evidence=use_dual_evidence,
            topk_tokens=topk_tokens, aux_diff_only=aux_diff_only,
        ).to(device)
    elif arch == "wade":
        model = WADENet(model_dir, topk_tokens=topk_tokens).to(device)
    else:
        raise ValueError(arch)
    model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    logits_out = np.zeros(len(seqs), dtype=np.float64)
    max_wins_batch = 64 if win_len >= 1024 else 128
    pos = 0
    while pos < len(order):
        b_idx = []; est_w = 0
        while pos < len(order) and len(b_idx) < 64:
            oi = order[pos]; L = len(seqs[oi])
            wc = 1 if (max_windows == 1 or L <= win_len - 2) else min(max_windows, 1 + max(0, math.ceil((L - (win_len - 2)) / stride)))
            if b_idx and est_w + wc > max_wins_batch:
                break
            b_idx.append(oi); est_w += wc; pos += 1
        in_ids, attn, cm, fwc, _ = pack_window_batch([seqs[i] for i in b_idx], win_len, stride, max_windows, cls_id, sep_id, pad_id)
        in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids, attn) if arch == "baseline" else model(in_ids, attn, cm, fwc)["logits"]
        vals = out.float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            logits_out[oi] = float(vals[bi])
    del model
    torch.cuda.empty_cache()
    return logits_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="List of exp_name_seedXX names")
    args = ap.parse_args()

    device = torch.device("cuda")
    t0 = time.time()
    funcs, labels = load_dedup_diversevul()
    print(f"Deduplicated DiverseVul test: n={len(labels)}, pos={labels.sum()} ({100*labels.mean():.2f}%)", flush=True)

    tok_cache = {}
    results = {}
    logits_store = {}

    for tag in args.models:
        jpath = os.path.join(OUT_DIR, f"{tag}.json")
        cpath = os.path.join(CKPT_DIR, f"{tag}_best.pt")
        if not os.path.exists(cpath):
            print(f"[SKIP] Missing checkpoint {cpath}", flush=True)
            continue
        with open(jpath) as f:
            meta = json.load(f)
        ma = meta["args"]
        mdir = ma["model_dir"]
        if mdir not in tok_cache:
            tok = AutoTokenizer.from_pretrained(mdir)
            seqs = tok(funcs, add_special_tokens=False, truncation=True, max_length=4096, return_attention_mask=False)["input_ids"]
            tok_cache[mdir] = (tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, [np.array(s, dtype=np.int32) for s in seqs])
        cls_id, sep_id, pad_id, seqs = tok_cache[mdir]

        arch = ma.get("arch", "wade")
        thr_f1 = meta["valid"]["cal_thresholds"]["thr_f1"]
        t1 = time.time()
        lg = infer_model(
            cpath, arch, mdir, seqs, cls_id, sep_id, pad_id,
            ma["win_len"], ma["stride"], ma["max_windows"], device,
            use_dual_evidence=ma.get("use_dual_evidence", False),
            aux_diff_only=ma.get("aux_diff_only", False),
            topk_tokens=ma.get("topk_tokens", 8),
        )
        m = compute_metrics(lg, labels, thr_f1=thr_f1)
        results[tag] = m
        logits_store[tag] = lg
        print(f"  {tag:40s} | VDS={m['VD-S']:6.2f}% pAUC={m['pAUC@0.5%']:5.2f}% | PR={m['PR-AUC']:5.2f}% ROC={m['ROC-AUC']:5.2f}% | F1@05={m['F1@0.5']:5.2f}% F1@val={m['F1@val_thr']:5.2f}% ({time.time()-t1:.1f}s)", flush=True)

    # Also evaluate frozen-PrimeVul-valid One-Sided Causal Guard Veto zero-shot on DiverseVul!
    if "V1_cas_wade_hard12_seed42" in logits_store:
        v1_val = np.load(os.path.join(OUT_DIR, "V1_cas_wade_hard12_seed42_preds.npz"))
        v1_vmap = dict(zip(v1_val["valid_idx"].tolist(), v1_val["valid_logit"].tolist()))
        w_dv = logits_store["V1_cas_wade_hard12_seed42"]
        for s_tag in list(logits_store.keys()):
            if s_tag == "V1_cas_wade_hard12_seed42" or "wade" in s_tag:
                continue
            pfile = os.path.join(OUT_DIR, f"{s_tag}_preds.npz")
            if not os.path.exists(pfile):
                pfile = os.path.join(OUT_DIR, f"{s_tag}_val_preds.npz")
            if not os.path.exists(pfile):
                continue
            sd = np.load(pfile)
            sv = sd["valid_logit"].astype(np.float64)
            wv = np.array([v1_vmap[int(i)] for i in sd["valid_idx"].tolist()], dtype=np.float64)
            q = float(np.percentile(sv, 90))
            c = float(np.percentile(wv[sv >= q], 50))
            s_dv = logits_store[s_tag]
            for alpha in [0.15, 0.35]:
                sig = 1.0 / (1.0 + np.exp(-1.5 * (s_dv - q)))
                veto = np.log1p(np.exp(-np.clip(w_dv - c, -30, 30)))
                f_dv = s_dv - alpha * sig * veto
                # Compute frozen thr_f1 from valid
                with open(os.path.join(OUT_DIR, f"{s_tag}.json")) as f:
                    thr_f1 = json.load(f)["valid"]["cal_thresholds"]["thr_f1"]
                m = compute_metrics(f_dv, labels, thr_f1=thr_f1)
                k = f"Veto({s_tag},V1,a={alpha})"
                results[k] = m
                print(f"  {k:40s} | VDS={m['VD-S']:6.2f}% pAUC={m['pAUC@0.5%']:5.2f}% | PR={m['PR-AUC']:5.2f}% ROC={m['ROC-AUC']:5.2f}% | F1@05={m['F1@0.5']:5.2f}% F1@val={m['F1@val_thr']:5.2f}%", flush=True)

    with open(os.path.join(OUT_DIR, "diversevul_zeroshot.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {os.path.join(OUT_DIR, 'diversevul_zeroshot.json')} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
