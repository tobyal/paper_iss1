"""
Strictly Training-Only Hard Attack-Surface Boundary Mining for CAS-WADE.
Scores train_all with Stage-1 Surface Triage Expert (T1_surf_1024x3) and saves the
indices of the Top-K% hardest non-paired benign functions in train_all (ZERO valid/test access!).
"""
import argparse, os, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from models import DualEvidenceVulNet, UniXcoderBaseline
from train_exp import predict_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--arch", choices=["baseline", "dual_ev"], default="dual_ev")
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt")
    ap.add_argument("--win_len", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=768)
    ap.add_argument("--max_windows", type=int, default=3)
    ap.add_argument("--out_npy", required=True)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda")
    cache = torch.load(args.cache_path, weights_only=False)
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    if args.arch == "baseline":
        model = UniXcoderBaseline(args.model_dir).to(device)
    else:
        model = DualEvidenceVulNet(args.model_dir, use_dual_evidence=False).to(device)
    model.load_state_dict(torch.load(args.ckpt, weights_only=True, map_location="cpu"))

    class A: pass
    a = A()
    a.arch = args.arch; a.win_len = args.win_len; a.stride = args.stride
    a.max_windows = args.max_windows; a.eval_batch_size = 128; a.eval_max_windows_per_batch = 96

    tr = cache["train"]
    idx_to_logit = predict_split(model, tr, a, tok.cls_token_id, tok.sep_token_id, tok.pad_token_id, device)
    logits = np.array([idx_to_logit[int(i)] for i in tr["idx"]], dtype=np.float32)
    np.save(args.out_npy, logits)
    neg_m = tr["target"] == 0
    pos_m = tr["target"] == 1
    print(f"Scored all {len(logits)} train_all funcs in {time.time()-t0:.1f}s -> {args.out_npy}")
    print(f"  train pos median={np.median(logits[pos_m]):+.3f}, train neg median={np.median(logits[neg_m]):+.3f}, neg p90={np.quantile(logits[neg_m], 0.90):+.3f}, neg p95={np.quantile(logits[neg_m], 0.95):+.3f}")


if __name__ == "__main__":
    main()
