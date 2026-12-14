#!/usr/bin/env python3
"""Append Q2 (Qwen2.5-Coder-1.5B) evaluation to results_next/wave5/e61b_cleanvul_confirmatory.json (bf16 bs=1, ~3.1 GB VRAM)."""
import json, os, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_ROOT = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_P = os.path.join(ROOT, "results_next", "wave5", "e61b_cleanvul_confirmatory.json")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts_next"))

from e61b_cleanvul_confirmatory import eval_strata, get_frozen_val_pair_thr
from train_qwen_wade import QwenDualEvidenceNet, pack_qwen_batch

@torch.no_grad()
def main():
    t0 = time.time()
    device = torch.device("cuda")
    data = json.load(open(OUT_P))
    kept = [json.loads(l) for l in open(data["manifest"]["frozen_jsonl"])]
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    cpath = os.path.join(CKPT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_best.pt")
    tok = AutoTokenizer.from_pretrained(mdir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    model = QwenDualEvidenceNet(mdir, lora_r=16, use_dual_evidence=True, topk_tokens=8).to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    all_texts = [p["func_before"] for p in kept] + [p["func_after"] for p in kept]
    seqs = [np.asarray(tok.encode(t, add_special_tokens=False, truncation=True, max_length=2048), dtype=np.int32) for t in all_texts]
    out_z = np.zeros(len(seqs), dtype=np.float64)
    for i, s in enumerate(seqs):
        in_ids, attn, _ = pack_qwen_batch([s], 2048, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lv = model(in_ids.to(device), attn.to(device))["logits"].float().cpu().item()
        out_z[i] = float(lv)
    n = len(kept)
    zv, zx = out_z[:n], out_z[n:]
    vthr = get_frozen_val_pair_thr("Q2_qwen15b_wade_causal_2048_seed42")
    res = eval_strata(zv, zx, kept, val_thr=vthr)
    data["models"]["Q2_qwen15b_wade_causal_2048_seed42"] = res
    with open(OUT_P, "w") as f:
        json.dump(data, f, indent=2)
    a = res["all"]
    print(
        f"  Q2_qwen15b_wade_causal_2048_seed42         | ALL={a['PRankHalf']:5.2f}% [{a['CI95_commit'][0]:5.2f},{a['CI95_commit'][1]:5.2f}] Net05={a['PNet05']:+5.2f} | "
        f"post23={res['post2023']['PRankHalf']:5.1f} | BV512={res['bv512']['PRankHalf']:5.1f} | "
        f"d>5={res['d_bpe_gt5']['PRankHalf']:5.1f} same={res['d_bpe_same']['PRankHalf']:5.1f} d<-5={res['d_bpe_lt_neg5']['PRankHalf']:5.1f} | ({time.time()-t0:.1f}s)",
        flush=True,
    )

if __name__ == "__main__":
    main()
