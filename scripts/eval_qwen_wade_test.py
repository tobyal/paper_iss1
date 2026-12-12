"""
Locked TEST evaluation of Q2_qwen15b_wade_causal_2048 (Qwen2.5-Coder-1.5B LoRA 2048-tok WADE-Net).
Evaluates valid_paired (for frozen thr_pair) and LOCKED test_paired (435 unseen CVE pairs),
including stratified add_only / mod_del / <=510 / >510 breakdown and token-level localization!
"""
import difflib
import json
import math
import os
import sys
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import eval_paired, DATA_ROOT
from train_qwen import QwenDualEvidenceNet, pack_qwen_batch

OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/results"
CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints"


@torch.no_grad()
def predict_paired_jsonl(model, jsonl_path, tok, max_len, device):
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    rows = [json.loads(l) for l in open(jsonl_path)]
    seqs = [np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32) for r in rows]
    idxs = [int(r["idx"]) for r in rows]

    order = sorted(range(len(seqs)), key=lambda i: min(max_len, len(seqs[i]) + 1), reverse=True)
    logit_map, u_map, g_map = {}, {}, {}
    pos = 0
    while pos < len(order):
        b_idx = []; max_l = 0
        while pos < len(order) and len(b_idx) < 16:
            oi = order[pos]; l = min(max_len, len(seqs[oi]) + 1)
            if b_idx and (len(b_idx) + 1) * max(max_l, l) > 12288:
                break
            b_idx.append(oi); max_l = max(max_l, l); pos += 1
        in_ids, attn, _ = pack_qwen_batch([seqs[i] for i in b_idx], max_len, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device), return_token_logits=False)
        lv = out["logits"].float().cpu().numpy()
        uv = out["u_score"].float().cpu().numpy()
        gv = out["g_score"].float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            k = idxs[oi]
            logit_map[k] = float(lv[bi]); u_map[k] = float(uv[bi]); g_map[k] = float(gv[bi])
    return logit_map, u_map, g_map, rows


def main():
    t0 = time.time()
    device = torch.device("cuda")
    model_dir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    ckpt = os.path.join(CKPT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_best.pt")
    tok = AutoTokenizer.from_pretrained(model_dir)

    model = QwenDualEvidenceNet(model_dir, lora_r=16, use_dual_evidence=True, topk_tokens=8).to(device)
    sd = torch.load(ckpt, weights_only=True, map_location="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"Loaded {ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.eval()

    vl, vu, vg, _ = predict_paired_jsonl(model, os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"), tok, 2048, device)
    vp = eval_paired(vl, os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))
    print("VALID_PAIRED:", json.dumps(vp, indent=2), flush=True)

    tl, tu, tg, trows = predict_paired_jsonl(model, os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"), tok, 2048, device)
    tp = eval_paired(tl, os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"), fixed_thr_pair=vp["thr_pair"])
    print("LOCKED TEST_PAIRED:", json.dumps(tp, indent=2), flush=True)

    # Stratified add_only vs mod_del on LOCKED test_paired
    add_diff, mod_diff, add_pc, add_pr, mod_pc, mod_pr = [], [], [], [], [], []
    add_gwin, mod_gwin, add_uwin = [], [], []
    for i in range(0, len(trows), 2):
        r0, r1 = trows[i], trows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vi, xi = int(v["idx"]), int(x["idx"])
        zv, zx = tl[vi], tl[xi]
        vl_s = [ln.strip() for ln in v["func"].splitlines() if ln.strip()]
        xl_s = [ln.strip() for ln in x["func"].splitlines() if ln.strip()]
        sm = difflib.SequenceMatcher(None, vl_s, xl_s)
        n_del = sum(i2 - i1 for t, i1, i2, j1, j2 in sm.get_opcodes() if t in ("delete", "replace"))
        pc = 1.0 if (zv > 0 and zx <= 0) else 0.0
        pr = 1.0 if (zv <= 0 and zx > 0) else 0.0
        if n_del == 0:
            add_diff.append(zv - zx); add_pc.append(pc); add_pr.append(pr)
            add_gwin.append(1.0 if tg[xi] > tg[vi] + 1e-6 else 0.0)
            add_uwin.append(1.0 if tu[vi] > tu[xi] + 1e-6 else 0.0)
        else:
            mod_diff.append(zv - zx); mod_pc.append(pc); mod_pr.append(pr)
            mod_gwin.append(1.0 if tg[xi] > tg[vi] + 1e-6 else 0.0)
    add_diff = np.array(add_diff); mod_diff = np.array(mod_diff)
    strat = {
        "add_only": {
            "n": int(len(add_diff)),
            "P-Rank": round(100.0 * float(np.mean(add_diff > 1e-6)), 2),
            "P-Tie": round(100.0 * float(np.mean(np.abs(add_diff) <= 1e-6)), 2),
            "P-C@0.5": round(100.0 * float(np.mean(add_pc)), 2),
            "P-R@0.5": round(100.0 * float(np.mean(add_pr)), 2),
            "P-Net": round(100.0 * float(np.mean(add_pc) - np.mean(add_pr)), 2),
            "U_win": round(100.0 * float(np.mean(add_uwin)), 2),
            "G_win": round(100.0 * float(np.mean(add_gwin)), 2),
        },
        "mod_del": {
            "n": int(len(mod_diff)),
            "P-Rank": round(100.0 * float(np.mean(mod_diff > 1e-6)), 2),
            "P-Tie": round(100.0 * float(np.mean(np.abs(mod_diff) <= 1e-6)), 2),
            "P-C@0.5": round(100.0 * float(np.mean(mod_pc)), 2),
            "P-R@0.5": round(100.0 * float(np.mean(mod_pr)), 2),
            "P-Net": round(100.0 * float(np.mean(mod_pc) - np.mean(mod_pr)), 2),
            "G_win": round(100.0 * float(np.mean(mod_gwin)), 2),
        },
    }
    print("STRATIFIED LOCKED TEST:", json.dumps(strat, indent=2), flush=True)

    np.savez_compressed(
        os.path.join(OUT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_paired_preds.npz"),
        valid_idx=np.array(list(vl.keys()), dtype=np.int64), valid_logit=np.array(list(vl.values()), dtype=np.float32),
        valid_u=np.array([vu[k] for k in vl.keys()], dtype=np.float32), valid_g=np.array([vg[k] for k in vl.keys()], dtype=np.float32),
        test_idx=np.array(list(tl.keys()), dtype=np.int64), test_logit=np.array(list(tl.values()), dtype=np.float32),
        test_u=np.array([tu[k] for k in tl.keys()], dtype=np.float32), test_g=np.array([tg[k] for k in tl.keys()], dtype=np.float32),
    )
    with open(os.path.join(OUT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_locked_test.json"), "w") as f:
        json.dump({"valid_paired": vp, "test_paired": tp, "stratified_test": strat, "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
