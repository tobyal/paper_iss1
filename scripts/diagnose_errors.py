"""
First-Principles Error & Bias Diagnostic on PrimeVul VALID split (zero test access!).
Quantifies:
  1. Length-bias Spearman correlation between logit and log(len) on benign functions.
  2. P-C / P-Rank breakdown by function length bucket (<=512, 513-1024, 1025-2048, >2048).
  3. P-C / P-Rank breakdown by patch topology (Addition-Only vs Modify/Delete).
  4. Top-0.5% False Positive benign analysis (what crowds out VD-S @ FPR<=0.5%?).
"""
import argparse, difflib, json, os, sys
import numpy as np
from scipy.stats import spearmanr

DATA_ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/data"


def load_jsonl(fn):
    return [json.loads(l) for l in open(os.path.join(DATA_ROOT, fn), "r", encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds_npz", required=True)
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt")
    args = ap.parse_args()

    import torch
    cache = torch.load(args.cache_path, weights_only=False)
    vd = cache["valid"]
    idx_to_len = {int(vd["idx"][i]): int(vd["lengths"][i]) for i in range(len(vd["idx"]))}

    d = np.load(args.preds_npz)
    idx_to_logit = {int(k): float(v) for k, v in zip(d["valid_idx"], d["valid_logit"])}

    va_all = load_jsonl("primevul_valid.jsonl")
    va_pair = load_jsonl("primevul_valid_paired.jsonl")

    # 1. Length-bias correlation on benign functions
    ben_logits, ben_lens = [], []
    vul_logits, vul_lens = [], []
    for r in va_all:
        idx = int(r["idx"])
        l = idx_to_logit[idx]
        ln = idx_to_len[idx]
        if int(r["target"]) == 0:
            ben_logits.append(l); ben_lens.append(ln)
        else:
            vul_logits.append(l); vul_lens.append(ln)
    rho_ben, p_ben = spearmanr(ben_logits, ben_lens)
    rho_vul, p_vul = spearmanr(vul_logits, vul_lens)
    print(f"=== 1. LENGTH CONFOUNDER AUDIT (valid_all) ===")
    print(f"  Benign logit vs BPE-len: Spearman rho = {rho_ben:+.4f} (p={p_ben:.2e})")
    print(f"  Vuln   logit vs BPE-len: Spearman rho = {rho_vul:+.4f} (p={p_vul:.2e})")

    # Top-0.5% FP benigns
    ben_logits = np.array(ben_logits); ben_lens = np.array(ben_lens)
    thr_05 = np.quantile(ben_logits, 0.995)
    top_fp_mask = ben_logits >= thr_05
    pair_fix_idx = {int(r["idx"]) for r in va_pair if int(r["target"]) == 0}
    top_fp_are_patched = sum(1 for r in va_all if int(r["target"]) == 0 and idx_to_logit[int(r["idx"])] >= thr_05 and int(r["idx"]) in pair_fix_idx)
    print(f"  Top-0.5% FP benigns (n={top_fp_mask.sum()}): median_BPE_len={np.median(ben_lens[top_fp_mask]):.0f} vs all benign median={np.median(ben_lens):.0f}")
    print(f"  Patched f_fix functions inside Top-0.5% FPs: {top_fp_are_patched}/{top_fp_mask.sum()} ({100*top_fp_are_patched/max(1,top_fp_mask.sum()):.1f}%)")

    # 2 & 3. Paired breakdown by length & patch topology
    buckets = {"<=512": [], "513-1024": [], "1025-2048": [], ">2048": []}
    topos = {"add_only": [], "modify_or_del": []}
    for i in range(0, len(va_pair), 2):
        r0, r1 = va_pair[i], va_pair[i+1]
        vul, fix = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        lv = idx_to_logit[int(vul["idx"])]
        lx = idx_to_logit[int(fix["idx"])]
        blen = max(idx_to_len[int(vul["idx"])], idx_to_len[int(fix["idx"])])
        rec = (lv, lx, lv >= 0 and lx < 0, lv < 0 and lx >= 0, lv > lx + 1e-12, abs(lv - lx) <= 1e-12)
        if blen <= 512: buckets["<=512"].append(rec)
        elif blen <= 1024: buckets["513-1024"].append(rec)
        elif blen <= 2048: buckets["1025-2048"].append(rec)
        else: buckets[">2048"].append(rec)

        sm = difflib.SequenceMatcher(None, vul["func"].splitlines(), fix["func"].splitlines())
        n_del = sum(i2 - i1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("delete", "replace"))
        n_add = sum(j2 - j1 for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("insert", "replace"))
        if n_del == 0 and n_add > 0: topos["add_only"].append(rec)
        else: topos["modify_or_del"].append(rec)

    print(f"\n=== 2. PAIRED BREAKDOWN BY BPE LENGTH (valid_paired) ===")
    for k, arr in buckets.items():
        if not arr: continue
        pc = 100 * np.mean([x[2] for x in arr])
        pr = 100 * np.mean([x[3] for x in arr])
        prank = 100 * np.mean([x[4] for x in arr])
        ptie = 100 * np.mean([x[5] for x in arr])
        dlt = np.mean([x[0] - x[1] for x in arr])
        print(f"  {k:10s} (n={len(arr):3d}): P-C={pc:5.2f}% P-R={pr:5.2f}% Net={pc-pr:+6.2f}% | P-Rank={prank:5.2f}% Tie={ptie:5.2f}% | dLogit={dlt:+.4f}")

    print(f"\n=== 3. PAIRED BREAKDOWN BY PATCH TOPOLOGY (valid_paired) ===")
    for k, arr in topos.items():
        pc = 100 * np.mean([x[2] for x in arr])
        pr = 100 * np.mean([x[3] for x in arr])
        prank = 100 * np.mean([x[4] for x in arr])
        ptie = 100 * np.mean([x[5] for x in arr])
        dlt = np.mean([x[0] - x[1] for x in arr])
        print(f"  {k:14s} (n={len(arr):3d}): P-C={pc:5.2f}% P-R={pr:5.2f}% Net={pc-pr:+6.2f}% | P-Rank={prank:5.2f}% Tie={ptie:5.2f}% | dLogit={dlt:+.4f}")


if __name__ == "__main__":
    main()
