"""
Pre-tokenize all PrimeVul splits once with UniXcoder (or any HF tokenizer) using multiprocessing,
and compute TRAINING-ONLY token-level causal diff spans for primevul_train_paired.jsonl.
Zero diffs or metadata are ever exposed at valid/test inference time.
"""
import argparse
import difflib
import json
import os
import time
from multiprocessing import Pool
import numpy as np
import torch
from transformers import AutoTokenizer

DATA_ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/data"
_TOK = None
_MAX_LEN = 4096


def _init_worker(model_dir, max_len):
    global _TOK, _MAX_LEN
    _TOK = AutoTokenizer.from_pretrained(model_dir)
    _MAX_LEN = max_len


def _tok_batch(funcs):
    out = _TOK(
        funcs,
        add_special_tokens=False,
        truncation=True,
        max_length=_MAX_LEN,
        return_attention_mask=False,
    )["input_ids"]
    return out


def tokenize_split(jsonl_path, model_dir, max_len=4096, workers=16, chunk_size=1024):
    rows = [json.loads(l) for l in open(jsonl_path, "r", encoding="utf-8")]
    funcs = [r["func"] for r in rows]
    idxs = np.array([int(r["idx"]) for r in rows], dtype=np.int64)
    targets = np.array([int(r["target"]) for r in rows], dtype=np.int8)
    cwes = []
    for r in rows:
        c = r.get("cwe") or []
        if isinstance(c, str):
            c = [c]
        cwes.append(c[0] if len(c) > 0 else "NONE")

    chunks = [funcs[i : i + chunk_size] for i in range(0, len(funcs), chunk_size)]
    with Pool(workers, initializer=_init_worker, initargs=(model_dir, max_len)) as pool:
        results = pool.map(_tok_batch, chunks)

    all_ids = [seq for part in results for seq in part]
    # Pack as flat int32 array + offsets for ultra-fast loading & tiny RAM
    lengths = np.array([len(s) for s in all_ids], dtype=np.int32)
    offsets = np.zeros(len(all_ids) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat = np.empty(int(offsets[-1]), dtype=np.int32)
    for i, s in enumerate(all_ids):
        if len(s) > 0:
            flat[offsets[i] : offsets[i + 1]] = s

    return {
        "idx": idxs,
        "target": targets,
        "lengths": lengths,
        "offsets": offsets,
        "flat_ids": flat,
        "cwe": cwes,
    }


def _diff_pair_worker(pair):
    v_ids, x_ids = pair
    sm = difflib.SequenceMatcher(None, v_ids, x_ids, autojunk=False)
    v_del = []
    v_ins = []
    x_add = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag in ("delete", "replace"):
            v_del.append((i1, i2))
        if tag == "insert":
            # Anchor around exact missing-guard site in f_vul
            lo = max(0, i1 - 6)
            hi = min(len(v_ids), i1 + 6)
            v_ins.append((lo, hi))
        if tag in ("insert", "replace"):
            x_add.append((j1, j2))
    return v_del, v_ins, x_add


def build_train_pair_diffs(train_data, pair_jsonl_path, workers=16):
    idx_to_pos = {int(idx): i for i, idx in enumerate(train_data["idx"])}
    rows = [json.loads(l) for l in open(pair_jsonl_path, "r", encoding="utf-8")]
    assert len(rows) % 2 == 0
    offsets = train_data["offsets"]
    flat = train_data["flat_ids"]

    pair_positions = []
    pair_seqs = []
    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        vul, fix = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vp = idx_to_pos[int(vul["idx"])]
        xp = idx_to_pos[int(fix["idx"])]
        v_ids = flat[offsets[vp] : offsets[vp + 1]].tolist()
        x_ids = flat[offsets[xp] : offsets[xp + 1]].tolist()
        pair_positions.append((vp, xp))
        pair_seqs.append((v_ids, x_ids))

    with Pool(workers) as pool:
        diffs = pool.map(_diff_pair_worker, pair_seqs)

    return {
        "pair_positions": np.array(pair_positions, dtype=np.int32),
        "v_del_spans": [d[0] for d in diffs],
        "v_ins_spans": [d[1] for d in diffs],
        "x_add_spans": [d[2] for d in diffs],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    ap.add_argument("--out_path", default="/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt")
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    cache = {"model_dir": args.model_dir, "max_len": args.max_len}
    for split in ["train", "valid", "test"]:
        ts = time.time()
        p = os.path.join(DATA_ROOT, f"primevul_{split}.jsonl")
        cache[split] = tokenize_split(p, args.model_dir, args.max_len, args.workers)
        print(f"Tokenized {split}: n={len(cache[split]['idx'])}, flat_tokens={len(cache[split]['flat_ids']):,}, time={time.time()-ts:.1f}s")

    ts = time.time()
    cache["train_pairs"] = build_train_pair_diffs(
        cache["train"], os.path.join(DATA_ROOT, "primevul_train_paired.jsonl"), args.workers
    )
    print(f"Built train_pairs diffs: n_pairs={len(cache['train_pairs']['pair_positions'])}, time={time.time()-ts:.1f}s")

    # Verify valid_paired and test_paired are 100% subsets of valid/test
    for split in ["valid", "test"]:
        s_idx = set(int(x) for x in cache[split]["idx"])
        p_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, f"primevul_{split}_paired.jsonl"))]
        missing = sum(1 for r in p_rows if int(r["idx"]) not in s_idx)
        print(f"Verify {split}_paired in {split}: {len(p_rows)-missing}/{len(p_rows)} present")

    torch.save(cache, args.out_path)
    print(f"Saved cache to {args.out_path} ({os.path.getsize(args.out_path)/1e6:.1f} MB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
