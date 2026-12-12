"""
Unified, Reproducible, Zero-Leakage Autoresearch Trainer for PrimeVul (ICSE 2025).
Supports:
  - Exact official PrimeVul baselines (B0: BCE, B1: Weighted BCE, B2: CA-CLR)
  - Modular Dual-Evidence Causal Multi-Window Vulnerability Detection:
      * Multi-window long-context encoding (win_len=512 or 1024, up to K windows)
      * Length-deconfounded + Hard-Negative Dual-Stream sampling
      * Direct Signed Pairwise Causal Margin + Centered Pairwise Anchor
      * Training-Only Privileged Diff-Guided Dual-Evidence (Hazard vs Guard) Localization
      * Cross-Batch Top-0.5% FIFO Queue Differentiable VD-S (pAUC) Loss
      * Strict single-function zero-leakage inference on valid / locked test
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_harness import evaluate_predictions, format_summary, DATA_ROOT
from models import UniXcoderBaseline, DualEvidenceVulNet


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_seq(split_dict, pos):
    s = int(split_dict["offsets"][pos])
    e = int(split_dict["offsets"][pos + 1])
    return split_dict["flat_ids"][s:e]


def slice_windows(token_ids, win_len, stride, max_windows, cls_id, sep_id):
    """
    Slice raw code token_ids (no special tokens) into 1..max_windows overlapping windows.
    Each window has [cls_id] + chunk + [sep_id], length <= win_len.
    Returns list of (win_ids_list, code_start_offset_in_orig, code_len).
    """
    cap = win_len - 2
    n = len(token_ids)
    if n == 0:
        return [([cls_id, sep_id], 0, 0)]
    if n <= cap or max_windows == 1:
        chunk = token_ids[:cap].tolist() if isinstance(token_ids, np.ndarray) else list(token_ids[:cap])
        return [([cls_id] + chunk + [sep_id], 0, len(chunk))]

    windows = []
    start = 0
    while start < n and len(windows) < max_windows:
        end = min(n, start + cap)
        chunk = token_ids[start:end].tolist() if isinstance(token_ids, np.ndarray) else list(token_ids[start:end])
        windows.append(([cls_id] + chunk + [sep_id], start, len(chunk)))
        if end >= n:
            break
        start += stride
    return windows


def pack_window_batch(seqs, win_len, stride, max_windows, cls_id, sep_id, pad_id, diff_spans_list=None):
    """
    Pack a list of code token sequences into padded window tensors.
    Optionally builds exact token-level binary masks aligned with each window (TRAINING ONLY!).
    """
    all_wins = []
    all_offsets = []
    all_clens = []
    func_win_counts = []
    win_to_func = []

    for fi, seq in enumerate(seqs):
        ws = slice_windows(seq, win_len, stride, max_windows, cls_id, sep_id)
        func_win_counts.append(len(ws))
        for w_ids, st, cl in ws:
            all_wins.append(w_ids)
            all_offsets.append(st)
            all_clens.append(cl)
            win_to_func.append(fi)

    max_l = max(len(w) for w in all_wins)
    max_l = min(win_len, ((max_l + 7) // 8) * 8)
    W = len(all_wins)
    # Fast numpy->torch packing (avoids per-window torch.tensor overhead)
    in_np = np.full((W, max_l), pad_id, dtype=np.int64)
    attn_np = np.zeros((W, max_l), dtype=np.int64)
    code_np = np.zeros((W, max_l), dtype=bool)
    for wi, w in enumerate(all_wins):
        lw = len(w)
        in_np[wi, :lw] = w
        attn_np[wi, :lw] = 1
        if lw > 2:
            code_np[wi, 1 : lw - 1] = True
    input_ids = torch.from_numpy(in_np)
    attn_mask = torch.from_numpy(attn_np)
    code_mask = torch.from_numpy(code_np)

    diff_mask = None
    if diff_spans_list is not None:
        diff_mask = torch.zeros((W, max_l), dtype=torch.float32)
        for wi in range(W):
            fi = win_to_func[wi]
            spans = diff_spans_list[fi]
            if not spans:
                continue
            st = all_offsets[wi]
            cl = all_clens[wi]
            en = st + cl
            for a, b in spans:
                lo = max(a, st)
                hi = min(b, en)
                if hi > lo:
                    diff_mask[wi, (lo - st + 1) : (hi - st + 1)] = 1.0

    return input_ids, attn_mask, code_mask, func_win_counts, diff_mask


class FIFOQueue:
    """Detached ring buffer of realistic benign logits for online FPR=0.5% threshold estimation."""

    def __init__(self, max_size=4096):
        self.max_size = max_size
        self.buf = np.empty(max_size, dtype=np.float32)
        self.count = 0
        self.ptr = 0

    def push(self, vals_np):
        vals = np.asarray(vals_np, dtype=np.float32).reshape(-1)
        n = len(vals)
        if n == 0:
            return
        if n >= self.max_size:
            self.buf[:] = vals[-self.max_size :]
            self.count = self.max_size
            self.ptr = 0
            return
        end = self.ptr + n
        if end <= self.max_size:
            self.buf[self.ptr : end] = vals
        else:
            k = self.max_size - self.ptr
            self.buf[self.ptr :] = vals[:k]
            self.buf[: n - k] = vals[k:]
        self.ptr = end % self.max_size
        self.count = min(self.max_size, self.count + n)

    def quantile(self, q):
        if self.count < 64:
            return None
        return float(np.quantile(self.buf[: self.count], q))


def build_length_matched_neg_probs(train_dict):
    """
    Compute sampling weights over train_all benign functions so that length-matched
    sampling aligns benign length distribution with vulnerable function lengths (breaking 4.5x bias!).
    """
    targets = train_dict["target"]
    lengths = train_dict["lengths"]
    pos_lens = lengths[targets == 1]
    neg_idx = np.where(targets == 0)[0]
    neg_lens = lengths[neg_idx]

    bins = np.linspace(np.log1p(1), np.log1p(4096), 21)
    pos_hist, _ = np.histogram(np.log1p(pos_lens), bins=bins)
    neg_hist, _ = np.histogram(np.log1p(neg_lens), bins=bins)
    pos_p = (pos_hist + 1.0) / (pos_hist.sum() + len(pos_hist))
    neg_p = (neg_hist + 1.0) / (neg_hist.sum() + len(neg_hist))
    ratio = pos_p / neg_p

    bin_ids = np.clip(np.digitize(np.log1p(neg_lens), bins) - 1, 0, len(ratio) - 1)
    weights = ratio[bin_ids].astype(np.float64)
    weights /= weights.sum()
    return neg_idx, weights


@torch.no_grad()
def predict_split(model, split_dict, args, cls_id, sep_id, pad_id, device, extra_rows=None):
    """
    Zero-leakage single-function inference over all functions in split_dict (plus optional extra_rows
    for the 1 test_paired sample absent from test_all). Uses dynamic length sorting for 4x speedup.
    """
    model.eval()
    n = len(split_dict["idx"])
    seqs = [get_seq(split_dict, i) for i in range(n)]
    idxs = [int(split_dict["idx"][i]) for i in range(n)]

    if extra_rows:
        seen = set(idxs)
        for r_idx, r_toks in extra_rows:
            if r_idx not in seen:
                seqs.append(r_toks)
                idxs.append(r_idx)
                seen.add(r_idx)

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    idx_to_logit = {}

    pos = 0
    total = len(order)
    max_wins_per_batch = args.eval_max_windows_per_batch
    while pos < total:
        batch_indices = []
        est_wins = 0
        while pos < total and len(batch_indices) < args.eval_batch_size:
            oi = order[pos]
            L = len(seqs[oi])
            w_cnt = 1 if (args.max_windows == 1 or L <= args.win_len - 2) else min(
                args.max_windows, 1 + max(0, math.ceil((L - (args.win_len - 2)) / args.stride))
            )
            if batch_indices and (est_wins + w_cnt > max_wins_per_batch):
                break
            batch_indices.append(oi)
            est_wins += w_cnt
            pos += 1

        batch_seqs = [seqs[i] for i in batch_indices]
        in_ids, attn, cmask, fwc, _ = pack_window_batch(
            batch_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id
        )
        in_ids = in_ids.to(device, non_blocking=True)
        attn = attn.to(device, non_blocking=True)
        cmask = cmask.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if args.arch == "baseline":
                logits = model(in_ids, attn)
            else:
                out = model(in_ids, attn, cmask, fwc, return_token_logits=False)
                logits = out["logits"]

        logits_np = logits.float().cpu().numpy()
        for bi, oi in enumerate(batch_indices):
            idx_to_logit[idxs[oi]] = float(logits_np[bi])

    return idx_to_logit


def make_length_bucketed_batches(indices, lengths, batch_size, rng, mega_mult=32):
    """
    Mathematically unbiased full-pass batching that cuts padding waste by ~3.5-4x:
    shuffle -> split into megabatches -> sort each megabatch by length -> slice batches -> shuffle batches.
    """
    perm = rng.permutation(indices)
    mega = batch_size * mega_mult
    batches = []
    for st in range(0, len(perm), mega):
        chunk = perm[st : st + mega]
        order = np.argsort(lengths[chunk])
        chunk = chunk[order]
        for b in range(0, len(chunk), batch_size):
            batches.append(chunk[b : b + batch_size])
    b_perm = rng.permutation(len(batches))
    return [batches[i] for i in b_perm]


def compute_diff_loc_loss(tok_logits, diff_mask, code_mask, pos_weight=8.0):
    valid = code_mask.bool()
    if valid.sum() == 0:
        return tok_logits.new_zeros(())
    logits_v = tok_logits[valid]
    targets_v = diff_mask[valid]
    pw = torch.tensor(pos_weight, device=tok_logits.device, dtype=logits_v.dtype)
    return F.binary_cross_entropy_with_logits(logits_v, targets_v, pos_weight=pw)


def compute_focal_bce(logits, targets, pos_weight=1.0, gamma=0.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if gamma > 0.0:
        p = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, p, 1.0 - p)
        bce = ((1.0 - pt).clamp(min=1e-4) ** gamma) * bce
    if pos_weight != 1.0:
        w = torch.where(
            targets > 0.5,
            torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype),
            torch.ones_like(targets),
        )
        bce = bce * w
    return bce.mean()


def append_ledger(ledger_path, row_dict):
    os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
    exists = os.path.exists(ledger_path)
    fields = list(row_dict.keys())
    with open(ledger_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if not exists:
            w.writeheader()
        w.writerow(row_dict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt")
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/results")
    ap.add_argument("--ckpt_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints")
    ap.add_argument("--arch", choices=["baseline", "dual_ev"], default="baseline")
    ap.add_argument("--use_dual_evidence", action="store_true")
    ap.add_argument("--aux_diff_only", action="store_true")
    ap.add_argument("--topk_tokens", type=int, default=8)
    ap.add_argument("--win_len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--max_windows", type=int, default=1)
    ap.add_argument("--sampling", choices=["full", "dual_stream", "paired_only"], default="full")
    ap.add_argument("--neg_per_epoch", type=int, default=20000)
    ap.add_argument("--len_match_frac", type=float, default=0.5)
    ap.add_argument("--hard_mine_frac", type=float, default=0.0)
    ap.add_argument("--pair_batch_size", type=int, default=8)
    ap.add_argument("--unpaired_batch_size", type=int, default=32)
    ap.add_argument("--eval_batch_size", type=int, default=128)
    ap.add_argument("--eval_max_windows_per_batch", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr_mult", type=float, default=5.0)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.08)
    ap.add_argument("--pos_weight", type=float, default=1.0)
    ap.add_argument("--focal_gamma", type=float, default=0.0)
    ap.add_argument("--loss_pair_w", type=float, default=0.0)
    ap.add_argument("--pair_margin", type=float, default=2.0)
    ap.add_argument("--pair_bce_w", type=float, default=0.0)
    ap.add_argument("--loss_diff_w", type=float, default=0.0)
    ap.add_argument("--diff_pos_weight", type=float, default=10.0)
    ap.add_argument("--loss_vds_w", type=float, default=0.0)
    ap.add_argument("--vds_margin", type=float, default=1.5)
    ap.add_argument("--vds_topk_neg", type=int, default=4)
    ap.add_argument("--loss_invar_w", type=float, default=0.0)
    ap.add_argument("--loss_decorr_w", type=float, default=0.0)
    ap.add_argument("--loss_caclr_w", type=float, default=0.0)
    ap.add_argument("--init_ckpt", type=str, default="")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--select_metric", choices=["composite", "f1", "vds", "pc"], default="composite")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unlock_test", action="store_true")
    ap.add_argument("--save_preds", action="store_true")
    ap.add_argument("--keep_ckpt", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    print(
        f"=== EXP: {args.exp_name} | arch={args.arch} dual={args.use_dual_evidence} "
        f"win={args.win_len}x{args.max_windows} sampling={args.sampling} seed={args.seed} ===",
        flush=True,
    )
    cache = torch.load(args.cache_path, weights_only=False)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id
    pad_id = tok.pad_token_id

    train_d = cache["train"]
    valid_d = cache["valid"]
    test_d = cache["test"]
    tp_d = cache["train_pairs"]

    extra_test_rows = []
    if args.unlock_test:
        test_seen = set(int(x) for x in test_d["idx"])
        with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if int(r["idx"]) not in test_seen:
                    ids = np.array(
                        tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096),
                        dtype=np.int32,
                    )
                    extra_test_rows.append((int(r["idx"]), ids))

    if args.arch == "baseline":
        model = UniXcoderBaseline(args.model_dir).to(device)
    else:
        model = DualEvidenceVulNet(
            args.model_dir,
            use_dual_evidence=args.use_dual_evidence,
            topk_tokens=args.topk_tokens,
            aux_diff_only=args.aux_diff_only,
        ).to(device)

    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable()

    if args.init_ckpt and os.path.exists(args.init_ckpt):
        sd = torch.load(args.init_ckpt, weights_only=True, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"Loaded init_ckpt={args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)

    enc_params, head_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder."):
            enc_params.append((n, p))
        else:
            head_params.append((n, p))

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    opt_groups = [
        {"params": [p for n, p in enc_params if not any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": [p for n, p in enc_params if any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.0},
        {"params": [p for n, p in head_params if not any(nd in n for nd in no_decay)], "lr": args.lr * args.head_lr_mult, "weight_decay": args.weight_decay},
        {"params": [p for n, p in head_params if any(nd in n for nd in no_decay)], "lr": args.lr * args.head_lr_mult, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(opt_groups)

    pos_indices = np.where(train_d["target"] == 1)[0]
    neg_indices, neg_len_weights = build_length_matched_neg_probs(train_d)
    n_pairs = len(tp_d["pair_positions"])

    if args.sampling == "full":
        steps_per_epoch = math.ceil(len(train_d["idx"]) / args.unpaired_batch_size)
    elif args.sampling == "paired_only":
        steps_per_epoch = math.ceil(n_pairs / args.pair_batch_size)
    else:
        n_unp = len(pos_indices) + args.neg_per_epoch
        steps_per_epoch = math.ceil(n_unp / args.unpaired_batch_size)

    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * args.warmup_ratio), num_training_steps=total_steps
    )

    neg_queue = FIFOQueue(max_size=4096)
    hard_neg_scores = np.full(len(neg_indices), -10.0, dtype=np.float32)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt = os.path.join(args.ckpt_dir, f"{args.exp_name}_seed{args.seed}_best.pt")
    best_score = -1e9
    best_valid_eval = None
    best_epoch = -1

    def score_for_selection(ev):
        u, p = ev["unpaired"], ev["paired"]
        if args.select_metric == "f1":
            return u["F1@0.5"]
        elif args.select_metric == "vds":
            return -u["VD-S"]
        elif args.select_metric == "pc":
            return p["P-C@0.5"]
        else:
            return (100.0 - u["VD-S"]) * 0.45 + u["PR-AUC"] * 0.30 + p["P-C@0.5"] * 0.80 + (p["P-Rank"] - 50.0) * 0.40

    rng = np.random.default_rng(args.seed)

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        loss_sums = {"tot": 0.0, "bce": 0.0, "pair": 0.0, "diff": 0.0, "vds": 0.0, "inv": 0.0, "clr": 0.0}
        n_steps = 0

        if args.sampling == "full":
            batches = make_length_bucketed_batches(
                np.arange(len(train_d["idx"])), train_d["lengths"], args.unpaired_batch_size, rng
            )
            for bi, b_pos in enumerate(batches):
                seqs = [get_seq(train_d, i) for i in b_pos]
                y = torch.tensor(train_d["target"][b_pos], dtype=torch.float32, device=device)
                in_ids, attn, cmask, fwc, _ = pack_window_batch(
                    seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id
                )
                in_ids, attn, cmask = in_ids.to(device), attn.to(device), cmask.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if args.arch == "baseline":
                        logits = model(in_ids, attn)
                    else:
                        logits = model(in_ids, attn, cmask, fwc)["logits"]
                    loss = compute_focal_bce(logits, y, pos_weight=args.pos_weight, gamma=args.focal_gamma)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                loss_sums["tot"] += float(loss.item())
                loss_sums["bce"] += float(loss.item())
                n_steps += 1
                if (bi + 1) % 1000 == 0:
                    print(f"  [Ep {ep}] step {bi+1}/{len(batches)} ({time.time()-ep_t0:.0f}s) loss={loss_sums['tot']/n_steps:.4f}", flush=True)

        elif args.sampling == "paired_only":
            p_order = rng.permutation(n_pairs)
            for st in range(0, n_pairs, args.pair_batch_size):
                bp = p_order[st : st + args.pair_batch_size]
                vp_list = [int(tp_d["pair_positions"][i][0]) for i in bp]
                xp_list = [int(tp_d["pair_positions"][i][1]) for i in bp]
                seqs = [get_seq(train_d, p) for p in vp_list] + [get_seq(train_d, p) for p in xp_list]
                B = len(bp)
                haz_spans = [tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i] for i in bp] + [[] for _ in bp]
                grd_spans = [[] for _ in bp] + [tp_d["x_add_spans"][i] for i in bp]
                in_ids, attn, cmask, fwc, haz_m = pack_window_batch(
                    seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, diff_spans_list=haz_spans
                )
                _, _, _, _, grd_m = pack_window_batch(
                    seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, diff_spans_list=grd_spans
                )
                in_ids, attn, cmask = in_ids.to(device), attn.to(device), cmask.to(device)
                haz_m, grd_m = haz_m.to(device), grd_m.to(device)
                y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if args.arch == "baseline":
                        logits = model(in_ids, attn)
                        out = {"logits": logits}
                    else:
                        out = model(in_ids, attn, cmask, fwc, return_token_logits=(args.loss_diff_w > 0))
                        logits = out["logits"]
                    l_bce = compute_focal_bce(logits, y, pos_weight=1.0, gamma=args.focal_gamma)
                    z_v, z_x = logits[:B], logits[B:]
                    l_pair = F.softplus(args.pair_margin - (z_v - z_x)).mean() if args.loss_pair_w > 0 else logits.new_zeros(())
                    l_diff = logits.new_zeros(())
                    if args.loss_diff_w > 0 and args.use_dual_evidence:
                        l_diff = 0.5 * (
                            compute_diff_loc_loss(out["haz_logits"], haz_m, cmask, pos_weight=args.diff_pos_weight)
                            + compute_diff_loc_loss(out["grd_logits"], grd_m, cmask, pos_weight=args.diff_pos_weight)
                        )
                    loss = l_bce + args.loss_pair_w * l_pair + args.loss_diff_w * l_diff
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                loss_sums["tot"] += float(loss.item())
                loss_sums["bce"] += float(l_bce.item())
                loss_sums["pair"] += float(l_pair.item())
                loss_sums["diff"] += float(l_diff.item())
                n_steps += 1

        else:
            # === DUAL-STREAM DECONFOUNDED TRAINING ===
            n_neg_tot = args.neg_per_epoch
            n_hard = int(n_neg_tot * args.hard_mine_frac) if ep > 1 else 0
            n_len = int((n_neg_tot - n_hard) * args.len_match_frac)
            n_uni = n_neg_tot - n_hard - n_len

            chosen_negs = []
            if n_hard > 0:
                top_k_pool = np.argsort(-hard_neg_scores)[: max(n_hard * 2, 1000)]
                chosen_negs.append(neg_indices[rng.choice(top_k_pool, size=n_hard, replace=False)])
            if n_len > 0:
                chosen_negs.append(rng.choice(neg_indices, size=min(n_len, len(neg_indices)), replace=False, p=neg_len_weights))
            if n_uni > 0:
                if n_uni >= len(neg_indices):
                    chosen_negs.append(neg_indices.copy())
                else:
                    chosen_negs.append(rng.choice(neg_indices, size=n_uni, replace=False))

            # NOTE: when using length-decorrelation, mix lengths within batches (mega_mult=1 = random)
            # so each batch has true length variance for covariance estimation!
            unp_pool = np.concatenate([pos_indices] + chosen_negs)
            if args.loss_decorr_w > 0:
                rng.shuffle(unp_pool)
                unp_batches = [
                    unp_pool[i : i + args.unpaired_batch_size]
                    for i in range(0, len(unp_pool), args.unpaired_batch_size)
                ]
            else:
                unp_batches = make_length_bucketed_batches(
                    unp_pool, train_d["lengths"], args.unpaired_batch_size, rng, mega_mult=16
                )
            pair_order = rng.permutation(n_pairs)
            pair_batches = [
                pair_order[i : i + args.pair_batch_size]
                for i in range(0, n_pairs, args.pair_batch_size)
            ]

            neg_pos_to_local = {int(g): i for i, g in enumerate(neg_indices)} if args.hard_mine_frac > 0 else None

            n_unp_batches = len(unp_batches)
            n_pair_batches = len(pair_batches)
            n_iter = n_unp_batches
            # Evenly space exactly 1 pass of pair_batches across n_iter unpaired steps (no pair overfitting!)
            if n_pair_batches >= n_iter:
                pair_schedule = set(range(n_iter))
            else:
                pair_schedule = set(np.linspace(0, n_iter - 1, n_pair_batches, dtype=int).tolist())
            pair_cursor = 0

            for step_i in range(n_iter):
                if step_i > 0 and step_i % 1000 == 0:
                    print(f"  [Ep {ep}] step {step_i}/{n_iter} ({time.time()-ep_t0:.0f}s) loss={loss_sums['tot']/n_steps:.4f} (bce={loss_sums['bce']/n_steps:.4f} pair={loss_sums['pair']/n_steps:.4f} diff={loss_sums['diff']/n_steps:.4f})", flush=True)
                optimizer.zero_grad(set_to_none=True)

                # --- Stream A: Unpaired Realistic Batch ---
                u_pos = unp_batches[step_i]
                u_seqs = [get_seq(train_d, i) for i in u_pos]
                u_y = torch.tensor(train_d["target"][u_pos], dtype=torch.float32, device=device)
                u_ids, u_attn, u_cm, u_fwc, _ = pack_window_batch(
                    u_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id
                )
                u_ids, u_attn, u_cm = u_ids.to(device), u_attn.to(device), u_cm.to(device)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if args.arch == "baseline":
                        u_logits = model(u_ids, u_attn)
                    else:
                        u_out = model(u_ids, u_attn, u_cm, u_fwc, return_token_logits=False)
                        u_logits = u_out["logits"]

                    l_bce = compute_focal_bce(u_logits, u_y, pos_weight=args.pos_weight, gamma=args.focal_gamma)

                    neg_mask_b = u_y < 0.5
                    pos_mask_b = u_y > 0.5
                    if neg_mask_b.any():
                        neg_vals = u_logits[neg_mask_b].detach().float().cpu().numpy()
                        neg_queue.push(neg_vals)
                        if neg_pos_to_local is not None:
                            for gp, val in zip(u_pos[neg_mask_b.cpu().numpy()], neg_vals):
                                li = neg_pos_to_local.get(int(gp))
                                if li is not None:
                                    hard_neg_scores[li] = float(val)

                    l_vds = u_logits.new_zeros(())
                    if args.loss_vds_w > 0 and pos_mask_b.any() and neg_mask_b.any():
                        # Symmetric Top-k Hard-Negative Pairwise Ranking (Direct Smooth pAUC/VD-S Surrogate)
                        # Zero global intercept drift: pushes z_pos UP and hardest z_neg DOWN symmetrically!
                        z_p = u_logits[pos_mask_b]
                        z_n = u_logits[neg_mask_b]
                        k_h = min(args.vds_topk_neg, z_n.numel())
                        z_nh = torch.topk(z_n, k=k_h).values  # hardest negatives in batch
                        # Pairwise matrix: (n_pos, k_h)
                        diff_mat = z_p.unsqueeze(1) - z_nh.unsqueeze(0)
                        l_vds = F.softplus(args.vds_margin - diff_mat).mean()

                    l_decorr = u_logits.new_zeros(())
                    if args.loss_decorr_w > 0 and neg_mask_b.sum() >= 6:
                        # Conditional Benign Length-Decorrelation: enforce z(f) _|_ log(len) | Y=0
                        z_n = u_logits[neg_mask_b].float()
                        n_lens = torch.tensor(
                            np.log1p(train_d["lengths"][u_pos[neg_mask_b.cpu().numpy()]]),
                            dtype=torch.float32,
                            device=device,
                        )
                        z_c = z_n - z_n.mean()
                        l_c = n_lens - n_lens.mean()
                        denom = torch.sqrt((z_c * z_c).mean() + 1e-4) * torch.sqrt((l_c * l_c).mean() + 1e-4)
                        if float(l_c.std().item()) > 0.05:
                            corr = (z_c * l_c).mean() / denom
                            l_decorr = corr * corr

                    loss_a = l_bce + args.loss_vds_w * l_vds + args.loss_decorr_w * l_decorr

                loss_a.backward()

                # --- Stream B: Counterfactual Paired Batch (1x/epoch evenly spaced!) ---
                l_pair_val = 0.0
                l_diff_val = 0.0
                l_inv_val = 0.0
                l_clr_val = 0.0
                if (
                    step_i in pair_schedule
                    and pair_cursor < n_pair_batches
                    and (args.loss_pair_w > 0 or args.pair_bce_w > 0 or args.loss_diff_w > 0 or args.loss_caclr_w > 0)
                ):
                    bp = pair_batches[pair_cursor]
                    pair_cursor += 1
                    B = len(bp)
                    vp_list = [int(tp_d["pair_positions"][i][0]) for i in bp]
                    xp_list = [int(tp_d["pair_positions"][i][1]) for i in bp]
                    p_seqs = [get_seq(train_d, p) for p in vp_list] + [get_seq(train_d, p) for p in xp_list]

                    haz_spans = [tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i] for i in bp] + [[] for _ in bp]
                    grd_spans = [[] for _ in bp] + [tp_d["x_add_spans"][i] for i in bp]

                    p_ids, p_attn, p_cm, p_fwc, haz_m = pack_window_batch(
                        p_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id,
                        diff_spans_list=haz_spans if args.loss_diff_w > 0 else None,
                    )
                    if args.loss_diff_w > 0:
                        _, _, _, _, grd_m = pack_window_batch(
                            p_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id,
                            diff_spans_list=grd_spans,
                        )
                        haz_m, grd_m = haz_m.to(device), grd_m.to(device)
                    p_ids, p_attn, p_cm = p_ids.to(device), p_attn.to(device), p_cm.to(device)
                    p_y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if args.arch == "baseline":
                            p_logits, p_emb = model(p_ids, p_attn, return_emb=True)
                            p_out = {"logits": p_logits, "func_emb": p_emb}
                        else:
                            p_out = model(p_ids, p_attn, p_cm, p_fwc, return_token_logits=(args.loss_diff_w > 0))
                            p_logits = p_out["logits"]
                            p_emb = p_out["func_emb"]

                        z_v, z_x = p_logits[:B], p_logits[B:]
                        loss_b = p_logits.new_zeros(())

                        if args.loss_pair_w > 0:
                            l_pair = F.softplus(args.pair_margin - (z_v - z_x)).mean()
                            loss_b = loss_b + args.loss_pair_w * l_pair
                            l_pair_val = float(l_pair.item())

                        if args.pair_bce_w > 0:
                            l_pbce = F.binary_cross_entropy_with_logits(p_logits, p_y)
                            loss_b = loss_b + args.pair_bce_w * l_pbce

                        if args.loss_diff_w > 0 and args.use_dual_evidence:
                            l_haz = compute_diff_loc_loss(p_out["haz_logits"], haz_m, p_cm, pos_weight=args.diff_pos_weight)
                            l_grd = compute_diff_loc_loss(p_out["grd_logits"], grd_m, p_cm, pos_weight=args.diff_pos_weight)
                            u_v, u_x = p_out["u_score"][:B], p_out["u_score"][B:]
                            g_v, g_x = p_out["g_score"][:B], p_out["g_score"][B:]
                            l_dual_rank = 0.5 * (
                                F.softplus(0.5 - (u_v - u_x)).mean()
                                + F.softplus(0.5 - (g_x - g_v)).mean()
                            )
                            l_diff = 0.5 * (l_haz + l_grd) + 0.5 * l_dual_rank
                            loss_b = loss_b + args.loss_diff_w * l_diff
                            l_diff_val = float(l_diff.item())

                        if args.loss_invar_w > 0 and args.use_dual_evidence:
                            z_cv, z_cx = p_out["z_ctx"][:B], p_out["z_ctx"][B:]
                            l_inv = F.smooth_l1_loss(z_cv, z_cx.detach())
                            loss_b = loss_b + args.loss_invar_w * l_inv
                            l_inv_val = float(l_inv.item())

                        if args.loss_caclr_w > 0:
                            if args.arch == "baseline":
                                _, p_emb2 = model(p_ids, p_attn, return_emb=True)
                            else:
                                p_emb2 = model(p_ids, p_attn, p_cm, p_fwc)["func_emb"]
                            z1 = F.normalize(p_emb, dim=-1)
                            z2 = F.normalize(p_emb2, dim=-1)
                            sim = torch.matmul(z1, z2.T) / 0.1
                            same_cls = p_y.unsqueeze(1) == p_y.unsqueeze(0)
                            eye = torch.eye(2 * B, device=device, dtype=torch.bool)
                            sim = sim.masked_fill(same_cls & (~eye), -1e4)
                            l_clr = F.cross_entropy(sim, torch.arange(2 * B, device=device))
                            loss_b = loss_b + args.loss_caclr_w * l_clr
                            l_clr_val = float(l_clr.item())

                    loss_b.backward()
                    tot_step = float(loss_a.item()) + float(loss_b.item())
                else:
                    tot_step = float(loss_a.item())

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                loss_sums["tot"] += tot_step
                loss_sums["bce"] += float(l_bce.item())
                loss_sums["vds"] += float(l_vds.item())
                loss_sums["pair"] += l_pair_val
                loss_sums["diff"] += l_diff_val
                loss_sums["inv"] += l_inv_val
                loss_sums["clr"] += l_clr_val
                n_steps += 1

        # === Evaluate strictly on VALID ===
        eval_t0 = time.time()
        val_logits = predict_split(model, valid_d, args, cls_id, sep_id, pad_id, device)
        val_ev = evaluate_predictions(val_logits, split="valid")
        sel = score_for_selection(val_ev)
        is_best = sel > best_score
        if is_best:
            best_score = sel
            best_valid_eval = val_ev
            best_epoch = ep
            torch.save(model.state_dict(), best_ckpt)

        avg = {k: v / max(1, n_steps) for k, v in loss_sums.items()}
        print(
            f"Ep {ep}/{args.epochs} ({time.time()-ep_t0:.0f}s, eval {time.time()-eval_t0:.0f}s) "
            f"loss={avg['tot']:.3f} (bce={avg['bce']:.3f} pair={avg['pair']:.3f} diff={avg['diff']:.3f} vds={avg['vds']:.3f}) "
            f"sel={sel:.2f}{'*' if is_best else ''}\n  {format_summary(val_ev)}",
            flush=True,
        )

    summary = {
        "exp_name": args.exp_name,
        "seed": args.seed,
        "args": vars(args),
        "best_epoch": best_epoch,
        "best_sel_score": round(best_score, 4),
        "valid": best_valid_eval,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    if args.unlock_test:
        print(f"Loading best checkpoint (ep {best_epoch}) for LOCKED TEST evaluation...", flush=True)
        model.load_state_dict(torch.load(best_ckpt, weights_only=True))
        test_logits = predict_split(model, test_d, args, cls_id, sep_id, pad_id, device, extra_rows=extra_test_rows)
        test_ev = evaluate_predictions(test_logits, split="test", cal_thresholds=best_valid_eval["cal_thresholds"])
        summary["test"] = test_ev
        print(f"  {format_summary(test_ev)}", flush=True)
        if args.save_preds:
            val_logits_best = predict_split(model, valid_d, args, cls_id, sep_id, pad_id, device)
            np.savez_compressed(
                os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_preds.npz"),
                valid_idx=np.array(list(val_logits_best.keys()), dtype=np.int64),
                valid_logit=np.array(list(val_logits_best.values()), dtype=np.float32),
                test_idx=np.array(list(test_logits.keys()), dtype=np.int64),
                test_logit=np.array(list(test_logits.values()), dtype=np.float32),
            )
    elif args.save_preds:
        model.load_state_dict(torch.load(best_ckpt, weights_only=True))
        val_logits_best = predict_split(model, valid_d, args, cls_id, sep_id, pad_id, device)
        np.savez_compressed(
            os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_val_preds.npz"),
            valid_idx=np.array(list(val_logits_best.keys()), dtype=np.int64),
            valid_logit=np.array(list(val_logits_best.values()), dtype=np.float32),
        )

    out_json = os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    vu, vp = best_valid_eval["unpaired"], best_valid_eval["paired"]
    ledger_row = {
        "exp_name": args.exp_name,
        "seed": args.seed,
        "best_ep": best_epoch,
        "val_VDS": vu["VD-S"],
        "val_pAUC05": vu["pAUC@0.5%"],
        "val_F1_05": vu["F1@0.5"],
        "val_F1_cal": vu["F1@cal"],
        "val_PRAUC": vu["PR-AUC"],
        "val_ROCAUC": vu["ROC-AUC"],
        "val_PC_05": vp["P-C@0.5"],
        "val_PV_05": vp["P-V@0.5"],
        "val_PB_05": vp["P-B@0.5"],
        "val_PR_05": vp["P-R@0.5"],
        "val_PNet_05": vp["P-Net@0.5"],
        "val_PC_f1": vp.get("P-C@f1thr", 0.0),
        "val_PC_cal": vp["P-C@cal"],
        "val_PRank": vp["P-Rank"],
        "val_PTie": vp["P-Tie"],
        "test_VDS": summary["test"]["unpaired"]["VD-S"] if "test" in summary else "",
        "test_F1_05": summary["test"]["unpaired"]["F1@0.5"] if "test" in summary else "",
        "test_PRAUC": summary["test"]["unpaired"]["PR-AUC"] if "test" in summary else "",
        "test_PC_05": summary["test"]["paired"]["P-C@0.5"] if "test" in summary else "",
        "test_PR_05": summary["test"]["paired"]["P-R@0.5"] if "test" in summary else "",
        "test_PRank": summary["test"]["paired"]["P-Rank"] if "test" in summary else "",
        "elapsed_s": summary["elapsed_sec"],
    }
    append_ledger(os.path.join(args.out_dir, "ledger.csv"), ledger_row)
    if (not args.keep_ckpt) and os.path.exists(best_ckpt):
        os.remove(best_ckpt)
    print(f"DONE {args.exp_name} in {summary['elapsed_sec']}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
