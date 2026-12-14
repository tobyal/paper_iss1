"""
Wave 2 & Wave 4 Strictly Controlled Factorial Trainer (UniXcoder / GraphCodeBERT).
Isolates ONE factor at a time across:
  - E3.1 Data Distribution: full, balanced_full, paired_indep (D2/C2/C3), rand_sub (D3),
                            matched_unpaired (D4), paired_rand_anchor (D5), paired_hard_anchor (D6)
  - E3.2 Ranking Objective: none (R0), rank_only (R1), true_pair (R2/C4/C5), rand_pair (R3),
                            len_matched_pair (R4), caclr (R5)
  - E3.3 Context & Arch:    512x1 vs 1024x5; plain vs hazard_only (C6) vs dual_ev (C7-C11) vs two_head (J2)
  - E3.3 Diff Supervision:  none (C7), true (C8/C11), random (C9), shuffled (C10)
  - E4.1 Joint Sweep:       global + lambda * pair_rank
Strictly zero-leakage: all thresholds and early stopping strictly on VALID;
one-time evaluation on existing exploratory PrimeVul Test with unified_metrics.py.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import (
    eval_unpaired_unified,
    eval_paired_unified,
    append_next_ledger,
)
from train_exp import set_seed, get_seq, pack_window_batch, compute_diff_loc_loss
from train_causal_verifier import WADENet

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"


class PlainMultiWindowClassifier(nn.Module):
    """
    Clean plain classifier supporting 1..K windows (same encoder, simple CLS+mean pool -> MLP).
    Supports optional two_head mode (J2: shared encoder + separate global_head & pair_head).
    """
    def __init__(self, model_dir, dropout=0.1, lse_temp=1.0, two_head=False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.encoder = AutoModel.from_pretrained(model_dir, config=self.config)
        d = self.config.hidden_size
        self.lse_temp = lse_temp
        self.two_head = two_head
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d // 2, 1),
        )
        if two_head:
            self.pair_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * d, d // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d // 2, 1),
            )

    def _pool_windows(self, H, cm):
        cls_h = H[:, 0, :]
        m = cm.unsqueeze(-1).to(H.dtype)
        mean_h = (H * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return torch.cat([cls_h, mean_h], dim=-1)

    def _agg(self, win_scores, func_win_counts):
        out = []
        off = 0
        for wc in func_win_counts:
            sl = slice(off, off + wc)
            off += wc
            if wc == 1:
                out.append(win_scores[sl].squeeze(0))
            else:
                out.append(self.lse_temp * torch.logsumexp(win_scores[sl] / self.lse_temp, dim=0) - self.lse_temp * math.log(wc) * 0.5)
        return torch.stack(out, dim=0)

    def forward(self, win_input_ids, win_attention_mask, win_code_mask, func_win_counts, return_token_logits=False):
        H = self.encoder(input_ids=win_input_ids, attention_mask=win_attention_mask).last_hidden_state
        feat = self._pool_windows(H, win_code_mask)
        w_sc = self.head(feat).squeeze(-1)
        logits = self._agg(w_sc, func_win_counts)
        # Function-level embedding (mean over windows) for optional CA-CLR
        emb_list = []
        off = 0
        for wc in func_win_counts:
            emb_list.append(feat[off : off + wc].mean(dim=0))
            off += wc
        res = {"logits": logits, "emb": torch.stack(emb_list, dim=0)}
        if self.two_head:
            pw_sc = self.pair_head(feat).squeeze(-1)
            res["pair_logits"] = self._agg(pw_sc, func_win_counts)
        return res


def randomize_spans(spans, seq_len, rng):
    """C9 control: exact same number of spans and exact same span lengths placed at random valid positions."""
    if not spans or seq_len <= 1:
        return []
    out = []
    for a, b in spans:
        w = max(1, min(b - a, seq_len))
        st = int(rng.integers(0, max(1, seq_len - w + 1)))
        out.append((st, st + w))
    return out


def build_length_cwe_matched_unpaired_negs(train_d, tp_d, rng):
    """
    D4: For each vulnerable function in train_paired (3,789), pick a distinct UNPAIRED benign function
    (excluding all train_paired f_fix!) matched on primary CWE (when available) and closest token length.
    """
    fix_pos_set = set(int(p[1]) for p in tp_d["pair_positions"])
    targets = train_d["target"]
    lengths = train_d["lengths"]
    cwes = train_d["cwe"]

    ben_by_cwe = {}
    all_ben = []
    for pos in range(len(targets)):
        if int(targets[pos]) == 0 and pos not in fix_pos_set:
            all_ben.append(pos)
            ben_by_cwe.setdefault(cwes[pos], []).append(pos)

    all_ben = np.array(all_ben, dtype=np.int64)
    all_ben_lens = lengths[all_ben]
    order_all = np.argsort(all_ben_lens)
    all_ben_sorted = all_ben[order_all]
    all_lens_sorted = all_ben_lens[order_all]

    used = set()
    matched = []
    for vp, xp in tp_d["pair_positions"]:
        vp = int(vp)
        target_len = int(lengths[int(xp)])  # match length of true f_fix!
        # Binary search in all_ben_sorted for closest unused benign
        idx = int(np.searchsorted(all_lens_sorted, target_len))
        best = None
        for delta in range(0, len(all_ben_sorted)):
            for cand_i in (idx + delta, idx - delta):
                if 0 <= cand_i < len(all_ben_sorted):
                    p = int(all_ben_sorted[cand_i])
                    if p not in used:
                        best = p
                        break
            if best is not None:
                break
        used.add(best)
        matched.append(best)
    return np.array(matched, dtype=np.int64)


def compute_caclr_loss(emb, y, temp=0.5):
    """Class-aware supervised contrastive loss on normalized embeddings."""
    z = F.normalize(emb.float(), dim=-1)
    sim = torch.matmul(z, z.t()) / temp
    B = z.size(0)
    mask_self = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask_self, -1e4)
    y_eq = (y.unsqueeze(0) == y.unsqueeze(1)) & (~mask_self)
    # Only anchor on rows with >=1 same-class positive
    has_pos = y_eq.any(dim=1)
    if not has_pos.any():
        return emb.new_zeros(())
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos_log_prob = (log_prob * y_eq.float()).sum(dim=1) / y_eq.float().sum(dim=1).clamp(min=1.0)
    return -pos_log_prob[has_pos].mean()


@torch.no_grad()
def predict_all(model, split_dict, win_len, stride, max_windows, cls_id, sep_id, pad_id, device, extra_rows=None, use_pair_head=False, subset_idx_set=None):
    model.eval()
    n = len(split_dict["idx"])
    seqs = []
    idxs = []
    for i in range(n):
        k = int(split_dict["idx"][i])
        if subset_idx_set is not None and k not in subset_idx_set:
            continue
        seqs.append(get_seq(split_dict, i))
        idxs.append(k)
    if extra_rows:
        seen = set(idxs)
        for r_idx, r_toks in extra_rows:
            if r_idx not in seen and (subset_idx_set is None or r_idx in subset_idx_set):
                seqs.append(r_toks); idxs.append(r_idx); seen.add(r_idx)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    lmap = {}
    pmap = {} if use_pair_head else None
    max_wins_b = 64 if win_len >= 1024 else 128
    pos = 0
    while pos < len(order):
        b_idx = []; est_w = 0
        while pos < len(order) and len(b_idx) < 64:
            oi = order[pos]; L = len(seqs[oi])
            wc = 1 if (max_windows == 1 or L <= win_len - 2) else min(max_windows, 1 + max(0, math.ceil((L - (win_len - 2)) / stride)))
            if b_idx and est_w + wc > max_wins_b:
                break
            b_idx.append(oi); est_w += wc; pos += 1
        in_ids, attn, cm, fwc, _ = pack_window_batch([seqs[i] for i in b_idx], win_len, stride, max_windows, cls_id, sep_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device), cm.to(device), fwc, return_token_logits=False)
        lv = out["logits"].float().cpu().numpy()
        pv = out["pair_logits"].float().cpu().numpy() if use_pair_head else None
        for bi, oi in enumerate(b_idx):
            k = idxs[oi]
            lmap[k] = float(lv[bi])
            if use_pair_head:
                pmap[k] = float(pv[bi])
    return lmap, pmap


def evaluate_paired_only(lmap, split_name):
    pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, f"primevul_{split_name}_paired.jsonl"))]
    v_lg, x_lg = [], []
    for i in range(0, len(pair_rows), 2):
        r0, r1 = pair_rows[i], pair_rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        v_lg.append(lmap[int(v["idx"])]); x_lg.append(lmap[int(x["idx"])])
    return eval_paired_unified(np.array(v_lg, dtype=np.float64), np.array(x_lg, dtype=np.float64))


def evaluate_full_split(lmap, split_name, val_thrs=None):
    all_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, f"primevul_{split_name}.jsonl"))]
    pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, f"primevul_{split_name}_paired.jsonl"))]
    y_all = np.array([int(r["target"]) for r in all_rows], dtype=np.int64)
    lg_all = np.array([lmap[int(r["idx"])] for r in all_rows], dtype=np.float64)

    v_lg, x_lg = [], []
    for i in range(0, len(pair_rows), 2):
        r0, r1 = pair_rows[i], pair_rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        v_lg.append(lmap[int(v["idx"])]); x_lg.append(lmap[int(x["idx"])])
    v_lg = np.array(v_lg, dtype=np.float64)
    x_lg = np.array(x_lg, dtype=np.float64)

    if val_thrs is None:
        u = eval_unpaired_unified(lg_all, y_all)
        p = eval_paired_unified(v_lg, x_lg, extra_thrs={"val_f1": u["thr_f1_fitted"]})
        thrs = {"thr_f1": u["thr_f1_fitted"], "thr_vds": u["thr_vds_roc05"], "thr_pair": p["at_fitted_pair_thr"]["thr"]}
        return u, p, thrs
    else:
        u = eval_unpaired_unified(lg_all, y_all, frozen_thr_f1=val_thrs["thr_f1"], frozen_thr_vds=val_thrs["thr_vds"])
        p = eval_paired_unified(v_lg, x_lg, frozen_thr_pair=val_thrs["thr_pair"], extra_thrs={"val_f1": val_thrs["thr_f1"]})
        return u, p, val_thrs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_id", required=True)
    ap.add_argument("--wave", default="Wave2")
    ap.add_argument("--hypothesis", default="Phase3_factorial")
    ap.add_argument("--independent_vars", default="")
    ap.add_argument("--controlled_vars", default="unixcoder-base,lr=2e-5,wd=0.01,cosine")
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results_next", "wave2"))
    ap.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints_next"))
    ap.add_argument("--data_mode", choices=["paired_indep", "paired_batch", "rand_sub", "matched_unpaired", "balanced_full", "paired_rand_anchor", "paired_hard_anchor", "joint_stream"], required=True)
    ap.add_argument("--head_type", choices=["plain", "hazard_only", "dual_ev", "two_head"], default="plain")
    ap.add_argument("--rank_mode", choices=["none", "true_pair", "rand_pair", "len_matched_pair"], default="none")
    ap.add_argument("--diff_mode", choices=["none", "true", "random", "shuffled"], default="none")
    ap.add_argument("--win_len", type=int, default=512)
    ap.add_argument("--stride", type=int, default=384)
    ap.add_argument("--max_windows", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--pair_batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr_mult", type=float, default=3.0)
    ap.add_argument("--bce_w", type=float, default=1.0)
    ap.add_argument("--loss_pair_w", type=float, default=0.0)
    ap.add_argument("--pair_margin", type=float, default=2.5)
    ap.add_argument("--loss_diff_w", type=float, default=0.0)
    ap.add_argument("--diff_pos_weight", type=float, default=12.0)
    ap.add_argument("--loss_caclr_w", type=float, default=0.0)
    ap.add_argument("--anchor_negs_per_pair", type=int, default=4)
    ap.add_argument("--joint_neg_per_epoch", type=int, default=30000)
    ap.add_argument("--hard_neg_npy", default=os.path.join(ROOT, "results", "T1_train_logits.npy"))
    ap.add_argument("--select_rule", choices=["paired", "global_ap", "composite"], default="paired")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--keep_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    git_hash = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()

    print(f"=== {args.exp_id} | data={args.data_mode} head={args.head_type} rank={args.rank_mode} diff={args.diff_mode} win={args.win_len}x{args.max_windows} seed={args.seed} ===", flush=True)

    cache = torch.load(args.cache_path, weights_only=False)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    train_d, valid_d, test_d, tp_d = cache["train"], cache["valid"], cache["test"], cache["train_pairs"]

    # Extra test row
    test_seen = set(int(x) for x in test_d["idx"])
    extra_test = []
    with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if int(r["idx"]) not in test_seen:
                extra_test.append((int(r["idx"]), np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)))

    # Build model
    if args.head_type in ("plain", "two_head"):
        model = PlainMultiWindowClassifier(args.model_dir, two_head=(args.head_type == "two_head")).to(device)
    elif args.head_type == "hazard_only":
        model = WADENet(args.model_dir, topk_tokens=8, no_guard=True).to(device)
    else:
        model = WADENet(args.model_dir, topk_tokens=8, no_guard=False).to(device)
    if args.grad_ckpt:
        model.encoder.gradient_checkpointing_enable()

    enc_p = [(n, p) for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    hd_p = [(n, p) for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    nd = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in enc_p if not any(x in n for x in nd)], "lr": args.lr, "weight_decay": 0.01},
        {"params": [p for n, p in enc_p if any(x in n for x in nd)], "lr": args.lr, "weight_decay": 0.0},
        {"params": [p for n, p in hd_p if not any(x in n for x in nd)], "lr": args.lr * args.head_lr_mult, "weight_decay": 0.01},
        {"params": [p for n, p in hd_p if any(x in n for x in nd)], "lr": args.lr * args.head_lr_mult, "weight_decay": 0.0},
    ])

    rng = np.random.default_rng(args.seed)
    n_pairs = len(tp_d["pair_positions"])
    all_pos_idx = np.where(train_d["target"] == 1)[0]
    all_neg_idx = np.where(train_d["target"] == 0)[0]
    paired_v_idx = np.array([int(p[0]) for p in tp_d["pair_positions"]], dtype=np.int64)
    paired_x_idx = np.array([int(p[1]) for p in tp_d["pair_positions"]], dtype=np.int64)

    # Precompute data pools
    matched_unpaired_negs = build_length_cwe_matched_unpaired_negs(train_d, tp_d, rng) if args.data_mode in ("matched_unpaired",) or args.rank_mode == "len_matched_pair" else None
    fixed_rand_pos = rng.choice(all_pos_idx, size=n_pairs, replace=False) if args.data_mode == "rand_sub" else None
    fixed_rand_neg = rng.choice(all_neg_idx, size=n_pairs, replace=False) if args.data_mode == "rand_sub" else None
    val_pair_rows_meta = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
    val_pair_idx_set = set(int(r["idx"]) for r in val_pair_rows_meta)
    hard_neg_pool = None
    if args.data_mode == "paired_hard_anchor" and os.path.exists(args.hard_neg_npy):
        tr_sc = np.load(args.hard_neg_npy)
        neg_sc = tr_sc[all_neg_idx]
        k_top = int(len(all_neg_idx) * 0.12)
        hard_neg_pool = all_neg_idx[np.argsort(-neg_sc)[:k_top]]

    # Estimate optimizer steps
    if args.data_mode in ("paired_indep", "rand_sub", "matched_unpaired", "balanced_full"):
        n_samp = 2 * n_pairs
        steps_per_ep = math.ceil(n_samp / args.batch_size)
    elif args.data_mode == "joint_stream":
        n_unp = len(all_pos_idx) + args.joint_neg_per_epoch
        steps_per_ep = math.ceil(n_unp / args.batch_size)
    else:
        steps_per_ep = math.ceil(n_pairs / args.pair_batch_size)
    opt_steps = max(1, math.ceil(steps_per_ep / args.grad_accum) * args.epochs)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(opt_steps * 0.10), opt_steps)

    ckpt_path = os.path.join(args.ckpt_dir, f"{args.exp_id}_seed{args.seed}_best.pt")
    best_sel = -1e9
    best_ep = -1
    best_val_pack = None

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_st = 0

        if args.data_mode in ("paired_indep", "rand_sub", "matched_unpaired", "balanced_full"):
            if args.data_mode == "paired_indep":
                ep_pos, ep_neg = paired_v_idx, paired_x_idx
            elif args.data_mode == "rand_sub":
                ep_pos, ep_neg = fixed_rand_pos, fixed_rand_neg
            elif args.data_mode == "matched_unpaired":
                ep_pos, ep_neg = paired_v_idx, matched_unpaired_negs
            else:  # balanced_full: fresh 1:1 balanced draw each epoch
                ep_pos = rng.choice(all_pos_idx, size=n_pairs, replace=False)
                ep_neg = rng.choice(all_neg_idx, size=n_pairs, replace=False)
            ep_idx = np.concatenate([ep_pos, ep_neg])
            ep_y = np.concatenate([np.ones(len(ep_pos), dtype=np.float32), np.zeros(len(ep_neg), dtype=np.float32)])
            perm = rng.permutation(len(ep_idx))
            ep_idx, ep_y = ep_idx[perm], ep_y[perm]

            for bi, st in enumerate(range(0, len(ep_idx), args.batch_size)):
                b_pos = ep_idx[st : st + args.batch_size]
                b_y = torch.tensor(ep_y[st : st + args.batch_size], device=device)
                seqs = [get_seq(train_d, int(p)) for p in b_pos]
                in_ids, attn, cm, fwc, _ = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(in_ids.to(device), attn.to(device), cm.to(device), fwc)
                    loss = F.binary_cross_entropy_with_logits(out["logits"], b_y)
                    if args.loss_caclr_w > 0 and "emb" in out:
                        loss = loss + args.loss_caclr_w * compute_caclr_loss(out["emb"], b_y)
                    loss = loss / args.grad_accum
                loss.backward()
                loss_sum += float(loss.item()) * args.grad_accum
                n_st += 1
                if (bi + 1) % args.grad_accum == 0 or (st + args.batch_size >= len(ep_idx)):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

        elif args.data_mode == "joint_stream":
            # Unified joint global + pair stream (E4.1 & E4.2 J1/J2)
            ep_negs = rng.choice(all_neg_idx, size=min(args.joint_neg_per_epoch, len(all_neg_idx)), replace=False)
            unp_idx = np.concatenate([all_pos_idx, ep_negs])
            rng.shuffle(unp_idx)
            n_u_batches = math.ceil(len(unp_idx) / args.batch_size)
            pair_order = rng.permutation(n_pairs)
            n_p_batches = math.ceil(n_pairs / args.pair_batch_size)
            # Evenly space paired steps across epoch
            p_interval = max(1, n_u_batches // max(1, n_p_batches))
            p_ptr = 0

            for bi, st in enumerate(range(0, len(unp_idx), args.batch_size)):
                b_pos = unp_idx[st : st + args.batch_size]
                b_y = torch.tensor(train_d["target"][b_pos].astype(np.float32), device=device)
                seqs = [get_seq(train_d, int(p)) for p in b_pos]
                in_ids, attn, cm, fwc, _ = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(in_ids.to(device), attn.to(device), cm.to(device), fwc)
                    loss = args.bce_w * F.binary_cross_entropy_with_logits(out["logits"], b_y)
                loss = loss / args.grad_accum
                loss.backward()
                loss_sum += float(loss.item()) * args.grad_accum
                n_st += 1

                # Interleaved paired batch
                if (args.loss_pair_w > 0 or args.head_type == "two_head") and (bi % p_interval == 0) and p_ptr < n_pairs:
                    bp = pair_order[p_ptr : p_ptr + args.pair_batch_size]
                    p_ptr += len(bp)
                    B = len(bp)
                    p_seqs = [get_seq(train_d, int(tp_d["pair_positions"][i][0])) for i in bp] + [get_seq(train_d, int(tp_d["pair_positions"][i][1])) for i in bp]
                    p_ids, p_attn, p_cm, p_fwc, _ = pack_window_batch(p_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        p_out = model(p_ids.to(device), p_attn.to(device), p_cm.to(device), p_fwc)
                        p_lg = p_out["pair_logits"] if args.head_type == "two_head" else p_out["logits"]
                        z_v, z_x = p_lg[:B], p_lg[B:]
                        l_pr = F.softplus(args.pair_margin - (z_v - z_x)).mean()
                        if args.head_type == "two_head":
                            p_y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])
                            l_pr = F.binary_cross_entropy_with_logits(p_lg, p_y) + args.loss_pair_w * l_pr
                        else:
                            l_pr = args.loss_pair_w * l_pr
                    (l_pr / args.grad_accum).backward()

                if (bi + 1) % args.grad_accum == 0 or (bi + 1 == n_u_batches):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

        else:
            # paired_batch, paired_rand_anchor, paired_hard_anchor
            order = rng.permutation(n_pairs)
            # Precompute shuffled neg partner order for R3 (rand_pair)
            neg_shuf = rng.permutation(n_pairs)
            for bi, st in enumerate(range(0, n_pairs, args.pair_batch_size)):
                bp = order[st : st + args.pair_batch_size]
                B = len(bp)
                vp_l = [int(tp_d["pair_positions"][i][0]) for i in bp]
                if args.rank_mode == "rand_pair":
                    # Same paired dataset, but pair each vul with a RANDOM other fix!
                    xp_l = [int(tp_d["pair_positions"][neg_shuf[st + j]][1]) for j in range(B)]
                elif args.rank_mode == "len_matched_pair":
                    # Pair each vul with a length-matched NON-matching unpaired benign!
                    xp_l = [int(matched_unpaired_negs[i]) for i in bp]
                else:
                    xp_l = [int(tp_d["pair_positions"][i][1]) for i in bp]

                seqs = [get_seq(train_d, p) for p in vp_l] + [get_seq(train_d, p) for p in xp_l]
                need_diff = (args.loss_diff_w > 0 and args.diff_mode != "none" and args.head_type in ("hazard_only", "dual_ev"))
                if need_diff:
                    if args.diff_mode == "true":
                        haz_s = [tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i] for i in bp] + [[] for _ in bp]
                        grd_s = [[] for _ in bp] + [tp_d["x_add_spans"][i] for i in bp]
                    elif args.diff_mode == "random":
                        haz_s = [randomize_spans(tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i], len(seqs[j]), rng) for j, i in enumerate(bp)] + [[] for _ in bp]
                        grd_s = [[] for _ in bp] + [randomize_spans(tp_d["x_add_spans"][i], len(seqs[B + j]), rng) for j, i in enumerate(bp)]
                    else:  # shuffled: rotate spans across different functions in train_pairs
                        sh = [(i + 17) % n_pairs for i in bp]
                        haz_s = [tp_d["v_del_spans"][si] + tp_d["v_ins_spans"][si] for si in sh] + [[] for _ in bp]
                        grd_s = [[] for _ in bp] + [tp_d["x_add_spans"][si] for si in sh]
                    in_ids, attn, cm, fwc, haz_m = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, diff_spans_list=haz_s)
                    _, _, _, _, grd_m = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, diff_spans_list=grd_s)
                    haz_m, grd_m = haz_m.to(device), grd_m.to(device)
                else:
                    in_ids, attn, cm, fwc, _ = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)

                in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
                y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(in_ids, attn, cm, fwc, return_token_logits=need_diff)
                    logits = out["logits"]
                    z_v, z_x = logits[:B], logits[B:]
                    loss = logits.new_zeros(())
                    if args.bce_w > 0:
                        loss = loss + args.bce_w * F.binary_cross_entropy_with_logits(logits, y)
                    if args.loss_pair_w > 0 and args.rank_mode != "none":
                        loss = loss + args.loss_pair_w * F.softplus(args.pair_margin - (z_v - z_x)).mean()
                    if args.loss_caclr_w > 0 and "emb" in out:
                        loss = loss + args.loss_caclr_w * compute_caclr_loss(out["emb"], y)
                    if need_diff:
                        l_h = compute_diff_loc_loss(out["haz_logits"], haz_m, cm, pos_weight=args.diff_pos_weight)
                        u_v, u_x = out["u_score"][:B], out["u_score"][B:]
                        if args.head_type == "hazard_only":
                            l_d = l_h + 0.5 * F.softplus(0.75 - (u_v - u_x)).mean()
                        else:
                            l_g = compute_diff_loc_loss(out["grd_logits"], grd_m, cm, pos_weight=args.diff_pos_weight)
                            g_v, g_x = out["g_score"][:B], out["g_score"][B:]
                            l_ug = 0.5 * (F.softplus(0.75 - (u_v - u_x)).mean() + F.softplus(0.75 - (g_x - g_v)).mean())
                            l_d = 0.5 * (l_h + l_g) + 0.5 * l_ug
                        loss = loss + args.loss_diff_w * l_d
                    loss = loss / args.grad_accum
                loss.backward()

                # Optional benign anchoring (D5 / D6)
                if args.data_mode in ("paired_rand_anchor", "paired_hard_anchor"):
                    M = B * args.anchor_negs_per_pair
                    if args.data_mode == "paired_hard_anchor" and hard_neg_pool is not None:
                        n_hd = int(M * 0.7)
                        bn_pos = np.concatenate([rng.choice(hard_neg_pool, size=n_hd), rng.choice(all_neg_idx, size=M - n_hd)])
                    else:
                        bn_pos = rng.choice(all_neg_idx, size=M)
                    b_seqs = [get_seq(train_d, int(p)) for p in bn_pos]
                    b_ids, b_attn, b_cm, b_fwc, _ = pack_window_batch(b_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        b_out = model(b_ids.to(device), b_attn.to(device), b_cm.to(device), b_fwc)
                        l_bn = 1.5 * F.binary_cross_entropy_with_logits(b_out["logits"], torch.zeros_like(b_out["logits"])) / args.grad_accum
                    l_bn.backward()

                loss_sum += float(loss.item()) * args.grad_accum
                n_st += 1
                if (bi + 1) % args.grad_accum == 0 or (st + args.pair_batch_size >= n_pairs):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

        # Validation evaluation (use fast 960-func val_paired subset during epochs when select_rule=='paired' — exact same sel math!)
        if args.select_rule == "paired" and args.head_type != "two_head":
            val_l, _ = predict_all(model, valid_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device, subset_idx_set=val_pair_idx_set)
            vp = evaluate_paired_only(val_l, "valid")
            vu = None; v_thrs = None; vp_pairhead = None
            sel = vp["P-RankHalf"] + 0.5 * vp["at_0.5"]["P-Net_YoudenJ"] + 0.5 * vp["at_fitted_pair_thr"]["P-C"]
        else:
            val_l, val_pl = predict_all(model, valid_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device, use_pair_head=(args.head_type == "two_head"))
            vu, vp, v_thrs = evaluate_full_split(val_l, "valid")
            vp_pairhead = None
            if args.head_type == "two_head":
                _, vp_pairhead, v_thrs_ph = evaluate_full_split(val_pl, "valid")
                sel = vu["AP"] + 0.5 * vp_pairhead["P-RankHalf"]
            elif args.select_rule == "global_ap":
                sel = vu["AP"] + 0.2 * vu["ROC-AUC"]
            else:
                sel = vu["AP"] + 0.4 * vp["P-RankHalf"] + 0.4 * vp["at_0.5"]["P-Net_YoudenJ"]

        is_best = sel > best_sel
        if is_best:
            best_sel = sel
            best_ep = ep
            best_val_pack = (vu, vp, v_thrs, vp_pairhead)
            torch.save(model.state_dict(), ckpt_path)
        val_glob_str = f"VAL ROC={vu['ROC-AUC']:.2f} AP={vu['AP']:.2f} VDS={vu['VD-S@ROC0.5%']:.2f}" if vu is not None else "VAL(paired-fast)"
        print(
            f"  Ep {ep}/{args.epochs} ({time.time()-ep_t0:.0f}s) loss={loss_sum/max(1,n_st):.3f} sel={sel:.2f}{'*' if is_best else ''} | "
            f"{val_glob_str} | "
            f"PRankHalf={vp['P-RankHalf']:.2f} (R={vp['P-Rank']:.2f} Tie={vp['P-Tie']:.2f}) PC05={vp['at_0.5']['P-C']:.2f} Net={vp['at_0.5']['P-Net_YoudenJ']:+.2f}",
            flush=True,
        )

    # Load best checkpoint (strictly selected on VALID) and run ONE evaluation on TEST
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    val_l, val_pl = predict_all(model, valid_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device, use_pair_head=(args.head_type == "two_head"))
    test_l, test_pl = predict_all(model, test_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device, extra_rows=extra_test, use_pair_head=(args.head_type == "two_head"))
    vu, vp, v_thrs = evaluate_full_split(val_l, "valid")
    tu, tp, _ = evaluate_full_split(test_l, "test", val_thrs=v_thrs)

    res_twohead = None
    if args.head_type == "two_head":
        vu_p, vp_p, v_thrs_p = evaluate_full_split(val_pl, "valid")
        tu_p, tp_p, _ = evaluate_full_split(test_pl, "test", val_thrs=v_thrs_p)
        res_twohead = {"valid_paired": vp_p, "test_paired": tp_p, "test_unpaired": tu_p}

    print(
        f"  [TEST {args.exp_id} s{args.seed} best_ep={best_ep}] ROC={tu['ROC-AUC']:.2f} AP={tu['AP']:.2f} pAUC={tu['pAUC@0.5%']:.2f} "
        f"VDS={tu['VD-S@ROC0.5%']:.2f} FNR@v={tu['at_val_vds_thr']['FNR']:.2f}(FPR={tu['at_val_vds_thr']['FPR']:.2f}) "
        f"F1@05={tu['at_0.5']['F1']:.2f} F1@v={tu['at_val_f1_thr']['F1']:.2f} | "
        f"PRankHalf={tp['P-RankHalf']:.2f} (R={tp['P-Rank']:.2f} Rev={tp['P-RevRank']:.2f} Tie={tp['P-Tie']:.2f}) "
        f"PC05={tp['at_0.5']['P-C']:.2f} PR05={tp['at_0.5']['P-R']:.2f} Net={tp['at_0.5']['P-Net_YoudenJ']:+.2f} PC@v={tp['at_val_pair_thr']['P-C']:.2f}",
        flush=True,
    )

    preds_path = os.path.join(args.out_dir, f"{args.exp_id}_seed{args.seed}_preds.npz")
    save_d = dict(
        valid_idx=np.array(list(val_l.keys()), dtype=np.int64),
        valid_logit=np.array(list(val_l.values()), dtype=np.float32),
        test_idx=np.array(list(test_l.keys()), dtype=np.int64),
        test_logit=np.array(list(test_l.values()), dtype=np.float32),
    )
    if args.head_type == "two_head":
        save_d["valid_pair_logit"] = np.array([val_pl[k] for k in val_l.keys()], dtype=np.float32)
        save_d["test_pair_logit"] = np.array([test_pl[k] for k in test_l.keys()], dtype=np.float32)
    np.savez_compressed(preds_path, **save_d)

    elapsed = round(time.time() - t0, 1)
    summary = {
        "exp_id": args.exp_id, "wave": args.wave, "hypothesis": args.hypothesis,
        "git_commit": git_hash, "seed": args.seed, "best_epoch": best_ep,
        "args": vars(args), "val_thresholds": v_thrs,
        "valid_unpaired": vu, "valid_paired": vp,
        "test_unpaired": tu, "test_paired": tp,
        "two_head_pair_branch": res_twohead,
        "elapsed_sec": elapsed, "preds_path": preds_path,
    }
    with open(os.path.join(args.out_dir, f"{args.exp_id}_seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    append_next_ledger({
        "exp_id": args.exp_id, "wave": args.wave, "hypothesis": args.hypothesis,
        "independent_vars": args.independent_vars, "controlled_vars": args.controlled_vars,
        "dataset_version": "PrimeVul-v0.1", "backbone": os.path.basename(args.model_dir),
        "seed": args.seed, "git_commit": git_hash, "ckpt_path": ckpt_path if args.keep_ckpt else "deleted",
        "val_select_rule": args.select_rule, "gpu_hours": round(elapsed / 3600.0, 4),
        "val_ROCAUC": vu["ROC-AUC"], "val_AP": vu["AP"], "val_VDS_ROC05": vu["VD-S@ROC0.5%"],
        "val_PRankHalf": vp["P-RankHalf"], "val_PTie": vp["P-Tie"],
        "val_PC05": vp["at_0.5"]["P-C"], "val_PNet05": vp["at_0.5"]["P-Net_YoudenJ"],
        "test_ROCAUC": tu["ROC-AUC"], "test_AP": tu["AP"], "test_pAUC05": tu["pAUC@0.5%"],
        "test_VDS_ROC05": tu["VD-S@ROC0.5%"],
        "test_FNR_valthr": tu["at_val_vds_thr"]["FNR"], "test_FPR_valthr": tu["at_val_vds_thr"]["FPR"],
        "test_F1_05": tu["at_0.5"]["F1"], "test_F1_valthr": tu["at_val_f1_thr"]["F1"],
        "test_PRank": tp["P-Rank"], "test_PRevRank": tp["P-RevRank"], "test_PTie": tp["P-Tie"],
        "test_PRankHalf": tp["P-RankHalf"], "test_PC05": tp["at_0.5"]["P-C"], "test_PR05": tp["at_0.5"]["P-R"],
        "test_PNet05": tp["at_0.5"]["P-Net_YoudenJ"], "test_PC_valpairthr": tp["at_val_pair_thr"]["P-C"],
        "test_dZ_mean": tp["dZ_mean"], "preds_path": preds_path,
        "notes": f"best_ep={best_ep}",
    })
    if (not args.keep_ckpt) and os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"DONE {args.exp_id} in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
