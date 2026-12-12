"""
Dedicated Window-Aligned Dual-Evidence Causal Verifier (WADE-Net) for PrimeVul.
Covers up to 4,096 tokens (win_len=1024 x 5 windows on UniXcoder, or 512 x 6 on GraphCodeBERT).
Supervises token-level Hazard vs. Guard evidence STRICTLY on training pairs (zero test leakage).
Fast: ~2-3 min/epoch on single A6000!
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_harness import evaluate_predictions, format_summary, DATA_ROOT
from train_exp import set_seed, get_seq, pack_window_batch, compute_diff_loc_loss, append_ledger, build_length_matched_neg_probs


class WADENet(nn.Module):
    """Window-Aligned Dual-Evidence (Hazard vs. Guard) Causal Verifier."""

    def __init__(self, model_dir, topk_tokens=8, dropout=0.1, lse_temp=1.0, no_guard=False):
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_dir)
        self.encoder = AutoModel.from_pretrained(model_dir, config=self.config)
        d = self.config.hidden_size
        self.topk_tokens = topk_tokens
        self.lse_temp = lse_temp
        self.no_guard = no_guard

        self.haz_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        self.grd_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        # Salience-guided window context head
        self.tok_attn = nn.Sequential(
            nn.Linear(d, d // 4),
            nn.Tanh(),
            nn.Linear(d // 4, 1),
        )
        self.salience_w = nn.Parameter(torch.tensor([1.0, 1.0]))
        self.win_ctx_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * d, d // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d // 2, 1),
        )
        # Strictly positive dual-evidence gains
        self.raw_win_u = nn.Parameter(torch.tensor(0.0))
        self.raw_win_g = nn.Parameter(torch.tensor(0.0))
        self.raw_glob_u = nn.Parameter(torch.tensor(-0.5))
        self.raw_glob_g = nn.Parameter(torch.tensor(-0.5))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, win_input_ids, win_attention_mask, win_code_mask, func_win_counts, return_token_logits=False):
        out = self.encoder(input_ids=win_input_ids, attention_mask=win_attention_mask)
        H = out.last_hidden_state  # (W_tot, L, d)
        cls_h = H[:, 0, :]
        cm = win_code_mask.bool()

        haz_logits = self.haz_head(H).squeeze(-1)  # (W_tot, L)
        grd_logits = self.grd_head(H).squeeze(-1)  # (W_tot, L)

        haz_act = F.softplus(haz_logits)
        grd_act = torch.zeros_like(haz_act) if self.no_guard else F.softplus(grd_logits)

        tok_scores = (
            self.tok_attn(H).squeeze(-1)
            + F.softplus(self.salience_w[0]) * haz_act
            + F.softplus(self.salience_w[1]) * grd_act
        )
        tok_scores = tok_scores.masked_fill(~cm, -1e4)
        tok_w = torch.softmax(tok_scores, dim=-1)
        attn_h = torch.bmm(tok_w.unsqueeze(1), H).squeeze(1)
        win_ctx = self.win_ctx_head(torch.cat([cls_h, attn_h], dim=-1)).squeeze(-1)  # (W_tot,)

        # Per-window top-k hazard & guard
        W_tot = H.size(0)
        haz_masked = haz_act.masked_fill(~cm, -1e4)
        grd_masked = grd_act.masked_fill(~cm, -1e4)
        k_w = min(self.topk_tokens, H.size(1))
        # Clamp negative fill to 0 in case a window has < k_w valid tokens
        w_u = torch.topk(haz_masked, k=k_w, dim=-1).values.clamp(min=0.0).mean(dim=-1)
        w_g = torch.topk(grd_masked, k=k_w, dim=-1).values.clamp(min=0.0).mean(dim=-1)

        wu_gain = F.softplus(self.raw_win_u)
        wg_gain = torch.zeros_like(wu_gain) if self.no_guard else F.softplus(self.raw_win_g)
        gu_gain = F.softplus(self.raw_glob_u)
        gg_gain = torch.zeros_like(gu_gain) if self.no_guard else F.softplus(self.raw_glob_g)

        win_risk = win_ctx + wu_gain * w_u - wg_gain * w_g  # (W_tot,)

        logits_list, u_list, g_list, ctx_list = [], [], [], []
        off = 0
        for wc in func_win_counts:
            sl = slice(off, off + wc)
            off += wc
            if wc == 1:
                r_agg = win_risk[sl].squeeze(0)
                c_agg = win_ctx[sl].squeeze(0)
                u_glob = w_u[sl].squeeze(0)
                g_glob = w_g[sl].squeeze(0)
            else:
                # Smooth max across windows (captures single unmitigated vulnerable window!)
                r_agg = self.lse_temp * torch.logsumexp(win_risk[sl] / self.lse_temp, dim=0) - self.lse_temp * math.log(wc) * 0.5
                c_agg = win_ctx[sl].mean()
                # Global top-k across all windows of function
                u_glob = w_u[sl].max()
                g_glob = w_g[sl].max()
            logits_list.append(r_agg + gu_gain * u_glob - gg_gain * g_glob + self.bias)
            u_list.append(u_glob)
            g_list.append(g_glob)
            ctx_list.append(c_agg)

        res = {
            "logits": torch.stack(logits_list, dim=0),
            "u_score": torch.stack(u_list, dim=0),
            "g_score": torch.stack(g_list, dim=0),
            "z_ctx": torch.stack(ctx_list, dim=0),
        }
        if return_token_logits:
            res["haz_logits"] = haz_logits
            res["grd_logits"] = grd_logits
        return res


@torch.no_grad()
def predict_wade(model, split_dict, win_len, stride, max_windows, cls_id, sep_id, pad_id, device, extra_rows=None):
    model.eval()
    n = len(split_dict["idx"])
    seqs = [get_seq(split_dict, i) for i in range(n)]
    idxs = [int(split_dict["idx"][i]) for i in range(n)]
    if extra_rows:
        seen = set(idxs)
        for r_idx, r_toks in extra_rows:
            if r_idx not in seen:
                seqs.append(r_toks); idxs.append(r_idx); seen.add(r_idx)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    logit_map, u_map, g_map = {}, {}, {}
    pos = 0
    max_wins_batch = 64 if win_len >= 1024 else 128
    while pos < len(order):
        b_idx = []; est_w = 0
        while pos < len(order) and len(b_idx) < 64:
            oi = order[pos]; L = len(seqs[oi])
            wc = 1 if (max_windows == 1 or L <= win_len - 2) else min(max_windows, 1 + max(0, math.ceil((L - (win_len - 2)) / stride)))
            if b_idx and est_w + wc > max_wins_batch:
                break
            b_idx.append(oi); est_w += wc; pos += 1
        in_ids, attn, cm, fwc, _ = pack_window_batch([seqs[i] for i in b_idx], win_len, stride, max_windows, cls_id, sep_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device), cm.to(device), fwc)
        lv = out["logits"].float().cpu().numpy()
        uv = out["u_score"].float().cpu().numpy()
        gv = out["g_score"].float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            k = idxs[oi]
            logit_map[k] = float(lv[bi]); u_map[k] = float(uv[bi]); g_map[k] = float(gv[bi])
    return logit_map, u_map, g_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt")
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/results")
    ap.add_argument("--ckpt_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints")
    ap.add_argument("--win_len", type=int, default=1024)
    ap.add_argument("--stride", type=int, default=768)
    ap.add_argument("--max_windows", type=int, default=5)
    ap.add_argument("--topk_tokens", type=int, default=8)
    ap.add_argument("--pair_batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr_mult", type=float, default=5.0)
    ap.add_argument("--pair_margin", type=float, default=2.5)
    ap.add_argument("--loss_pair_w", type=float, default=1.5)
    ap.add_argument("--loss_diff_w", type=float, default=1.0)
    ap.add_argument("--diff_pos_weight", type=float, default=12.0)
    ap.add_argument("--neg_per_pair", type=int, default=0)
    ap.add_argument("--len_match_frac", type=float, default=0.25)
    ap.add_argument("--loss_vds_w", type=float, default=0.0)
    ap.add_argument("--vds_margin", type=float, default=2.0)
    ap.add_argument("--benign_haz_w", type=float, default=0.25)
    ap.add_argument("--select_metric", choices=["paired", "unified"], default="paired")
    ap.add_argument("--init_ckpt", type=str, default="")
    ap.add_argument("--hard_neg_scores_npy", type=str, default="")
    ap.add_argument("--hard_top_pct", type=float, default=0.12)
    ap.add_argument("--hard_frac", type=float, default=0.70)
    ap.add_argument("--no_guard", action="store_true")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unlock_test", action="store_true")
    ap.add_argument("--keep_ckpt", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    t0 = time.time()
    print(f"=== WADE CAUSAL VERIFIER: {args.exp_name} | win={args.win_len}x{args.max_windows} stride={args.stride} seed={args.seed} ===", flush=True)

    cache = torch.load(args.cache_path, weights_only=False)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    train_d, valid_d, test_d, tp_d = cache["train"], cache["valid"], cache["test"], cache["train_pairs"]

    extra_test_rows = []
    if args.unlock_test:
        test_seen = set(int(x) for x in test_d["idx"])
        with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                if int(r["idx"]) not in test_seen:
                    extra_test_rows.append((int(r["idx"]), np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)))

    model = WADENet(args.model_dir, topk_tokens=args.topk_tokens, no_guard=args.no_guard).to(device)
    if args.init_ckpt and os.path.exists(args.init_ckpt):
        sd = torch.load(args.init_ckpt, weights_only=True, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"Loaded init_ckpt={args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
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

    n_pairs = len(tp_d["pair_positions"])
    neg_indices, neg_len_weights = build_length_matched_neg_probs(train_d)
    hard_neg_pool = None
    if args.hard_neg_scores_npy and os.path.exists(args.hard_neg_scores_npy):
        tr_scores = np.load(args.hard_neg_scores_npy)
        neg_sc = tr_scores[neg_indices]
        k_top = max(2000, int(len(neg_indices) * args.hard_top_pct))
        top_local = np.argsort(-neg_sc)[:k_top]
        hard_neg_pool = neg_indices[top_local]
        print(f"Loaded hard_neg_pool: top {k_top}/{len(neg_indices)} ({100*args.hard_top_pct:.1f}%) train_all benigns from {args.hard_neg_scores_npy}", flush=True)
    n_batches = math.ceil(n_pairs / args.pair_batch_size)
    opt_steps = math.ceil(n_batches / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(opt_steps * 0.10), opt_steps)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt = os.path.join(args.ckpt_dir, f"{args.exp_name}_seed{args.seed}_best.pt")
    best_score = -1e9
    best_valid_eval = None
    best_ep = -1
    rng = np.random.default_rng(args.seed)

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        order = rng.permutation(n_pairs)
        # Pre-sample realistic unpaired benign pool for this epoch if neg_per_pair > 0
        if args.neg_per_pair > 0:
            n_tot_neg = n_pairs * args.neg_per_pair
            if hard_neg_pool is not None:
                n_hd = int(n_tot_neg * args.hard_frac)
                n_uni = n_tot_neg - n_hd
                ep_negs = np.concatenate([
                    rng.choice(hard_neg_pool, size=n_hd, replace=(n_hd > len(hard_neg_pool))),
                    rng.choice(neg_indices, size=n_uni, replace=(n_uni > len(neg_indices))),
                ])
            else:
                n_lm = int(n_tot_neg * args.len_match_frac)
                n_uni = n_tot_neg - n_lm
                ep_negs = np.concatenate([
                    rng.choice(neg_indices, size=n_lm, replace=(n_lm > len(neg_indices)), p=neg_len_weights),
                    rng.choice(neg_indices, size=n_uni, replace=(n_uni > len(neg_indices))),
                ])
            rng.shuffle(ep_negs)
        else:
            ep_negs = None
        neg_ptr = 0

        optimizer.zero_grad(set_to_none=True)
        lsum = {"tot": 0.0, "bce": 0.0, "pair": 0.0, "diff": 0.0, "vds": 0.0}
        n_st = 0

        for bi, st in enumerate(range(0, n_pairs, args.pair_batch_size)):
            if bi > 0 and bi % 600 == 0:
                print(f"  [Ep {ep}] batch {bi}/{n_batches} ({time.time()-ep_t0:.0f}s) loss={lsum['tot']/n_st:.3f}", flush=True)
            bp = order[st : st + args.pair_batch_size]
            B = len(bp)
            vp_l = [int(tp_d["pair_positions"][i][0]) for i in bp]
            xp_l = [int(tp_d["pair_positions"][i][1]) for i in bp]
            seqs = [get_seq(train_d, p) for p in vp_l] + [get_seq(train_d, p) for p in xp_l]
            haz_s = [tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i] for i in bp] + [[] for _ in bp]
            grd_s = [[] for _ in bp] + [tp_d["x_add_spans"][i] for i in bp]

            # Step 1: Forward/backward on paired batch (f_vul, f_fix)
            in_ids, attn, cm, fwc, haz_m = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, diff_spans_list=haz_s)
            _, _, _, _, grd_m = pack_window_batch(seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, diff_spans_list=grd_s)
            in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
            haz_m, grd_m = haz_m.to(device), grd_m.to(device)
            y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(in_ids, attn, cm, fwc, return_token_logits=True)
                logits = out["logits"]
                z_v, z_x = logits[:B], logits[B:]
                l_bce = F.binary_cross_entropy_with_logits(logits, y)
                l_pair = F.softplus(args.pair_margin - (z_v - z_x)).mean()
                l_haz = compute_diff_loc_loss(out["haz_logits"], haz_m, cm, pos_weight=args.diff_pos_weight)
                u_v, u_x = out["u_score"][:B], out["u_score"][B:]
                if args.no_guard:
                    l_ug = F.softplus(0.75 - (u_v - u_x)).mean()
                    l_diff = l_haz + 0.5 * l_ug
                else:
                    l_grd = compute_diff_loc_loss(out["grd_logits"], grd_m, cm, pos_weight=args.diff_pos_weight)
                    g_v, g_x = out["g_score"][:B], out["g_score"][B:]
                    l_ug = 0.5 * (F.softplus(0.75 - (u_v - u_x)).mean() + F.softplus(0.75 - (g_x - g_v)).mean())
                    l_diff = 0.5 * (l_haz + l_grd) + 0.5 * l_ug
                loss_p = (l_bce + args.loss_pair_w * l_pair + args.loss_diff_w * l_diff) / args.grad_accum

            # Step 2 (optional Unified Realistic Anchoring): separate forward pass for M*B realistic benigns
            # Keeps VRAM tiny while anchoring global ROC-AUC/PR-AUC/VD-S and haz_logits=0 on benign code!
            l_vds_val = 0.0
            if args.neg_per_pair > 0:
                M = B * args.neg_per_pair
                bn_pos = ep_negs[neg_ptr : neg_ptr + M]
                neg_ptr += M
                bn_seqs = [get_seq(train_d, int(p)) for p in bn_pos]
                b_ids, b_attn, b_cm, b_fwc, _ = pack_window_batch(bn_seqs, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id)
                b_ids, b_attn, b_cm = b_ids.to(device), b_attn.to(device), b_cm.to(device)

                # Save detached z_v for cross-pass hard-negative ranking OR keep grad on both?
                # Do backward on loss_p first, then run benign pass with fresh z_v_det + paired hard-neg!
                # Better: run benign pass BEFORE loss_p.backward() so z_v & z_bn BOTH get symmetric VD-S gradients!
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    b_out = model(b_ids, b_attn, b_cm, b_fwc, return_token_logits=(args.benign_haz_w > 0))
                    z_bn = b_out["logits"]
                    # Realistic benign BCE (y=0)
                    l_bn_bce = F.binary_cross_entropy_with_logits(z_bn, torch.zeros_like(z_bn))
                    # Benign code must have zero hazard spikes!
                    l_bn_haz = z_bn.new_zeros(())
                    if args.benign_haz_w > 0:
                        vm_b = b_cm.bool()
                        if vm_b.any():
                            l_bn_haz = F.binary_cross_entropy_with_logits(
                                b_out["haz_logits"][vm_b], torch.zeros_like(b_out["haz_logits"][vm_b])
                            )
                    # Symmetric Top-k Hard-Negative VD-S Ranking against BOTH f_fix and hardest real benigns!
                    l_vds = z_bn.new_zeros(())
                    if args.loss_vds_w > 0:
                        all_negs = torch.cat([z_x, z_bn], dim=0)
                        k_h = min(max(2, B), all_negs.numel())
                        top_negs = torch.topk(all_negs, k=k_h).values
                        l_vds = F.softplus(args.vds_margin - (z_v.unsqueeze(1) - top_negs.unsqueeze(0))).mean()
                        # Also push u_v > u_bn
                        u_bn_top = torch.topk(b_out["u_score"], k=min(2, b_out["u_score"].numel())).values
                        l_vds = l_vds + 0.3 * F.softplus(0.75 - (u_v.unsqueeze(1) - u_bn_top.unsqueeze(0))).mean()
                        l_vds_val = float(l_vds.item())
                    loss_tot = loss_p + (1.5 * l_bn_bce + args.benign_haz_w * l_bn_haz + args.loss_vds_w * l_vds) / args.grad_accum
                loss_tot.backward()
                lsum["tot"] += float(loss_tot.item()) * args.grad_accum
                lsum["bce"] += float((l_bce + l_bn_bce).item())
            else:
                loss_p.backward()
                lsum["tot"] += float(loss_p.item()) * args.grad_accum
                lsum["bce"] += float(l_bce.item())

            lsum["pair"] += float(l_pair.item())
            lsum["diff"] += float(l_diff.item())
            lsum["vds"] += l_vds_val
            n_st += 1

            if (bi + 1) % args.grad_accum == 0 or (bi + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ev_t0 = time.time()
        val_l, val_u, val_g = predict_wade(model, valid_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device)
        val_ev = evaluate_predictions(val_l, split="valid")
        vu, vp = val_ev["unpaired"], val_ev["paired"]
        if args.select_metric == "paired":
            sel = vp["P-Rank"] + 0.5 * vp["P-Net@0.5"] + 0.5 * vp["P-C@cal"]
        else:
            sel = (100.0 - vu["VD-S"]) * 0.8 + vu["PR-AUC"] * 0.6 + vu["F1@0.5"] * 0.4 + vp["P-C@0.5"] * 1.0 + vp["P-Net@0.5"] * 0.8 + (vp["P-Rank"] - 50.0) * 0.6
        is_best = sel > best_score
        if is_best:
            best_score = sel
            best_valid_eval = val_ev
            best_ep = ep
            torch.save(model.state_dict(), best_ckpt)
            np.savez_compressed(
                os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_val_preds.npz"),
                valid_idx=np.array(list(val_l.keys()), dtype=np.int64),
                valid_logit=np.array(list(val_l.values()), dtype=np.float32),
                valid_u=np.array([val_u[k] for k in val_l.keys()], dtype=np.float32),
                valid_g=np.array([val_g[k] for k in val_l.keys()], dtype=np.float32),
            )
        print(
            f"Ep {ep}/{args.epochs} ({time.time()-ep_t0:.0f}s, eval {time.time()-ev_t0:.0f}s) "
            f"loss={lsum['tot']/n_st:.3f} (bce={lsum['bce']/n_st:.3f} pair={lsum['pair']/n_st:.3f} diff={lsum['diff']/n_st:.3f} vds={lsum['vds']/n_st:.3f}) sel={sel:.2f}{'*' if is_best else ''}\n  {format_summary(val_ev)}",
            flush=True,
        )

    summary = {"exp_name": args.exp_name, "seed": args.seed, "args": vars(args), "best_epoch": best_ep, "valid": best_valid_eval, "elapsed_sec": round(time.time() - t0, 1)}
    if args.unlock_test:
        model.load_state_dict(torch.load(best_ckpt, weights_only=True))
        val_l, val_u, val_g = predict_wade(model, valid_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device)
        test_l, test_u, test_g = predict_wade(model, test_d, args.win_len, args.stride, args.max_windows, cls_id, sep_id, pad_id, device, extra_rows=extra_test_rows)
        test_ev = evaluate_predictions(test_l, split="test", cal_thresholds=best_valid_eval["cal_thresholds"])
        summary["test"] = test_ev
        print(f"  {format_summary(test_ev)}", flush=True)
        np.savez_compressed(
            os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_preds.npz"),
            valid_idx=np.array(list(val_l.keys()), dtype=np.int64), valid_logit=np.array(list(val_l.values()), dtype=np.float32),
            valid_u=np.array([val_u[k] for k in val_l.keys()], dtype=np.float32), valid_g=np.array([val_g[k] for k in val_l.keys()], dtype=np.float32),
            test_idx=np.array(list(test_l.keys()), dtype=np.int64), test_logit=np.array(list(test_l.values()), dtype=np.float32),
            test_u=np.array([test_u[k] for k in test_l.keys()], dtype=np.float32), test_g=np.array([test_g[k] for k in test_l.keys()], dtype=np.float32),
        )
    with open(os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    vu, vp = best_valid_eval["unpaired"], best_valid_eval["paired"]
    append_ledger(os.path.join(args.out_dir, "ledger.csv"), {
        "exp_name": args.exp_name, "seed": args.seed, "best_ep": best_ep,
        "val_VDS": vu["VD-S"], "val_pAUC05": vu["pAUC@0.5%"], "val_F1_05": vu["F1@0.5"], "val_F1_cal": vu["F1@cal"],
        "val_PRAUC": vu["PR-AUC"], "val_ROCAUC": vu["ROC-AUC"],
        "val_PC_05": vp["P-C@0.5"], "val_PV_05": vp["P-V@0.5"], "val_PB_05": vp["P-B@0.5"], "val_PR_05": vp["P-R@0.5"],
        "val_PNet_05": vp["P-Net@0.5"], "val_PC_f1": vp.get("P-C@f1thr", 0.0), "val_PC_cal": vp["P-C@cal"],
        "val_PRank": vp["P-Rank"], "val_PTie": vp["P-Tie"],
        "test_VDS": summary["test"]["unpaired"]["VD-S"] if "test" in summary else "",
        "test_F1_05": summary["test"]["unpaired"]["F1@0.5"] if "test" in summary else "",
        "test_PRAUC": summary["test"]["unpaired"]["PR-AUC"] if "test" in summary else "",
        "test_PC_05": summary["test"]["paired"]["P-C@0.5"] if "test" in summary else "",
        "test_PR_05": summary["test"]["paired"]["P-R@0.5"] if "test" in summary else "",
        "test_PRank": summary["test"]["paired"]["P-Rank"] if "test" in summary else "",
        "elapsed_s": summary["elapsed_sec"],
    })
    if (not args.keep_ckpt) and os.path.exists(best_ckpt):
        os.remove(best_ckpt)
    print(f"DONE {args.exp_name} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
