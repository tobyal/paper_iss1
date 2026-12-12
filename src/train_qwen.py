"""
Native Long-Context (up to 2048 tokens single-pass) Causal Dual-Evidence LoRA Trainer
for Qwen2.5-Coder-1.5B on PrimeVul (ICSE 2025).
Zero test-time leakage: inference takes ONLY a standalone single C/C++ function string/tokens.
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
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_harness import evaluate_predictions, format_summary, DATA_ROOT
from train_exp import (
    set_seed,
    get_seq,
    build_length_matched_neg_probs,
    make_length_bucketed_batches,
    compute_focal_bce,
    append_ledger,
)


class QwenDualEvidenceNet(nn.Module):
    def __init__(self, model_dir, lora_r=16, lora_alpha=32, lora_dropout=0.05, use_dual_evidence=True, topk_tokens=8):
        super().__init__()
        base = AutoModel.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        base.config.use_cache = False
        base.gradient_checkpointing_enable()
        lcfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        self.encoder = get_peft_model(base, lcfg)
        d = base.config.hidden_size
        self.use_dual_evidence = use_dual_evidence
        self.topk_tokens = topk_tokens

        self.ctx_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Dropout(0.1),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        if use_dual_evidence:
            self.haz_head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(d, d // 4),
                nn.GELU(),
                nn.Linear(d // 4, 1),
            )
            self.grd_head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(d, d // 4),
                nn.GELU(),
                nn.Linear(d // 4, 1),
            )
            self.raw_gain_u = nn.Parameter(torch.tensor(-0.5))
            self.raw_gain_g = nn.Parameter(torch.tensor(-0.5))

    def forward(self, input_ids, attention_mask, return_token_logits=False):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        H = out.last_hidden_state.float()  # (B, L, d)
        # Last valid token pooling (causal decoder sees full function up to last token!)
        seq_lens = attention_mask.sum(dim=1) - 1  # (B,)
        B = input_ids.size(0)
        last_h = H[torch.arange(B, device=H.device), seq_lens]  # (B, d)
        z_ctx = self.ctx_head(last_h).squeeze(-1)

        if not self.use_dual_evidence:
            return {"logits": z_ctx, "z_ctx": z_ctx}

        haz_logits = self.haz_head(H).squeeze(-1)  # (B, L)
        grd_logits = self.grd_head(H).squeeze(-1)  # (B, L)
        valid_b = attention_mask.bool()
        u_list, g_list = [], []
        for i in range(B):
            hl = haz_logits[i][valid_b[i]]
            gl = grd_logits[i][valid_b[i]]
            k = min(self.topk_tokens, hl.numel())
            u_list.append(F.softplus(torch.topk(hl, k=k).values).mean())
            g_list.append(F.softplus(torch.topk(gl, k=k).values).mean())
        u_vec = torch.stack(u_list, dim=0)
        g_vec = torch.stack(g_list, dim=0)
        logits = z_ctx + F.softplus(self.raw_gain_u) * u_vec - F.softplus(self.raw_gain_g) * g_vec
        res = {"logits": logits, "z_ctx": z_ctx, "u_score": u_vec, "g_score": g_vec}
        if return_token_logits:
            res["haz_logits"] = haz_logits
            res["grd_logits"] = grd_logits
        return res


def pack_qwen_batch(seqs, max_len, eos_id, pad_id, diff_spans_list=None):
    trunc = []
    for s in seqs:
        arr = s[: max_len - 1].tolist() if isinstance(s, np.ndarray) else list(s[: max_len - 1])
        arr.append(eos_id)
        trunc.append(arr)
    max_l = max(len(a) for a in trunc)
    max_l = min(max_len, ((max_l + 7) // 8) * 8)
    B = len(trunc)
    in_np = np.full((B, max_l), pad_id, dtype=np.int64)
    attn_np = np.zeros((B, max_l), dtype=np.int64)
    for i, a in enumerate(trunc):
        la = len(a)
        in_np[i, :la] = a
        attn_np[i, :la] = 1
    diff_m = None
    if diff_spans_list is not None:
        dm_np = np.zeros((B, max_l), dtype=np.float32)
        for i, spans in enumerate(diff_spans_list):
            cl = len(trunc[i]) - 1
            for a, b in spans:
                lo = max(0, a)
                hi = min(cl, b)
                if hi > lo:
                    dm_np[i, lo:hi] = 1.0
        diff_m = torch.from_numpy(dm_np)
    return torch.from_numpy(in_np), torch.from_numpy(attn_np), diff_m


@torch.no_grad()
def predict_qwen(model, split_dict, max_len, eos_id, pad_id, device, batch_tokens=16384, extra_rows=None):
    model.eval()
    n = len(split_dict["idx"])
    seqs = [get_seq(split_dict, i) for i in range(n)]
    idxs = [int(split_dict["idx"][i]) for i in range(n)]
    if extra_rows:
        seen = set(idxs)
        for r_idx, r_toks in extra_rows:
            if r_idx not in seen:
                seqs.append(r_toks); idxs.append(r_idx); seen.add(r_idx)
    order = sorted(range(len(seqs)), key=lambda i: min(max_len, len(seqs[i]) + 1), reverse=True)
    idx_to_logit = {}
    pos = 0
    while pos < len(order):
        b_idx = []
        max_l_cur = 0
        while pos < len(order) and len(b_idx) < 64:
            oi = order[pos]
            l_cur = min(max_len, len(seqs[oi]) + 1)
            new_max = max(max_l_cur, l_cur)
            if b_idx and (len(b_idx) + 1) * new_max > batch_tokens:
                break
            b_idx.append(oi); max_l_cur = new_max; pos += 1
        in_ids, attn, _ = pack_qwen_batch([seqs[i] for i in b_idx], max_len, eos_id, pad_id)
        in_ids, attn = in_ids.to(device), attn.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(in_ids, attn, return_token_logits=False)["logits"]
        vals = logits.float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            idx_to_logit[idxs[oi]] = float(vals[bi])
    return idx_to_logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B")
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_qwen15b_4096.pt")
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/results")
    ap.add_argument("--ckpt_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--use_dual_evidence", action="store_true")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--neg_per_epoch", type=int, default=40000)
    ap.add_argument("--len_match_frac", type=float, default=0.15)
    ap.add_argument("--unpaired_batch_size", type=int, default=16)
    ap.add_argument("--pair_batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--loss_pair_w", type=float, default=0.35)
    ap.add_argument("--pair_margin", type=float, default=2.0)
    ap.add_argument("--pair_bce_w", type=float, default=0.0)
    ap.add_argument("--loss_diff_w", type=float, default=0.30)
    ap.add_argument("--loss_vds_w", type=float, default=0.15)
    ap.add_argument("--loss_decorr_w", type=float, default=0.0)
    ap.add_argument("--loss_invar_w", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unlock_test", action="store_true")
    ap.add_argument("--save_preds", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    t0 = time.time()
    print(f"=== QWEN EXP: {args.exp_name} | max_len={args.max_len} dual={args.use_dual_evidence} seed={args.seed} ===", flush=True)

    cache = torch.load(args.cache_path, weights_only=False)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    train_d, valid_d, test_d, tp_d = cache["train"], cache["valid"], cache["test"], cache["train_pairs"]
    extra_test_rows = []
    if args.unlock_test:
        test_seen = set(int(x) for x in test_d["idx"])
        with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                if int(r["idx"]) not in test_seen:
                    extra_test_rows.append((int(r["idx"]), np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)))

    model = QwenDualEvidenceNet(args.model_dir, lora_r=args.lora_r, use_dual_evidence=args.use_dual_evidence).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    pos_indices = np.where(train_d["target"] == 1)[0]
    neg_indices, neg_len_weights = build_length_matched_neg_probs(train_d)
    n_pairs = len(tp_d["pair_positions"])
    n_unp = len(pos_indices) + args.neg_per_epoch
    n_iter_ep = math.ceil(n_unp / args.unpaired_batch_size)
    opt_steps = math.ceil(n_iter_ep / args.grad_accum) * args.epochs

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(opt_steps * 0.08), opt_steps)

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
        n_len = int(args.neg_per_epoch * args.len_match_frac)
        n_uni = args.neg_per_epoch - n_len
        chosen = np.concatenate([
            pos_indices,
            rng.choice(neg_indices, size=n_len, replace=False, p=neg_len_weights),
            rng.choice(neg_indices, size=n_uni, replace=False),
        ])
        unp_batches = make_length_bucketed_batches(chosen, train_d["lengths"], args.unpaired_batch_size, rng, mega_mult=32)
        pair_order = rng.permutation(n_pairs)
        pair_batches = [pair_order[i : i + args.pair_batch_size] for i in range(0, n_pairs, args.pair_batch_size)]
        n_iter = len(unp_batches)
        # Evenly space 1 pass of pair_batches across n_iter unpaired steps (no pair overfitting!)
        pair_schedule = set(np.linspace(0, n_iter - 1, len(pair_batches), dtype=int).tolist())
        pair_cursor = 0

        optimizer.zero_grad(set_to_none=True)
        tot_l = 0.0
        for step_i in range(n_iter):
            u_pos = unp_batches[step_i]
            u_y = torch.tensor(train_d["target"][u_pos], dtype=torch.float32, device=device)
            u_ids, u_attn, _ = pack_qwen_batch([get_seq(train_d, i) for i in u_pos], args.max_len, eos_id, pad_id)
            u_ids, u_attn = u_ids.to(device), u_attn.to(device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                u_logits = model(u_ids, u_attn)["logits"]
                l_bce = compute_focal_bce(u_logits, u_y, pos_weight=1.0)
                neg_m, pos_m = u_y < 0.5, u_y > 0.5
                l_vds = u_logits.new_zeros(())
                if args.loss_vds_w > 0 and pos_m.any() and neg_m.any():
                    z_p, z_n = u_logits[pos_m], u_logits[neg_m]
                    z_nh = torch.topk(z_n, k=min(4, z_n.numel())).values
                    l_vds = F.softplus(1.5 - (z_p.unsqueeze(1) - z_nh.unsqueeze(0))).mean()
                loss_a = (l_bce + args.loss_vds_w * l_vds) / args.grad_accum
            loss_a.backward()

            loss_b_val = 0.0
            if step_i in pair_schedule and pair_cursor < len(pair_batches) and (args.loss_pair_w > 0 or args.loss_diff_w > 0):
                bp = pair_batches[pair_cursor]
                pair_cursor += 1
                B = len(bp)
                p_seqs = [get_seq(train_d, int(tp_d["pair_positions"][i][0])) for i in bp] + [get_seq(train_d, int(tp_d["pair_positions"][i][1])) for i in bp]
                haz_s = [tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i] for i in bp] + [[] for _ in bp]
                grd_s = [[] for _ in bp] + [tp_d["x_add_spans"][i] for i in bp]
                p_ids, p_attn, haz_m = pack_qwen_batch(p_seqs, args.max_len, eos_id, pad_id, diff_spans_list=haz_s if args.loss_diff_w > 0 else None)
                if args.loss_diff_w > 0:
                    _, _, grd_m = pack_qwen_batch(p_seqs, args.max_len, eos_id, pad_id, diff_spans_list=grd_s)
                    haz_m, grd_m = haz_m.to(device), grd_m.to(device)
                p_ids, p_attn = p_ids.to(device), p_attn.to(device)
                p_y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    p_out = model(p_ids, p_attn, return_token_logits=(args.loss_diff_w > 0 and args.use_dual_evidence))
                    pl = p_out["logits"]
                    z_v, z_x = pl[:B], pl[B:]
                    loss_b = args.loss_pair_w * F.softplus(args.pair_margin - (z_v - z_x)).mean()
                    if args.pair_bce_w > 0:
                        loss_b = loss_b + args.pair_bce_w * F.binary_cross_entropy_with_logits(pl, p_y)
                    if args.loss_diff_w > 0 and args.use_dual_evidence:
                        vm = p_attn.bool()
                        pw = torch.tensor(10.0, device=device)
                        l_h = F.binary_cross_entropy_with_logits(p_out["haz_logits"][vm], haz_m[vm], pos_weight=pw)
                        l_g = F.binary_cross_entropy_with_logits(p_out["grd_logits"][vm], grd_m[vm], pos_weight=pw)
                        u_v, u_x = p_out["u_score"][:B], p_out["u_score"][B:]
                        g_v, g_x = p_out["g_score"][:B], p_out["g_score"][B:]
                        l_dr = 0.5 * (F.softplus(0.5 - (u_v - u_x)).mean() + F.softplus(0.5 - (g_x - g_v)).mean())
                        loss_b = loss_b + args.loss_diff_w * (0.5 * (l_h + l_g) + 0.5 * l_dr)
                    if args.loss_invar_w > 0 and args.use_dual_evidence:
                        loss_b = loss_b + args.loss_invar_w * F.smooth_l1_loss(p_out["z_ctx"][:B], p_out["z_ctx"][B:].detach())
                    loss_b = loss_b / args.grad_accum
                loss_b.backward()
                loss_b_val = float(loss_b.item()) * args.grad_accum
            tot_l += float(loss_a.item()) * args.grad_accum + loss_b_val

            if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == n_iter:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if (step_i + 1) % 200 == 0:
                print(f"  [Ep {ep}] step {step_i+1}/{n_iter} ({time.time()-ep_t0:.0f}s) loss={tot_l/(step_i+1):.3f}", flush=True)

        ev_t0 = time.time()
        val_logits = predict_qwen(model, valid_d, args.max_len, eos_id, pad_id, device)
        val_ev = evaluate_predictions(val_logits, split="valid")
        vu, vp = val_ev["unpaired"], val_ev["paired"]
        sel = (100.0 - vu["VD-S"]) * 0.45 + vu["PR-AUC"] * 0.30 + vp["P-C@0.5"] * 0.80 + (vp["P-Rank"] - 50.0) * 0.40
        is_best = sel > best_score
        if is_best:
            best_score = sel
            best_valid_eval = val_ev
            best_ep = ep
            # Save only trainable adapter + heads (compact ~40 MB!)
            torch.save({k: v.cpu() for k, v in model.state_dict().items() if any(t in k for t in ("lora_", "ctx_head", "haz_head", "grd_head", "raw_gain"))}, best_ckpt)
        print(f"Ep {ep}/{args.epochs} ({time.time()-ep_t0:.0f}s, eval {time.time()-ev_t0:.0f}s) loss={tot_l/n_iter:.3f} sel={sel:.2f}{'*' if is_best else ''}\n  {format_summary(val_ev)}", flush=True)

    summary = {"exp_name": args.exp_name, "seed": args.seed, "args": vars(args), "best_epoch": best_ep, "best_sel_score": round(best_score, 4), "valid": best_valid_eval, "elapsed_sec": round(time.time() - t0, 1)}
    if args.unlock_test:
        sd = torch.load(best_ckpt, weights_only=True, map_location="cpu")
        model.load_state_dict(sd, strict=False)
        test_logits = predict_qwen(model, test_d, args.max_len, eos_id, pad_id, device, extra_rows=extra_test_rows)
        test_ev = evaluate_predictions(test_logits, split="test", cal_thresholds=best_valid_eval["cal_thresholds"])
        summary["test"] = test_ev
        print(f"  {format_summary(test_ev)}", flush=True)
        if args.save_preds:
            val_logits = predict_qwen(model, valid_d, args.max_len, eos_id, pad_id, device)
            np.savez_compressed(os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_preds.npz"),
                valid_idx=np.array(list(val_logits.keys()), dtype=np.int64), valid_logit=np.array(list(val_logits.values()), dtype=np.float32),
                test_idx=np.array(list(test_logits.keys()), dtype=np.int64), test_logit=np.array(list(test_logits.values()), dtype=np.float32))
    out_json = os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}.json")
    with open(out_json, "w") as f:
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
    print(f"DONE {args.exp_name} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
