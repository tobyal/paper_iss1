"""
Qwen2.5-Coder-1.5B Native Long-Context (2048-token Single-Pass) WADE-Net Causal Verifier.
Zero test-time leakage: inference takes ONLY a single standalone C/C++ function.
Training supervises token-level Hazard vs. Guard evidence + direct pairwise causal margin
on train_paired (3,789 pairs) with optional realistic benign anchoring.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_harness import evaluate_predictions, format_summary, DATA_ROOT
from train_exp import set_seed, get_seq, append_ledger
from train_qwen import QwenDualEvidenceNet, pack_qwen_batch, predict_qwen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_name", required=True)
    ap.add_argument("--model_dir", default="/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B")
    ap.add_argument("--cache_path", default="/home/kxliu/.hf_cache_pvl/cache_qwen15b_4096.pt")
    ap.add_argument("--out_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/results")
    ap.add_argument("--ckpt_dir", default="/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints")
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--pair_batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--pair_margin", type=float, default=2.5)
    ap.add_argument("--loss_pair_w", type=float, default=1.5)
    ap.add_argument("--loss_diff_w", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unlock_test", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    t0 = time.time()
    print(f"=== QWEN WADE-NET: {args.exp_name} | max_len={args.max_len} seed={args.seed} ===", flush=True)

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

    model = QwenDualEvidenceNet(args.model_dir, lora_r=args.lora_r, use_dual_evidence=True, topk_tokens=8).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    n_pairs = len(tp_d["pair_positions"])
    n_batches = math.ceil(n_pairs / args.pair_batch_size)
    opt_steps = math.ceil(n_batches / args.grad_accum) * args.epochs
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(opt_steps * 0.10), opt_steps)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    best_ckpt = os.path.join(args.ckpt_dir, f"{args.exp_name}_seed{args.seed}_best.pt")
    best_score = -1e9
    best_valid_eval = None
    best_ep = -1
    rng = np.random.default_rng(args.seed)

    # Precompute valid_paired subset dict for ultra-fast epoch eval (~12s instead of 450s!),
    # and run full valid eval on the final best checkpoint!
    vp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
    vp_idx_set = set(int(r["idx"]) for r in vp_rows)
    vp_pos = [i for i, idx in enumerate(valid_d["idx"]) if int(idx) in vp_idx_set]

    @torch.no_grad()
    def eval_valid_paired_fast():
        model.eval()
        seqs = [get_seq(valid_d, p) for p in vp_pos]
        idxs = [int(valid_d["idx"][p]) for p in vp_pos]
        order = sorted(range(len(seqs)), key=lambda i: min(args.max_len, len(seqs[i]) + 1), reverse=True)
        out_map = {}
        pos = 0
        while pos < len(order):
            b_idx = []; max_l = 0
            while pos < len(order) and len(b_idx) < 32:
                oi = order[pos]; l = min(args.max_len, len(seqs[oi]) + 1)
                if b_idx and (len(b_idx) + 1) * max(max_l, l) > 16384: break
                b_idx.append(oi); max_l = max(max_l, l); pos += 1
            in_ids, attn, _ = pack_qwen_batch([seqs[i] for i in b_idx], args.max_len, eos_id, pad_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(in_ids.to(device), attn.to(device))["logits"].float().cpu().numpy()
            for bi, oi in enumerate(b_idx):
                out_map[idxs[oi]] = float(lg[bi])
        from eval_harness import eval_paired
        return eval_paired(out_map, os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl")), out_map

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        order = rng.permutation(n_pairs)
        optimizer.zero_grad(set_to_none=True)
        lsum = {"tot": 0.0, "bce": 0.0, "pair": 0.0, "diff": 0.0}
        n_st = 0

        for bi, st in enumerate(range(0, n_pairs, args.pair_batch_size)):
            if bi > 0 and bi % 400 == 0:
                print(f"  [Ep {ep}] batch {bi}/{n_batches} ({time.time()-ep_t0:.0f}s) loss={lsum['tot']/n_st:.3f}", flush=True)
            bp = order[st : st + args.pair_batch_size]
            B = len(bp)
            p_seqs = [get_seq(train_d, int(tp_d["pair_positions"][i][0])) for i in bp] + [get_seq(train_d, int(tp_d["pair_positions"][i][1])) for i in bp]
            haz_s = [tp_d["v_del_spans"][i] + tp_d["v_ins_spans"][i] for i in bp] + [[] for _ in bp]
            grd_s = [[] for _ in bp] + [tp_d["x_add_spans"][i] for i in bp]
            p_ids, p_attn, haz_m = pack_qwen_batch(p_seqs, args.max_len, eos_id, pad_id, diff_spans_list=haz_s)
            _, _, grd_m = pack_qwen_batch(p_seqs, args.max_len, eos_id, pad_id, diff_spans_list=grd_s)
            p_ids, p_attn = p_ids.to(device), p_attn.to(device)
            haz_m, grd_m = haz_m.to(device), grd_m.to(device)
            p_y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                p_out = model(p_ids, p_attn, return_token_logits=True)
                pl = p_out["logits"]
                z_v, z_x = pl[:B], pl[B:]
                l_bce = F.binary_cross_entropy_with_logits(pl, p_y)
                l_pair = F.softplus(args.pair_margin - (z_v - z_x)).mean()
                vm = p_attn.bool()
                pw = torch.tensor(12.0, device=device)
                l_h = F.binary_cross_entropy_with_logits(p_out["haz_logits"][vm], haz_m[vm], pos_weight=pw)
                l_g = F.binary_cross_entropy_with_logits(p_out["grd_logits"][vm], grd_m[vm], pos_weight=pw)
                u_v, u_x = p_out["u_score"][:B], p_out["u_score"][B:]
                g_v, g_x = p_out["g_score"][:B], p_out["g_score"][B:]
                l_ug = 0.5 * (F.softplus(0.75 - (u_v - u_x)).mean() + F.softplus(0.75 - (g_x - g_v)).mean())
                l_diff = 0.5 * (l_h + l_g) + 0.5 * l_ug
                loss = (l_bce + args.loss_pair_w * l_pair + args.loss_diff_w * l_diff) / args.grad_accum

            loss.backward()
            lsum["tot"] += float(loss.item()) * args.grad_accum
            lsum["bce"] += float(l_bce.item())
            lsum["pair"] += float(l_pair.item())
            lsum["diff"] += float(l_diff.item())
            n_st += 1

            if (bi + 1) % args.grad_accum == 0 or (bi + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ev_t0 = time.time()
        vp, vp_map = eval_valid_paired_fast()
        sel = vp["P-Rank"] + 0.5 * vp["P-Net@0.5"] + 0.5 * vp["P-C@cal"]
        is_best = sel > best_score
        if is_best:
            best_score = sel
            best_ep = ep
            torch.save({k: v.cpu() for k, v in model.state_dict().items() if any(t in k for t in ("lora_", "ctx_head", "haz_head", "grd_head", "raw_gain"))}, best_ckpt)
        print(
            f"Ep {ep}/{args.epochs} ({time.time()-ep_t0:.0f}s, eval {time.time()-ev_t0:.0f}s) "
            f"loss={lsum['tot']/n_st:.3f} (bce={lsum['bce']/n_st:.3f} pair={lsum['pair']/n_st:.3f} diff={lsum['diff']/n_st:.3f}) sel={sel:.2f}{'*' if is_best else ''}\n"
            f"  [VALID-PAIRED] P-C@0.5={vp['P-C@0.5']:.2f}% (P-V={vp['P-V@0.5']:.1f}% P-B={vp['P-B@0.5']:.1f}% P-R={vp['P-R@0.5']:.2f}% Net={vp['P-Net@0.5']:+.2f}%) | P-C@cal={vp['P-C@cal']:.2f}% | P-Rank={vp['P-Rank']:.2f}% (Tie={vp['P-Tie']:.2f}%)",
            flush=True,
        )

    # Load best checkpoint and run full VALID (and optional locked TEST)
    sd = torch.load(best_ckpt, weights_only=True, map_location="cpu")
    model.load_state_dict(sd, strict=False)
    val_l = predict_qwen(model, valid_d, args.max_len, eos_id, pad_id, device)
    best_valid_eval = evaluate_predictions(val_l, split="valid")
    print("FULL VALID:", format_summary(best_valid_eval), flush=True)
    summary = {"exp_name": args.exp_name, "seed": args.seed, "args": vars(args), "best_epoch": best_ep, "valid": best_valid_eval, "elapsed_sec": round(time.time() - t0, 1)}
    if args.unlock_test:
        test_l = predict_qwen(model, test_d, args.max_len, eos_id, pad_id, device, extra_rows=extra_test_rows)
        test_ev = evaluate_predictions(test_l, split="test", cal_thresholds=best_valid_eval["cal_thresholds"])
        summary["test"] = test_ev
        print("LOCKED TEST:", format_summary(test_ev), flush=True)
        np.savez_compressed(os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_preds.npz"),
            valid_idx=np.array(list(val_l.keys()), dtype=np.int64), valid_logit=np.array(list(val_l.values()), dtype=np.float32),
            test_idx=np.array(list(test_l.keys()), dtype=np.int64), test_logit=np.array(list(test_l.values()), dtype=np.float32))
    else:
        np.savez_compressed(os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}_val_preds.npz"),
            valid_idx=np.array(list(val_l.keys()), dtype=np.int64), valid_logit=np.array(list(val_l.values()), dtype=np.float32))
    with open(os.path.join(args.out_dir, f"{args.exp_name}_seed{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"DONE {args.exp_name} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
