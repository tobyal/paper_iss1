#!/usr/bin/env python3
"""
E3.4 Cross-Backbone Controlled Ablation on Qwen2.5-Coder-1.5B (LoRA r=16, max_len=2048, lr=1e-4, epochs=2):
Controls backbone, tokenizer, LoRA rank, context length (2048), optimizer, and training steps against Q2 (Full WADE):
  - Q_D1_bal_full_2048_plain_bce  : Standard 1:1 balanced full-dataset BCE (plain last-token head)
  - Q_C3_paired_2048_plain_bce    : Paired-dataset BCE only (plain last-token head, no ranking, no dual head, no diff)
  - Q_C5_paired_2048_plain_rank   : Paired-dataset BCE + True Pair Ranking (plain last-token head, no dual head, no diff)
Evaluates on PrimeVul test_paired (with d_bpe stratification), E2.2b Pure-C controls, and E6.1b CleanVul (1,615 pairs)!
"""
import argparse, json, math, os, subprocess, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_ROOT = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts_next"))

from train_exp import set_seed, get_seq
from train_qwen import QwenDualEvidenceNet, pack_qwen_batch
from unified_metrics import TIE_TOL, append_next_ledger, eval_paired_unified
from e22b_pure_c_controls import make_comment_matched, make_pure_c_dowhile_matched
from e61b_cleanvul_confirmatory import eval_strata


@torch.no_grad()
def predict_qwen_texts(model, tok, texts, max_len, eos_id, pad_id, device, bs=4):
    model.eval()
    seqs = [np.asarray(tok.encode(t, add_special_tokens=False, truncation=True, max_length=max_len), dtype=np.int32) for t in texts]
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    out = np.zeros(len(seqs), dtype=np.float64)
    for st in range(0, len(order), bs):
        b_idx = order[st : st + bs]
        in_ids, attn, _ = pack_qwen_batch([seqs[i] for i in b_idx], max_len, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(in_ids.to(device), attn.to(device))["logits"].float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            out[oi] = float(lg[bi])
    return out


@torch.no_grad()
def predict_qwen_split_paired(model, split_d, pair_jsonl, max_len, eos_id, pad_id, device, extra_rows=None):
    model.eval()
    prows = [json.loads(l) for l in open(pair_jsonl)]
    p_idxs = set(int(r["idx"]) for r in prows)
    seqs, idxs = [], []
    seen = set()
    for i, idx in enumerate(split_d["idx"]):
        k = int(idx)
        if k in p_idxs:
            seqs.append(get_seq(split_d, i)); idxs.append(k); seen.add(k)
    if extra_rows:
        for rk, rseq in extra_rows:
            if rk in p_idxs and rk not in seen:
                seqs.append(rseq); idxs.append(rk); seen.add(rk)
    order = sorted(range(len(seqs)), key=lambda i: min(max_len, len(seqs[i]) + 1), reverse=True)
    lmap = {}
    pos = 0
    while pos < len(order):
        b_idx = []; max_l = 0
        while pos < len(order) and len(b_idx) < 16:
            oi = order[pos]; l = min(max_len, len(seqs[oi]) + 1)
            if b_idx and (len(b_idx) + 1) * max(max_l, l) > 8192:
                break
            b_idx.append(oi); max_l = max(max_l, l); pos += 1
        in_ids, attn, _ = pack_qwen_batch([seqs[i] for i in b_idx], max_len, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = model(in_ids.to(device), attn.to(device))["logits"].float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            lmap[idxs[oi]] = float(lg[bi])
    zv, zx = [], []
    for i in range(0, len(prows), 2):
        r0, r1 = prows[i], prows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        zv.append(lmap[int(v["idx"])]); zx.append(lmap[int(x["idx"])])
    return np.array(zv, dtype=np.float64), np.array(zx, dtype=np.float64), lmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_id", required=True)
    ap.add_argument("--mode", choices=["bal_full_bce", "paired_bce", "paired_rank"], required=True)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--pair_batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda")
    t0 = time.time()
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    cache_path = "/home/kxliu/.hf_cache_pvl/cache_qwen15b_4096.pt"
    out_dir = os.path.join(ROOT, "results_next", "wave2")
    ckpt_dir = os.path.join(ROOT, "checkpoints_next")
    os.makedirs(out_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
    git_hash = subprocess.check_output(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"]).decode().strip()

    print(f"=== E3.4 QWEN CONTROLLED: {args.exp_id} | mode={args.mode} max_len={args.max_len} r={args.lora_r} ep={args.epochs} s={args.seed} ===", flush=True)
    cache = torch.load(cache_path, weights_only=False)
    tok = AutoTokenizer.from_pretrained(mdir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    train_d, valid_d, test_d, tp_d = cache["train"], cache["valid"], cache["test"], cache["train_pairs"]

    test_seen = set(int(x) for x in test_d["idx"])
    extra_test = []
    for line in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")):
        r = json.loads(line)
        if int(r["idx"]) not in test_seen:
            extra_test.append((int(r["idx"]), np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)))

    model = QwenDualEvidenceNet(mdir, lora_r=args.lora_r, use_dual_evidence=False, topk_tokens=8).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_pairs = len(tp_d["pair_positions"])
    all_pos = np.where(train_d["target"] == 1)[0]
    all_neg = np.where(train_d["target"] == 0)[0]
    n_batches = math.ceil(n_pairs / args.pair_batch_size)
    opt_steps = math.ceil(n_batches / args.grad_accum) * args.epochs
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(opt_steps * 0.10), opt_steps)

    rng = np.random.default_rng(args.seed)
    ckpt_path = os.path.join(ckpt_dir, f"{args.exp_id}_seed{args.seed}_best.pt")
    best_sel = -1e9; best_ep = -1

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        lsum = 0.0; nst = 0

        if args.mode == "bal_full_bce":
            ep_p = rng.choice(all_pos, size=n_pairs, replace=False)
            ep_n = rng.choice(all_neg, size=n_pairs, replace=False)
            seq_idx = np.concatenate([ep_p, ep_n])
            seq_y = np.concatenate([np.ones(n_pairs, np.float32), np.zeros(n_pairs, np.float32)])
            perm = rng.permutation(len(seq_idx))
            seq_idx, seq_y = seq_idx[perm], seq_y[perm]
            bs = 2 * args.pair_batch_size
            for bi, st in enumerate(range(0, len(seq_idx), bs)):
                b_p = seq_idx[st : st + bs]
                b_y = torch.tensor(seq_y[st : st + bs], device=device)
                in_ids, attn, _ = pack_qwen_batch([get_seq(train_d, int(p)) for p in b_p], args.max_len, eos_id, pad_id)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(in_ids.to(device), attn.to(device))["logits"]
                    loss = F.binary_cross_entropy_with_logits(lg, b_y) / args.grad_accum
                loss.backward()
                lsum += float(loss.item()) * args.grad_accum; nst += 1
                if (bi + 1) % args.grad_accum == 0 or (st + bs >= len(seq_idx)):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
        else:
            order = rng.permutation(n_pairs)
            for bi, st in enumerate(range(0, n_pairs, args.pair_batch_size)):
                bp = order[st : st + args.pair_batch_size]
                B = len(bp)
                p_seqs = [get_seq(train_d, int(tp_d["pair_positions"][i][0])) for i in bp] + [get_seq(train_d, int(tp_d["pair_positions"][i][1])) for i in bp]
                in_ids, attn, _ = pack_qwen_batch(p_seqs, args.max_len, eos_id, pad_id)
                y = torch.cat([torch.ones(B, device=device), torch.zeros(B, device=device)])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(in_ids.to(device), attn.to(device))["logits"]
                    loss = F.binary_cross_entropy_with_logits(lg, y)
                    if args.mode == "paired_rank":
                        loss = loss + 1.5 * F.softplus(2.5 - (lg[:B] - lg[B:])).mean()
                    loss = loss / args.grad_accum
                loss.backward()
                lsum += float(loss.item()) * args.grad_accum; nst += 1
                if (bi + 1) % args.grad_accum == 0 or (st + args.pair_batch_size >= n_pairs):
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)

        vv, vx, _ = predict_qwen_split_paired(model, valid_d, os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"), args.max_len, eos_id, pad_id, device)
        vp = eval_paired_unified(vv, vx)
        sel = vp["P-RankHalf"] + 0.5 * vp["at_0.5"]["P-Net_YoudenJ"] + 0.5 * vp["at_fitted_pair_thr"]["P-C"]
        is_best = sel > best_sel
        if is_best:
            best_sel = sel; best_ep = ep
            torch.save(model.state_dict(), ckpt_path)
        print(f"  Ep {ep}/{args.epochs} ({time.time()-ep_t0:.0f}s) loss={lsum/max(1,nst):.3f} sel={sel:.2f}{'*' if is_best else ''} | VAL PRankHalf={vp['P-RankHalf']:.2f} (R={vp['P-Rank']:.2f} Tie={vp['P-Tie']:.2f}) PC05={vp['at_0.5']['P-C']:.2f} Net={vp['at_0.5']['P-Net_YoudenJ']:+.2f}", flush=True)

    # Final eval on best checkpoint
    model.load_state_dict(torch.load(ckpt_path, weights_only=True))
    vv, vx, vmap = predict_qwen_split_paired(model, valid_d, os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"), args.max_len, eos_id, pad_id, device)
    tv, tx, tmap = predict_qwen_split_paired(model, test_d, os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"), args.max_len, eos_id, pad_id, device, extra_rows=extra_test)
    vp = eval_paired_unified(vv, vx)
    vthr = vp["at_fitted_pair_thr"]["thr"]
    tp = eval_paired_unified(tv, tx, frozen_thr_pair=vthr)

    # Stratify PrimeVul test_paired by d_bpe & BV512
    df = pd.read_csv(os.path.join(ROOT, "results_next", "wave1", "e11_per_pair_predictions.csv"))
    dz = tv - tx
    def rh(m):
        sub = dz[m]
        return round(100.0 * float(np.mean(sub > TIE_TOL) + 0.5 * np.mean(np.abs(sub) <= TIE_TOL)), 2)
    pv_strat = {
        "BV512": rh(((df["v_bpe"] <= 510) & (df["x_bpe"] <= 510)).values),
        "d_gt5": rh((df["d_bpe"] > 5).values),
        "d_same": rh((df["d_bpe"].abs() <= 5).values),
        "d_lt_neg5": rh((df["d_bpe"] < -5).values),
    }
    print(f"  [TEST {args.exp_id} best_ep={best_ep}] PRankHalf={tp['P-RankHalf']:.2f} (R={tp['P-Rank']:.2f} Rev={tp['P-RevRank']:.2f} Tie={tp['P-Tie']:.2f}) PC05={tp['at_0.5']['P-C']:.2f} Net={tp['at_0.5']['P-Net_YoudenJ']:+.2f} | BV512={pv_strat['BV512']} d>5={pv_strat['d_gt5']} same={pv_strat['d_same']} d<-5={pv_strat['d_lt_neg5']}", flush=True)

    # E2.2b Pure-C controls
    tok_ux = AutoTokenizer.from_pretrained("/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")
    e22 = json.load(open(os.path.join(ROOT, "results_next", "wave3", "e22_semantic_interventions.json")))
    pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    i2f = {int(r["idx"]): r["func"] for r in pair_rows}
    A_l, B_l, P1_l, P2_l, p2_ok = [], [], [], [], []
    for m in e22["verified_cases_meta"]:
        fa, fb = i2f[m["v_idx"]], i2f[m["x_idx"]]
        db = max(0, int(m["d_bpe_orig"]))
        p1 = make_comment_matched(fa, db, tok_ux)
        p2 = make_pure_c_dowhile_matched(fa, db, tok_ux)
        A_l.append(fa); B_l.append(fb); P1_l.append(p1); P2_l.append(p2)
        p2_ok.append(len(tok_ux.encode(p2, add_special_tokens=False)) > len(tok_ux.encode(fa, add_special_tokens=False)) + 5)
    p2_ok = np.array(p2_ok, dtype=bool)
    v_std = max(float(np.std(np.concatenate([vv, vx]))), 1e-4)
    za = predict_qwen_texts(model, tok, A_l, args.max_len, eos_id, pad_id, device, bs=4)
    zb = predict_qwen_texts(model, tok, B_l, args.max_len, eos_id, pad_id, device, bs=4)
    zp1 = predict_qwen_texts(model, tok, P1_l, args.max_len, eos_id, pad_id, device, bs=4)
    zp2 = predict_qwen_texts(model, tok, P2_l, args.max_len, eos_id, pad_id, device, bs=4)
    e22b_res = {
        "orig_AB_acc": round(100.0 * float(np.mean(za > zb)), 2),
        "P1_cmt_drift_std": round(float(np.mean((za - zp1) / v_std)), 4),
        "P1_cmt_A_gt_P1_pct": round(100.0 * float(np.mean(za > zp1)), 2),
        "P1_gt_B_acc": round(100.0 * float(np.mean(zp1 > zb)), 2),
        "P2_do_drift_std": round(float(np.mean((za[p2_ok] - zp2[p2_ok]) / v_std)), 4),
        "P2_gt_B_acc": round(100.0 * float(np.mean(zp2[p2_ok] > zb[p2_ok])), 2),
    }
    print(f"  [E2.2b] AB={e22b_res['orig_AB_acc']} | P1_drift={e22b_res['P1_cmt_drift_std']:+.3f}({e22b_res['P1_cmt_A_gt_P1_pct']}%) P1>B={e22b_res['P1_gt_B_acc']} | P2_drift={e22b_res['P2_do_drift_std']:+.3f} P2>B={e22b_res['P2_gt_B_acc']}", flush=True)

    # E6.1b CleanVul 1,615 confirmatory
    cv_jsonl = os.path.join(DATA_ROOT, "external", "cleanvul", "cleanvul_score4_cpp_strict_disjoint.jsonl")
    cv_kept = [json.loads(l) for l in open(cv_jsonl)]
    cv_all = predict_qwen_texts(model, tok, [p["func_before"] for p in cv_kept] + [p["func_after"] for p in cv_kept], args.max_len, eos_id, pad_id, device, bs=4)
    nc = len(cv_kept)
    cv_res = eval_strata(cv_all[:nc], cv_all[nc:], cv_kept, val_thr=vthr)
    a = cv_res["all"]
    print(f"  [E6.1b CleanVul] ALL={a['PRankHalf']:5.2f}% [{a['CI95_commit'][0]:5.2f},{a['CI95_commit'][1]:5.2f}] Net05={a['PNet05']:+5.2f} | post23={cv_res['post2023']['PRankHalf']:5.1f} | d>5={cv_res['d_bpe_gt5']['PRankHalf']:5.1f} same={cv_res['d_bpe_same']['PRankHalf']:5.1f} d<-5={cv_res['d_bpe_lt_neg5']['PRankHalf']:5.1f}", flush=True)

    # Save preds & summary, clean temporary checkpoint
    preds_path = os.path.join(out_dir, f"{args.exp_id}_seed{args.seed}_paired_preds.npz")
    np.savez(preds_path, valid_idx=np.array(list(vmap.keys())), valid_logit=np.array(list(vmap.values()), np.float32), test_idx=np.array(list(tmap.keys())), test_logit=np.array(list(tmap.values()), np.float32))
    out_json = os.path.join(out_dir, f"{args.exp_id}_seed{args.seed}.json")
    with open(out_json, "w") as f:
        json.dump({"exp_id": args.exp_id, "mode": args.mode, "best_ep": best_ep, "valid_paired": vp, "test_paired": tp, "pv_strat": pv_strat, "e22b_pure_c": e22b_res, "cleanvul_1615": cv_res, "gpu_hours": round((time.time() - t0) / 3600.0, 4)}, f, indent=2)
    append_next_ledger({
        "exp_id": args.exp_id, "wave": "Wave2_E34_Qwen", "hypothesis": "E3.4_qwen_controlled",
        "independent_vars": f"mode={args.mode},head=plain", "controlled_vars": f"Qwen2.5-Coder-1.5B,LoRA_r={args.lora_r},ctx={args.max_len},ep={args.epochs}",
        "dataset_version": "PrimeVul-v0.1", "backbone": "Qwen2.5-Coder-1.5B", "seed": args.seed, "git_commit": git_hash,
        "ckpt_path": "deleted", "val_select_rule": "paired", "gpu_hours": round((time.time() - t0) / 3600.0, 4),
        "val_PRankHalf": vp["P-RankHalf"], "val_PTie": vp["P-Tie"], "val_PC05": vp["at_0.5"]["P-C"], "val_PNet05": vp["at_0.5"]["P-Net_YoudenJ"],
        "test_PRank": tp["P-Rank"], "test_PRevRank": tp["P-RevRank"], "test_PTie": tp["P-Tie"], "test_PRankHalf": tp["P-RankHalf"],
        "test_PC05": tp["at_0.5"]["P-C"], "test_PR05": tp["at_0.5"]["P-R"], "test_PNet05": tp["at_0.5"]["P-Net_YoudenJ"],
        "test_PC_valpairthr": tp["at_val_pair_thr"]["P-C"], "test_dZ_mean": tp["dZ_mean"], "preds_path": preds_path,
        "notes": f"best_ep={best_ep};CleanVul={a['PRankHalf']:.2f};P1>B={e22b_res['P1_gt_B_acc']:.1f}",
    })
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"DONE {args.exp_id} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
