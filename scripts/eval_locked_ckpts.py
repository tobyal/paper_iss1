"""
One-time locked TEST evaluation of already-trained best checkpoints (using strictly frozen VALID thresholds).
Saves full valid+test predictions (.npz) and updates each experiment's .json with locked 'test' metrics.
"""
import json
import os
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import evaluate_predictions, format_summary, DATA_ROOT
from train_causal_verifier import WADENet, predict_wade
from train_exp import predict_split
from models import DualEvidenceVulNet, UniXcoderBaseline

OUT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/results"
CKPT_DIR = "/mnt/sda/ubuntu/lkx/papers/paper_pvl/checkpoints"


def load_extra_test(test_d, tok):
    test_seen = set(int(x) for x in test_d["idx"])
    extra = []
    with open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if int(r["idx"]) not in test_seen:
                extra.append((
                    int(r["idx"]),
                    np.array(tok.encode(r["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32),
                ))
    return extra


def eval_wade_ckpt(exp_name, seed, device):
    jpath = os.path.join(OUT_DIR, f"{exp_name}_seed{seed}.json")
    cpath = os.path.join(CKPT_DIR, f"{exp_name}_seed{seed}_best.pt")
    with open(jpath) as f:
        summary = json.load(f)
    args = summary["args"]
    print(f"\n=== LOCKED TEST EVAL (WADE): {exp_name} seed={seed} ===", flush=True)
    t0 = time.time()
    cache = torch.load(args["cache_path"], weights_only=False)
    tok = AutoTokenizer.from_pretrained(args["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    valid_d, test_d = cache["valid"], cache["test"]
    extra = load_extra_test(test_d, tok)

    model = WADENet(args["model_dir"], topk_tokens=args.get("topk_tokens", 8)).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)

    val_l, val_u, val_g = predict_wade(model, valid_d, args["win_len"], args["stride"], args["max_windows"], cls_id, sep_id, pad_id, device)
    val_ev = evaluate_predictions(val_l, split="valid")
    print("  [VAL CHECK]", format_summary(val_ev), flush=True)

    test_l, test_u, test_g = predict_wade(model, test_d, args["win_len"], args["stride"], args["max_windows"], cls_id, sep_id, pad_id, device, extra_rows=extra)
    test_ev = evaluate_predictions(test_l, split="test", cal_thresholds=val_ev["cal_thresholds"])
    print("  [LOCKED TEST]", format_summary(test_ev), f"({time.time()-t0:.1f}s)", flush=True)

    summary["test"] = test_ev
    with open(jpath, "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        os.path.join(OUT_DIR, f"{exp_name}_seed{seed}_preds.npz"),
        valid_idx=np.array(list(val_l.keys()), dtype=np.int64),
        valid_logit=np.array(list(val_l.values()), dtype=np.float32),
        valid_u=np.array([val_u[k] for k in val_l.keys()], dtype=np.float32),
        valid_g=np.array([val_g[k] for k in val_l.keys()], dtype=np.float32),
        test_idx=np.array(list(test_l.keys()), dtype=np.int64),
        test_logit=np.array(list(test_l.values()), dtype=np.float32),
        test_u=np.array([test_u[k] for k in test_l.keys()], dtype=np.float32),
        test_g=np.array([test_g[k] for k in test_l.keys()], dtype=np.float32),
    )


def eval_train_exp_ckpt(exp_name, seed, device):
    jpath = os.path.join(OUT_DIR, f"{exp_name}_seed{seed}.json")
    cpath = os.path.join(CKPT_DIR, f"{exp_name}_seed{seed}_best.pt")
    with open(jpath) as f:
        summary = json.load(f)
    args = summary["args"]
    print(f"\n=== LOCKED TEST EVAL (EXP): {exp_name} seed={seed} ===", flush=True)
    t0 = time.time()
    cache = torch.load(args["cache_path"], weights_only=False)
    tok = AutoTokenizer.from_pretrained(args["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    valid_d, test_d = cache["valid"], cache["test"]
    extra = load_extra_test(test_d, tok)

    if args["arch"] == "baseline":
        model = UniXcoderBaseline(args["model_dir"]).to(device)
    else:
        model = DualEvidenceVulNet(
            args["model_dir"],
            use_dual_evidence=args.get("use_dual_evidence", False),
            topk_tokens=args.get("topk_tokens", 8),
            aux_diff_only=args.get("aux_diff_only", False),
        ).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)

    from types import SimpleNamespace
    args_ns = SimpleNamespace(**args)
    val_l = predict_split(model, valid_d, args_ns, cls_id, sep_id, pad_id, device)
    val_ev = evaluate_predictions(val_l, split="valid")
    print("  [VAL CHECK]", format_summary(val_ev), flush=True)

    test_l = predict_split(model, test_d, args_ns, cls_id, sep_id, pad_id, device, extra_rows=extra)
    test_ev = evaluate_predictions(test_l, split="test", cal_thresholds=val_ev["cal_thresholds"])
    print("  [LOCKED TEST]", format_summary(test_ev), f"({time.time()-t0:.1f}s)", flush=True)

    summary["test"] = test_ev
    with open(jpath, "w") as f:
        json.dump(summary, f, indent=2)
    np.savez_compressed(
        os.path.join(OUT_DIR, f"{exp_name}_seed{seed}_preds.npz"),
        valid_idx=np.array(list(val_l.keys()), dtype=np.int64),
        valid_logit=np.array(list(val_l.values()), dtype=np.float32),
        test_idx=np.array(list(test_l.keys()), dtype=np.int64),
        test_logit=np.array(list(test_l.values()), dtype=np.float32),
    )


if __name__ == "__main__":
    dev = torch.device("cuda")
    if len(sys.argv) > 1 and sys.argv[1] == "T1":
        eval_train_exp_ckpt("T1_surf_1024x3", 42, dev)
    else:
        for name in ["H5_wade_1024x5", "G1_gcb_wade_512x6", "V1_cas_wade_hard12"]:
            eval_wade_ckpt(name, 42, dev)
        eval_train_exp_ckpt("T1_surf_1024x3", 42, dev)
    print("\nALL LOCKED CHECKPOINT EVALUATIONS DONE!", flush=True)
