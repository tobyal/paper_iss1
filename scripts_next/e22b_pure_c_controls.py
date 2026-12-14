#!/usr/bin/env python3
"""
E2.2b Addendum: Pure-C Zero-__typeof__ Semantic-Preserving Controls.
Resolves whether Q2/V1's large A->Cv drop in E2.2 was driven by:
  (a) Pure token-length slope (negative length shortcut), OR
  (b) GNU __typeof__ staging syntax OOD artifact.
Tests on the exact same 36 unbiased BV512 pairs from E2.2:
  - A: Original f_vul
  - B: Original f_fix
  - P1 (Comment-matched A): Add standard C comments matching d_bpe(B - A) tokens (zero AST change)
  - P2 (Pure-C Brace/Do-While matched A): Wrap statements in pure ANSI C `do { ... } while (0);` & redundant parens matching d_bpe (zero __typeof__, zero guard keywords)
  - P3 (Cv vs Df from E2.2): Compare identically __typeof__-refactored vul vs fix so syntax OOD cancels out!
"""
import json, os, re, sys, time
import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_ROOT = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_DIR = os.path.join(ROOT, "results_next", "wave3")
sys.path.insert(0, os.path.join(ROOT, "src"))

from models import UniXcoderBaseline
from train_causal_verifier import WADENet
from train_exp import pack_window_batch

# Neutral C prose words (no security/guard keywords!) for comment length matching
NEUTRAL_WORDS = [
    "local", "step", "value", "entry", "state", "context", "record", "field",
    "handle", "item", "table", "slot", "phase", "mode", "frame", "unit",
    "node", "block", "path", "stage", "detail", "note", "section", "part",
]


def make_comment_matched(func_code, target_extra_toks, tok):
    """Insert a neutral C block comment near the top of the function body matching target_extra_toks."""
    if target_extra_toks <= 3:
        return func_code
    idx = func_code.find("{")
    if idx < 0:
        return func_code
    # Build neutral comment until token increase matches target_extra_toks within +/-2
    base_len = len(tok.encode(func_code, add_special_tokens=False))
    words = []
    k = 0
    while True:
        words.append(NEUTRAL_WORDS[k % len(NEUTRAL_WORDS)])
        k += 1
        cmt = "\n    /* " + " ".join(words) + " */\n"
        cand = func_code[: idx + 1] + cmt + func_code[idx + 1 :]
        if len(tok.encode(cand, add_special_tokens=False)) - base_len >= target_extra_toks or k > 300:
            return cand


def make_pure_c_dowhile_matched(func_code, target_extra_toks, tok):
    """Pure ANSI-C semantic-preserving expansion: wrap standalone simple `;` statements in `do { stmt } while (0);`
    and add harmless nested `{ ... }` blocks — zero __typeof__, zero new variables, zero guard keywords."""
    if target_extra_toks <= 3:
        return func_code
    base_len = len(tok.encode(func_code, add_special_tokens=False))
    lines = func_code.splitlines()
    out_lines = []
    cur_code = func_code
    # Iteratively wrap safe assignment/call statements (not declarations, not control headers, not case/labels)
    decl_kw = re.compile(r"^\s*(int|char|void|long|short|unsigned|signed|struct|enum|union|const|static|extern|typedef|size_t|ssize_t|u\d+|uint\d+_t|int\d+_t|bool|auto|float|double|return|break|continue|goto|case|default|if|else|for|while|switch|do|#)\b")
    for ln in lines:
        s = ln.strip()
        cur_extra = len(tok.encode("\n".join(out_lines + [ln]), add_special_tokens=False))
        # Wrap safe single-line expression statement ending in ; with balanced parens and no braces
        if (
            s.endswith(";")
            and len(s) > 3
            and "{" not in s and "}" not in s and "?" not in s
            and s.count("(") == s.count(")")
            and not decl_kw.match(ln)
            and not s.startswith("//") and not s.startswith("/*") and not s.startswith("*")
        ):
            indent = ln[: len(ln) - len(ln.lstrip())]
            # Check remaining tokens needed
            test_code = "\n".join(out_lines + [f"{indent}do {{ {s} }} while (0);"])
            # Estimate total extra so far
            wrapped = f"{indent}do {{ {s} }} while (0);"
            # Only wrap while we haven't exceeded target_extra_toks
            out_lines.append(wrapped)
            if len(tok.encode("\n".join(out_lines + lines[len(out_lines):]), add_special_tokens=False)) - base_len >= target_extra_toks:
                out_lines.extend(lines[len(out_lines):])
                break
        else:
            out_lines.append(ln)
    cand = "\n".join(out_lines)
    # If still short of target_extra_toks, wrap additional outer do { ... } while (0); around already wrapped lines (idempotent pure C!)
    for _ in range(12):
        if len(tok.encode(cand, add_special_tokens=False)) - base_len >= target_extra_toks:
            break
        new_cand = re.sub(r"do \{ ([^;]+;) \} while \(0\);", r"do { do { \1 } while (0); } while (0);", cand, count=3)
        if new_cand == cand:
            break
        cand = new_cand
    return cand


@torch.no_grad()
def score_texts_encoder(model, tok, texts, win_len, stride, max_windows, device, is_b0=False):
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    out_z = []
    for t in texts:
        seq = np.asarray(tok.encode(t, add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)
        in_ids, attn, cm, fwc, _ = pack_window_batch([seq], win_len, stride, max_windows, cls_id, sep_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_b0:
                z = model(in_ids.to(device), attn.to(device))
            else:
                z = model(in_ids.to(device), attn.to(device), cm.to(device), fwc, return_token_logits=False)["logits"]
        out_z.append(float(z.float().cpu().item()))
    return np.array(out_z, dtype=np.float64)


@torch.no_grad()
def score_texts_qwen(cpath, texts, device):
    from train_qwen_wade import QwenDualEvidenceNet, pack_qwen_batch
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    tok = AutoTokenizer.from_pretrained(mdir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    model = QwenDualEvidenceNet(mdir, lora_r=16, use_dual_evidence=True, topk_tokens=8).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()
    seqs = [np.array(tok.encode(t, add_special_tokens=False, truncation=True, max_length=2048), dtype=np.int32) for t in texts]
    out_sc = np.zeros(len(seqs), dtype=np.float64)
    bs = 4
    for st in range(0, len(seqs), bs):
        in_ids, attn, _ = pack_qwen_batch(seqs[st : st + bs], 2048, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device))["logits"]
        out_sc[st : st + len(out)] = out.float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out_sc


def main():
    t0 = time.time()
    device = torch.device("cuda")
    e22 = json.load(open(os.path.join(OUT_DIR, "e22_semantic_interventions.json")))
    meta = e22["verified_cases_meta"]
    mdir_ux = "/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base"
    mdir_gcb = "/home/kxliu/.hf_cache_pvl/local_models/graphcodebert-base"
    tok_ux = AutoTokenizer.from_pretrained(mdir_ux)

    # Map test_paired by idx
    idx_to_func = {}
    for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl")):
        r = json.loads(l)
        idx_to_func[int(r["idx"])] = r["func"]

    # Build A, B, P1 (comment-matched A), P2 (pure-C do-while matched A)
    A_list, B_list, P1_list, P2_list = [], [], [], []
    p1_diffs, p2_diffs, p2_ok_mask = [], [], []
    for m in meta:
        fa = idx_to_func[m["v_idx"]]
        fb = idx_to_func[m["x_idx"]]
        d_bpe = max(0, int(m["d_bpe_orig"]))
        p1 = make_comment_matched(fa, d_bpe, tok_ux)
        p2 = make_pure_c_dowhile_matched(fa, d_bpe, tok_ux)
        la = len(tok_ux.encode(fa, add_special_tokens=False))
        lb = len(tok_ux.encode(fb, add_special_tokens=False))
        lp1 = len(tok_ux.encode(p1, add_special_tokens=False))
        lp2 = len(tok_ux.encode(p2, add_special_tokens=False))
        A_list.append(fa); B_list.append(fb); P1_list.append(p1); P2_list.append(p2)
        p1_diffs.append(lb - lp1)
        p2_diffs.append(lb - lp2)
        p2_ok_mask.append(lp2 > la + 5)

    p2_ok = np.array(p2_ok_mask, dtype=bool)
    print(f"E2.2b built on n={len(meta)} pairs | P1 mean(B-P1)={np.mean(p1_diffs):+.1f} tok | P2 expanded n={int(p2_ok.sum())}/{len(meta)}, mean(B-P2)={np.mean(np.array(p2_diffs)[p2_ok]):+.1f} tok", flush=True)

    # Also compute P3 (Cv vs Df) directly from E2.2 summary values!
    specs = [
        ("B0_unixcoder_official_seed43", os.path.join(CKPT_DIR, "B0_unixcoder_official_seed43_best.pt"), mdir_ux, 512, 384, 1, True),
        ("T1_surf_1024x3_seed42", os.path.join(CKPT_DIR, "T1_surf_1024x3_seed42_best.pt"), mdir_ux, 1024, 768, 3, False),
        ("M1_unixcoder_1024_full_auxdiff_pair_seed42", os.path.join(CKPT_DIR, "M1_unixcoder_1024_full_auxdiff_pair_seed42_best.pt"), mdir_ux, 1024, 768, 3, False),
        ("H5_wade_1024x5_seed42", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("H5_wade_1024x5_seed44", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed44_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("G1_gcb_wade_512x6_seed42", os.path.join(CKPT_DIR, "G1_gcb_wade_512x6_seed42_best.pt"), mdir_gcb, 512, 384, 6, False),
        ("V1_cas_wade_hard12_seed42", os.path.join(CKPT_DIR, "V1_cas_wade_hard12_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
    ]

    q2_only = ("--q2_only" in sys.argv)
    out_p = os.path.join(OUT_DIR, "e22b_pure_c_controls.json")
    results = json.load(open(out_p))["models"] if (q2_only and os.path.exists(out_p)) else {}
    for name, cpath, mdir, wl, st, mw, is_b0 in ([] if q2_only else specs):
        tok = AutoTokenizer.from_pretrained(mdir)
        if is_b0:
            model = UniXcoderBaseline(mdir).to(device)
        elif "T1_" in name or "M1_" in name:
            from models import DualEvidenceVulNet
            # Check checkpoint keys to instantiate right class
            sd = torch.load(cpath, weights_only=True, map_location="cpu")
            if any(k.startswith("haz_head.") for k in sd):
                model = WADENet(mdir, topk_tokens=8).to(device)
            elif any(k.startswith("head.") for k in sd):
                from train_exp import MultiWindowBaseline
                model = MultiWindowBaseline(mdir).to(device)
            else:
                model = DualEvidenceVulNet(mdir).to(device)
            model.load_state_dict(sd, strict=False)
            model.eval()
            za = score_texts_encoder(model, tok, A_list, wl, st, mw, device, is_b0=False)
            zb = score_texts_encoder(model, tok, B_list, wl, st, mw, device, is_b0=False)
            zp1 = score_texts_encoder(model, tok, P1_list, wl, st, mw, device, is_b0=False)
            zp2 = score_texts_encoder(model, tok, P2_list, wl, st, mw, device, is_b0=False)
        else:
            model = WADENet(mdir, topk_tokens=8).to(device)
        if is_b0 or not ("T1_" in name or "M1_" in name):
            sd = torch.load(cpath, weights_only=True, map_location="cpu")
            model.load_state_dict(sd, strict=False)
            model.eval()
            za = score_texts_encoder(model, tok, A_list, wl, st, mw, device, is_b0=is_b0)
            zb = score_texts_encoder(model, tok, B_list, wl, st, mw, device, is_b0=is_b0)
            zp1 = score_texts_encoder(model, tok, P1_list, wl, st, mw, device, is_b0=is_b0)
            zp2 = score_texts_encoder(model, tok, P2_list, wl, st, mw, device, is_b0=is_b0)
        del model
        torch.cuda.empty_cache()

        s_std = e22["models"][name]["val_logit_std"]
        r = {
            "val_logit_std": s_std,
            "orig_AB_acc": round(100.0 * float(np.mean(za > zb)), 2),
            "orig_AB_dZ_std": round(float(np.mean((za - zb) / s_std)), 4),
            "P1_comment_drift_A_minus_P1_std": round(float(np.mean((za - zp1) / s_std)), 4),
            "P1_comment_A_gt_P1_pct": round(100.0 * float(np.mean(za > zp1)), 2),
            "P1_lenmatched_P1_gt_B_acc": round(100.0 * float(np.mean(zp1 > zb)), 2),
            "P1_lenmatched_P1_minus_B_std": round(float(np.mean((zp1 - zb) / s_std)), 4),
            "P2_dowhile_n": int(p2_ok.sum()),
            "P2_dowhile_drift_A_minus_P2_std": round(float(np.mean((za[p2_ok] - zp2[p2_ok]) / s_std)), 4),
            "P2_dowhile_A_gt_P2_pct": round(100.0 * float(np.mean(za[p2_ok] > zp2[p2_ok])), 2),
            "P2_lenmatched_P2_gt_B_acc": round(100.0 * float(np.mean(zp2[p2_ok] > zb[p2_ok])), 2),
            "P2_lenmatched_P2_minus_B_std": round(float(np.mean((zp2[p2_ok] - zb[p2_ok]) / s_std)), 4),
            "P3_implied_Cv_minus_Df_std": round(e22["models"][name]["orig_A_vs_B_mean_dZ_norm"] - e22["models"][name]["pure_struct_A_vs_Cv_mean_dZ_norm"] + e22["models"][name]["fix_struct_B_vs_Df_mean_dZ_norm"], 4),
        }
        results[name] = r
        print(
            f"  {name:42s} | AB={r['orig_AB_acc']:5.1f}({r['orig_AB_dZ_std']:+.3f}) | "
            f"P1_cmt: drift={r['P1_comment_drift_A_minus_P1_std']:+.3f}({r['P1_comment_A_gt_P1_pct']:4.1f}%) P1>B={r['P1_lenmatched_P1_gt_B_acc']:5.1f}({r['P1_lenmatched_P1_minus_B_std']:+.3f}) | "
            f"P2_do: drift={r['P2_dowhile_drift_A_minus_P2_std']:+.3f}({r['P2_dowhile_A_gt_P2_pct']:4.1f}%) P2>B={r['P2_lenmatched_P2_gt_B_acc']:5.1f}({r['P2_lenmatched_P2_minus_B_std']:+.3f}) | "
            f"P3(Cv-Df)={r['P3_implied_Cv_minus_Df_std']:+.3f}",
            flush=True,
        )

    # Also score Q2 (Qwen2.5-Coder-1.5B)!
    q_ckpt = os.path.join(CKPT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_best.pt")
    if os.path.exists(q_ckpt):
        try:
            name = "Q2_qwen15b_wade_causal_2048_seed42"
            za = score_texts_qwen(q_ckpt, A_list, device)
            zb = score_texts_qwen(q_ckpt, B_list, device)
            zp1 = score_texts_qwen(q_ckpt, P1_list, device)
            zp2 = score_texts_qwen(q_ckpt, P2_list, device)
            s_std = e22["models"][name]["val_logit_std"]
            r = {
                "val_logit_std": s_std,
                "orig_AB_acc": round(100.0 * float(np.mean(za > zb)), 2),
                "orig_AB_dZ_std": round(float(np.mean((za - zb) / s_std)), 4),
                "P1_comment_drift_A_minus_P1_std": round(float(np.mean((za - zp1) / s_std)), 4),
                "P1_comment_A_gt_P1_pct": round(100.0 * float(np.mean(za > zp1)), 2),
                "P1_lenmatched_P1_gt_B_acc": round(100.0 * float(np.mean(zp1 > zb)), 2),
                "P1_lenmatched_P1_minus_B_std": round(float(np.mean((zp1 - zb) / s_std)), 4),
                "P2_dowhile_n": int(p2_ok.sum()),
                "P2_dowhile_drift_A_minus_P2_std": round(float(np.mean((za[p2_ok] - zp2[p2_ok]) / s_std)), 4),
                "P2_dowhile_A_gt_P2_pct": round(100.0 * float(np.mean(za[p2_ok] > zp2[p2_ok])), 2),
                "P2_lenmatched_P2_gt_B_acc": round(100.0 * float(np.mean(zp2[p2_ok] > zb[p2_ok])), 2),
                "P2_lenmatched_P2_minus_B_std": round(float(np.mean((zp2[p2_ok] - zb[p2_ok]) / s_std)), 4),
                "P3_implied_Cv_minus_Df_std": round(e22["models"][name]["orig_A_vs_B_mean_dZ_norm"] - e22["models"][name]["pure_struct_A_vs_Cv_mean_dZ_norm"] + e22["models"][name]["fix_struct_B_vs_Df_mean_dZ_norm"], 4),
            }
            results[name] = r
            print(
                f"  {name:42s} | AB={r['orig_AB_acc']:5.1f}({r['orig_AB_dZ_std']:+.3f}) | "
                f"P1_cmt: drift={r['P1_comment_drift_A_minus_P1_std']:+.3f}({r['P1_comment_A_gt_P1_pct']:4.1f}%) P1>B={r['P1_lenmatched_P1_gt_B_acc']:5.1f}({r['P1_lenmatched_P1_minus_B_std']:+.3f}) | "
                f"P2_do: drift={r['P2_dowhile_drift_A_minus_P2_std']:+.3f}({r['P2_dowhile_A_gt_P2_pct']:4.1f}%) P2>B={r['P2_lenmatched_P2_gt_B_acc']:5.1f}({r['P2_lenmatched_P2_minus_B_std']:+.3f}) | "
                f"P3(Cv-Df)={r['P3_implied_Cv_minus_Df_std']:+.3f}",
                flush=True,
            )
        except Exception as e:
            print(f"  Q2 skipped/err: {e}", flush=True)

    out_p = os.path.join(OUT_DIR, "e22b_pure_c_controls.json")
    with open(out_p, "w") as f:
        json.dump({"n_pairs": len(meta), "p2_expanded_n": int(p2_ok.sum()), "models": results, "elapsed_sec": round(time.time() - t0, 1)}, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
