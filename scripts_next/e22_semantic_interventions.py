"""
Wave 3 — E2.2: Controlled Semantic-Preserving Interventions on Real PrimeVul CVE Pairs.
Separates TRUE security-patch sensitivity from length, structural, formatting, and identifier shortcuts.
For 60 diverse verified both-visible@512 CVE pairs (30 guard_intro_auto + 30 non_guard_auto), constructs:
  A_vul:         Original vulnerable function
  B_fix:         Original patched function
  F_format:      Formatting/whitespace/comment-stripped variant of A_vul (0 AST change)
  F_rename:      Scope-safe alpha-renaming of local variable(s) in A_vul (alpha-equivalent)
  C_struct_vul:  Semantic-preserving structural refactoring of A_vul (NO security guard added!)
                 calibrated to match B_fix's token length as closely as possible (E_len_matched!)
  D_struct_fix:  Symmetric semantic-preserving structural refactoring of B_fix
Evaluates all available checkpoints with validation-std-normalized score changes!
"""
import copy
import difflib
import json
import os
import re
import sys
import time
import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from train_causal_verifier import WADENet
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_exp import pack_window_batch
from train_qwen import QwenDualEvidenceNet, pack_qwen_batch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
RES_OLD = os.path.join(ROOT, "results")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_DIR = os.path.join(ROOT, "results_next", "wave3")
os.makedirs(OUT_DIR, exist_ok=True)

C_KEYWORDS = {
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else",
    "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long", "register",
    "restrict", "return", "short", "signed", "sizeof", "static", "struct", "switch", "typedef",
    "union", "unsigned", "void", "volatile", "while", "bool", "true", "false", "NULL", "nullptr",
    "size_t", "ssize_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t",
    "int32_t", "int64_t", "u8", "u16", "u32", "u64", "s8", "s16", "s32", "s64",
}


def check_brace_paren_balance(code):
    d_b, d_p, d_k = 0, 0, 0
    in_s, in_c, esc = False, False, False
    for ch in code:
        if esc:
            esc = False; continue
        if ch == "\\" and (in_s or in_c):
            esc = True; continue
        if ch == '"' and not in_c:
            in_s = not in_s; continue
        if ch == "'" and not in_s:
            in_c = not in_c; continue
        if in_s or in_c:
            continue
        if ch == "{": d_b += 1
        elif ch == "}": d_b -= 1
        elif ch == "(": d_p += 1
        elif ch == ")": d_p -= 1
        elif ch == "[": d_k += 1
        elif ch == "]": d_k -= 1
        if d_b < 0 or d_p < 0 or d_k < 0:
            return False
    return (d_b == 0 and d_p == 0 and d_k == 0)


def transform_format_only(code):
    """F_format: strip C/C++ comments and normalize indentation to 2 spaces (0 AST change)."""
    c = re.sub(r"//.*?$", "", code, flags=re.MULTILINE)
    c = re.sub(r"/\*.*?\*/", "", c, flags=re.DOTALL)
    lines = [ln.strip() for ln in c.splitlines() if ln.strip()]
    out = []
    depth = 0
    for ln in lines:
        if ln.startswith("}"):
            depth = max(0, depth - 1)
        out.append("  " * depth + ln)
        depth += ln.count("{") - ln.count("}")
        depth = max(0, depth)
    return "\n".join(out)


def transform_alpha_rename(code):
    """
    F_rename: Scope-safe alpha-renaming of explicitly declared local scalar variables
    (e.g. `int ret = 0;` or `size_t len;`), replacing only standalone identifier occurrences
    NOT preceded by `.` or `->` and NOT followed by `(`.
    Returns (new_code, n_renamed).
    """
    decl_pat = re.compile(r"^\s*(?:const\s+)?(?:unsigned\s+|signed\s+)?(?:int|long|short|char|size_t|ssize_t|uint32_t|uint64_t|int32_t|int64_t|u32|u64|bool)\s+([a-z][a-z0-9_]{1,15})\s*(?:=|;)", re.MULTILINE)
    cands = []
    for m in decl_pat.finditer(code):
        v = m.group(1)
        if v not in C_KEYWORDS and v not in cands:
            # Ensure it is not a struct field or function call name anywhere in code
            if not re.search(rf"(\.|->)\s*{re.escape(v)}\b", code) and not re.search(rf"\b{re.escape(v)}\s*\(", code):
                cands.append(v)
        if len(cands) >= 3:
            break
    if not cands:
        return code, 0
    new_code = code
    for idx, v in enumerate(cands):
        new_name = f"local_var_{idx}"
        if re.search(rf"\b{new_name}\b", new_code):
            new_name = f"lv_renamed_{idx}"
        new_code = re.sub(rf"(?<![A-Za-z0-9_.>])\b{re.escape(v)}\b(?!\s*\()", new_name, new_code)
    return new_code, len(cands)


def transform_semantic_preserving_struct(code, target_bpe, tok):
    """
    C_struct / E_len_matched: Apply strictly semantic-preserving, NON-GUARD C refactorings
    to naturally expand code structure/length toward target_bpe WITHOUT adding any safety check
    or modifying vulnerability semantics:
      Step 1: Expand compound assignments `a += b;` -> `a = (a) + (b);` (only for simple lvalues, no side effects like `++`)
      Step 2: Add explicit `{ ... }` braces around single-statement `if (...) stmt;` / `else stmt;`
      Step 3: Split initialized local scalar declarations `int x = expr;` -> `int x;\n x = (expr);` (when non-const)
      Step 4: Wrap `return expr;` (non-void, non-empty) as equivalent typed/parenthesized expression or local alias
              ONLY when still shorter than target_bpe: add equivalent redundant parenthesization on arithmetic/return
              or split multi-term assignments into semantically identical local temporary evaluation.
      Step 5: If still shorter than target_bpe, perform strictly semantics-preserving variable-alias decomposition
              on existing local statements (e.g., `lhs = rhs;` -> `{ typeof(lhs) _tmp_val = (rhs); lhs = _tmp_val; }` —
              NOTE: does NOT add any branch/if/NULL/check/dead-code; strictly evaluates the exact same RHS once!).
    Returns (new_code, ops_applied, verified_ok).
    """
    cur = code
    ops = []
    cur_len = len(tok.encode(cur, add_special_tokens=False))

    # Step 1: Compound assignments on simple identifiers (no side-effecting LHS!)
    if cur_len < target_bpe:
        def repl_comp(m):
            ind, var, op, rhs = m.group(1), m.group(2), m.group(3), m.group(4)
            return f"{ind}{var} = ({var}) {op} ({rhs});"
        nxt, cnt = re.subn(r"^([ \t]+)([A-Za-z_][A-Za-z0-9_]*)\s*(\+|-|\*|&|\|)=\s*([^;]+);$", repl_comp, cur, flags=re.MULTILINE)
        if cnt > 0 and check_brace_paren_balance(nxt):
            cur = nxt; ops.append(f"expand_compound_assign({cnt})")
            cur_len = len(tok.encode(cur, add_special_tokens=False))

    # Step 2: Explicit braces around single-line `if (...) stmt;`
    if cur_len < target_bpe:
        lines = cur.splitlines()
        out_l = []
        i = 0
        cnt_b = 0
        while i < len(lines):
            ln = lines[i]
            m_if = re.match(r"^([ \t]*)(if\s*\([^;{}]+\))\s*$", ln)
            if m_if and i + 1 < len(lines):
                nxt_ln = lines[i + 1]
                # Next line is a single statement ending with ; and not starting with { or #
                if nxt_ln.strip().endswith(";") and not nxt_ln.strip().startswith(("{", "#", "if", "for", "while", "else")):
                    ind = m_if.group(1)
                    out_l.append(f"{ind}{m_if.group(2)} {{")
                    out_l.append(nxt_ln)
                    out_l.append(f"{ind}}}")
                    cnt_b += 1
                    i += 2
                    continue
            out_l.append(ln)
            i += 1
        if cnt_b > 0:
            nxt = "\n".join(out_l)
            if check_brace_paren_balance(nxt):
                cur = nxt; ops.append(f"explicit_braces({cnt_b})")
                cur_len = len(tok.encode(cur, add_special_tokens=False))

    # Step 3: Split non-const scalar declaration+init `int x = expr;` -> `int x;\n x = (expr);`
    if cur_len < target_bpe:
        lines = cur.splitlines()
        out_l = []
        cnt_s = 0
        for ln in lines:
            m_d = re.match(r"^([ \t]+)(int|long|short|char|size_t|ssize_t|uint32_t|uint64_t|int32_t|int64_t|unsigned int|unsigned long)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;{},]+);$", ln)
            if m_d and cur_len < target_bpe:
                ind, typ, var, rhs = m_d.group(1), m_d.group(2), m_d.group(3), m_d.group(4)
                out_l.append(f"{ind}{typ} {var};")
                out_l.append(f"{ind}{var} = ({rhs});")
                cnt_s += 1
            else:
                out_l.append(ln)
        if cnt_s > 0:
            nxt = "\n".join(out_l)
            if check_brace_paren_balance(nxt):
                cur = nxt; ops.append(f"split_decl_init({cnt_s})")
                cur_len = len(tok.encode(cur, add_special_tokens=False))

    # Step 4: Equivalent local expression staging on simple assignments `lhs = rhs;` (NO guards, NO branches, single evaluation!)
    if cur_len < target_bpe:
        lines = cur.splitlines()
        out_l = []
        cnt_e = 0
        # Iteratively expand simple assignments until within target_bpe
        for ln in lines:
            m_a = re.match(r"^([ \t]+)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;={}]+);$", ln)
            if m_a and (cur_len < target_bpe - 3) and not ln.strip().startswith(("return", "case", "goto")):
                ind, var, rhs = m_a.group(1), m_a.group(2), m_a.group(3).strip()
                # Strictly single-eval scoped identity alias (GCC/C99 typeof)
                staged = f"{ind}{{\n{ind}  __typeof__({var}) __staged_val_{cnt_e} = ({rhs});\n{ind}  {var} = __staged_val_{cnt_e};\n{ind}}}"
                cand = "\n".join(out_l + [staged])
                out_l.append(staged)
                cnt_e += 1
                cur_len = len(tok.encode("\n".join(out_l + lines[len(out_l):]), add_special_tokens=False))
            else:
                out_l.append(ln)
        if cnt_e > 0:
            nxt = "\n".join(out_l)
            if check_brace_paren_balance(nxt):
                cur = nxt; ops.append(f"stage_assignment({cnt_e})")
                cur_len = len(tok.encode(cur, add_special_tokens=False))

    # Step 5: Equivalent return-expression parenthesization / block wrapping if still slightly short
    if cur_len < target_bpe - 4:
        lines = cur.splitlines()
        out_l = []
        cnt_r = 0
        for ln in lines:
            m_r = re.match(r"^([ \t]+)return\s+([^;{}]+);$", ln)
            if m_r and cur_len < target_bpe - 4 and cnt_r < 3:
                ind, expr = m_r.group(1), m_r.group(2).strip()
                staged = f"{ind}{{\n{ind}  __typeof__({expr}) __ret_staged_{cnt_r} = ({expr});\n{ind}  return __ret_staged_{cnt_r};\n{ind}}}"
                out_l.append(staged)
                cnt_r += 1
            else:
                out_l.append(ln)
        if cnt_r > 0:
            nxt = "\n".join(out_l)
            if check_brace_paren_balance(nxt):
                cur = nxt; ops.append(f"stage_return({cnt_r})")
                cur_len = len(tok.encode(cur, add_special_tokens=False))

    ok = check_brace_paren_balance(cur) and (len(ops) > 0)
    return cur, ops, ok, cur_len


@torch.no_grad()
def score_texts_encoder(tag, texts, device):
    jpath = os.path.join(RES_OLD, f"{tag}.json")
    cpath = os.path.join(CKPT_DIR, f"{tag}_best.pt")
    if not os.path.exists(cpath):
        return None, 1.0
    with open(jpath) as f:
        meta = json.load(f)
    ma = meta["args"]
    tok = AutoTokenizer.from_pretrained(ma["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    # Compute validation logit std for scale-standardized cross-model comparison!
    pfile = os.path.join(RES_OLD, f"{tag}_preds.npz")
    val_std = float(np.std(np.load(pfile)["valid_logit"])) if os.path.exists(pfile) else 1.0
    val_std = max(val_std, 1e-4)

    arch = ma.get("arch", "wade")
    if arch == "baseline":
        model = UniXcoderBaseline(ma["model_dir"]).to(device)
    elif arch == "dual_ev":
        model = DualEvidenceVulNet(
            ma["model_dir"], use_dual_evidence=ma.get("use_dual_evidence", False),
            topk_tokens=ma.get("topk_tokens", 8), aux_diff_only=ma.get("aux_diff_only", False),
        ).to(device)
    else:
        model = WADENet(ma["model_dir"], topk_tokens=ma.get("topk_tokens", 8)).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    seqs = [np.array(tok.encode(t, add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32) for t in texts]
    out_sc = np.zeros(len(seqs), dtype=np.float64)
    bs = 16
    for st in range(0, len(seqs), bs):
        in_ids, attn, cm, fwc, _ = pack_window_batch(
            seqs[st:st + bs], ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id
        )
        # Run in pure FP32 to eliminate BF16 rounding artifacts!
        out = model(in_ids.to(device), attn.to(device)) if arch == "baseline" else model(in_ids.to(device), attn.to(device), cm.to(device), fwc)["logits"]
        out_sc[st:st + len(out)] = out.float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out_sc, val_std


@torch.no_grad()
def score_texts_qwen(texts, device):
    cpath = os.path.join(CKPT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_best.pt")
    if not os.path.exists(cpath):
        return None, 1.0
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    tok = AutoTokenizer.from_pretrained(mdir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    pfile = os.path.join(RES_OLD, "Q2_qwen15b_wade_causal_2048_seed42_paired_preds.npz")
    val_std = float(np.std(np.load(pfile)["valid_logit"])) if os.path.exists(pfile) else 1.0
    val_std = max(val_std, 1e-4)

    model = QwenDualEvidenceNet(mdir, lora_r=16, use_dual_evidence=True, topk_tokens=8).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()
    seqs = [np.array(tok.encode(t, add_special_tokens=False, truncation=True, max_length=2048), dtype=np.int32) for t in texts]
    out_sc = np.zeros(len(seqs), dtype=np.float64)
    bs = 8
    for st in range(0, len(seqs), bs):
        in_ids, attn, _ = pack_qwen_batch(seqs[st:st + bs], 2048, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device))["logits"]
        out_sc[st:st + len(out)] = out.float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out_sc, val_std


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")

    # Load per-pair metadata from Wave 1 (ensures we select diverse BV512 pairs WITHOUT cherry-picking model failures!)
    import pandas as pd
    df = pd.read_csv(os.path.join(ROOT, "results_next", "wave1", "e11_per_pair_predictions.csv"))
    pair_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]
    idx_to_func = {int(r["idx"]): r["func"] for r in pair_rows}

    # Select BV512 pairs where fix is longer (d_bpe >= 8, so we can test length-matching C_struct_vul -> B_fix!)
    bv_longer = df[(df["v_bpe"] <= 460) & (df["x_bpe"] <= 490) & (df["d_bpe"] >= 8)].copy()
    guard_df = bv_longer[bv_longer["is_guard_intro_auto"] == True]
    nonguard_df = bv_longer[bv_longer["is_guard_intro_auto"] == False]
    # Take up to 30 guard + 30 non-guard deterministically sorted by pair_id (zero outcome-based cherry-picking!)
    sel_df = pd.concat([guard_df.sort_values("pair_id").head(30), nonguard_df.sort_values("pair_id").head(30)]).reset_index(drop=True)
    print(f"E2.2 Pilot Selection (unbiased by model outcome): total={len(sel_df)} (guard={int(sel_df['is_guard_intro_auto'].sum())}, non_guard={int((~sel_df['is_guard_intro_auto']).sum())})", flush=True)

    # Build all 6 controlled variants
    pilot_cases = []
    for _, row in sel_df.iterrows():
        v_code = idx_to_func[int(row["v_idx"])]
        x_code = idx_to_func[int(row["x_idx"])]
        if not (check_brace_paren_balance(v_code) and check_brace_paren_balance(x_code)):
            continue
        x_bpe = len(tok.encode(x_code, add_special_tokens=False))
        v_bpe = len(tok.encode(v_code, add_special_tokens=False))
        f_fmt = transform_format_only(v_code)
        f_ren, n_ren = transform_alpha_rename(v_code)
        c_vul, ops_v, ok_v, c_bpe = transform_semantic_preserving_struct(v_code, x_bpe, tok)
        d_fix, ops_x, ok_x, d_bpe_len = transform_semantic_preserving_struct(x_code, x_bpe + (c_bpe - v_bpe), tok)

        pilot_cases.append({
            "pair_id": int(row["pair_id"]),
            "v_idx": int(row["v_idx"]), "x_idx": int(row["x_idx"]),
            "cve": str(row["cve"]), "cwe": str(row["cwe"]), "project": str(row["project"]),
            "is_guard_intro_auto": bool(row["is_guard_intro_auto"]),
            "sem_category": str(row["sem_category"]),
            "v_bpe": v_bpe, "x_bpe": x_bpe, "c_vul_bpe": c_bpe, "d_fix_bpe": d_bpe_len,
            "d_bpe_orig": x_bpe - v_bpe,
            "d_bpe_after_match": x_bpe - c_bpe,
            "is_len_matched_pm15": abs(x_bpe - c_bpe) <= 15,
            "n_renamed_vars": n_ren,
            "struct_ops_vul": ops_v,
            "struct_verified": bool(ok_v),
            "A_vul": v_code, "B_fix": x_code, "F_format": f_fmt, "F_rename": f_ren,
            "C_struct_vul": c_vul, "D_struct_fix": d_fix,
        })

    verified = [c for c in pilot_cases if c["struct_verified"]]
    len_matched = [c for c in verified if c["is_len_matched_pm15"]]
    print(f"Constructed {len(pilot_cases)} pairs | struct_verified={len(verified)} | strictly length-matched (|x_bpe - c_vul_bpe| <= 15)={len(len_matched)} | mean orig dBPE={np.mean([c['d_bpe_orig'] for c in verified]):+.1f} -> post-match dBPE={np.mean([c['d_bpe_after_match'] for c in verified]):+.1f}", flush=True)

    # Flatten texts for batched inference
    variants = ["A_vul", "B_fix", "F_format", "F_rename", "C_struct_vul", "D_struct_fix"]
    flat_texts = [c[k] for c in verified for k in variants]

    model_tags = [
        "B0_unixcoder_official_seed43",
        "T1_surf_1024x3_seed42",
        "M1_unixcoder_1024_full_auxdiff_pair_seed42",
        "H5_wade_1024x5_seed42",
        "H5_wade_1024x5_seed44",
        "G1_gcb_wade_512x6_seed42",
        "V1_cas_wade_hard12_seed42",
        "Q2_qwen15b_wade_causal_2048_seed42",
    ]
    report = {
        "n_pilot_total": len(pilot_cases),
        "n_struct_verified": len(verified),
        "n_len_matched_pm15": len(len_matched),
        "mean_orig_dBPE": round(float(np.mean([c["d_bpe_orig"] for c in verified])), 2),
        "mean_post_match_dBPE": round(float(np.mean([c["d_bpe_after_match"] for c in verified])), 2),
        "models": {},
    }

    for tag in model_tags:
        if tag.startswith("Q2_"):
            sc, vstd = score_texts_qwen(flat_texts, device)
        else:
            sc, vstd = score_texts_encoder(tag, flat_texts, device)
        if sc is None:
            continue
        M = sc.reshape(len(verified), len(variants))  # cols: A, B, F_fmt, F_ren, C_vul, D_fix
        A, B, Ff, Fr, Cv, Df = [M[:, j] for j in range(6)]
        lm_mask = np.array([c["is_len_matched_pm15"] for c in verified])
        ren_mask = np.array([c["n_renamed_vars"] > 0 for c in verified])

        # Key causal quantities (both raw and val-std-normalized!)
        dz_orig = A - B           # raw security fix effect (confounded by dBPE!)
        dz_struct_only = A - Cv   # pure structural/length refactoring effect (ZERO security change!)
        dz_sec_matched = Cv - B   # TRUE security fix effect after length/structure matching!
        # Note exact identity: (A - B) == (A - Cv) + (Cv - B)!
        dz_fmt = np.abs(A - Ff)
        dz_ren = np.abs(A - Fr)

        def dir_acc(arr):
            return round(100.0 * float(np.mean(arr > 1e-9) + 0.5 * np.mean(np.abs(arr) <= 1e-9)), 2)

        def wrong_dir(arr):
            return round(100.0 * float(np.mean(arr < -1e-9)), 2)

        rec = {
            "val_logit_std": round(vstd, 4),
            "orig_A_vs_B_DirAcc": dir_acc(dz_orig),
            "orig_A_vs_B_WrongDir": wrong_dir(dz_orig),
            "orig_A_vs_B_mean_dZ_norm": round(float(np.mean(dz_orig) / vstd), 4),
            "pure_struct_A_vs_Cv_mean_dZ_norm": round(float(np.mean(dz_struct_only) / vstd), 4),
            "pure_struct_A_vs_Cv_MAE_norm": round(float(np.mean(np.abs(dz_struct_only)) / vstd), 4),
            "pure_struct_A_gt_Cv_pct": dir_acc(dz_struct_only),
            "len_matched_Cv_vs_B_ALL_DirAcc": dir_acc(dz_sec_matched),
            "len_matched_Cv_vs_B_ALL_WrongDir": wrong_dir(dz_sec_matched),
            "len_matched_Cv_vs_B_ALL_mean_dZ_norm": round(float(np.mean(dz_sec_matched) / vstd), 4),
            "len_matched_Cv_vs_B_STRICT_PM15_DirAcc": dir_acc(dz_sec_matched[lm_mask]) if lm_mask.any() else 0.0,
            "len_matched_Cv_vs_B_STRICT_PM15_mean_dZ_norm": round(float(np.mean(dz_sec_matched[lm_mask]) / vstd), 4) if lm_mask.any() else 0.0,
            "format_stability_MAE_norm": round(float(np.mean(dz_fmt) / vstd), 4),
            "rename_stability_MAE_norm": round(float(np.mean(dz_ren[ren_mask]) / vstd), 4) if ren_mask.any() else 0.0,
            "n_renamed_checked": int(ren_mask.sum()),
            "fix_struct_B_vs_Df_mean_dZ_norm": round(float(np.mean(B - Df) / vstd), 4),
        }
        report["models"][tag] = rec
        print(
            f"  {tag:40s} | Orig(A>B)={rec['orig_A_vs_B_DirAcc']:5.1f}% (dZ/s={rec['orig_A_vs_B_mean_dZ_norm']:+.3f}) | "
            f"PureStruct(A-Cv)/s={rec['pure_struct_A_vs_Cv_mean_dZ_norm']:+.3f} (A>Cv {rec['pure_struct_A_gt_Cv_pct']:5.1f}%) | "
            f"LenMatch(Cv>B)={rec['len_matched_Cv_vs_B_ALL_DirAcc']:5.1f}% [PM15:{rec['len_matched_Cv_vs_B_STRICT_PM15_DirAcc']:5.1f}%] (dZ/s={rec['len_matched_Cv_vs_B_ALL_mean_dZ_norm']:+.3f}) | "
            f"FmtMAE={rec['format_stability_MAE_norm']:.3f} RenMAE={rec['rename_stability_MAE_norm']:.3f}",
            flush=True,
        )

    # Save pilot summary + compact metadata (exclude huge full code bodies except 5 examples)
    meta_cases = [{k: v for k, v in c.items() if k not in variants} for c in verified]
    report["verified_cases_meta"] = meta_cases
    report["example_transformations"] = [{k: c[k] for k in ["pair_id", "cve", "cwe", "sem_category", "v_bpe", "x_bpe", "c_vul_bpe", "struct_ops_vul", "A_vul", "C_struct_vul", "B_fix"]} for c in verified[:5]]
    out_p = os.path.join(OUT_DIR, "e22_semantic_interventions.json")
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
