"""
Phase 5: Comprehensive Evidence Localization Baselines, Common Source-Line Mapping, and Causal Faithfulness.
Evaluates on LOCKED PrimeVul test_paired (435 pairs) using EXACT window offsets (slice_windows_exact)
and UNTRUNCATED-FIRST patch-derived weak labels (ins_hw=6 matching training + ins_hw=2):
  Baselines (Token-Level AND Common Source-Line Level for cross-tokenizer fairness!):
    1. Random ranking (analytic + empirical 5-seed)
    2. Position Prior (distance from function center, since edits cluster in body)
    3. Token Frequency Prior (inverse corpus frequency from train_all)
    4. Guard Keyword Heuristic (pure lexical scoring of if/NULL/len/size/return/goto/sizeof/errno/cmp)
    5. Hazard Keyword Heuristic (pure lexical scoring of memcpy/strcpy/malloc/free/ptr/index/arith)
    6. Attention-based Localization (tok_w in WADENet)
    7. Gradient x Input Attribution on B0 (official BCE) and H5 (WADENet)
    8. WADE-Net Dual Heads (H5_s42, H5_s44, G1_s42, V1_s42)
    9. Wave 2B Controls (if checkpoints exist: C6 single-hazard, C9 random-diff, C10 shuffled-diff!)
  Faithfulness (Causal Occlusion / Masking on 120 test_paired pairs):
    - Mask Top-10% Guard-head tokens in f_fix vs 10% random code tokens -> measure dZ_fix jump!
    - Mask Top-10% Hazard-head tokens in f_vul vs 10% random code tokens -> measure dZ_vul drop!
"""
import difflib
import json
import math
import os
import re
import sys
import time
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import (
    slice_windows_exact,
    aggregate_window_token_scores,
    compute_untruncated_diff_spans,
)
from models import UniXcoderBaseline
from train_causal_verifier import WADENet
from train_exp import pack_window_batch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
RES_OLD = os.path.join(ROOT, "results")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
CKPT_NEXT = os.path.join(ROOT, "checkpoints_next")
OUT_DIR = os.path.join(ROOT, "results_next", "wave3")
os.makedirs(OUT_DIR, exist_ok=True)

RE_GUARD_TOK = re.compile(r"(if|else|null|nullptr|return|goto|break|sizeof|len|size|max|min|limit|bound|err|einval|enomem|efault|is_err|unlikely|assert|==|!=|<=|>=|<|>|\|\||&&)", re.I)
RE_HAZ_TOK = re.compile(r"(memcpy|memmove|strcpy|strncpy|sprintf|malloc|calloc|realloc|free|kfree|kmalloc|->|\*|\[|\]|\+|-|/|<<|>>|buf|ptr|data|src|dst)", re.I)


def spans_to_mask(L, spans):
    m = np.zeros(L, dtype=np.int32)
    for a, b in spans:
        lo, hi = max(0, a), min(L, b)
        if hi > lo:
            m[lo:hi] = 1
    return m


def eval_scores_list(scores_list, masks_list):
    aucs, aps, r1, r5, r10, eff = [], [], [], [], [], []
    for sc, m in zip(scores_list, masks_list):
        if m.sum() == 0 or m.sum() == len(m):
            continue
        aucs.append(roc_auc_score(m, sc))
        aps.append(average_precision_score(m, sc))
        n = len(m)
        order = np.argsort(-sc, kind="mergesort")
        for k_frac, arr in [(0.01, r1), (0.05, r5), (0.10, r10)]:
            k = max(1, int(math.ceil(k_frac * n)))
            arr.append(float(m[order[:k]].sum()) / float(m.sum()))
        # Inspection effort: fraction of tokens inspected before hitting FIRST ground-truth edited token
        first_hit = int(np.where(m[order] == 1)[0][0]) + 1
        eff.append(first_hit / float(n))
    return {
        "n": len(aucs),
        "AUROC": round(100.0 * float(np.mean(aucs)), 2) if aucs else 0.0,
        "AP": round(100.0 * float(np.mean(aps)), 2) if aps else 0.0,
        "Top1_Rec": round(100.0 * float(np.mean(r1)), 2) if r1 else 0.0,
        "Top5_Rec": round(100.0 * float(np.mean(r5)), 2) if r5 else 0.0,
        "Top10_Rec": round(100.0 * float(np.mean(r10)), 2) if r10 else 0.0,
        "FirstHit_Effort_pct": round(100.0 * float(np.mean(eff)), 2) if eff else 0.0,
    }


def map_tokens_to_lines(func_text, tok, tok_scores):
    """Map BPE token scores [0..cov_len) onto source code line indices [0..n_lines) via prefix tokenization."""
    lines = func_text.splitlines()
    if not lines:
        return np.zeros(0), []
    line_scores = np.full(len(lines), -1e9, dtype=np.float64)
    pos = 0
    n_sc = len(tok_scores)
    for li, ln in enumerate(lines):
        lt = tok.encode(ln + "\n", add_special_tokens=False)
        k = len(lt)
        if k == 0:
            line_scores[li] = float(np.min(tok_scores)) if n_sc > 0 else 0.0
            continue
        if pos >= n_sc:
            line_scores[li] = float(np.min(tok_scores)) - 1.0 if n_sc > 0 else 0.0
        else:
            hi = min(n_sc, pos + k)
            line_scores[li] = float(np.max(tok_scores[pos:hi]))
        pos += k
    return line_scores, lines


def compute_line_edit_masks(v_text, x_text):
    vl = v_text.splitlines()
    xl = x_text.splitlines()
    sm = difflib.SequenceMatcher(None, [s.strip() for s in vl], [s.strip() for s in xl])
    vm = np.zeros(len(vl), dtype=np.int32)
    xm = np.zeros(len(xl), dtype=np.int32)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("delete", "replace"):
            vm[i1:i2] = 1
        elif tag == "insert":
            lo = max(0, i1 - 1); hi = min(len(vl), i1 + 1)
            vm[lo:hi] = 1
        if tag in ("insert", "replace"):
            xm[j1:j2] = 1
    return vm, xm


def eval_wade_model_all_signals(tag, cpath, model_dir, win_len, stride, max_windows, rows, device, no_guard=False):
    tok = AutoTokenizer.from_pretrained(model_dir)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    model = WADENet(model_dir, topk_tokens=8, no_guard=no_guard).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()

    haz_sc, haz_m, grd_sc, grd_m = [], [], [], []
    attn_haz_sc, attn_grd_sc = [], []
    line_haz_sc, line_haz_m, line_grd_sc, line_grd_m = [], [], [], []

    with torch.no_grad():
        for i in range(0, len(rows), 2):
            r0, r1 = rows[i], rows[i + 1]
            v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
            vt = tok.encode(v["func"], add_special_tokens=False)
            xt = tok.encode(x["func"], add_special_tokens=False)
            vd, vi, xa = compute_untruncated_diff_spans(vt, xt, ins_half_width=2)
            vm_l, xm_l = compute_line_edit_masks(v["func"], x["func"])

            for is_fix, seq_full, spans, l_text, l_mask in [(False, vt, vd + vi, v["func"], vm_l), (True, xt, xa, x["func"], xm_l)]:
                seq_np = np.asarray(seq_full, dtype=np.int32)
                ws = slice_windows_exact(seq_np, win_len, stride, max_windows, cls_id, sep_id)
                wmeta = [(w[1], w[2]) for w in ws]
                in_ids, attn, cm, fwc, _ = pack_window_batch([seq_np], win_len, stride, max_windows, cls_id, sep_id, pad_id)
                in_ids, attn, cm = in_ids.to(device), attn.to(device), cm.to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    # Also extract tok_attn scores!
                    H = model.encoder(input_ids=in_ids, attention_mask=attn).last_hidden_state
                    hl = model.haz_head(H).squeeze(-1)
                    gl = model.grd_head(H).squeeze(-1)
                    ha = torch.nn.functional.softplus(hl)
                    ga = torch.zeros_like(ha) if no_guard else torch.nn.functional.softplus(gl)
                    t_att = model.tok_attn(H).squeeze(-1) + torch.nn.functional.softplus(model.salience_w[0]) * ha + torch.nn.functional.softplus(model.salience_w[1]) * ga
                h_avg, _, cov = aggregate_window_token_scores(hl.float().cpu().numpy(), wmeta, len(seq_full))
                g_avg, _, _ = aggregate_window_token_scores(gl.float().cpu().numpy(), wmeta, len(seq_full))
                a_avg, _, _ = aggregate_window_token_scores(t_att.float().cpu().numpy(), wmeta, len(seq_full))
                m_tok = spans_to_mask(cov, spans)
                if not is_fix:
                    haz_sc.append(h_avg); haz_m.append(m_tok); attn_haz_sc.append(a_avg)
                    ls, _ = map_tokens_to_lines(l_text, tok, h_avg)
                    line_haz_sc.append(ls); line_haz_m.append(l_mask)
                else:
                    grd_sc.append(g_avg); grd_m.append(m_tok); attn_grd_sc.append(a_avg)
                    ls, _ = map_tokens_to_lines(l_text, tok, g_avg)
                    line_grd_sc.append(ls); line_grd_m.append(l_mask)

    del model
    torch.cuda.empty_cache()
    return {
        "tok_hazard": eval_scores_list(haz_sc, haz_m),
        "tok_guard": eval_scores_list(grd_sc, grd_m) if not no_guard else None,
        "tok_attn_on_hazard": eval_scores_list(attn_haz_sc, haz_m),
        "tok_attn_on_guard": eval_scores_list(attn_grd_sc, grd_m),
        "line_hazard": eval_scores_list(line_haz_sc, line_haz_m),
        "line_guard": eval_scores_list(line_grd_sc, line_grd_m) if not no_guard else None,
    }


def eval_grad_input_b0(rows, device):
    """Gradient x Input attribution baseline on official B0_unixcoder_official_seed43."""
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base"
    cpath = os.path.join(CKPT_DIR, "B0_unixcoder_official_seed43_best.pt")
    tok = AutoTokenizer.from_pretrained(mdir)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    model = UniXcoderBaseline(mdir).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()
    emb_layer = model.encoder.embeddings.word_embeddings

    haz_sc, haz_m, grd_sc, grd_m = [], [], [], []
    line_haz_sc, line_haz_m, line_grd_sc, line_grd_m = [], [], [], []

    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vt = tok.encode(v["func"], add_special_tokens=False)
        xt = tok.encode(x["func"], add_special_tokens=False)
        vd, vi, xa = compute_untruncated_diff_spans(vt, xt, ins_half_width=2)
        vm_l, xm_l = compute_line_edit_masks(v["func"], x["func"])

        for is_fix, seq_full, spans, l_text, l_mask in [(False, vt, vd + vi, v["func"], vm_l), (True, xt, xa, x["func"], xm_l)]:
            seq_np = np.asarray(seq_full[:510], dtype=np.int32)
            in_ids, attn, _, _, _ = pack_window_batch([seq_np], 512, 384, 1, cls_id, sep_id, pad_id)
            in_ids, attn = in_ids.to(device), attn.to(device)
            # Capture gradient w.r.t. input token embeddings
            model.zero_grad(set_to_none=True)
            in_emb = emb_layer(in_ids).detach().requires_grad_(True)
            out = model.encoder(inputs_embeds=in_emb, attention_mask=attn).last_hidden_state[:, 0, :]
            logit = model.head(out).squeeze(-1).sum()
            logit.backward()
            sal = (in_emb.grad * in_emb).abs().sum(dim=-1).squeeze(0).detach().cpu().numpy()
            cl = len(seq_np)
            sc = sal[1 : 1 + cl]
            m_tok = spans_to_mask(cl, spans)
            ls, _ = map_tokens_to_lines(l_text, tok, sc)
            if not is_fix:
                haz_sc.append(sc); haz_m.append(m_tok); line_haz_sc.append(ls); line_haz_m.append(l_mask)
            else:
                grd_sc.append(sc); grd_m.append(m_tok); line_grd_sc.append(ls); line_grd_m.append(l_mask)

    del model
    torch.cuda.empty_cache()
    return {
        "tok_hazard": eval_scores_list(haz_sc, haz_m),
        "tok_guard": eval_scores_list(grd_sc, grd_m),
        "line_hazard": eval_scores_list(line_haz_sc, line_haz_m),
        "line_guard": eval_scores_list(line_grd_sc, line_grd_m),
    }


@torch.no_grad()
def eval_occlusion_faithfulness(cpath, model_dir, win_len, stride, max_windows, rows, device, n_pairs=120):
    """
    Causal Faithfulness Test via Token Masking/Occlusion:
      - In f_fix: replace Top-10% Guard-head tokens with pad_id vs 10% random code tokens -> measure dZ_fix = z_occl - z_orig!
      - In f_vul: replace Top-10% Hazard-head tokens with pad_id vs 10% random code tokens -> measure dZ_vul = z_occl - z_orig!
    """
    tok = AutoTokenizer.from_pretrained(model_dir)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    mask_tok_id = tok.mask_token_id if tok.mask_token_id is not None else pad_id
    model = WADENet(model_dir, topk_tokens=8).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()
    rng = np.random.default_rng(42)

    fix_grd_delta, fix_rand_delta, fix_bot_delta = [], [], []
    vul_haz_delta, vul_rand_delta, vul_bot_delta = [], [], []

    def score_seq(seq_np):
        in_ids, attn, cm, fwc, _ = pack_window_batch([seq_np], win_len, stride, max_windows, cls_id, sep_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device), cm.to(device), fwc, return_token_logits=True)
        return float(out["logits"].float().cpu().item()), out["haz_logits"].float().cpu().numpy(), out["grd_logits"].float().cpu().numpy()

    for pi in range(min(n_pairs, len(rows) // 2)):
        r0, r1 = rows[2 * pi], rows[2 * pi + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vt = np.asarray(tok.encode(v["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)
        xt = np.asarray(tok.encode(x["func"], add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32)
        if len(vt) < 20 or len(xt) < 20:
            continue

        # f_fix guard occlusion
        ws_x = slice_windows_exact(xt, win_len, stride, max_windows, cls_id, sep_id)
        zx0, _, gl = score_seq(xt)
        g_avg, _, cov_x = aggregate_window_token_scores(gl, [(w[1], w[2]) for w in ws_x], len(xt))
        k = max(1, int(math.ceil(0.10 * cov_x)))
        top_g = np.argsort(-g_avg)[:k]
        bot_g = np.argsort(g_avg)[:k]
        rnd_g = rng.choice(cov_x, size=k, replace=False)
        for idxs, arr in [(top_g, fix_grd_delta), (rnd_g, fix_rand_delta), (bot_g, fix_bot_delta)]:
            xm = xt.copy(); xm[idxs] = mask_tok_id
            z_m, _, _ = score_seq(xm)
            arr.append(z_m - zx0)

        # f_vul hazard occlusion
        ws_v = slice_windows_exact(vt, win_len, stride, max_windows, cls_id, sep_id)
        zv0, hl, _ = score_seq(vt)
        h_avg, _, cov_v = aggregate_window_token_scores(hl, [(w[1], w[2]) for w in ws_v], len(vt))
        kv = max(1, int(math.ceil(0.10 * cov_v)))
        top_h = np.argsort(-h_avg)[:kv]
        bot_h = np.argsort(h_avg)[:kv]
        rnd_h = rng.choice(cov_v, size=kv, replace=False)
        for idxs, arr in [(top_h, vul_haz_delta), (rnd_h, vul_rand_delta), (bot_h, vul_bot_delta)]:
            vm = vt.copy(); vm[idxs] = mask_tok_id
            z_m, _, _ = score_seq(vm)
            arr.append(z_m - zv0)

    del model
    torch.cuda.empty_cache()
    return {
        "n_pairs": len(fix_grd_delta),
        "f_fix_mask_top10pct_guard_mean_dZ": round(float(np.mean(fix_grd_delta)), 4),
        "f_fix_mask_10pct_random_mean_dZ": round(float(np.mean(fix_rand_delta)), 4),
        "f_fix_mask_bot10pct_guard_mean_dZ": round(float(np.mean(fix_bot_delta)), 4),
        "f_fix_top_guard_raises_risk_more_than_rand_pct": round(100.0 * float(np.mean(np.array(fix_grd_delta) > np.array(fix_rand_delta))), 2),
        "f_vul_mask_top10pct_hazard_mean_dZ": round(float(np.mean(vul_haz_delta)), 4),
        "f_vul_mask_10pct_random_mean_dZ": round(float(np.mean(vul_rand_delta)), 4),
        "f_vul_mask_bot10pct_hazard_mean_dZ": round(float(np.mean(vul_bot_delta)), 4),
        "f_vul_top_hazard_lowers_risk_more_than_rand_pct": round(100.0 * float(np.mean(np.array(vul_haz_delta) < np.array(vul_rand_delta))), 2),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mdir_ux = "/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base"
    tok_ux = AutoTokenizer.from_pretrained(mdir_ux)
    rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_test_paired.jsonl"))]

    # Build corpus inverse token frequency from cache_unixcoder_4096.pt train_all
    cache = torch.load("/home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt", weights_only=False)
    flat_tr = cache["train"]["flat_ids"]
    max_id = int(flat_tr.max()) + 1
    counts = np.bincount(flat_tr, minlength=max_id).astype(np.float64)
    idf = np.log((len(flat_tr) + 1.0) / (counts + 1.0))
    del cache

    # 1. Non-neural baselines (Random, Position Prior, Token IDF Frequency, Guard Keyword, Hazard Keyword)
    print("=== PHASE 5: NON-NEURAL LOCALIZATION BASELINES (TOKEN & LINE LEVEL) ===", flush=True)
    rng = np.random.default_rng(42)
    b_lists = {k: ([], [], [], []) for k in ["random", "pos_center_prior", "idf_freq_prior", "guard_kw_heuristic", "hazard_kw_heuristic"]}
    l_lists = {k: ([], [], [], []) for k in ["random", "pos_center_prior", "guard_kw_heuristic", "hazard_kw_heuristic"]}

    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
        vt = tok_ux.encode(v["func"], add_special_tokens=False)
        xt = tok_ux.encode(x["func"], add_special_tokens=False)
        vd, vi, xa = compute_untruncated_diff_spans(vt, xt, ins_half_width=2)
        vm_l, xm_l = compute_line_edit_masks(v["func"], x["func"])

        for is_fix, seq_full, spans, l_text, l_mask in [(False, vt, vd + vi, v["func"], vm_l), (True, xt, xa, x["func"], xm_l)]:
            cov = min(len(seq_full), 4094)
            seq_c = seq_full[:cov]
            m_tok = spans_to_mask(cov, spans)
            toks_str = tok_ux.convert_ids_to_tokens(seq_c)

            sc_rand = rng.random(cov)
            # Position prior: negative distance from center (0.5)
            pos_norm = np.linspace(0.0, 1.0, cov)
            sc_pos = -np.abs(pos_norm - 0.5)
            sc_idf = np.array([idf[tid] if tid < len(idf) else 10.0 for tid in seq_c], dtype=np.float64)
            sc_gkw = np.array([1.0 if RE_GUARD_TOK.search(s.replace("Ġ", "")) else 0.0 for s in toks_str], dtype=np.float64) + 1e-3 * sc_pos
            sc_hkw = np.array([1.0 if RE_HAZ_TOK.search(s.replace("Ġ", "")) else 0.0 for s in toks_str], dtype=np.float64) + 1e-3 * sc_pos

            for k, sc in [("random", sc_rand), ("pos_center_prior", sc_pos), ("idf_freq_prior", sc_idf), ("guard_kw_heuristic", sc_gkw), ("hazard_kw_heuristic", sc_hkw)]:
                idx_s = 2 if is_fix else 0
                b_lists[k][idx_s].append(sc); b_lists[k][idx_s + 1].append(m_tok)
                if k in l_lists:
                    ls, _ = map_tokens_to_lines(l_text, tok_ux, sc)
                    l_lists[k][idx_s].append(ls); l_lists[k][idx_s + 1].append(l_mask)

    report = {"non_neural_baselines": {}, "neural_models": {}, "faithfulness_occlusion": {}}
    for k, (hs, hm, gs, gm) in b_lists.items():
        r = {
            "tok_hazard": eval_scores_list(hs, hm),
            "tok_guard": eval_scores_list(gs, gm),
        }
        if k in l_lists:
            lhs, lhm, lgs, lgm = l_lists[k]
            r["line_hazard"] = eval_scores_list(lhs, lhm)
            r["line_guard"] = eval_scores_list(lgs, lgm)
        report["non_neural_baselines"][k] = r
        print(f"  {k:22s} | Tok Haz AUROC={r['tok_hazard']['AUROC']:5.2f} AP={r['tok_hazard']['AP']:5.2f} | Tok Grd AUROC={r['tok_guard']['AUROC']:5.2f} AP={r['tok_guard']['AP']:5.2f} Top5={r['tok_guard']['Top5_Rec']:5.2f}", flush=True)

    # 2. Gradient x Input on B0
    print("\n=== PHASE 5: GRADIENT x INPUT ON B0 ===", flush=True)
    report["neural_models"]["B0_grad_x_input"] = eval_grad_input_b0(rows, device)
    gb0 = report["neural_models"]["B0_grad_x_input"]
    print(f"  B0_grad_x_input        | Tok Haz AUROC={gb0['tok_hazard']['AUROC']:5.2f} | Tok Grd AUROC={gb0['tok_guard']['AUROC']:5.2f} | Line Grd AUROC={gb0['line_guard']['AUROC']:5.2f}", flush=True)

    # 3. Neural WADE models (including Wave 2B C6/C9/C10 if already saved!)
    print("\n=== PHASE 5: NEURAL MODELS (EXACT WINDOW ALIGNMENT + LINE LEVEL) ===", flush=True)
    neural_specs = [
        ("H5_wade_1024x5_seed42", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("H5_wade_1024x5_seed44", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed44_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("G1_gcb_wade_512x6_seed42", os.path.join(CKPT_DIR, "G1_gcb_wade_512x6_seed42_best.pt"), "/home/kxliu/.hf_cache_pvl/local_models/graphcodebert-base", 512, 384, 6, False),
        ("V1_cas_wade_hard12_seed42", os.path.join(CKPT_DIR, "V1_cas_wade_hard12_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("C6_haz_only_seed42", os.path.join(CKPT_NEXT, "C6_paired_1024x5_haz_rank_seed42_best.pt"), mdir_ux, 1024, 768, 5, True),
        ("C9_wade_randdiff_seed42", os.path.join(CKPT_NEXT, "C9_paired_1024x5_wade_randdiff_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("C10_wade_shufdiff_seed42", os.path.join(CKPT_NEXT, "C10_paired_1024x5_wade_shufdiff_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
    ]
    for name, cpath, mdir, wl, st, mw, nog in neural_specs:
        if not os.path.exists(cpath):
            continue
        r = eval_wade_model_all_signals(name, cpath, mdir, wl, st, mw, rows, device, no_guard=nog)
        report["neural_models"][name] = r
        g_str = f"TokGrd={r['tok_guard']['AUROC']:5.2f} LineGrd={r['line_guard']['AUROC']:5.2f} Top5={r['tok_guard']['Top5_Rec']:5.2f}" if r["tok_guard"] else "no_guard"
        print(f"  {name:26s} | TokHaz={r['tok_hazard']['AUROC']:5.2f} LineHaz={r['line_hazard']['AUROC']:5.2f} | {g_str} | AttnGrd={r['tok_attn_on_guard']['AUROC']:5.2f}", flush=True)

    # 4. Causal Occlusion Faithfulness on H5_s42 and G1_s42
    print("\n=== PHASE 5: CAUSAL OCCLUSION FAITHFULNESS (TOP-10% HEAD TOKENS vs RANDOM 10%) ===", flush=True)
    for name, cpath, mdir, wl, st, mw in [
        ("H5_wade_1024x5_seed42", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed42_best.pt"), mdir_ux, 1024, 768, 5),
        ("G1_gcb_wade_512x6_seed42", os.path.join(CKPT_DIR, "G1_gcb_wade_512x6_seed42_best.pt"), "/home/kxliu/.hf_cache_pvl/local_models/graphcodebert-base", 512, 384, 6),
    ]:
        if os.path.exists(cpath):
            fr = eval_occlusion_faithfulness(cpath, mdir, wl, st, mw, rows, device, n_pairs=120)
            report["faithfulness_occlusion"][name] = fr
            print(f"  {name}: {json.dumps(fr)}", flush=True)

    out_p = os.path.join(OUT_DIR, "e5_localization_baselines_and_faithfulness.json")
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
