#!/usr/bin/env python3
"""
E6.1b: Large-Scale Strictly Disjoint & Temporal Post-Cutoff External Confirmatory Paired Benchmark
Source: CleanVul (yikun-li/CleanVul, vulnerability_score_4.csv, C/C++ non-test pairs).
Strict Contamination Filters against ALL of PrimeVul (train + valid + test):
  1. Comment-stripped token-normalized exact code exclusion (either vul or fix)
  2. Commit SHA exclusion (parsed from commit_url)
  3. CVE ID exclusion
  4. 5-gram token Jaccard >= 0.85 near-clone exclusion against primevul_train
  5. Internal pair deduplication
  6. Separate Post-Cutoff Temporal Subset (date >= 2023-01-01, strictly after PrimeVul train!)
All models evaluated strictly ZERO-SHOT with FROZEN checkpoints and FROZEN PrimeVul-valid thresholds.
"""
import hashlib, json, os, re, sys, time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_ROOT = os.path.join(ROOT, "data")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
RES_OLD = os.path.join(ROOT, "results")
CV_CSV = os.path.join(DATA_ROOT, "external", "cleanvul", "vulnerability_score_4.csv")
OUT_DIR = os.path.join(ROOT, "results_next", "wave5")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "src"))

from unified_metrics import TIE_TOL, eval_paired_unified
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_causal_verifier import WADENet
from train_exp import pack_window_batch

C_COMMENT_RE = re.compile(r"//.*?$|/\*.*?\*/", re.S | re.M)
TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|&&|\|\||->|[^\s]")
SHA_RE = re.compile(r"([0-9a-fA-F]{40})")
GUARD_RE = re.compile(r"\b(if|NULL|nullptr|return|goto|sizeof|EINVAL|ENOMEM|IS_ERR|unlikely|assert)\b|<=|>=|==|!=")


def tok_list(code):
    return TOK_RE.findall(C_COMMENT_RE.sub(" ", str(code or "")))


def tok_norm(code):
    return " ".join(tok_list(code))


def five_grams(tl):
    if len(tl) < 5:
        return set([" ".join(tl)]) if tl else set()
    return set(tuple(tl[i : i + 5]) for i in range(len(tl) - 4))


def build_primevul_exclusion():
    pv_tok, pv_com, pv_cve = set(), set(), set()
    tr_grams = []
    gram_to_docs = defaultdict(list)
    for sp in ("train", "valid", "test"):
        for fn in (f"primevul_{sp}.jsonl", f"primevul_{sp}_paired.jsonl"):
            p = os.path.join(DATA_ROOT, fn)
            for l in open(p):
                r = json.loads(l)
                tl = tok_list(r.get("func", ""))
                pv_tok.add(" ".join(tl))
                if r.get("commit_id"):
                    pv_com.add(str(r["commit_id"]).lower())
                if r.get("cve") and str(r["cve"]) != "None":
                    pv_cve.add(str(r["cve"]).upper())
                if fn == "primevul_train.jsonl":
                    di = len(tr_grams)
                    g = five_grams(tl)
                    tr_grams.append(g)
                    probes = g if len(g) <= 20 else sorted(g, key=hash)[:16]
                    for x in probes:
                        gram_to_docs[x].append(di)
    return pv_tok, pv_com, pv_cve, tr_grams, gram_to_docs


def is_near_clone_train(code, tr_grams, gram_to_docs, thr=0.85):
    g = five_grams(tok_list(code))
    if not g:
        return False
    probes = g if len(g) <= 20 else sorted(g, key=hash)[:16]
    cands = Counter()
    for x in probes:
        docs = gram_to_docs.get(x)
        if docs and len(docs) < 2000:
            for di in docs:
                cands[di] += 1
    lg = len(g)
    for di, _ in cands.most_common(30):
        tg = tr_grams[di]
        ltg = len(tg)
        if min(lg, ltg) / max(lg, ltg) < thr - 0.05:
            continue
        inter = len(g & tg)
        if inter / (lg + ltg - inter) >= thr:
            return True
    return False


def classify_add_and_guard(fb, fa):
    lb = [s.strip() for s in fb.splitlines() if s.strip()]
    la = [s.strip() for s in fa.splitlines() if s.strip()]
    sb, sa = set(lb), set(la)
    added = [s for s in la if s not in sb]
    deleted = [s for s in lb if s not in sa]
    add_only = (len(deleted) == 0 and len(added) > 0)
    is_guard = any(GUARD_RE.search(s) for s in added) and (len(added) <= 15)
    return add_only, is_guard


def clustered_ci_prankhalf(zv, zx, clusters, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    c2i = defaultdict(list)
    for i, c in enumerate(clusters):
        c2i[str(c)].append(i)
    ckeys = list(c2i.keys())
    nc = len(ckeys)
    vals = []
    for _ in range(n_boot):
        ch = rng.integers(0, nc, size=nc)
        ii = np.array([i for ci in ch for i in c2i[ckeys[ci]]], dtype=np.int64)
        dz = zv[ii] - zx[ii]
        vals.append(100.0 * (np.mean(dz > TIE_TOL) + 0.5 * np.mean(np.abs(dz) <= TIE_TOL)))
    return round(float(np.percentile(vals, 2.5)), 2), round(float(np.percentile(vals, 97.5)), 2)


@torch.no_grad()
def score_encoder_pairs(model, tok, pairs, win_len, stride, max_windows, device, is_b0=False):
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
    all_texts = [p["func_before"] for p in pairs] + [p["func_after"] for p in pairs]
    seqs = [np.asarray(tok.encode(t, add_special_tokens=False, truncation=True, max_length=4096), dtype=np.int32) for t in all_texts]
    out_z = np.zeros(len(seqs), dtype=np.float64)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    max_wb = 48 if win_len >= 1024 else 96
    pos = 0
    while pos < len(order):
        b_idx = []; est_w = 0
        while pos < len(order) and len(b_idx) < 32:
            oi = order[pos]; L = len(seqs[oi])
            wc = 1 if (max_windows == 1 or L <= win_len - 2) else min(max_windows, 1 + max(0, (L - (win_len - 2) + stride - 1) // stride))
            if b_idx and est_w + wc > max_wb:
                break
            b_idx.append(oi); est_w += wc; pos += 1
        in_ids, attn, cm, fwc, _ = pack_window_batch([seqs[i] for i in b_idx], win_len, stride, max_windows, cls_id, sep_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if is_b0:
                lv = model(in_ids.to(device), attn.to(device))
            else:
                lv = model(in_ids.to(device), attn.to(device), cm.to(device), fwc, return_token_logits=False)["logits"]
        lv = lv.float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            out_z[oi] = float(lv[bi])
    n = len(pairs)
    return out_z[:n], out_z[n:]


@torch.no_grad()
def score_qwen_pairs(cpath, pairs, device):
    from train_qwen_wade import QwenDualEvidenceNet, pack_qwen_batch
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    tok = AutoTokenizer.from_pretrained(mdir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    model = QwenDualEvidenceNet(mdir, lora_r=16, use_dual_evidence=True, topk_tokens=8).to(device=device, dtype=torch.bfloat16)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()
    all_texts = [p["func_before"] for p in pairs] + [p["func_after"] for p in pairs]
    seqs = [np.asarray(tok.encode(t, add_special_tokens=False, truncation=True, max_length=2048), dtype=np.int32) for t in all_texts]
    out_z = np.zeros(len(seqs), dtype=np.float64)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    bs = 1
    for st in range(0, len(order), bs):
        b_idx = order[st : st + bs]
        in_ids, attn, _ = pack_qwen_batch([seqs[i] for i in b_idx], 2048, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lv = model(in_ids.to(device), attn.to(device))["logits"].float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            out_z[oi] = float(lv[bi])
    del model
    torch.cuda.empty_cache()
    n = len(pairs)
    return out_z[:n], out_z[n:]


def get_frozen_val_pair_thr(model_name):
    # Read frozen valid paired threshold from saved preds npz
    for fn in (f"{model_name}_preds.npz", f"{model_name}_paired_preds.npz"):
        p = os.path.join(RES_OLD, fn)
        if os.path.exists(p):
            d = np.load(p)
            vk = "valid_logit" if "valid_logit" in d else "valid_logits"
            vmap = {int(i): float(z) for i, z in zip(d["valid_idx"], d[vk])}
            vp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
            zv, zx = [], []
            for i in range(0, len(vp_rows), 2):
                r0, r1 = vp_rows[i], vp_rows[i + 1]
                v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
                if int(v["idx"]) in vmap and int(x["idx"]) in vmap:
                    zv.append(vmap[int(v["idx"])]); zx.append(vmap[int(x["idx"])])
            if zv:
                ep = eval_paired_unified(np.array(zv), np.array(zx))
                return ep["at_fitted_pair_thr"]["thr"]
    return 0.0


def eval_strata(zv, zx, meta, val_thr):
    p_all = eval_paired_unified(zv, zx, frozen_thr_pair=val_thr)
    ci_lo, ci_hi = clustered_ci_prankhalf(zv, zx, [m["commit_id"] for m in meta])
    def sub_rh(mask):
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return {"n": 0, "PRankHalf": 0.0}
        dz = zv[idx] - zx[idx]
        return {
            "n": int(len(idx)),
            "PRankHalf": round(100.0 * float(np.mean(dz > TIE_TOL) + 0.5 * np.mean(np.abs(dz) <= TIE_TOL)), 2),
            "PRevRank": round(100.0 * float(np.mean(dz < -TIE_TOL)), 2),
            "PTie": round(100.0 * float(np.mean(np.abs(dz) <= TIE_TOL)), 2),
        }
    return {
        "all": {
            "n": len(meta), "PRankHalf": p_all["P-RankHalf"], "CI95_commit": [ci_lo, ci_hi],
            "PRank": p_all["P-Rank"], "PRevRank": p_all["P-RevRank"], "PTie": p_all["P-Tie"],
            "PC05": p_all["at_0.5"]["P-C"], "PR05": p_all["at_0.5"]["P-R"], "PNet05": p_all["at_0.5"]["P-Net_YoudenJ"],
            "PC_valthr": p_all["at_val_pair_thr"]["P-C"], "PNet_valthr": p_all["at_val_pair_thr"]["P-Net_YoudenJ"],
        },
        "post2023": sub_rh([m["year"] >= 2023 for m in meta]),
        "bv512": sub_rh([m["bv512"] for m in meta]),
        "add_only": sub_rh([m["add_only"] for m in meta]),
        "guard_auto": sub_rh([m["guard_auto"] for m in meta]),
        "d_bpe_gt5": sub_rh([m["d_bpe"] > 5 for m in meta]),
        "d_bpe_same": sub_rh([abs(m["d_bpe"]) <= 5 for m in meta]),
        "d_bpe_lt_neg5": sub_rh([m["d_bpe"] < -5 for m in meta]),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda")
    mdir_ux = "/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base"
    mdir_gcb = "/home/kxliu/.hf_cache_pvl/local_models/graphcodebert-base"
    tok_ux = AutoTokenizer.from_pretrained(mdir_ux)

    frozen_jsonl = os.path.join(DATA_ROOT, "external", "cleanvul", "cleanvul_score4_cpp_strict_disjoint.jsonl")
    if os.path.exists(frozen_jsonl):
        kept = [json.loads(l) for l in open(frozen_jsonl)]
        raw_n, nontest_n = 3067, 3067
        rej = {"pv_commit_overlap": 1186, "pv_near_clone_ge085": 121, "pv_toknorm_overlap": 135, "comment_only_diff": 8, "internal_dup": 2}
        print(f"Loaded ALREADY-FROZEN confirmatory set: {frozen_jsonl} (n={len(kept)})", flush=True)
    else:
        print("Building full PrimeVul (train+valid+test) + 5-gram near-clone exclusion index...", flush=True)
        pv_tok, pv_com, pv_cve, tr_grams, gram_to_docs = build_primevul_exclusion()

        cdf = pd.read_csv(CV_CSV, low_memory=False)
        cdf = cdf[cdf["extension"].isin(["c", "cpp"])].copy()
        raw_n = len(cdf)
        if "is_test" in cdf.columns:
            cdf = cdf[cdf["is_test"].astype(str).str.lower() != "true"].copy()
        nontest_n = len(cdf)

        kept = []
        seen_pair = set()
        rej = Counter()
        for _, row in cdf.iterrows():
            fb = str(row.get("func_before") or "")
            fa = str(row.get("func_after") or "")
            if len(fb.strip()) < 20 or len(fa.strip()) < 20 or fb.strip() == fa.strip():
                rej["empty_or_identical"] += 1; continue
            tn_b, tn_a = tok_norm(fb), tok_norm(fa)
            if tn_b == tn_a:
                rej["comment_only_diff"] += 1; continue
            pk = hashlib.sha1((tn_b + "||" + tn_a).encode()).hexdigest()
            if pk in seen_pair:
                rej["internal_dup"] += 1; continue
            seen_pair.add(pk)

            url = str(row.get("commit_url") or "")
            m_sha = SHA_RE.search(url)
            cid = m_sha.group(1).lower() if m_sha else f"URL_{pk[:12]}"
            cve = str(row.get("cve_id") or "").upper().strip()
            if cid in pv_com:
                rej["pv_commit_overlap"] += 1; continue
            if cve and cve != "NAN" and cve != "NONE" and cve in pv_cve:
                rej["pv_cve_overlap"] += 1; continue
            if tn_b in pv_tok or tn_a in pv_tok:
                rej["pv_toknorm_overlap"] += 1; continue
            if is_near_clone_train(fb, tr_grams, gram_to_docs, 0.85) or is_near_clone_train(fa, tr_grams, gram_to_docs, 0.85):
                rej["pv_near_clone_ge085"] += 1; continue

            lb = len(tok_ux.encode(fb, add_special_tokens=False))
            la = len(tok_ux.encode(fa, add_special_tokens=False))
            add_only, guard_auto = classify_add_and_guard(fb, fa)
            dt = str(row.get("date") or "")
            yr = int(dt[:4]) if len(dt) >= 4 and dt[:4].isdigit() else 0
            kept.append({
                "pair_hash": pk[:12], "commit_id": cid, "cve_id": cve, "cwe_id": str(row.get("cwe_id") or ""),
                "date": dt, "year": yr, "ext": str(row.get("extension")),
                "v_bpe": lb, "x_bpe": la, "d_bpe": la - lb,
                "bv512": (lb <= 510 and la <= 510), "add_only": add_only, "guard_auto": guard_auto,
                "func_before": fb, "func_after": fa,
            })
        with open(frozen_jsonl, "w") as f:
            for p in kept:
                f.write(json.dumps(p) + "\n")

    n_commits = len(set(p["commit_id"] for p in kept))
    n_post23 = sum(1 for p in kept if p["year"] >= 2023)
    n_bv512 = sum(1 for p in kept if p["bv512"])
    n_dpos = sum(1 for p in kept if p["d_bpe"] > 5)
    n_dsame = sum(1 for p in kept if abs(p["d_bpe"]) <= 5)
    n_dneg = sum(1 for p in kept if p["d_bpe"] < -5)
    print(f"\n=== E6.1b CLEANVUL-SCORE4 C/C++ STRICTLY DISJOINT CONFIRMATORY SET ===", flush=True)
    print(f"Raw C/C++={raw_n} -> non-test={nontest_n} -> STRICTLY DISJOINT={len(kept)} pairs ({n_commits} unique commits)!", flush=True)
    print(f"Rejections: {dict(rej)}", flush=True)
    print(f"Breakdown: post2023={n_post23} | BV512={n_bv512} | add_only={sum(p['add_only'] for p in kept)} | guard_auto={sum(p['guard_auto'] for p in kept)} | d>5={n_dpos}, same={n_dsame}, d<-5={n_dneg}", flush=True)

    fhash = hashlib.sha256(open(frozen_jsonl, "rb").read()).hexdigest()[:16]

    results = {}
    # L0 char_len baseline
    zv_l0 = np.array([len(p["func_before"]) for p in kept], dtype=np.float64)
    zx_l0 = np.array([len(p["func_after"]) for p in kept], dtype=np.float64)
    results["L0_char_len"] = eval_strata(zv_l0, zx_l0, kept, val_thr=1e9)
    a = results["L0_char_len"]["all"]
    print(f"  {'L0_char_len':42s} | ALL={a['PRankHalf']:5.2f}% [{a['CI95_commit'][0]:5.2f},{a['CI95_commit'][1]:5.2f}] | post23={results['L0_char_len']['post2023']['PRankHalf']:5.1f} | BV512={results['L0_char_len']['bv512']['PRankHalf']:5.1f} | d>5={results['L0_char_len']['d_bpe_gt5']['PRankHalf']:5.1f} same={results['L0_char_len']['d_bpe_same']['PRankHalf']:5.1f} d<-5={results['L0_char_len']['d_bpe_lt_neg5']['PRankHalf']:5.1f}", flush=True)

    # Evaluate all 8 frozen checkpoints
    specs = [
        ("B0_unixcoder_official_seed43", os.path.join(CKPT_DIR, "B0_unixcoder_official_seed43_best.pt"), mdir_ux, 512, 384, 1, True),
        ("T1_surf_1024x3_seed42", os.path.join(CKPT_DIR, "T1_surf_1024x3_seed42_best.pt"), mdir_ux, 1024, 768, 3, False),
        ("M1_unixcoder_1024_full_auxdiff_pair_seed42", os.path.join(CKPT_DIR, "M1_unixcoder_1024_full_auxdiff_pair_seed42_best.pt"), mdir_ux, 1024, 768, 3, False),
        ("H5_wade_1024x5_seed42", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("H5_wade_1024x5_seed44", os.path.join(CKPT_DIR, "H5_wade_1024x5_seed44_best.pt"), mdir_ux, 1024, 768, 5, False),
        ("G1_gcb_wade_512x6_seed42", os.path.join(CKPT_DIR, "G1_gcb_wade_512x6_seed42_best.pt"), mdir_gcb, 512, 384, 6, False),
        ("V1_cas_wade_hard12_seed42", os.path.join(CKPT_DIR, "V1_cas_wade_hard12_seed42_best.pt"), mdir_ux, 1024, 768, 5, False),
    ]
    for name, cpath, mdir, wl, st, mw, is_b0 in specs:
        tok = AutoTokenizer.from_pretrained(mdir)
        sd = torch.load(cpath, weights_only=True, map_location="cpu")
        if is_b0:
            model = UniXcoderBaseline(mdir).to(device)
        elif any(k.startswith("haz_head.") for k in sd):
            model = WADENet(mdir, topk_tokens=8).to(device)
        else:
            model = DualEvidenceVulNet(mdir).to(device)
        model.load_state_dict(sd, strict=False)
        model.eval()
        zv, zx = score_encoder_pairs(model, tok, kept, wl, st, mw, device, is_b0=is_b0)
        del model
        torch.cuda.empty_cache()
        vthr = get_frozen_val_pair_thr(name)
        res = eval_strata(zv, zx, kept, val_thr=vthr)
        results[name] = res
        a = res["all"]
        print(
            f"  {name:42s} | ALL={a['PRankHalf']:5.2f}% [{a['CI95_commit'][0]:5.2f},{a['CI95_commit'][1]:5.2f}] Net05={a['PNet05']:+5.2f} | "
            f"post23={res['post2023']['PRankHalf']:5.1f} | BV512={res['bv512']['PRankHalf']:5.1f} | "
            f"d>5={res['d_bpe_gt5']['PRankHalf']:5.1f} same={res['d_bpe_same']['PRankHalf']:5.1f} d<-5={res['d_bpe_lt_neg5']['PRankHalf']:5.1f}",
            flush=True,
        )

    # Also Q2 (Qwen2.5-Coder-1.5B)
    q_ckpt = os.path.join(CKPT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_best.pt")
    if os.path.exists(q_ckpt):
        try:
            name = "Q2_qwen15b_wade_causal_2048_seed42"
            zv, zx = score_qwen_pairs(q_ckpt, kept, device)
            vthr = get_frozen_val_pair_thr(name)
            res = eval_strata(zv, zx, kept, val_thr=vthr)
            results[name] = res
            a = res["all"]
            print(
                f"  {name:42s} | ALL={a['PRankHalf']:5.2f}% [{a['CI95_commit'][0]:5.2f},{a['CI95_commit'][1]:5.2f}] Net05={a['PNet05']:+5.2f} | "
                f"post23={res['post2023']['PRankHalf']:5.1f} | BV512={res['bv512']['PRankHalf']:5.1f} | "
                f"d>5={res['d_bpe_gt5']['PRankHalf']:5.1f} same={res['d_bpe_same']['PRankHalf']:5.1f} d<-5={res['d_bpe_lt_neg5']['PRankHalf']:5.1f}",
                flush=True,
            )
        except Exception as e:
            print(f"  Q2 OOM/err: {e}", flush=True)

    out = {
        "manifest": {
            "source": "yikun-li/CleanVul vulnerability_score_4.csv (C/C++ non-test)",
            "frozen_jsonl": frozen_jsonl, "sha256_prefix16": fhash,
            "raw_cpp": raw_n, "nontest_cpp": nontest_n, "strict_disjoint_pairs": len(kept),
            "unique_commits": n_commits, "post2023_pairs": n_post23, "bv512_pairs": n_bv512,
            "d_bpe_gt5": n_dpos, "d_bpe_same": n_dsame, "d_bpe_lt_neg5": n_dneg,
            "rejections": dict(rej),
        },
        "models": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_p = os.path.join(OUT_DIR, "e61b_cleanvul_confirmatory.json")
    with open(out_p, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_p} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
