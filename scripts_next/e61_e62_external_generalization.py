"""
Wave 5 — E6.1 (Independent External Hand-Verified SVEN C/C++ Paired Benchmark)
       & E6.2 (Strictly Disjoint DiverseVul Zero-Shot Re-Audit, fixing threshold mixing & valid/test/commit leakage).
All models and thresholds are strictly FROZEN from PrimeVul Valid (zero target-domain tuning!).
"""
import difflib
import glob
import hashlib
import json
import math
import os
import re
import sys
import time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from eval_harness import DATA_ROOT
from unified_metrics import (
    eval_unpaired_unified,
    eval_paired_unified,
    clustered_bootstrap_diff,
    exact_mcnemar_binary,
    TIE_TOL,
)
from models import UniXcoderBaseline, DualEvidenceVulNet
from train_causal_verifier import WADENet
from train_exp import pack_window_batch
from train_qwen import QwenDualEvidenceNet, pack_qwen_batch

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
RES_OLD = os.path.join(ROOT, "results")
CKPT_DIR = os.path.join(ROOT, "checkpoints")
OUT_DIR = os.path.join(ROOT, "results_next", "wave5")
os.makedirs(OUT_DIR, exist_ok=True)


def norm_ws(s):
    return " ".join(s.split())


def norm_toks(s):
    s = re.sub(r"//.*?$", " ", s, flags=re.MULTILINE)
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.DOTALL)
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s\w]", s)


def md5_s(s):
    return hashlib.md5(s.encode("utf-8", "ignore")).hexdigest()


def build_primevul_exclusion_sets():
    ws_all, tok_all, commits_all = set(), set(), set()
    for sp in ["train", "valid", "test"]:
        with open(os.path.join(DATA_ROOT, f"primevul_{sp}.jsonl")) as f:
            for line in f:
                r = json.loads(line)
                ws_all.add(md5_s(norm_ws(r["func"])))
                tok_all.add(md5_s(" ".join(norm_toks(r["func"]))))
                cid = r.get("commit_id")
                if cid and str(cid) != "None":
                    commits_all.add(str(cid).lower())
    return ws_all, tok_all, commits_all


@torch.no_grad()
def infer_encoder_texts(tag, texts, device):
    jpath = os.path.join(RES_OLD, f"{tag}.json")
    cpath = os.path.join(CKPT_DIR, f"{tag}_best.pt")
    if not os.path.exists(cpath):
        return None
    meta = json.load(open(jpath))
    ma = meta["args"]
    tok = AutoTokenizer.from_pretrained(ma["model_dir"])
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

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
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]), reverse=True)
    logits = np.zeros(len(seqs), dtype=np.float64)
    max_wins_b = 64 if ma["win_len"] >= 1024 else 128
    pos = 0
    while pos < len(order):
        b_idx = []; est_w = 0
        while pos < len(order) and len(b_idx) < 64:
            oi = order[pos]; L = len(seqs[oi])
            wc = 1 if (ma["max_windows"] == 1 or L <= ma["win_len"] - 2) else min(ma["max_windows"], 1 + max(0, math.ceil((L - (ma["win_len"] - 2)) / ma["stride"])))
            if b_idx and est_w + wc > max_wins_b:
                break
            b_idx.append(oi); est_w += wc; pos += 1
        in_ids, attn, cm, fwc, _ = pack_window_batch([seqs[i] for i in b_idx], ma["win_len"], ma["stride"], ma["max_windows"], cls_id, sep_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device)) if arch == "baseline" else model(in_ids.to(device), attn.to(device), cm.to(device), fwc)["logits"]
        vals = out.float().cpu().numpy()
        for bi, oi in enumerate(b_idx):
            logits[oi] = float(vals[bi])
    del model
    torch.cuda.empty_cache()
    return logits


@torch.no_grad()
def infer_qwen_texts(texts, device):
    cpath = os.path.join(CKPT_DIR, "Q2_qwen15b_wade_causal_2048_seed42_best.pt")
    if not os.path.exists(cpath):
        return None
    mdir = "/home/kxliu/.hf_cache_pvl/local_models/Qwen2.5-Coder-1.5B"
    tok = AutoTokenizer.from_pretrained(mdir)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    model = QwenDualEvidenceNet(mdir, lora_r=16, use_dual_evidence=True, topk_tokens=8).to(device)
    model.load_state_dict(torch.load(cpath, weights_only=True, map_location="cpu"), strict=False)
    model.eval()
    seqs = [np.array(tok.encode(t, add_special_tokens=False, truncation=True, max_length=2048), dtype=np.int32) for t in texts]
    logits = np.zeros(len(seqs), dtype=np.float64)
    bs = 8
    for st in range(0, len(seqs), bs):
        in_ids, attn, _ = pack_qwen_batch(seqs[st:st+bs], 2048, eos_id, pad_id)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(in_ids.to(device), attn.to(device))["logits"]
        logits[st:st+len(out)] = out.float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return logits


def load_valid_frozen_thresholds(tag):
    """Recompute exact frozen valid thresholds using unified_metrics.py on saved valid preds."""
    val_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid.jsonl"))]
    vp_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid_paired.jsonl"))]
    y_val = np.array([int(r["target"]) for r in val_rows], dtype=np.int64)
    v_idxs = [int(r["idx"]) for r in val_rows]
    for suf in ["_preds.npz", "_paired_preds.npz", "_val_preds.npz"]:
        p = os.path.join(RES_OLD, f"{tag}{suf}")
        if os.path.exists(p):
            d = np.load(p)
            mp = dict(zip(d["valid_idx"].tolist(), d["valid_logit"].tolist()))
            thrs = {}
            if len(mp) >= len(v_idxs):
                vl = np.array([mp[i] for i in v_idxs], dtype=np.float64)
                uv = eval_unpaired_unified(vl, y_val)
                thrs["thr_f1"] = uv["thr_f1_fitted"]
                thrs["thr_vds"] = uv["thr_vds_roc05"]
            vl_p, xl_p = [], []
            for i in range(0, len(vp_rows), 2):
                r0, r1 = vp_rows[i], vp_rows[i+1]
                v, x = (r0, r1) if int(r0["target"]) == 1 else (r1, r0)
                vl_p.append(mp[int(v["idx"])]); xl_p.append(mp[int(x["idx"])])
            pv = eval_paired_unified(np.array(vl_p), np.array(xl_p))
            thrs["thr_pair"] = pv["at_fitted_pair_thr"]["thr"]
            return thrs
    return {"thr_f1": 0.5, "thr_vds": 0.5, "thr_pair": 0.5}


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Building full PrimeVul (train+valid+test) exclusion sets...", flush=True)
    ws_pv, tok_pv, commits_pv = build_primevul_exclusion_sets()
    tok_ux = AutoTokenizer.from_pretrained("/home/kxliu/.hf_cache_pvl/local_models/unixcoder-base")

    # =========================================================================
    # E6.1: External Independent Hand-Verified SVEN C/C++ Paired Benchmark
    # =========================================================================
    print("\n=== E6.1: EXTERNAL INDEPENDENT SVEN C/C++ PAIRED BENCHMARK ===", flush=True)
    sven_files = sorted(glob.glob(os.path.join(ROOT, "data", "external", "sven_repo", "data_train_val", "**", "*.jsonl"), recursive=True))
    sven_all_c = []
    seen_sven = set()
    n_ov_code, n_ov_commit = 0, 0
    sven_disjoint = []
    for sf in sven_files:
        for line in open(sf, "r", encoding="utf-8"):
            r = json.loads(line)
            fn = str(r.get("file_name", ""))
            if not fn.endswith((".c", ".cpp", ".cc", ".h", ".hpp")):
                continue
            v_src = r["func_src_before"]
            x_src = r["func_src_after"]
            if norm_ws(v_src) == norm_ws(x_src):
                continue
            key = (md5_s(norm_ws(v_src)), md5_s(norm_ws(x_src)))
            if key in seen_sven:
                continue
            seen_sven.add(key)
            # Extract commit hash from commit_link
            clink = str(r.get("commit_link", ""))
            m_c = re.search(r"([0-9a-f]{40})", clink.lower())
            cid = m_c.group(1) if m_c else ""
            sven_all_c.append(r)

            ov_c = (md5_s(norm_ws(v_src)) in ws_pv) or (md5_s(norm_ws(x_src)) in ws_pv) or \
                   (md5_s(" ".join(norm_toks(v_src))) in tok_pv) or (md5_s(" ".join(norm_toks(x_src))) in tok_pv)
            ov_cm = bool(cid and cid in commits_pv)
            if ov_c:
                n_ov_code += 1
            if ov_cm:
                n_ov_commit += 1
            if ov_c or ov_cm:
                continue

            vt = tok_ux.encode(v_src, add_special_tokens=False)
            xt = tok_ux.encode(x_src, add_special_tokens=False)
            vl_l = [ln.strip() for ln in v_src.splitlines() if ln.strip()]
            xl_l = [ln.strip() for ln in x_src.splitlines() if ln.strip()]
            sm = difflib.SequenceMatcher(None, vl_l, xl_l)
            n_del = sum(i2 - i1 for t, i1, i2, j1, j2 in sm.get_opcodes() if t in ("delete", "replace"))
            n_add = sum(j2 - j1 for t, i1, i2, j1, j2 in sm.get_opcodes() if t in ("insert", "replace"))
            added = [xl_l[j] for t, i1, i2, j1, j2 in sm.get_opcodes() if t in ("insert", "replace") for j in range(j1, j2)]
            add_txt = "\n".join(added)
            is_guard = bool(re.search(r"\bif\s*\(", add_txt) and re.search(r"\b(return|goto|break|abort|err)\b", add_txt))
            sven_disjoint.append({
                "vul_type": r.get("vul_type", "UNK"), "commit_id": cid, "file_name": fn, "func_name": r.get("func_name", ""),
                "v_src": v_src, "x_src": x_src, "v_bpe": len(vt), "x_bpe": len(xt), "d_bpe": len(xt) - len(vt),
                "add_only": (n_del == 0 and n_add > 0), "is_guard_auto": is_guard,
                "bv512": (len(vt) <= 510 and len(xt) <= 510),
            })

    print(f"SVEN C/C++ unique pairs={len(sven_all_c)} | PrimeVul code overlap={n_ov_code}, commit overlap={n_ov_commit} | STRICTLY DISJOINT CONFIRMATORY SVEN PAIRS = {len(sven_disjoint)}", flush=True)
    print(f"  SVEN Disjoint breakdown: add_only={sum(p['add_only'] for p in sven_disjoint)}, guard_auto={sum(p['is_guard_auto'] for p in sven_disjoint)}, bv512={sum(p['bv512'] for p in sven_disjoint)}, d_bpe>5={sum(p['d_bpe']>5 for p in sven_disjoint)}, |d_bpe|<=5={sum(abs(p['d_bpe'])<=5 for p in sven_disjoint)}, d_bpe<-5={sum(p['d_bpe']<-5 for p in sven_disjoint)}", flush=True)

    sven_texts = [t for p in sven_disjoint for t in (p["v_src"], p["x_src"])]
    sven_results = {
        "n_sven_c_unique": len(sven_all_c),
        "n_primevul_code_overlap": n_ov_code,
        "n_primevul_commit_overlap": n_ov_commit,
        "n_strictly_disjoint": len(sven_disjoint),
        "models": {},
    }

    # Include pure length baseline L0 on SVEN!
    v_lens = np.array([np.log1p(len(p["v_src"])) for p in sven_disjoint])
    x_lens = np.array([np.log1p(len(p["x_src"])) for p in sven_disjoint])
    ev_l0 = eval_paired_unified(v_lens, x_lens)
    sven_results["models"]["L0_char_len"] = {"ALL": ev_l0}
    print(f"  {'L0_char_len':40s} | ALL PRankHalf={ev_l0['P-RankHalf']:5.2f}% (R={ev_l0['P-Rank']:5.2f} Rev={ev_l0['P-RevRank']:5.2f} Tie={ev_l0['P-Tie']:4.2f})", flush=True)

    eval_tags = [
        "B0_unixcoder_official_seed43",
        "T1_surf_1024x3_seed42",
        "M1_unixcoder_1024_full_auxdiff_pair_seed42",
        "H5_wade_1024x5_seed42",
        "H5_wade_1024x5_seed44",
        "G1_gcb_wade_512x6_seed42",
        "V1_cas_wade_hard12_seed42",
        "Q2_qwen15b_wade_causal_2048_seed42",
    ]
    sven_model_logits = {}
    for tag in eval_tags:
        thrs = load_valid_frozen_thresholds(tag)
        lg = infer_qwen_texts(sven_texts, device) if tag.startswith("Q2_") else infer_encoder_texts(tag, sven_texts, device)
        if lg is None:
            continue
        vl = lg[0::2]; xl = lg[1::2]
        sven_model_logits[tag] = (vl, xl)
        ev_all = eval_paired_unified(vl, xl, frozen_thr_pair=thrs["thr_pair"])
        sub_res = {"ALL": ev_all}
        for s_lbl, m in [
            ("bv512", np.array([p["bv512"] for p in sven_disjoint])),
            ("add_only", np.array([p["add_only"] for p in sven_disjoint])),
            ("guard_auto", np.array([p["is_guard_auto"] for p in sven_disjoint])),
            ("d_bpe_gt5", np.array([p["d_bpe"] > 5 for p in sven_disjoint])),
            ("d_bpe_same", np.array([abs(p["d_bpe"]) <= 5 for p in sven_disjoint])),
            ("d_bpe_lt_m5", np.array([p["d_bpe"] < -5 for p in sven_disjoint])),
        ]:
            if m.sum() >= 5:
                sub_res[s_lbl] = eval_paired_unified(vl[m], xl[m], frozen_thr_pair=thrs["thr_pair"])
        sven_results["models"][tag] = sub_res
        print(
            f"  {tag:40s} | ALL RH={ev_all['P-RankHalf']:5.2f}% (R={ev_all['P-Rank']:5.2f} Tie={ev_all['P-Tie']:4.2f}) PC05={ev_all['at_0.5']['P-C']:5.2f} Net={ev_all['at_0.5']['P-Net_YoudenJ']:+6.2f} PC@v={ev_all['at_val_pair_thr']['P-C']:5.2f} | "
            f"BV512={sub_res.get('bv512',{}).get('P-RankHalf',0):5.1f}% | d>5={sub_res.get('d_bpe_gt5',{}).get('P-RankHalf',0):5.1f}% same={sub_res.get('d_bpe_same',{}).get('P-RankHalf',0):5.1f}% d<-5={sub_res.get('d_bpe_lt_m5',{}).get('P-RankHalf',0):5.1f}%",
            flush=True,
        )

    # =========================================================================
    # E6.2: Strictly Disjoint DiverseVul Zero-Shot Re-Audit (Exclude ALL PrimeVul train+valid+test code & commits!)
    # =========================================================================
    print("\n=== E6.2: STRICTLY DISJOINT DIVERSEVUL ZERO-SHOT RE-AUDIT ===", flush=True)
    dv = pd.read_parquet(os.path.join(ROOT, "data", "diversevul", "test.parquet"))
    keep_mask = []
    for _, row in dv.iterrows():
        s = row["func"]
        cid = str(row["commit_id"]).lower() if pd.notna(row["commit_id"]) else ""
        if md5_s(norm_ws(s)) in ws_pv or md5_s(" ".join(norm_toks(s))) in tok_pv or (cid and cid in commits_pv):
            keep_mask.append(False)
        else:
            keep_mask.append(True)
    dv_clean = dv[keep_mask].reset_index(drop=True)
    dv_funcs = dv_clean["func"].tolist()
    dv_y = dv_clean["target"].astype(int).to_numpy()
    print(f"DiverseVul raw={len(dv)} -> STRICTLY DISJOINT (excl PrimeVul train+valid+test tok_norm & commits) n={len(dv_y)}, pos={dv_y.sum()} ({100*dv_y.mean():.2f}%)", flush=True)

    dv_results = {"n_raw": int(len(dv)), "n_strictly_disjoint": int(len(dv_y)), "n_pos": int(dv_y.sum()), "models": {}}
    dv_logits = {}
    for tag in ["B0_unixcoder_official_seed43", "T1_surf_1024x3_seed42", "M1_unixcoder_1024_full_auxdiff_pair_seed42", "V1_cas_wade_hard12_seed42", "H5_wade_1024x5_seed42"]:
        thrs = load_valid_frozen_thresholds(tag)
        lg = infer_encoder_texts(tag, dv_funcs, device)
        if lg is None:
            continue
        dv_logits[tag] = lg
        ev = eval_unpaired_unified(lg, dv_y, frozen_thr_f1=thrs["thr_f1"], frozen_thr_vds=thrs["thr_vds"])
        dv_results["models"][tag] = ev
        print(f"  {tag:42s} | ROC={ev['ROC-AUC']:5.2f} AP={ev['AP']:5.2f} pAUC={ev['pAUC@0.5%']:4.2f} VDS@ROC={ev['VD-S@ROC0.5%']:5.2f} | FNR@v={ev['at_val_vds_thr']['FNR']:5.2f}(FPR={ev['at_val_vds_thr']['FPR']:4.2f}) F1@05={ev['at_0.5']['F1']:5.2f} F1@v={ev['at_val_f1_thr']['F1']:5.2f}", flush=True)

    # Evaluate CAS-WADE Veto on DiverseVul with PROPERLY RECALIBRATED FUSED VALID THRESHOLDS (no threshold mixing!)
    val_rows = [json.loads(l) for l in open(os.path.join(DATA_ROOT, "primevul_valid.jsonl"))]
    y_val = np.array([int(r["target"]) for r in val_rows], dtype=np.int64)
    v_idxs = [int(r["idx"]) for r in val_rows]
    v1_vp = np.load(os.path.join(RES_OLD, "V1_cas_wade_hard12_seed42_preds.npz"))
    v1_vmp = dict(zip(v1_vp["valid_idx"].tolist(), v1_vp["valid_logit"].tolist()))
    wv_val = np.array([v1_vmp[i] for i in v_idxs], dtype=np.float64)
    w_dv = dv_logits["V1_cas_wade_hard12_seed42"]

    for s_tag in ["B0_unixcoder_official_seed43", "T1_surf_1024x3_seed42"]:
        sd = np.load(os.path.join(RES_OLD, f"{s_tag}_preds.npz"))
        smp = dict(zip(sd["valid_idx"].tolist(), sd["valid_logit"].tolist()))
        sv_val = np.array([smp[i] for i in v_idxs], dtype=np.float64)
        q90 = float(np.percentile(sv_val, 90))
        c50 = float(np.percentile(wv_val[sv_val >= q90], 50))
        for a in [0.15, 0.35]:
            fv_val = sv_val - a * (1.0 / (1.0 + np.exp(-1.5 * (sv_val - q90)))) * np.log1p(np.exp(-np.clip(wv_val - c50, -30, 30)))
            uv_f = eval_unpaired_unified(fv_val, y_val)
            s_dv = dv_logits[s_tag]
            f_dv = s_dv - a * (1.0 / (1.0 + np.exp(-1.5 * (s_dv - q90)))) * np.log1p(np.exp(-np.clip(w_dv - c50, -30, 30)))
            ev = eval_unpaired_unified(f_dv, dv_y, frozen_thr_f1=uv_f["thr_f1_fitted"], frozen_thr_vds=uv_f["thr_vds_roc05"])
            k = f"CAS_WADE({s_tag},V1,a={a})"
            dv_results["models"][k] = ev
            print(f"  {k:42s} | ROC={ev['ROC-AUC']:5.2f} AP={ev['AP']:5.2f} pAUC={ev['pAUC@0.5%']:4.2f} VDS@ROC={ev['VD-S@ROC0.5%']:5.2f} | FNR@v={ev['at_val_vds_thr']['FNR']:5.2f}(FPR={ev['at_val_vds_thr']['FPR']:4.2f}) F1@05={ev['at_0.5']['F1']:5.2f} F1@v={ev['at_val_f1_thr']['F1']:5.2f}", flush=True)

    with open(os.path.join(OUT_DIR, "e61_sven_external_paired.json"), "w") as f:
        json.dump(sven_results, f, indent=2)
    with open(os.path.join(OUT_DIR, "e62_diversevul_strict_disjoint.json"), "w") as f:
        json.dump(dv_results, f, indent=2)
    print(f"DONE E6.1 & E6.2 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
