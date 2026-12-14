#!/usr/bin/env python3
"""
Inspect D1/D2 (and any completed Wave 2 models) stratified by d_bpe regime & BV512,
AND download + inspect CleanVul (score 3 & 4) for E6.1 strictly disjoint external C/C++ paired benchmark!
"""
import json, os, re, urllib.request
import numpy as np
import pandas as pd

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_ROOT = os.path.join(ROOT, "data")
W2_DIR = os.path.join(ROOT, "results_next", "wave2")
CV_DIR = os.path.join(DATA_ROOT, "external", "cleanvul")
os.makedirs(CV_DIR, exist_ok=True)

# 1. Stratify all completed Wave 2 models on test_paired
df = pd.read_csv(os.path.join(ROOT, "results_next", "wave1", "e11_per_pair_predictions.csv"))
print("=== COMPLETED WAVE 2 STRATIFICATION (d_bpe & BV512) ===", flush=True)
for fn in sorted(os.listdir(W2_DIR)):
    if not fn.endswith("_preds.npz"):
        continue
    d = np.load(os.path.join(W2_DIR, fn))
    tk = "test_logit" if "test_logit" in d else "test_logits"
    tmap = {int(i): float(z) for i, z in zip(d["test_idx"], d[tk])}
    zv = np.array([tmap[int(i)] for i in df["v_idx"]])
    zx = np.array([tmap[int(i)] for i in df["x_idx"]])
    dz = zv - zx
    def rh(mask):
        if mask.sum() == 0:
            return 0.0
        sub = dz[mask]
        return 100.0 * (np.mean(sub > 1e-9) + 0.5 * np.mean(np.abs(sub) <= 1e-9))
    bv512 = (df["v_bpe"] <= 510) & (df["x_bpe"] <= 510)
    m_pos = df["d_bpe"] > 5
    m_same = df["d_bpe"].abs() <= 5
    m_neg = df["d_bpe"] < -5
    m_add = df["patch_type"] == "add_only"
    m_grd = df["is_guard_intro_auto"] == True
    print(
        f"  {fn[:-10]:38s} | ALL={rh(np.ones(len(df),bool)):5.2f} | BV512={rh(bv512):5.2f} | "
        f"d>5={rh(m_pos):5.2f} | same={rh(m_same):5.2f} | d<-5={rh(m_neg):5.2f} | add={rh(m_add):5.2f} | grd={rh(m_grd):5.2f}",
        flush=True,
    )

# 2. Download CleanVul score 4 & 3 CSVs if not already present
for fname in ["vulnerability_score_4.csv", "vulnerability_score_3.csv"]:
    out_p = os.path.join(CV_DIR, fname)
    if not os.path.exists(out_p):
        url = f"https://huggingface.co/datasets/yikun-li/CleanVul/resolve/main/{fname}"
        print(f"\nDownloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, out_p)
        print(f"  Saved {out_p} ({os.path.getsize(out_p):,} bytes)", flush=True)

# Inspect CleanVul schema & C/C++ pair counts
for fname in ["vulnerability_score_4.csv", "vulnerability_score_3.csv"]:
    p = os.path.join(CV_DIR, fname)
    cdf = pd.read_csv(p, low_memory=False)
    print(f"\n--- {fname}: shape={cdf.shape}, cols={list(cdf.columns)} ---", flush=True)
    for col in cdf.columns:
        if any(k in col.lower() for k in ("lang", "ext", "score", "vul", "file", "date", "year")):
            vals = cdf[col].dropna().astype(str).value_counts().head(8).to_dict()
            print(f"  {col}: {vals}", flush=True)
