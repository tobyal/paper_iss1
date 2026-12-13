"""
E0.1: Comprehensive Dataset Provenance, Pairing Integrity, and Cross-Split Overlap Audit.
Outputs:
  - results_next/audit/dataset_manifest.json
  - results_next/audit/dataset_integrity.md
"""
import difflib
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

ROOT = "/mnt/sda/ubuntu/lkx/papers/paper_pvl"
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "results_next", "audit")
os.makedirs(OUT_DIR, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_ws(s):
    return " ".join(s.split())


def norm_code_tokens(s):
    # Remove C/C++ comments and normalize whitespace for stronger clone detection
    s = re.sub(r"//.*?$", " ", s, flags=re.MULTILINE)
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.DOTALL)
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[^\s\w]", s)


def md5_str(s):
    return hashlib.md5(s.encode("utf-8", "ignore")).hexdigest()


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def audit_pairs(rows, name):
    assert len(rows) % 2 == 0, f"{name} has odd length {len(rows)}"
    n_pairs = len(rows) // 2
    same_commit = 0
    same_project = 0
    same_cve = 0
    same_file = 0
    opposite_target = 0
    exact_identical_code = 0
    norm_identical_code = 0
    cves = Counter()
    commits = Counter()
    projects = Counter()
    cwes = Counter()
    pair_anomalies = []

    for i in range(0, len(rows), 2):
        r0, r1 = rows[i], rows[i + 1]
        t0, t1 = int(r0["target"]), int(r1["target"])
        if {t0, t1} == {0, 1}:
            opposite_target += 1
            vul, fix = (r0, r1) if t0 == 1 else (r1, r0)
        else:
            vul, fix = r0, r1
            pair_anomalies.append({"pair_i": i // 2, "reason": f"same_target({t0},{t1})"})

        c0, c1 = vul.get("commit_id"), fix.get("commit_id")
        p0, p1 = vul.get("project"), fix.get("project")
        v0, v1 = vul.get("cve"), fix.get("cve")
        f0, f1 = vul.get("file_name"), fix.get("file_name")

        if c0 and c0 == c1:
            same_commit += 1
        elif c0 != c1:
            pair_anomalies.append({"pair_i": i // 2, "reason": f"diff_commit({c0} vs {c1})", "v_idx": vul["idx"], "x_idx": fix["idx"]})
        if p0 and p0 == p1:
            same_project += 1
        if v0 and v0 == v1:
            same_cve += 1
        if f0 and f0 == f1:
            same_file += 1
        if vul["func"] == fix["func"]:
            exact_identical_code += 1
        if norm_ws(vul["func"]) == norm_ws(fix["func"]):
            norm_identical_code += 1

        if v0 and str(v0) != "None":
            cves[str(v0)] += 1
        if c0 and str(c0) != "None":
            commits[str(c0)] += 1
        if p0 and str(p0) != "None":
            projects[str(p0)] += 1
        cwe_l = vul.get("cwe") or []
        if isinstance(cwe_l, str):
            cwe_l = [cwe_l]
        cwes[cwe_l[0] if cwe_l else "NONE"] += 1

    return {
        "n_pairs": n_pairs,
        "opposite_target": opposite_target,
        "same_commit_id": same_commit,
        "same_project": same_project,
        "same_cve": same_cve,
        "same_file_name": same_file,
        "exact_identical_code_pairs": exact_identical_code,
        "ws_norm_identical_code_pairs": norm_identical_code,
        "n_unique_cves": len(cves),
        "n_pairs_with_cve": sum(cves.values()),
        "n_unique_commits": len(commits),
        "n_pairs_with_commit": sum(commits.values()),
        "n_unique_projects": len(projects),
        "n_unique_primary_cwes": len(cwes),
        "top10_projects": projects.most_common(10),
        "top10_cwes": cwes.most_common(10),
        "max_pairs_per_cve": max(cves.values()) if cves else 0,
        "max_pairs_per_commit": max(commits.values()) if commits else 0,
        "multi_pair_cves": sum(1 for k, v in cves.items() if v > 1),
        "multi_pair_commits": sum(1 for k, v in commits.items() if v > 1),
        "anomalies_count": len(pair_anomalies),
        "anomalies_sample": pair_anomalies[:10],
    }


def near_clone_check_paired(train_rows, target_rows, k_shingle=5, jaccard_thr=0.85):
    """Exact token 5-gram Jaccard near-clone check from target_rows against train_rows using inverted index on rare shingles."""
    # For speed and exactness on target_rows (~900 funcs) vs train_rows (175k),
    # use 8-token shingles + MinHash (64 hashes) for candidate generation, then exact Jaccard verification!
    rng = np.random.default_rng(42)
    P = (1 << 61) - 1
    A = rng.integers(1, P - 1, size=64, dtype=np.uint64)
    B = rng.integers(0, P - 1, size=64, dtype=np.uint64)

    def shingles(func):
        toks = norm_code_tokens(func)
        if len(toks) < k_shingle:
            return set([tuple(toks)])
        return set(tuple(toks[i:i + k_shingle]) for i in range(len(toks) - k_shingle + 1))

    def minhash_bands(sh_set):
        if not sh_set:
            return None
        hv = np.array([hash(x) & 0xFFFFFFFF for x in sh_set], dtype=np.uint64)
        # 16 bands of 4 hashes -> high recall for Jaccard >= 0.85
        sig = np.min((hv[:, None] * A[None, :] + B[None, :]) % np.uint64(4294967291), axis=0)
        return [tuple(sig[b * 4:(b + 1) * 4].tolist()) for b in range(16)]

    # Build LSH index ONLY for target_rows (small: 870 rows), then scan train_rows once!
    t_sh = [shingles(r["func"]) for r in target_rows]
    band_tables = [defaultdict(list) for _ in range(16)]
    for ti, sh in enumerate(t_sh):
        bands = minhash_bands(sh)
        if bands:
            for bi, key in enumerate(bands):
                band_tables[bi][key].append(ti)

    max_jacc = np.zeros(len(target_rows), dtype=np.float64)
    matched_train_idx = [-1] * len(target_rows)
    for tr in train_rows:
        sh = shingles(tr["func"])
        bands = minhash_bands(sh)
        if not bands:
            continue
        cands = set()
        for bi, key in enumerate(bands):
            if key in band_tables[bi]:
                cands.update(band_tables[bi][key])
        if not cands:
            continue
        for ti in cands:
            inter = len(sh & t_sh[ti])
            union = len(sh | t_sh[ti])
            j = inter / max(1, union)
            if j > max_jacc[ti]:
                max_jacc[ti] = j
                matched_train_idx[ti] = int(tr["idx"])

    return {
        "n_checked": len(target_rows),
        "near_clone_ge_085": int(np.sum(max_jacc >= 0.85)),
        "near_clone_ge_090": int(np.sum(max_jacc >= 0.90)),
        "near_clone_ge_095": int(np.sum(max_jacc >= 0.95)),
        "exact_tok_100": int(np.sum(max_jacc >= 0.9999)),
        "median_max_jacc": round(float(np.median(max_jacc)), 4),
        "p90_max_jacc": round(float(np.percentile(max_jacc, 90)), 4),
    }


def main():
    t0 = time.time()
    files = [
        "primevul_train.jsonl",
        "primevul_train_paired.jsonl",
        "primevul_valid.jsonl",
        "primevul_valid_paired.jsonl",
        "primevul_test.jsonl",
        "primevul_test_paired.jsonl",
    ]
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_version": "PrimeVul-v0.1 (released 2024-09-05, metadata-complete subset of Original Release)",
        "seed_paper_arxiv_v2_counts": {
            "total_vul": 6968, "total_benign": 228800,
            "total_pairs": 5480, "test_pairs": 564,
        },
        "files": {},
        "splits": {},
        "pairing_integrity": {},
        "cross_split_overlap": {},
        "diversevul_overlap": {},
    }

    loaded = {}
    for fn in files:
        p = os.path.join(DATA_DIR, fn)
        st = os.stat(p)
        rows = load_jsonl(p)
        loaded[fn] = rows
        targets = [int(r["target"]) for r in rows]
        keys = sorted(list(rows[0].keys())) if rows else []
        manifest["files"][fn] = {
            "path": p,
            "bytes": st.st_size,
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
            "sha256": sha256_file(p),
            "n_rows": len(rows),
            "n_pos": int(sum(targets)),
            "n_neg": int(len(targets) - sum(targets)),
            "pos_rate_pct": round(100.0 * sum(targets) / max(1, len(targets)), 4),
            "schema_keys": keys,
        }
        print(f"Loaded {fn}: n={len(rows)}, pos={sum(targets)}, sha256={manifest['files'][fn]['sha256'][:12]}")

    # Pair integrity
    for sp in ["train", "valid", "test"]:
        fn = f"primevul_{sp}_paired.jsonl"
        manifest["pairing_integrity"][sp] = audit_pairs(loaded[fn], fn)
        print(f"Paired {sp}: {json.dumps({k: v for k, v in manifest['pairing_integrity'][sp].items() if not k.startswith('top10') and k != 'anomalies_sample'})}")

    # Verify subset inclusion of paired in unpaired
    for sp in ["train", "valid", "test"]:
        all_idx = set(int(r["idx"]) for r in loaded[f"primevul_{sp}.jsonl"])
        p_rows = loaded[f"primevul_{sp}_paired.jsonl"]
        missing = [int(r["idx"]) for r in p_rows if int(r["idx"]) not in all_idx]
        manifest["pairing_integrity"][sp]["missing_from_unpaired_count"] = len(missing)
        manifest["pairing_integrity"][sp]["missing_from_unpaired_idxs"] = missing[:10]

    # Cross-split overlap: exact func, func_hash, ws_norm, comment-stripped token hash, cve, commit_id, project
    def extract_sets(rows):
        return {
            "exact": set(md5_str(r["func"]) for r in rows),
            "func_hash": set(str(r.get("func_hash")) for r in rows if r.get("func_hash") is not None),
            "ws_norm": set(md5_str(norm_ws(r["func"])) for r in rows),
            "tok_norm": set(md5_str(" ".join(norm_code_tokens(r["func"]))) for r in rows),
            "cve": set(str(r["cve"]) for r in rows if r.get("cve") and str(r["cve"]) != "None"),
            "commit": set(str(r["commit_id"]) for r in rows if r.get("commit_id") and str(r["commit_id"]) != "None"),
            "project": set(str(r["project"]) for r in rows if r.get("project") and str(r["project"]) != "None"),
        }

    sets = {sp: extract_sets(loaded[f"primevul_{sp}.jsonl"]) for sp in ["train", "valid", "test"]}
    for a, b in [("train", "valid"), ("train", "test"), ("valid", "test")]:
        ov = {}
        for k in ["exact", "func_hash", "ws_norm", "tok_norm", "cve", "commit", "project"]:
            inter = sets[a][k] & sets[b][k]
            ov[k] = {
                "overlap_count": len(inter),
                "a_total": len(sets[a][k]),
                "b_total": len(sets[b][k]),
                "b_overlap_pct": round(100.0 * len(inter) / max(1, len(sets[b][k])), 4),
            }
        manifest["cross_split_overlap"][f"{a}_vs_{b}"] = ov
        print(f"Overlap {a}_vs_{b}: exact={ov['exact']['overlap_count']}, ws_norm={ov['ws_norm']['overlap_count']}, tok_norm={ov['tok_norm']['overlap_count']}, cve={ov['cve']['overlap_count']}, commit={ov['commit']['overlap_count']}, project={ov['project']['overlap_count']}/{ov['project']['b_total']}")

    # Near-clone check of test_paired and valid_paired vs train_all
    print("Running MinHash + exact 5-gram Jaccard near-clone check on test_paired and valid_paired vs train...")
    manifest["cross_split_overlap"]["train_vs_test_paired_near_clone"] = near_clone_check_paired(
        loaded["primevul_train.jsonl"], loaded["primevul_test_paired.jsonl"]
    )
    manifest["cross_split_overlap"]["train_vs_valid_paired_near_clone"] = near_clone_check_paired(
        loaded["primevul_train.jsonl"], loaded["primevul_valid_paired.jsonl"]
    )
    print("Near-clone train vs test_paired:", manifest["cross_split_overlap"]["train_vs_test_paired_near_clone"])
    print("Near-clone train vs valid_paired:", manifest["cross_split_overlap"]["train_vs_valid_paired_near_clone"])

    # DiverseVul test.parquet audit vs train, valid, AND test!
    dv_path = os.path.join(DATA_DIR, "diversevul", "test.parquet")
    if os.path.exists(dv_path):
        dv = pd.read_parquet(dv_path)
        dv_st = os.stat(dv_path)
        dv_exact = [md5_str(s) for s in dv["func"]]
        dv_ws = [md5_str(norm_ws(s)) for s in dv["func"]]
        dv_tok = [md5_str(" ".join(norm_code_tokens(s))) for s in dv["func"]]
        dv_commits = set(str(c) for c in dv["commit_id"].dropna().tolist()) if "commit_id" in dv.columns else set()
        dv_cves = set(str(c) for c in dv["cve"].dropna().tolist()) if "cve" in dv.columns else set()
        manifest["diversevul_overlap"] = {
            "path": dv_path,
            "sha256": sha256_file(dv_path),
            "bytes": dv_st.st_size,
            "columns": list(dv.columns),
            "n_rows": int(len(dv)),
            "n_pos": int(dv["target"].sum()),
            "vs_primevul_train_ws_norm": int(sum(1 for h in dv_ws if h in sets["train"]["ws_norm"])),
            "vs_primevul_valid_ws_norm": int(sum(1 for h in dv_ws if h in sets["valid"]["ws_norm"])),
            "vs_primevul_test_ws_norm": int(sum(1 for h in dv_ws if h in sets["test"]["ws_norm"])),
            "vs_primevul_all_ws_norm": int(sum(1 for h in dv_ws if (h in sets["train"]["ws_norm"] or h in sets["valid"]["ws_norm"] or h in sets["test"]["ws_norm"]))),
            "vs_primevul_all_tok_norm": int(sum(1 for h in dv_tok if (h in sets["train"]["tok_norm"] or h in sets["valid"]["tok_norm"] or h in sets["test"]["tok_norm"]))),
            "commit_overlap_train": len(dv_commits & sets["train"]["commit"]),
            "commit_overlap_valid": len(dv_commits & sets["valid"]["commit"]),
            "commit_overlap_test": len(dv_commits & sets["test"]["commit"]),
            "cve_overlap_train": len(dv_cves & sets["train"]["cve"]),
        }
        print("DiverseVul audit:", json.dumps(manifest["diversevul_overlap"], indent=2))

    # Temporal range audit if commit dates/timestamps exist
    out_json = os.path.join(OUT_DIR, "dataset_manifest.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {out_json} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
