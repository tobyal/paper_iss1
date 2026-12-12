"""
CAS-DE: Causal Attack-Surface Gated Dual-Evidence Fusion (Zero-Leakage, 4-Scalar Analytic Gate).
Fits strictly 4 interpretable scalar parameters (tau_gate, scale_s, alpha, bias_b) on VALID ONLY,
then evaluates frozen on TEST ONLY when --eval_test is passed.
  z_total(f) = z_surf(f) + sigmoid((z_surf(f) - tau_gate) / s) * alpha * z_causal(f) + b
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_harness import evaluate_predictions, format_summary


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def fuse_scores(surf_map, causal_map, tau_gate, scale_s, alpha, bias_b, c_mean=0.0, c_std=1.0):
    out = {}
    for k, zs in surf_map.items():
        zc = (causal_map[k] - c_mean) / max(1e-6, c_std)
        g = float(sigmoid((zs - tau_gate) / max(1e-3, scale_s)))
        out[k] = float(zs + g * alpha * zc + bias_b)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surf_npz", required=True)
    ap.add_argument("--causal_npz", required=True)
    ap.add_argument("--eval_test", action="store_true")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    s_d = np.load(args.surf_npz)
    c_d = np.load(args.causal_npz)
    s_val = {int(k): float(v) for k, v in zip(s_d["valid_idx"], s_d["valid_logit"])}
    c_val = {int(k): float(v) for k, v in zip(c_d["valid_idx"], c_d["valid_logit"])}

    c_vals = np.array([c_val[k] for k in s_val], dtype=np.float64)
    c_mean, c_std = float(c_vals.mean()), float(c_vals.std())

    s_vals = np.array(list(s_val.values()), dtype=np.float64)
    print("SURF alone:  ", format_summary(evaluate_predictions(s_val, split="valid")))
    print("CAUSAL alone:", format_summary(evaluate_predictions(c_val, split="valid")))

    # Clean coarse-to-fine grid strictly on VALID for (tau_gate, scale_s, alpha) — ranking metrics are bias-invariant!
    tau_quantiles = [0.0, 0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97]
    tau_cands = [-100.0] + [float(np.quantile(s_vals, q)) for q in tau_quantiles[1:]]
    best_obj = -1e9
    best_params = None
    best_ev = None

    for tau in tau_cands:
        for s in [0.5, 1.0, 2.0]:
            for alpha in [0.25, 0.5, 0.8, 1.2, 1.6, 2.2, 3.0, 4.0]:
                fused = fuse_scores(s_val, c_val, tau, s, alpha, 0.0, c_mean, c_std)
                ev = evaluate_predictions(fused, split="valid")
                u, p = ev["unpaired"], ev["paired"]
                # Balanced multi-axis objective on VALID: crush VD-S, boost PR-AUC & F1, rocket P-Rank & P-C!
                obj = (100.0 - u["VD-S"]) * 1.2 + u["PR-AUC"] * 1.0 + u["pAUC@0.5%"] * 1.0 + p["P-C@cal"] * 0.8 + (p["P-Rank"] - 50.0) * 0.6
                if obj > best_obj:
                    best_obj = obj
                    best_params = (tau, s, alpha)
                    best_ev = ev

    tau, s, alpha = best_params
    # Choose single scalar bias_b strictly on VALID to maximize joint F1@0.5 + P-C@0.5 (without changing rankings!)
    raw_fused = fuse_scores(s_val, c_val, tau, s, alpha, 0.0, c_mean, c_std)
    # Test bias shifts corresponding to F1@cal threshold and nearby thresholds
    f_arr = np.array(list(raw_fused.values()))
    best_b = 0.0
    best_b_score = -1e9
    for q in np.linspace(0.90, 0.992, 30):
        thr = float(np.quantile(f_arr, q))
        shifted = {k: v - thr for k, v in raw_fused.items()}
        ev_b = evaluate_predictions(shifted, split="valid")
        sc = ev_b["unpaired"]["F1@0.5"] * 1.0 + ev_b["paired"]["P-C@0.5"] * 1.5 - ev_b["paired"]["P-R@0.5"] * 1.5
        if sc > best_b_score:
            best_b_score = sc
            best_b = -thr
            best_ev = ev_b

    print(f"\nBEST VALID GATE PARAMS: tau={tau:.3f}, s={s:.2f}, alpha={alpha:.2f}, bias={best_b:.3f}")
    print("FUSED VALID: ", format_summary(best_ev))

    res = {
        "params": {"tau_gate": tau, "scale_s": s, "alpha": alpha, "bias_b": best_b, "c_mean": c_mean, "c_std": c_std},
        "valid": best_ev,
    }
    if args.eval_test:
        s_te = {int(k): float(v) for k, v in zip(s_d["test_idx"], s_d["test_logit"])}
        c_te = {int(k): float(v) for k, v in zip(c_d["test_idx"], c_d["test_logit"])}
        fused_te = fuse_scores(s_te, c_te, tau, s, alpha, best_b, c_mean, c_std)
        te_ev = evaluate_predictions(fused_te, split="test", cal_thresholds=best_ev["cal_thresholds"])
        print("FUSED TEST:  ", format_summary(te_ev))
        res["test"] = te_ev

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
