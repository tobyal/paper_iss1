"""Unit tests for E0.2 (exact window alignment & untruncated diff) and E0.3 (unified metrics)."""
import sys
import os
import unittest
import numpy as np

sys.path.insert(0, "/mnt/sda/ubuntu/lkx/papers/paper_pvl/src")
from unified_metrics import (
    slice_windows_exact,
    aggregate_window_token_scores,
    compute_untruncated_diff_spans,
    find_best_f1_threshold_exact,
    eval_paired_unified,
    eval_unpaired_unified,
)
from train_exp import slice_windows as train_slice_windows


class TestWindowAlignment(unittest.TestCase):
    def test_matches_train_slice_windows_all_edge_cases(self):
        cases = [
            (0, 1024, 768, 5),      # empty
            (50, 1024, 768, 5),     # short
            (1022, 1024, 768, 5),   # exact boundary
            (1023, 1024, 768, 5),   # boundary + 1
            (1500, 1024, 768, 5),   # classic bug case: [0, 768] NOT [0, 478]!
            (2500, 1024, 768, 5),   # 3 overlapping windows
            (5000, 1024, 768, 5),   # exceeds max_windows=5
            (1500, 512, 384, 6),    # GraphCodeBERT config
            (1500, 512, 384, 1),    # single window cap
        ]
        for L, wl, st, mw in cases:
            seq = np.arange(10, 10 + L, dtype=np.int32)
            w_exact = slice_windows_exact(seq, wl, st, mw, 0, 2)
            w_train = train_slice_windows(seq, wl, st, mw, 0, 2)
            self.assertEqual(w_exact, w_train, f"Mismatch on {(L, wl, st, mw)}")

    def test_exact_token_score_recovery_on_1500_case(self):
        # Assign each token its exact original position as its score; verify 0.0 reconstruction error!
        L, wl, st, mw = 1500, 1024, 768, 5
        seq = np.arange(L, dtype=np.int32)
        ws = slice_windows_exact(seq, wl, st, mw, -1, -2)
        self.assertEqual([w[1] for w in ws], [0, 768])
        self.assertEqual([w[2] for w in ws], [1022, 732])
        W = len(ws)
        win_scores = np.zeros((W, wl), dtype=np.float64)
        for wi, (w_ids, start, clen) in enumerate(ws):
            win_scores[wi, 1 : 1 + clen] = np.arange(start, start + clen, dtype=np.float64)
        avg, cov, cov_len = aggregate_window_token_scores(win_scores, [(w[1], w[2]) for w in ws], L)
        self.assertEqual(cov_len, 1500)
        self.assertTrue(np.all(cov))
        np.testing.assert_allclose(avg, np.arange(1500, dtype=np.float64), atol=1e-12)

    def test_max_windows_cap_coverage(self):
        L, wl, st, mw = 5000, 1024, 768, 5
        seq = np.arange(L, dtype=np.int32)
        ws = slice_windows_exact(seq, wl, st, mw, -1, -2)
        self.assertEqual(len(ws), 5)
        expected_cov = 4 * 768 + 1022  # 4094
        win_scores = np.zeros((5, wl), dtype=np.float64)
        for wi, (_, start, clen) in enumerate(ws):
            win_scores[wi, 1 : 1 + clen] = np.arange(start, start + clen, dtype=np.float64)
        avg, cov, cov_len = aggregate_window_token_scores(win_scores, [(w[1], w[2]) for w in ws], L)
        self.assertEqual(cov_len, expected_cov)
        self.assertEqual(int(cov.sum()), expected_cov)
        np.testing.assert_allclose(avg, np.arange(expected_cov, dtype=np.float64), atol=1e-12)

    def test_untruncated_diff_avoids_tail_shift_artifact(self):
        # Insert 5 tokens at position 100 in a 4500-token function; truncation at 4096 before diff would invent false diff at tail!
        base = list(range(4500))
        fixed = base[:100] + [99991, 99992, 99993, 99994, 99995] + base[100:]
        v_del, v_ins, x_add = compute_untruncated_diff_spans(base, fixed, ins_half_width=6)
        self.assertEqual(v_del, [])
        self.assertEqual(x_add, [(100, 105)])
        self.assertEqual(v_ins, [(94, 106)])


class TestUnifiedMetrics(unittest.TestCase):
    def test_duplicate_score_f1_search(self):
        # Tied scores: 4 samples all with prob=0.8 (1 pos, 3 neg) and 2 samples with prob=0.2 (0 pos, 2 neg).
        # Old buggy cumsum would pick index 0 inside the tied 0.8 block (claiming F1=1.0!),
        # whereas exact search must treat all four 0.8 samples together (TP=1, FP=3, FN=0 -> F1=0.4).
        probs = np.array([0.8, 0.8, 0.8, 0.8, 0.2, 0.2])
        labels = np.array([1, 0, 0, 0, 0, 0])
        thr, f1_pct = find_best_f1_threshold_exact(probs, labels)
        self.assertAlmostEqual(thr, 0.8)
        self.assertAlmostEqual(f1_pct, 40.0, places=4)

    def test_paired_youden_j_identity_and_ties(self):
        v = np.array([1.0, -1.0, 0.5, 0.5, 0.2])
        x = np.array([-1.0, 1.0, 0.5, 0.8, -0.2])
        res = eval_paired_unified(v, x, frozen_thr_pair=0.5)
        # Pair 0: P-C (v>0, x<0), Pair 1: P-R (v<0, x>0), Pair 2: P-V (tie), Pair 3: P-V (rev), Pair 4: P-C
        self.assertAlmostEqual(res["P-Rank"], 40.0)
        self.assertAlmostEqual(res["P-RevRank"], 40.0)
        self.assertAlmostEqual(res["P-Tie"], 20.0)
        self.assertAlmostEqual(res["P-RankHalf"], 50.0)
        self.assertAlmostEqual(res["at_0.5"]["P-C"], 40.0)
        self.assertAlmostEqual(res["at_0.5"]["P-R"], 20.0)
        self.assertAlmostEqual(res["at_0.5"]["P-Net_YoudenJ"], 20.0)
        # Verify Youden's J identity: TPR - FPR == (P-C + P-V) - (P-R + P-V) == P-C - P-R
        tpr = (res["at_0.5"]["P-C"] + res["at_0.5"]["P-V"])
        fpr = (res["at_0.5"]["P-R"] + res["at_0.5"]["P-V"])
        self.assertAlmostEqual(tpr - fpr, res["at_0.5"]["P-Net_YoudenJ"])


if __name__ == "__main__":
    unittest.main()
