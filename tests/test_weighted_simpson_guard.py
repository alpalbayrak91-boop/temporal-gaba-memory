# SPDX-License-Identifier: MIT
"""Unit and property-based tests for Weighted Law of Total Covariance & Simpson Guard."""

from __future__ import annotations

from contextlib import redirect_stdout
from fractions import Fraction
import io
import json
from pathlib import Path
import random
import re
import unittest

from temporal_gaba_memory import (
    IncumbentCandidate,
    SimpsonAuditReport,
    StratumIncumbentSelection,
    WeightedObs,
    audit_stratified_memory_pool,
    center_weighted_groups,
    decompose_weighted_groups,
    matlach_weighted_3group_witness,
    select_simpson_safe_incumbent_stratum,
    zero_within_pure_composition_witness,
)
from temporal_gaba_memory.cli import main as cli_main


REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_FILE = REPO_ROOT / "formal" / "Konu10GeneralWeightedSimpsonCovDecomp.lean"


class TestWeightedSimpsonGuard(unittest.TestCase):
    def test_matlach_3group_lean_parity_witness(self) -> None:
        rep = matlach_weighted_3group_witness()
        self.assertIsInstance(rep, SimpsonAuditReport)
        self.assertEqual(rep.group_count, 3)
        self.assertEqual(rep.observation_count, 9)
        self.assertEqual(rep.total_weight, Fraction(21, 8))
        self.assertEqual(rep.per_group_sxy, (Fraction(29, 11), Fraction(2, 5), Fraction(46, 45)))
        self.assertTrue(all(v > 0 for v in rep.per_group_sxy))
        self.assertEqual(rep.sxy_within, Fraction(2009, 495))
        self.assertEqual(rep.sxy_between, Fraction(-173552, 3465))
        self.assertEqual(rep.sxy_total, Fraction(-1611, 35))
        self.assertEqual(rep.between_share, Fraction(173552, 159489))
        self.assertGreater(rep.between_share, Fraction(1, 1))
        self.assertTrue(rep.simpson_reversal_neg_pooled)
        self.assertFalse(rep.simpson_reversal_pos_pooled)
        self.assertTrue(rep.stratum_confounding_alert)

    def test_zero_within_pure_composition_witness(self) -> None:
        rep = zero_within_pure_composition_witness()
        self.assertEqual(rep.sxy_within, Fraction(0, 1))
        self.assertEqual(rep.sxy_total, rep.sxy_between)
        self.assertLess(rep.sxy_total, Fraction(0, 1))
        self.assertEqual(rep.between_share, Fraction(1, 1))
        self.assertTrue(rep.simpson_reversal_neg_pooled)
        self.assertTrue(rep.stratum_confounding_alert)

    def test_stratified_memory_pool_reversal_and_control(self) -> None:
        reversed_pool = {
            "branch_hot_recent": [
                (0.95, 0.20, 0.80),
                (0.90, 0.30, 0.85),
                (0.85, 0.40, 0.92),
            ],
            "branch_cold_archive": [
                (0.50, 0.70, 0.20),
                (0.45, 0.80, 0.25),
                (0.40, 0.90, 0.32),
            ],
        }
        rep_rev = audit_stratified_memory_pool(reversed_pool)
        self.assertTrue(all(v > 0 for v in rep_rev.per_group_sxy))
        self.assertGreater(rep_rev.cov_within, 0)
        self.assertLess(rep_rev.cov_total, 0)
        self.assertTrue(rep_rev.simpson_reversal_neg_pooled)
        self.assertTrue(rep_rev.stratum_confounding_alert)
        self.assertIsNotNone(rep_rev.between_share)
        self.assertGreater(rep_rev.between_share, Fraction(1, 1))

        aligned_pool = {
            "branch_a": [(1.0, 0.10, 0.20), (1.0, 0.20, 0.35)],
            "branch_b": [(1.0, 0.70, 0.80), (1.0, 0.85, 0.95)],
        }
        rep_ok = audit_stratified_memory_pool(aligned_pool)
        self.assertGreater(rep_ok.cov_within, 0)
        self.assertGreater(rep_ok.cov_total, 0)
        self.assertFalse(rep_ok.stratum_confounding_alert)

    def test_incumbent_as_ingredient_stratum_deconfounding(self) -> None:
        candidates = [
            IncumbentCandidate("easy_clone_1", "easy_branch", Fraction(9, 10), Fraction(1, 10), Fraction(90, 100)),
            IncumbentCandidate("easy_clone_2", "easy_branch", Fraction(9, 10), Fraction(2, 10), Fraction(92, 100)),
            IncumbentCandidate("hard_base", "frontier_branch", Fraction(9, 10), Fraction(6, 10), Fraction(30, 100)),
            IncumbentCandidate("hard_breakthrough", "frontier_branch", Fraction(9, 10), Fraction(9, 10), Fraction(58, 100)),
        ]
        sel = select_simpson_safe_incumbent_stratum(candidates, vendi_bonus_lambda=Fraction(1, 5))
        self.assertIsInstance(sel, StratumIncumbentSelection)
        self.assertTrue(sel.audit_report.simpson_reversal_neg_pooled)
        self.assertEqual(sel.pooled_top_id, "easy_clone_2")
        self.assertEqual(sel.deconfounded_top_id, "hard_breakthrough")
        self.assertTrue(sel.selection_changed)

    def test_exact_rational_property_based_1000_trials(self) -> None:
        rng = random.Random(20261201)
        neg_hits = 0
        pos_hits = 0
        for _ in range(1000):
            k = rng.randint(2, 5)
            groups = []
            for _g in range(k):
                nk = rng.randint(1, 5)
                grp = [
                    WeightedObs(
                        w=Fraction(rng.randint(1, 10), rng.randint(1, 5)),
                        x=Fraction(rng.randint(-20, 20), 1),
                        y=Fraction(rng.randint(-20, 20), 1),
                    )
                    for _i in range(nk)
                ]
                groups.append(grp)
            rep = decompose_weighted_groups(groups)
            self.assertEqual(rep.cov_total, rep.cov_between + rep.cov_within)
            self.assertEqual(rep.var_total, rep.var_between + rep.var_within)
            if rep.simpson_reversal_neg_pooled:
                neg_hits += 1
            if rep.simpson_reversal_pos_pooled:
                pos_hits += 1
        self.assertGreater(neg_hits, 20)
        self.assertGreater(pos_hits, 20)

    def test_fail_closed_guards(self) -> None:
        for bad in ([], [[]], [[(0, 1, 2)]], [[(-1, 1, 2)]], [[(float("nan"), 1.0, 2.0)]]):
            with self.assertRaises(ValueError):
                decompose_weighted_groups(bad)
        with self.assertRaises(TypeError):
            decompose_weighted_groups([[(True, 1, 2)]])
        with self.assertRaises(ValueError):
            audit_stratified_memory_pool({})
        with self.assertRaises(ValueError):
            select_simpson_safe_incumbent_stratum([])

    def test_cli_simpson_audit_subcommand(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["simpson-audit"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["matlach_weighted_3group"]["simpson_reversal_neg_pooled"])
        self.assertEqual(payload["matlach_weighted_3group"]["between_share"], "173552/159489")
        self.assertEqual(payload["zero_within_pure_composition"]["between_share"], "1")

    def test_lean_companion_file_structure(self) -> None:
        self.assertTrue(LEAN_FILE.is_file(), f"Missing Lean proof artifact: {LEAN_FILE}")
        src = LEAN_FILE.read_text(encoding="utf-8")
        uncommented = re.sub(r"/-[\s\S]*?-/", "", src)
        uncommented = re.sub(r"--.*", "", uncommented)
        self.assertIsNone(re.search(r"\bsorry\b", uncommented))
        self.assertIsNone(re.search(r"\badmit\b", uncommented))
        self.assertIsNone(re.search(r"\baxiom\b", uncommented))
        self.assertIsNone(re.search(r"\bdecide\b", uncommented))
        expected_theorems = [
            "group_centered_sxy_eq",
            "total_centered_sxy_eq",
            "between_centered_sxy_eq",
            "sxy_total_eq_between_plus_within",
            "cov_total_eq_between_plus_within",
            "var_total_eq_between_plus_within",
            "simpson_sign_reversal_iff",
            "simpson_necessary_negative_between",
            "simpson_between_share_ge_one",
            "simpson_between_share_gt_one",
            "ols_slope_convex_decomposition",
            "simpson_slope_reversal_iff",
            "matlach_weighted_3group_simpson_witness",
            "zero_within_pure_composition_witness",
            "simpson_pos_sign_reversal_iff",
            "simpson_necessary_positive_between",
            "simpson_pos_between_share_ge_one",
            "simpson_pos_between_share_gt_one",
            "centerPart_zero_centroids",
            "centerPart_covBetween_eq_zero",
            "centerPart_covTotal_eq_covWithin",
            "centerPart_simpson_impossible",
        ]
        for thm in expected_theorems:
            self.assertIn(f"theorem {thm}", src)



    def test_weighted_obs_and_float_scale_fail_closed_hardening(self) -> None:
        with self.assertRaises(TypeError):
            decompose_weighted_groups([[WeightedObs(True, 1, 2), WeightedObs(1, 2, 4)]])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            decompose_weighted_groups([[WeightedObs(float("nan"), 1.0, 2.0)]])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decompose_weighted_groups([[(1.0, 1.0, 2.0)]], float_scale=True)  # type: ignore[arg-type]
        rep_float = decompose_weighted_groups([[WeightedObs(0.1, 0.2, 0.3), WeightedObs(0.2, 0.4, 0.7)]])  # type: ignore[arg-type]
        self.assertIsInstance(rep_float.total_weight, Fraction)
        self.assertEqual(rep_float.total_weight, Fraction(3, 10))

    def test_positive_pooled_simpson_reversal_symmetry(self) -> None:
        groups = [
            [(Fraction(1, 1), 1, -20), (Fraction(1, 2), 2, -22), (Fraction(1, 3), 3, -25)],
            [(Fraction(1, 4), 4, -10), (Fraction(1, 6), 6, -12)],
            [(Fraction(1, 8), 8, -4), (Fraction(1, 10), 10, -5), (Fraction(1, 12), 12, -6), (Fraction(1, 15), 15, -7)],
        ]
        rep = decompose_weighted_groups(groups)
        self.assertTrue(all(v < 0 for v in rep.per_group_sxy))
        self.assertLess(rep.cov_within, 0)
        self.assertGreater(rep.cov_total, 0)
        self.assertGreater(rep.cov_between, rep.cov_total)
        self.assertIsNotNone(rep.between_share)
        self.assertGreater(rep.between_share, Fraction(1, 1))
        self.assertTrue(rep.simpson_reversal_pos_pooled)
        self.assertFalse(rep.simpson_reversal_neg_pooled)
        self.assertTrue(rep.stratum_confounding_alert)

    def test_stratum_centering_annihilates_between_cov_and_simpson(self) -> None:
        raw = [
            [(Fraction(1, 1), 1, 20), (Fraction(1, 2), 2, 22), (Fraction(1, 3), 3, 25)],
            [(Fraction(1, 4), 4, 10), (Fraction(1, 6), 6, 12)],
            [(Fraction(1, 8), 8, 4), (Fraction(1, 10), 10, 5), (Fraction(1, 12), 12, 6), (Fraction(1, 15), 15, 7)],
        ]
        orig = decompose_weighted_groups(raw)
        centered = center_weighted_groups(raw)
        rep = decompose_weighted_groups(centered)
        self.assertEqual(rep.total_weight, orig.total_weight)
        self.assertEqual(rep.mean_x, Fraction(0, 1))
        self.assertEqual(rep.mean_y, Fraction(0, 1))
        self.assertEqual(rep.sxy_between, Fraction(0, 1))
        self.assertEqual(rep.cov_between, Fraction(0, 1))
        self.assertEqual(rep.cov_within, orig.cov_within)
        self.assertEqual(rep.cov_total, orig.cov_within)
        self.assertFalse(rep.simpson_reversal_neg_pooled)
        self.assertFalse(rep.simpson_reversal_pos_pooled)
        self.assertFalse(rep.stratum_confounding_alert)


if __name__ == "__main__":
    unittest.main()
