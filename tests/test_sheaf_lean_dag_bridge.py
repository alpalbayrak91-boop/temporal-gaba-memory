"""Unit tests for Cellular Sheaf H^1 to Multi-Agent Lean 4 Spec-Drift DAG Bridge."""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import unittest

from temporal_gaba_memory.sheaf_lean_dag_bridge import (
    LeanSpecDagEdge,
    LeanSpecDagNode,
    SheafLeanDagBridgeAuditor,
    build_canonical_counterexample_suite,
    enumerate_strict_dag_paradox_spectrum,
    run_bridge_cli_verifier,
    verify_exact_rational_hodge_1d,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSheafLeanDagBridge(unittest.TestCase):
    def test_01_exhaustive_strict_dag_paradox_spectrum_n1_to_n5(self) -> None:
        rows = enumerate_strict_dag_paradox_spectrum(5)
        self.assertEqual([r.total_strict_dags for r in rows], [1, 2, 8, 64, 1024])
        self.assertEqual([r.forest_skeleton_dags for r in rows], [1, 2, 7, 38, 291])
        self.assertEqual([r.cyclic_skeleton_dags for r in rows], [0, 0, 1, 26, 733])
        self.assertEqual([r.triangle_free_cyclic_dags for r in rows], [0, 0, 0, 3, 97])
        self.assertEqual([r.min_paradox_edges for r in rows], [None, None, 3, 3, 3])

    def test_02_controls_tree_and_clean_diamond_pass_without_false_positive(self) -> None:
        suite = build_canonical_counterexample_suite()
        c1 = suite["controls"]["c1_tree_chain_n3"]
        c2 = suite["controls"]["c2_clean_diamond_n4"]
        self.assertEqual(c1["verdict"], "ACCEPT")
        self.assertEqual(c1["undirected_betti1"], 0)
        self.assertFalse(c1["has_local_to_global_paradox"])
        self.assertEqual(c2["verdict"], "ACCEPT")
        self.assertEqual(c2["undirected_betti1"], 1)
        self.assertEqual(c2["dim_h1"], 2)
        self.assertAlmostEqual(c2["global_h1_obstruction_norm"], 0.0, places=9)
        self.assertFalse(c2["has_local_to_global_paradox"])

    def test_03_minimal_n3_m3_witness_w3_paradox_and_exact_hodge(self) -> None:
        suite = build_canonical_counterexample_suite()
        w3 = suite["witnesses"]["w3_minimal_transitive_dag"]
        self.assertTrue(w3["is_strict_dag"])
        self.assertTrue(w3["postulate_union_only_accepts"])
        self.assertTrue(w3["all_edges_pairwise_consistent"])
        self.assertTrue(w3["has_local_to_global_paradox"])
        self.assertEqual(w3["verdict"], "REJECT")
        self.assertEqual(w3["primary_code"], "REJECT_SHEAF_COHOMOLOGY_H1_DRIFT")
        self.assertEqual(w3["gate_score_bps"], -22000)
        self.assertEqual(w3["dim_h0"], 1)
        self.assertEqual(w3["dim_h1"], 1)
        self.assertAlmostEqual(w3["global_h1_obstruction_energy"], 1.0 / 3.0, places=8)
        self.assertTrue(w3["cut_restores_global_consistency"])

        hodge = verify_exact_rational_hodge_1d(3, [(0, 1), (1, 2), (0, 2)], [1, 1, 1])
        self.assertEqual(hodge["harmonic_vec"], [Fraction(1, 3), Fraction(1, 3), Fraction(-1, 3)])
        self.assertEqual(hodge["exact_energy"], Fraction(8, 3))
        self.assertEqual(hodge["harmonic_energy"], Fraction(1, 3))
        self.assertTrue(hodge["pythagorean_exact"])
        self.assertTrue(hodge["divergence_zero"])

    def test_04_negative_finding_pure_d4_inversion_zero_absolute_dim_h1(self) -> None:
        suite = build_canonical_counterexample_suite()
        n4 = suite["negative_findings"]["n4_pure_d4_inversion_zero_dim_h1"]
        self.assertTrue(n4["all_edges_pairwise_consistent"])
        self.assertTrue(n4["all_3node_subgraphs_consistent"])
        self.assertEqual(n4["dim_h0"], 0)
        self.assertEqual(n4["dim_h1"], 0)
        self.assertAlmostEqual(n4["global_h1_obstruction_norm"], 0.0, places=9)
        self.assertAlmostEqual(n4["max_holonomy_defect"], math.sqrt(8.0), places=8)
        self.assertEqual(n4["primary_code"], "REJECT_SHEAF_HOLONOMY_FRUSTRATION")

    def test_05_triangle_free_n4_witnesses_w4a_and_w4b(self) -> None:
        suite = build_canonical_counterexample_suite()
        w4a = suite["witnesses"]["w4a_diamond_zerosum_swap"]
        w4b = suite["witnesses"]["w4b_diamond_mixed_h1_holonomy"]

        self.assertTrue(w4a["all_edges_pairwise_consistent"])
        self.assertTrue(w4a["all_3node_subgraphs_consistent"])
        self.assertEqual(w4a["dim_h1"], 2)
        self.assertAlmostEqual(w4a["global_h1_obstruction_energy"], 0.5, places=8)
        self.assertEqual(w4a["primary_code"], "REJECT_SHEAF_COHOMOLOGY_H1_DRIFT")

        self.assertTrue(w4b["all_edges_pairwise_consistent"])
        self.assertTrue(w4b["all_3node_subgraphs_consistent"])
        self.assertEqual(w4b["dim_h0"], 1)
        self.assertEqual(w4b["dim_h1"], 1)
        self.assertAlmostEqual(w4b["global_h1_obstruction_norm"], 0.5, places=8)
        self.assertAlmostEqual(w4b["max_holonomy_defect"], 2.0, places=8)
        self.assertEqual(w4b["obstruction_kinds"], ["mixed_h1_holonomy"])

    def test_06_coupled_n5_shared_bridge_kirchhoff_localization(self) -> None:
        suite = build_canonical_counterexample_suite()
        w5 = suite["witnesses"]["w5_coupled_shared_bridge"]
        self.assertEqual(w5["dim_h1"], 2)
        self.assertEqual(w5["recommended_cut_edges"], ["e13"])
        self.assertTrue(w5["cut_restores_global_consistency"])
        stress = w5["edge_harmonic_stress"]
        self.assertAlmostEqual(stress["e13"], 5.0 / 11.0, places=8)
        self.assertAlmostEqual(stress["e14"], 3.0 / 11.0, places=8)
        self.assertAlmostEqual(stress["e01"], 2.0 / 11.0, places=8)

        hodge5 = verify_exact_rational_hodge_1d(
            5,
            [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 4)],
            [0, 0, 1, 0, 0, 0],
        )
        self.assertEqual(
            hodge5["harmonic_vec"],
            [
                Fraction(2, 11),
                Fraction(-2, 11),
                Fraction(5, 11),
                Fraction(-2, 11),
                Fraction(-3, 11),
                Fraction(3, 11),
            ],
        )
        self.assertEqual(hodge5["harmonic_energy"], Fraction(5, 11))
        self.assertTrue(hodge5["pythagorean_exact"])
        self.assertTrue(hodge5["divergence_zero"])

    def test_07_unapproved_postulate_and_cycle_guards(self) -> None:
        aud = SheafLeanDagBridgeAuditor()
        nodes = [
            LeanSpecDagNode("n0", 0, 1, ("propext",)),
            LeanSpecDagNode("n1", 1, 1, ("sorryAx",)),
        ]
        edges = [LeanSpecDagEdge.shift_1d("e01", "n0", "n1", 0.0)]
        rep = aud.audit_dag(nodes, edges)
        self.assertEqual(rep.verdict, "REJECT")
        self.assertEqual(rep.primary_code, "REJECT_UNAPPROVED_KERNEL_POSTULATE")
        self.assertEqual(rep.gate_score_bps, -26000)

        bad_dag_edges = [LeanSpecDagEdge.shift_1d("e10", "n1", "n0", 0.0)]
        rep_cyc = aud.audit_dag(
            [LeanSpecDagNode("n0", 0, 1), LeanSpecDagNode("n1", 1, 1)],
            bad_dag_edges,
        )
        self.assertEqual(rep_cyc.primary_code, "REJECT_DAG_TOPOLOGICAL_CYCLE")

    def test_08_cli_verifier_exit_zero_and_lean_artifact_hygiene(self) -> None:
        self.assertEqual(run_bridge_cli_verifier(), 0)
        for rel in (
            "src/temporal_gaba_memory/sheaf_lean_dag_bridge.py",
            "tests/test_sheaf_lean_dag_bridge.py",
            "formal/SheafSpecDriftDagBridgeSoundness.lean",
        ):
            p = _REPO_ROOT / rel
            raw = p.read_bytes()
            self.assertEqual(raw.count(36), 0, msg=f"Unexpected ASCII-36 in {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
