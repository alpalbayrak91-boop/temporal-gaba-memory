"""Test suite for Stratified Cellular Sheaf H^1 Coboundary & Spectral Gap Discovery (v2.0.0).

Compatible with both `pytest -W error` and `python -m unittest discover` (zero skipped functions).
Enforces KURAL-3 (zero ASCII-36 bytes) across code, tests, Lean formalization, and JSON receipts.
"""

from __future__ import annotations

from collections import Counter
import json
import math
import pathlib
import random
import sys
import unittest

ROOT_DIR = pathlib.Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT_DIR / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import konu12_sheaf_erdos585_643_frustration_discovery as mod  # noqa: E402


class TestKonu12SheafErdosDiscovery(unittest.TestCase):
    """Verification tests for AILE3-20261130-SHEAF-ERDOS-DISCOVERY."""

    def test_01_kural3_zero_chr36_across_all_artifacts(self) -> None:
        candidates = [
            ROOT_DIR / "tools" / "konu12_sheaf_erdos585_643_frustration_discovery.py",
            ROOT_DIR / "tests" / "test_konu12_sheaf_erdos585_643_frustration_discovery.py",
            ROOT_DIR / "formal" / "Konu12SheafErdos585_643FrustrationSoundness.lean",
        ]
        checked = 0
        for path in candidates:
            if path.is_file():
                content = path.read_text(encoding="utf-8")
                self.assertTrue(mod.check_zero_dollar_symbol(content), f"ASCII-36 found in {path}")
                checked += 1
        self.assertGreaterEqual(checked, 2)

    def test_02_erdos23_c5_blowup_and_live_tgm_so2_parity(self) -> None:
        bridge = mod.verify_erdos23_and_sheaf_auditor_bridge()
        c5 = bridge["erdos23_c5_blowup"]
        self.assertEqual(c5["n"], 10)
        self.assertEqual(c5["m"], 20)
        self.assertEqual(c5["phi0_exact"], 4)
        self.assertEqual(c5["dim_h1_flat"], 11)
        self.assertEqual(c5["dim_h1_signed"], 10)
        self.assertAlmostEqual(c5["lam_min_sig"], 3.0 - math.sqrt(5.0), places=7)

        tgm = bridge["live_tgm_auditor"]
        if tgm["has_tgm_live"]:
            self.assertEqual(tgm["c5_flat_dim_h1"], 11)
            self.assertEqual(tgm["c5_signed_dim_h1"], 10)
            self.assertEqual(tgm["c5_fca_phi0"], 4)
            self.assertEqual(tgm["c5_cheeger_lb_combined"], 2)
            self.assertLessEqual(tgm["r10_so2_parity_abs_err"], 1e-9)

    def test_03_two_apex_bifurcation_both_branches_and_petersen_zero_dispersion(self) -> None:
        by_id = {w[0]: w for w in mod.E585_WITNESSES_4B8AE6A}
        expected_two_apex_ids = {
            "uc_n11_m31",
            "uc_n12_m36",
            "birlesim_n13_m39",
            "uclu_fano_n16_m50",
            "uclu_sts9_n23_m79",
        }
        detected_two_apex_ids = set()
        for wid, _, n_exp, m_exp, g6 in mod.E585_WITNESSES_4B8AE6A:
            if n_exp > 24:
                continue
            n, edges = mod.decode_graph6(g6)
            self.assertEqual((n, len(edges)), (n_exp, m_exp))
            bif = mod.verify_two_apex_bifurcation_identity(n, edges)
            if bif["is_two_apex_join"]:
                detected_two_apex_ids.add(wid)
                self.assertTrue(bif["exact_match"], wid)
            else:
                self.assertGreaterEqual(bif["bifurcation_min"], bif["phi0_full"], wid)
        self.assertEqual(detected_two_apex_ids, expected_two_apex_ids)

        n12, e12 = mod.decode_graph6(by_id["uc_n12_m36"][4])
        bif12 = mod.verify_two_apex_bifurcation_identity(n12, e12)
        self.assertEqual(bif12["phi0_residual"], 3)
        self.assertEqual(bif12["branch_a_split_apices"], 13)
        self.assertEqual(bif12["branch_b_locked_apices"], 12)
        self.assertEqual(bif12["phi0_full"], 12)
        self.assertEqual(bif12["winning_branch"], "BRANCH_B_LOCKED")
        nr10, er10, _ = mod.extract_apex_stripped_residual_core(n12, e12)
        m10 = mod.compute_graph_sheaf_metrics(nr10, er10)
        self.assertAlmostEqual(m10["std_pH1"], 0.0, places=9)

        n16, e16 = mod.decode_graph6(by_id["uclu_fano_n16_m50"][4])
        bif16 = mod.verify_two_apex_bifurcation_identity(n16, e16)
        self.assertEqual(bif16["phi0_residual"], 0)
        self.assertEqual(bif16["branch_a_split_apices"], 14)
        self.assertEqual(bif16["branch_b_locked_apices"], 15)
        self.assertEqual(bif16["phi0_full"], 14)
        self.assertEqual(bif16["winning_branch"], "BRANCH_A_SPLIT")

    def test_04_stdlib_vs_fast_backend_numerical_parity(self) -> None:
        n12, e12 = mod.decode_graph6("KsP@OkWHN~~~")
        m_fast = mod.compute_graph_sheaf_metrics(n12, e12, force_stdlib=False, include_exact_phi0=True)
        m_std = mod.compute_graph_sheaf_metrics(n12, e12, force_stdlib=True, include_exact_phi0=True)
        for key in m_fast:
            self.assertAlmostEqual(m_fast[key], m_std[key], places=7, msg=key)

        n21, t21 = mod.parse_e643_hypergraph(mod.E643_WITNESSES_4B8AE6A[-1][4])
        hl_fast = mod.compute_hypergraph_levi_metrics(n21, t21, force_stdlib=False)
        hl_std = mod.compute_hypergraph_levi_metrics(n21, t21, force_stdlib=True)
        for key in hl_fast:
            self.assertAlmostEqual(hl_fast[key], hl_std[key], places=7, msg=key)

    def test_05_connected_maslov_sneppen_preserves_degrees_and_connectivity(self) -> None:
        rng = random.Random(42)
        for _, _, _, _, g6 in mod.E585_WITNESSES_4B8AE6A[:6]:
            n, edges = mod.decode_graph6(g6)
            nr, er, _ = mod.extract_apex_stripped_residual_core(n, edges)
            orig_deg = Counter(v for e in er for v in e)
            for _ in range(5):
                null_e = mod.generate_connected_maslov_sneppen_null(nr, er, rng)
                self.assertEqual(len(null_e), len(er))
                self.assertTrue(mod.is_graph_connected(nr, null_e))
                self.assertEqual(Counter(v for e in null_e for v in e), orig_deg)

    def test_06_e643_unihypergraphic_rigidity_and_pg24_bibd_extremality(self) -> None:
        rng = random.Random(20261130)
        rigid_ids = []
        for wid, _, n_exp, t_exp, line in mod.E643_WITNESSES_4B8AE6A:
            n, triples = mod.parse_e643_hypergraph(line)
            self.assertEqual((n, len(triples)), (n_exp, t_exp))
            self.assertTrue(mod.verify_e643_forbidden_free(triples), wid)
            rig = mod.check_e643_unihypergraphic_rigidity(n, triples)
            if rig["is_unihypergraphic_rigid"]:
                rigid_ids.append(wid)
                wm = mod.compute_hypergraph_levi_metrics(n, triples)
                tn, _ = mod.generate_hypergraph_degree_preserving_null(triples, rng)
                nm = mod.compute_hypergraph_levi_metrics(n, tn)
                self.assertAlmostEqual(wm["lam2_norm_levi"], nm["lam2_norm_levi"], places=9)
                self.assertAlmostEqual(wm["codeg_sq"], nm["codeg_sq"], places=9)
        self.assertEqual(len(rigid_ids), 14)

        n21, t21 = mod.parse_e643_hypergraph(mod.E643_WITNESSES_4B8AE6A[-1][4])
        m21 = mod.compute_hypergraph_levi_metrics(n21, t21)
        self.assertAlmostEqual(m21["codeg_sq"], 1890.0, places=7)
        self.assertAlmostEqual(m21["lam2_norm_levi"], 1.0 - math.sqrt(3.0 / 10.0), places=7)

    def test_07_git_commit_4b8ae6a_parity_when_present(self) -> None:
        gp = mod.verify_git_commit_4b8ae6a_if_available()
        if gp["git_repo_present"]:
            self.assertEqual(gp["verified_files"], 35)

    def test_08_deterministic_sha256_and_full_stratified_verdicts(self) -> None:
        s1 = mod.run_sheaf_erdos_discovery_experiment(seed=mod.DEFAULT_SEED, null_trials=4, witness_subset_limit=6)
        s2 = mod.run_sheaf_erdos_discovery_experiment(seed=mod.DEFAULT_SEED, null_trials=4, witness_subset_limit=6)
        self.assertEqual(s1["receipt_sha256"], s2["receipt_sha256"])

        r1 = mod.run_sheaf_erdos_discovery_experiment(seed=mod.DEFAULT_SEED, null_trials=12)
        self.assertEqual(r1["cost_usd"], 0.0)
        self.assertTrue(mod.check_zero_dollar_symbol(json.dumps(r1, sort_keys=True)))

        full_m = r1["cohorts"]["E585_FULL"]["metrics"]
        res_m = r1["cohorts"]["E585_RESIDUAL_CORE"]["metrics"]

        self.assertEqual(full_m["dim_h1_flat"]["verdict_deg_null"], "FALSIFIED_ALGEBRAIC_INVARIANT")
        self.assertEqual(full_m["dim_h1_signed"]["verdict_deg_null"], "FALSIFIED_ALGEBRAIC_INVARIANT")
        self.assertEqual(full_m["lam_min_sig"]["verdict_deg_null"], "FALSIFIED_DEGREE_CONFOUNDED")
        self.assertEqual(res_m["lam_min_sig"]["verdict_deg_null"], "FALSIFIED_DEGREE_CONFOUNDED")
        self.assertEqual(
            full_m["phi0_exact_density_subcohort_n_le_18"]["verdict_deg_null"],
            "FALSIFIED_DEGREE_CONFOUNDED",
        )

        self.assertEqual(full_m["lam2_L"]["verdict_deg_null"], "SEPARATES_BONFERRONI_PASS")
        self.assertEqual(res_m["lam2_L"]["verdict_deg_null"], "SEPARATES_BONFERRONI_PASS")
        self.assertEqual(res_m["std_pH1"]["verdict_deg_null"], "SEPARATES_BONFERRONI_PASS")
        self.assertEqual(full_m["so2_curv_min_eig"]["verdict_deg_null"], "SEPARATES_BONFERRONI_PASS")
        self.assertEqual(res_m["so2_curv_min_eig"]["verdict_deg_null"], "SEPARATES_BONFERRONI_PASS")
        self.assertLessEqual(res_m["lam2_L"]["p_value_deg"], mod.ALPHA_BONFERRONI)
        self.assertLessEqual(res_m["std_pH1"]["p_value_deg"], mod.ALPHA_BONFERRONI)
        self.assertLessEqual(full_m["so2_curv_min_eig"]["p_value_deg"], mod.ALPHA_BONFERRONI)

        e643 = r1["cohorts"]["E643_3UNIF_LEVI_SHEAF"]
        self.assertEqual(e643["unihypergraphic_rigid_star_matching_count"], 14)
        pg21 = e643["furedi_pg24_regime_n20_21"][-1]
        self.assertLessEqual(pg21["empirical_p_deg_lam2_upper"], mod.ALPHA_RAW)
        self.assertLessEqual(pg21["empirical_p_deg_codeg_lower"], mod.ALPHA_RAW)


    def test_09_zero_dep_householder_ql_and_hermitian_so2_sub2s_parity(self) -> None:
        import time
        n63, e63 = mod.decode_graph6(mod.E585_WITNESSES_4B8AE6A[-1][4])
        self.assertEqual((n63, len(e63)), (63, 272))
        t0 = time.perf_counter()
        m_std = mod.compute_graph_sheaf_metrics(n63, e63, force_stdlib=True, include_exact_phi0=False)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0)
        self.assertAlmostEqual(m_std["lam2_L"], 3.5878615573, places=6)
        self.assertAlmostEqual(m_std["so2_curv_min_eig"], 1.6213727469, places=6)
        if mod._np is not None:
            m_fast = mod.compute_graph_sheaf_metrics(n63, e63, force_stdlib=False, include_exact_phi0=False)
            for key in m_fast:
                self.assertAlmostEqual(m_fast[key], m_std[key], places=7, msg=key)

if __name__ == "__main__":
    unittest.main()
