"""Stdlib unittest suite for IS-AHORTAZ-97DC2B (Temporal-GABA-Memory & Multi-Hub Logistics Sandpile Gate).

# agy-aile3 2026-12-01: replace pytest import with pure stdlib unittest.TestCase so zero-dep CI passes on py310/311/312
"""

from __future__ import annotations

import ast
import inspect
import random
import unittest

from temporal_gaba_memory.sandpile_avalanche import (
    certify_sandpile_gaba_gate_bps,
    compute_avalanche_vendi_diversity,
    dhar_burning_is_recurrent,
    enumerate_recurrent_configs,
    exact_integer_determinant,
    make_complete_graph,
    make_ladder_graph,
    make_wheel_graph,
    reduced_laplacian,
    run_showcase_benchmark,
    sandpile_avalanche_stability_gate,
    stabilize_sandpile,
)


class TestSandpileAvalanche(unittest.TestCase):
    def test_oeis_kirchhoff_matrix_tree_exact(self) -> None:
        kn = [exact_integer_determinant(reduced_laplacian(*make_complete_graph(n), sink=0)) for n in range(2, 9)]
        self.assertEqual(kn, [1, 3, 16, 125, 1296, 16807, 262144])

        wk = [exact_integer_determinant(reduced_laplacian(*make_wheel_graph(k), sink=0)) for k in range(3, 10)]
        self.assertEqual(wk, [16, 45, 121, 320, 841, 2205, 5776])

        ld = [exact_integer_determinant(reduced_laplacian(*make_ladder_graph(n), sink=0)) for n in range(1, 9)]
        self.assertEqual(ld, [1, 4, 15, 56, 209, 780, 2911, 10864])

    def test_exhaustive_dhar_burning_kirchhoff_bijection(self) -> None:
        families = [
            make_complete_graph(3),
            make_complete_graph(4),
            make_wheel_graph(3),
            make_wheel_graph(4),
            make_ladder_graph(2),
            make_ladder_graph(3),
        ]
        for nt, ed in families:
            det_val = exact_integer_determinant(reduced_laplacian(nt, ed, sink=0))
            rec_cnt = enumerate_recurrent_configs(nt, ed, sink=0)
            self.assertEqual(rec_cnt, det_val)

    def test_abelian_confluence_and_generalized_laplacian_identity_200_trials(self) -> None:
        rng = random.Random(20261129)
        gaba_reductions = []
        for t in range(200):
            nt = rng.randint(5, 9)
            edges_set = set()
            for v in range(1, nt):
                edges_set.add((rng.randint(0, v - 1), v))
            for i in range(nt):
                for j in range(i + 1, nt):
                    if (i, j) not in edges_set and rng.random() < 0.35:
                        edges_set.add((i, j))
            edges = sorted(edges_set)
            init_load = [rng.randint(1, 6) for _ in range(nt - 1)]

            for gamma in (0, 1):
                ref = stabilize_sandpile(nt, edges, init_load, sink=0, order="fifo", bulk_gaba_dissipation=gamma)
                for ord_name in ("lifo", "max_load", "random"):
                    alt = stabilize_sandpile(
                        nt, edges, init_load, sink=0, order=ord_name, bulk_gaba_dissipation=gamma, rng_seed=t + 31
                    )
                    self.assertEqual(alt["stable_load"], ref["stable_load"])
                    self.assertEqual(alt["toppling_vector"], ref["toppling_vector"])

                dmat = reduced_laplacian(nt, edges, sink=0, bulk_gaba_dissipation=gamma)
                u_vec = ref["toppling_vector"]
                s_prime = ref["stable_load"]
                self.assertIsInstance(u_vec, list)
                self.assertIsInstance(s_prime, list)
                for i in range(nt - 1):
                    du_i = sum(dmat[i][j] * u_vec[j] for j in range(nt - 1))
                    self.assertEqual(s_prime[i], init_load[i] - du_i)

            t0 = int(stabilize_sandpile(nt, edges, init_load, sink=0, bulk_gaba_dissipation=0)["total_topplings"])
            t1 = int(stabilize_sandpile(nt, edges, init_load, sink=0, bulk_gaba_dissipation=1)["total_topplings"])
            self.assertLessEqual(t1, t0)
            if t0 > 0:
                gaba_reductions.append((t0 - t1) / t0)
        self.assertGreater(sum(gaba_reductions) / len(gaba_reductions), 0.45)

    def test_vendi_avalanche_diversity_separation_and_psd(self) -> None:
        nt, ed = make_wheel_graph(6)
        diverse_shocks = [[10 if j == i else 0 for j in range(6)] for i in range(6)]
        collapsed_shocks = [[10, 0, 0, 0, 0, 0] for _ in range(6)]
        div_p = [stabilize_sandpile(nt, ed, sh, sink=0, bulk_gaba_dissipation=1)["toppling_vector"] for sh in diverse_shocks]
        col_p = [stabilize_sandpile(nt, ed, sh, sink=0, bulk_gaba_dissipation=1)["toppling_vector"] for sh in collapsed_shocks]

        div_res = compute_avalanche_vendi_diversity(div_p)  # type: ignore[arg-type]
        col_res = compute_avalanche_vendi_diversity(col_p)  # type: ignore[arg-type]
        self.assertIs(div_res["is_psd"], True)
        self.assertIs(col_res["is_psd"], True)
        self.assertGreaterEqual(float(div_res["vs2"]), 3.0)
        self.assertGreaterEqual(float(div_res["vs1"]), 3.0)
        self.assertLess(abs(float(col_res["vs2"]) - 1.0), 1e-6)
        self.assertLess(abs(float(col_res["vs1"]) - 1.0), 1e-6)

    def test_direct_entrypoint_hostile_domain_rejection(self) -> None:
        with self.assertRaises(ValueError):
            stabilize_sandpile(True, [(0, 1)], [1])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stabilize_sandpile(3, [(0, 1), (1, 2)], [True, 1])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            stabilize_sandpile(4, [(0, 1), (2, 3)], [1, 1, 1])
        with self.assertRaises(ValueError):
            dhar_burning_is_recurrent(3, [(0, 1), (1, 2)], [False, 1])  # type: ignore[arg-type]

        res_bool = sandpile_avalanche_stability_gate(3, [(0, 1), (1, 2)], [True, 1])  # type: ignore[arg-type]
        self.assertEqual(res_bool["verdict"], "INVALID_DOMAIN")
        res_gaba = sandpile_avalanche_stability_gate(4, [(0, 1), (1, 2), (2, 3), (0, 3)], [5, 5, 5], bulk_gaba_dissipation=1)
        self.assertEqual(res_gaba["verdict"], "GABA_BULK_DISSIPATIVE_BOUNDED")
        self.assertEqual(int(res_gaba["dissipated_bulk"]), int(res_gaba["total_topplings"]))

    def test_pure_ast_zero_call_6ring_gate_invariants(self) -> None:
        self.assertEqual(certify_sandpile_gaba_gate_bps.__code__.co_names, ())
        tree = ast.parse(inspect.getsource(certify_sandpile_gaba_gate_bps))
        forbidden = (ast.Call, ast.Attribute, ast.Subscript, ast.Try, ast.Raise)
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, forbidden)

        self.assertEqual(certify_sandpile_gaba_gate_bps(True, 80, 80, 80, 80, 80), -35000)
        self.assertEqual(certify_sandpile_gaba_gate_bps(80, False, 80, 80, 80, 80), -35000)
        self.assertEqual(certify_sandpile_gaba_gate_bps(None, 80, 80, 80, 80, 80), -31000)
        self.assertEqual(certify_sandpile_gaba_gate_bps(80.0, 80, 80, 80, 80, 80), -31000)
        self.assertEqual(certify_sandpile_gaba_gate_bps("80", 80, 80, 80, 80, 80), -31000)
        self.assertEqual(certify_sandpile_gaba_gate_bps(101, 80, 80, 80, 80, 80), -31000)
        self.assertEqual(certify_sandpile_gaba_gate_bps(59, 60, 60, 60, 60, 60), -28500)
        self.assertEqual(certify_sandpile_gaba_gate_bps(60, 60, 60, 60, 60, 60), 6600)
        self.assertEqual(
            certify_sandpile_gaba_gate_bps(60, 60, 60, 60, 60, 60)
            - certify_sandpile_gaba_gate_bps(59, 60, 60, 60, 60, 60),
            35100,
        )
        self.assertEqual(certify_sandpile_gaba_gate_bps(100, 100, 100, 100, 100, 100), 119400)

        h = (
            certify_sandpile_gaba_gate_bps(71, 71, 70, 70, 70, 70)
            - certify_sandpile_gaba_gate_bps(71, 70, 70, 70, 70, 70)
            - certify_sandpile_gaba_gate_bps(70, 71, 70, 70, 70, 70)
            + certify_sandpile_gaba_gate_bps(70, 70, 70, 70, 70, 70)
        )
        self.assertEqual(h, 2)

    def test_showcase_benchmark_receipt_and_hygiene(self) -> None:
        res = run_showcase_benchmark()
        self.assertEqual(res["cost_usd"], 0.0)
        self.assertEqual(res["chr36_count"], 0)
        self.assertEqual(res["co_names"], [])
        self.assertEqual(res["gate_max_bps"], 119400)
        self.assertEqual(len(str(res["receipt_sha256"])), 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
