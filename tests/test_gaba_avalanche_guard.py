"""Regression suite for EYLEM-893-11301151: Bulk GABA Avalanche Guard in Memory Activation Propagation."""
from __future__ import annotations

import random
import unittest

from temporal_gaba_memory import (
    EpisodeRecord,
    MemoryConfig,
    TemporalGABAMemoryEngine,
    build_activation_sandpile_topology,
    bulk_gaba_avalanche_guard,
    extract_python_ast_profile,
    propagate_memory_activation_with_gaba_guard,
    simulate_controlled_avalanche_benchmark,
    tokenize_text,
)
from temporal_gaba_memory.sandpile_avalanche import validate_sandpile_graph


class TestGABAAvalancheGuard(unittest.TestCase):
    def test_controlled_avalanche_reduction_exceeds_75_percent_for_gamma_ge_1(self) -> None:
        """Verify gamma>=1 bulk GABA dissipation cuts uncontrolled avalanche rate and topplings by >=75%."""
        res_g1 = simulate_controlled_avalanche_benchmark(
            layers=4,
            width=4,
            trials=120,
            seed=20261130,
            gamma_guard=1,
            avalanche_toppling_threshold=25,
        )
        self.assertTrue(res_g1["all_mass_conserved"])
        self.assertTrue(res_g1["all_bulk_bounds_satisfied"])
        self.assertTrue(res_g1["all_guarded_verdicts_bounded"])
        self.assertGreaterEqual(float(res_g1["baseline_avalanche_rate"]), 0.95)
        self.assertGreaterEqual(float(res_g1["avalanche_rate_reduction_pct"]), 75.0)
        self.assertGreaterEqual(float(res_g1["toppling_reduction_pct"]), 75.0)

        res_g2 = simulate_controlled_avalanche_benchmark(
            layers=4,
            width=4,
            trials=120,
            seed=20261130,
            gamma_guard=2,
            avalanche_toppling_threshold=25,
        )
        self.assertTrue(res_g2["all_mass_conserved"])
        self.assertTrue(res_g2["all_bulk_bounds_satisfied"])
        self.assertTrue(res_g2["all_guarded_verdicts_bounded"])
        self.assertGreaterEqual(float(res_g2["avalanche_rate_reduction_pct"]), 95.0)
        self.assertGreaterEqual(float(res_g2["toppling_reduction_pct"]), 90.0)

    def test_engine_query_wires_bulk_gaba_avalanche_guard_and_damps_cascades(self) -> None:
        """End-to-end check that TemporalGABAMemoryEngine couples gamma>=1 guard to activation spread."""
        episodes = [
            EpisodeRecord(
                episode_id=f"ep_{i}",
                timestamp_s=1000.0 + i * 100.0,
                tokens=tokenize_text("gaba avalanche memory cascade" if i < 4 else "memory node propagation"),
                dense_vec=[1.0 if i % 4 == d else 0.15 for d in range(4)],
                ast_profile=extract_python_ast_profile(f"def f_{i}(x):\n    return x + {i}\n"),
            )
            for i in range(10)
        ]
        causal_edges = [
            ("ep_0", "ep_4"),
            ("ep_0", "ep_5"),
            ("ep_1", "ep_5"),
            ("ep_1", "ep_6"),
            ("ep_4", "ep_7"),
            ("ep_5", "ep_8"),
            ("ep_6", "ep_9"),
        ]

        eng_base = TemporalGABAMemoryEngine(MemoryConfig(bulk_gaba_dissipation=0, lambda_div=0.0, pool_limit=10))
        eng_base.index(episodes, [], causal_edges)
        rep_base = eng_base.query(["gaba", "avalanche", "memory"], [1.0, 0.2, 0.2, 0.2], top_k=10)
        self.assertFalse(rep_base.avalanche_guard_report["guard_enabled"])
        self.assertEqual(rep_base.avalanche_guard_report["verdict"], "GUARD_DISABLED")

        eng_guard = TemporalGABAMemoryEngine(
            MemoryConfig(bulk_gaba_dissipation=1, avalanche_load_scale=12, lambda_div=0.0, pool_limit=10)
        )
        eng_guard.index(episodes, [], causal_edges)
        rep_guard = eng_guard.query(["gaba", "avalanche", "memory"], [1.0, 0.2, 0.2, 0.2], top_k=10)
        guard_info = rep_guard.avalanche_guard_report
        self.assertTrue(guard_info["guard_enabled"])
        self.assertEqual(guard_info["gamma"], 1)
        self.assertEqual(guard_info["verdict"], "GABA_BULK_DISSIPATIVE_BOUNDED")
        self.assertTrue(guard_info["mass_conserved"])
        self.assertTrue(guard_info["bulk_bound_satisfied"])
        self.assertGreater(int(guard_info["damped_propagations"]), 0)

        # Propagated downstream nodes must have strictly lower or equal score under bulk GABA damping
        for ep_id in ("ep_4", "ep_5", "ep_7", "ep_8"):
            if ep_id in rep_base.scores and ep_id in rep_guard.scores:
                self.assertLessEqual(rep_guard.scores[ep_id], rep_base.scores[ep_id])

    def test_monotonic_damping_across_gamma_values_50_random_trials(self) -> None:
        rng = random.Random(20261131)
        adj_out = {i: [j for j in (i + 1, i + 2) if j < 10] for i in range(10)}
        for _ in range(50):
            loads = [rng.randint(2, 8) for _ in range(10)]
            r0 = bulk_gaba_avalanche_guard(10, adj_out, loads, bulk_gaba_dissipation=0)
            r1 = bulk_gaba_avalanche_guard(10, adj_out, loads, bulk_gaba_dissipation=1)
            r2 = bulk_gaba_avalanche_guard(10, adj_out, loads, bulk_gaba_dissipation=2)
            self.assertLessEqual(int(r2["total_topplings"]), int(r1["total_topplings"]))
            self.assertLessEqual(int(r1["total_topplings"]), int(r0["total_topplings"]))
            self.assertTrue(r1["bulk_bound_satisfied"])
            self.assertTrue(r2["bulk_bound_satisfied"])
            self.assertTrue(r1["mass_conserved"])
            self.assertTrue(r2["mass_conserved"])

    def test_disconnected_and_cyclic_graph_topology_anchors_all_components_to_sink(self) -> None:
        # Two disconnected components: a 2-cycle (0 <-> 1) and an isolated edge (2 -> 3)
        adj_out = {0: [1], 1: [0], 2: [3], 3: []}
        n_total, edges = build_activation_sandpile_topology(4, adj_out)
        ok, reason = validate_sandpile_graph(n_total, edges, sink=0)
        self.assertTrue(ok, msg=reason)
        res = bulk_gaba_avalanche_guard(4, adj_out, [6, 6, 6, 1], bulk_gaba_dissipation=1)
        self.assertEqual(res["verdict"], "GABA_BULK_DISSIPATIVE_BOUNDED")
        self.assertTrue(res["mass_conserved"])
        self.assertTrue(res["bulk_bound_satisfied"])

    def test_hostile_domain_inputs_rejected(self) -> None:
        adj_out = {0: [1], 1: []}
        with self.assertRaises(ValueError):
            bulk_gaba_avalanche_guard(2, adj_out, [1, 1], bulk_gaba_dissipation=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bulk_gaba_avalanche_guard(2, adj_out, [1, 1], bulk_gaba_dissipation=-1)
        with self.assertRaises(ValueError):
            bulk_gaba_avalanche_guard(2, adj_out, [True, 1], bulk_gaba_dissipation=1)
        with self.assertRaises(ValueError):
            bulk_gaba_avalanche_guard(2, adj_out, [1], bulk_gaba_dissipation=1)
        with self.assertRaises(ValueError):
            MemoryConfig(bulk_gaba_dissipation=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            MemoryConfig(bulk_gaba_dissipation=-2)
        with self.assertRaises(ValueError):
            propagate_memory_activation_with_gaba_guard(adj_out, {0: 0.5}, 2, bulk_gaba_dissipation=-1)


if __name__ == "__main__":
    unittest.main()
