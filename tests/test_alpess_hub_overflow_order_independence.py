"""Production stdlib unittest suite for Logistics 10-hub overflow adapter & 200-iter async order-independence.

Work Items: EYLEM-892-11301151 / KOMUTAN-KURTAR-90b7069a2f
# agy-aile3 2026-12-01: replace pytest import with pure stdlib unittest.TestCase so zero-dep CI passes on py310/311/312
"""

from __future__ import annotations

import unittest

from temporal_gaba_memory.logistics_hub_overflow_adapter import (
    HUB_NAMES,
    N_HUBS,
    deduplicate_dlq_worker_deliveries,
    evaluate_logistics_hub_overflow_gate,
    run_200_iteration_async_order_independence_audit,
    run_bulut_os_pitstop_dlq_replay_invariance_audit,
)


class TestLogisticsHubOverflowOrderIndependence(unittest.TestCase):
    def test_logistics_hub_adapter_basic_gate(self) -> None:
        res = evaluate_logistics_hub_overflow_gate([2, 3, 1, 2, 3, 2, 2, 1, 2, 1])
        self.assertIn(res["verdict"], ("SUBCRITICAL_SAFE", "CRITICAL_RECURRENT_AVALANCHE_READY"))
        self.assertEqual(res["reduced_laplacian_det"], 212787)
        self.assertIs(res["mass_conserved"], True)
        self.assertEqual(set(res["hub_loads_by_name"].keys()), set(HUB_NAMES))  # type: ignore[union-attr]

    def test_logistics_200_iteration_async_worker_order_independence_conservative(self) -> None:
        audit = run_200_iteration_async_order_independence_audit(
            iterations=200, seed=20261130, bulk_gaba_dissipation=0
        )
        self.assertEqual(audit["iterations"], 200)
        self.assertEqual(audit["deviations"], 0)
        self.assertEqual(audit["deviation_ratio"], "0/200")
        self.assertEqual(audit["laplacian_identity_mismatches"], 0)
        self.assertEqual(audit["mass_conservation_mismatches"], 0)
        self.assertIs(audit["order_independent"], True)
        self.assertEqual(audit["reduced_laplacian_det"], 212787)

    def test_logistics_200_iteration_async_worker_order_independence_bulk_gaba(self) -> None:
        audit = run_200_iteration_async_order_independence_audit(
            iterations=200, seed=20261131, bulk_gaba_dissipation=1
        )
        self.assertEqual(audit["iterations"], 200)
        self.assertEqual(audit["deviations"], 0)
        self.assertEqual(audit["deviation_ratio"], "0/200")
        self.assertEqual(audit["laplacian_identity_mismatches"], 0)
        self.assertEqual(audit["mass_conservation_mismatches"], 0)
        self.assertIs(audit["order_independent"], True)

    def test_logistics_200_iteration_bulut_os_dlq_replay_invariance(self) -> None:
        audit = run_bulut_os_pitstop_dlq_replay_invariance_audit(
            iterations=200, seed=20261130, bulk_gaba_dissipation=1
        )
        self.assertEqual(audit["iterations"], 200)
        self.assertEqual(audit["deviations"], 0)
        self.assertEqual(audit["deviation_ratio"], "0/200")
        self.assertIs(audit["dlq_replay_invariant"], True)
        self.assertGreater(int(audit["total_dlq_duplicates_suppressed"]), 0)  # type: ignore[arg-type]
        chunks, supp = deduplicate_dlq_worker_deliveries(
            [("E1", 0, 3), ("E2", 4, 5), ("E1", 0, 3)]
        )
        self.assertEqual(chunks, [(0, 3), (4, 5)])
        self.assertEqual(supp, 1)

    def test_logistics_hub_adapter_rejects_hostile_inputs(self) -> None:
        cases = [
            ([True] + [0] * (N_HUBS - 1), 0),
            ([-1] + [0] * (N_HUBS - 1), 0),
            ([1, 2, 3], 0),
            ([0] * N_HUBS, -1),
        ]
        for bad_load, bad_gaba in cases:
            with self.subTest(bad_load=bad_load, bad_gaba=bad_gaba):
                res = evaluate_logistics_hub_overflow_gate(bad_load, bulk_gaba_dissipation=bad_gaba)
                self.assertEqual(res["verdict"], "INVALID_DOMAIN")


if __name__ == "__main__":
    unittest.main(verbosity=2)
