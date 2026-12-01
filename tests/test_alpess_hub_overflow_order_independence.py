"""Production tests for Logistics 10-hub overflow adapter & 200-iter async order-independence.

Work Items: EYLEM-892-11301151 / KOMUTAN-KURTAR-90b7069a2f
"""

from __future__ import annotations

import pytest

from temporal_gaba_memory.logistics_hub_overflow_adapter import (
    HUB_NAMES,
    N_HUBS,
    deduplicate_dlq_worker_deliveries,
    evaluate_logistics_hub_overflow_gate,
    run_200_iteration_async_order_independence_audit,
    run_bulut_os_pitstop_dlq_replay_invariance_audit,
)


def test_logistics_hub_adapter_basic_gate() -> None:
    res = evaluate_logistics_hub_overflow_gate([2, 3, 1, 2, 3, 2, 2, 1, 2, 1])
    assert res["verdict"] in ("SUBCRITICAL_SAFE", "CRITICAL_RECURRENT_AVALANCHE_READY")
    assert res["reduced_laplacian_det"] == 212787
    assert res["mass_conserved"] is True
    assert set(res["hub_loads_by_name"].keys()) == set(HUB_NAMES)  # type: ignore[union-attr]


def test_logistics_200_iteration_async_worker_order_independence_conservative() -> None:
    audit = run_200_iteration_async_order_independence_audit(
        iterations=200, seed=20261130, bulk_gaba_dissipation=0
    )
    assert audit["iterations"] == 200
    assert audit["deviations"] == 0
    assert audit["deviation_ratio"] == "0/200"
    assert audit["laplacian_identity_mismatches"] == 0
    assert audit["mass_conservation_mismatches"] == 0
    assert audit["order_independent"] is True
    assert audit["reduced_laplacian_det"] == 212787


def test_logistics_200_iteration_async_worker_order_independence_bulk_gaba() -> None:
    audit = run_200_iteration_async_order_independence_audit(
        iterations=200, seed=20261131, bulk_gaba_dissipation=1
    )
    assert audit["iterations"] == 200
    assert audit["deviations"] == 0
    assert audit["deviation_ratio"] == "0/200"
    assert audit["laplacian_identity_mismatches"] == 0
    assert audit["mass_conservation_mismatches"] == 0
    assert audit["order_independent"] is True


def test_logistics_200_iteration_bulut_os_dlq_replay_invariance() -> None:
    audit = run_bulut_os_pitstop_dlq_replay_invariance_audit(
        iterations=200, seed=20261130, bulk_gaba_dissipation=1
    )
    assert audit["iterations"] == 200
    assert audit["deviations"] == 0
    assert audit["deviation_ratio"] == "0/200"
    assert audit["dlq_replay_invariant"] is True
    assert int(audit["total_dlq_duplicates_suppressed"]) > 0  # type: ignore[arg-type]
    chunks, supp = deduplicate_dlq_worker_deliveries(
        [("E1", 0, 3), ("E2", 4, 5), ("E1", 0, 3)]
    )
    assert chunks == [(0, 3), (4, 5)]
    assert supp == 1


@pytest.mark.parametrize(
    "bad_load,bad_gaba",
    [
        ([True] + [0] * (N_HUBS - 1), 0),
        ([-1] + [0] * (N_HUBS - 1), 0),
        ([1, 2, 3], 0),
        ([0] * N_HUBS, -1),
    ],
)
def test_logistics_hub_adapter_rejects_hostile_inputs(bad_load: list[object], bad_gaba: int) -> None:
    res = evaluate_logistics_hub_overflow_gate(bad_load, bulk_gaba_dissipation=bad_gaba)
    assert res["verdict"] == "INVALID_DOMAIN"
