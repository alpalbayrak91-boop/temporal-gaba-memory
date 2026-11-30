"""Alpess 10-Hub Logistics Overflow Adapter for sandpile_avalanche_stability_gate.

Work Items: EYLEM-892-11301151 / KOMUTAN-KURTAR-90b7069a2f
Topics: KONU-1-BULUT-OS / KONU-4-ONCU-ARGE-VITRIN
Companion Test Suite: tests/test_alpess_hub_overflow_order_independence.py

Primary Literature:
  - Bak, Tang & Wiesenfeld (1987), Phys. Rev. Lett. 59, 381,
    https://link.aps.org/doi/10.1103/PhysRevLett.59.381
  - Dhar (1990), Phys. Rev. Lett. 64(14), 1613-1616,
    https://link.aps.org/doi/10.1103/PhysRevLett.64.1613
  - Tsuchiya & Katori (2000), Phys. Rev. E 61(2), 1183-1188,
    https://doi.org/10.1103/physreve.61.1183

Zero external dependencies (pure Python stdlib). Marginal API cost: 0.0000 USD.
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

from temporal_gaba_memory.sandpile_avalanche import (
    dhar_burning_is_recurrent,
    exact_integer_determinant,
    reduced_laplacian,
    sandpile_avalanche_stability_gate,
    stabilize_sandpile,
    validate_sandpile_graph,
)

SINK_INDEX: int = 0
SINK_NAME: str = "SPOT_KIRA_HAVUZU"

HUB_NAMES: Tuple[str, ...] = (
    "Istanbul",
    "Kocaeli",
    "Bursa",
    "Izmir",
    "Ankara",
    "Eskisehir",
    "Konya",
    "Adana",
    "Mersin",
    "Gaziantep",
)

N_HUBS: int = len(HUB_NAMES)
N_TOTAL_NODES: int = N_HUBS + 1

TURKIYE_HUB_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 2), (0, 4), (0, 5), (0, 9), (0, 10),
    (1, 2), (1, 3), (2, 3), (3, 4), (2, 5), (2, 6),
    (3, 6), (4, 6), (4, 7), (5, 6), (5, 7), (5, 8),
    (6, 7), (7, 8), (7, 9), (8, 9), (8, 10), (9, 10),
)

ASYNC_WORKER_ORDERS: Tuple[str, ...] = ("fifo", "lifo", "max_load", "random")


def _is_strict_int(val: object) -> bool:
    return type(val) is int


def evaluate_alpess_hub_overflow_gate(
    hub_loads: Sequence[object],
    bulk_gaba_dissipation: int = 0,
) -> Dict[str, object]:
    """Adapt Alpess 10-hub freight load vector to sandpile_avalanche_stability_gate."""
    raw = sandpile_avalanche_stability_gate(
        n_total=N_TOTAL_NODES,
        edges=TURKIYE_HUB_EDGES,
        initial_load=hub_loads,  # type: ignore[arg-type]
        sink=SINK_INDEX,
        bulk_gaba_dissipation=bulk_gaba_dissipation,
    )
    if raw["verdict"] == "INVALID_DOMAIN":
        return raw
    stable_load = list(raw["stable_load"])  # type: ignore[arg-type]
    dissipated_sink = int(raw["dissipated_sink"])  # type: ignore[arg-type]
    dissipated_bulk = int(raw["dissipated_bulk"])  # type: ignore[arg-type]
    total_initial_mass = sum(int(x) for x in hub_loads)  # type: ignore[arg-type]
    total_stable_mass = sum(stable_load)
    out = dict(raw)
    out["sink_name"] = SINK_NAME
    out["hub_loads_by_name"] = {HUB_NAMES[i]: stable_load[i] for i in range(N_HUBS)}
    out["mass_conserved"] = total_initial_mass == (total_stable_mass + dissipated_sink + dissipated_bulk)
    return out


def deduplicate_dlq_worker_deliveries(
    worker_events: Sequence[Tuple[str, int, int]],
) -> Tuple[List[Tuple[int, int]], int]:
    """Idempotently deduplicate Pit-Stop / DLQ retry worker deliveries by event token."""
    seen_tokens = set()
    unique_chunks: List[Tuple[int, int]] = []
    suppressed = 0
    for item in worker_events:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError("Each worker event must be a (event_id, hub_idx, units) 3-tuple")
        token, hub_idx, units = item[0], item[1], item[2]
        if not isinstance(token, str) or not token:
            raise ValueError("event_id must be a non-empty str")
        if not _is_strict_int(hub_idx) or not (0 <= hub_idx < N_HUBS):
            raise ValueError(f"hub_idx must be in 0..{N_HUBS - 1}")
        if not _is_strict_int(units) or units < 0:
            raise ValueError("units must be a non-negative strict int")
        if token in seen_tokens:
            suppressed += 1
            continue
        seen_tokens.add(token)
        unique_chunks.append((hub_idx, units))
    return unique_chunks, suppressed


def _apply_async_worker_arrival_order(
    base_load: Sequence[int],
    worker_chunks: Sequence[Tuple[int, int]],
    arrival_perm: Sequence[int],
    bulk_gaba_dissipation: int = 0,
    topple_order: str = "fifo",
    rng_seed: int = 0,
) -> Dict[str, object]:
    """Simulate incremental asynchronous worker deliveries with interleaved stabilization."""
    load = list(base_load)
    cumulative_topplings = [0] * N_HUBS
    cumulative_sink = 0
    cumulative_bulk = 0

    for step_idx, chunk_idx in enumerate(arrival_perm):
        hub_idx, units = worker_chunks[chunk_idx]
        load[hub_idx] += units
        step_res = stabilize_sandpile(
            N_TOTAL_NODES,
            TURKIYE_HUB_EDGES,
            load,
            sink=SINK_INDEX,
            order=topple_order,
            bulk_gaba_dissipation=bulk_gaba_dissipation,
            rng_seed=rng_seed + step_idx * 31,
        )
        load = list(step_res["stable_load"])  # type: ignore[arg-type]
        step_u = list(step_res["toppling_vector"])  # type: ignore[arg-type]
        for i in range(N_HUBS):
            cumulative_topplings[i] += step_u[i]
        cumulative_sink += int(step_res["dissipated_sink"])  # type: ignore[arg-type]
        cumulative_bulk += int(step_res["dissipated_bulk"])  # type: ignore[arg-type]

    return {
        "stable_load": load,
        "toppling_vector": cumulative_topplings,
        "total_topplings": sum(cumulative_topplings),
        "dissipated_sink": cumulative_sink,
        "dissipated_bulk": cumulative_bulk,
    }


def run_200_iteration_async_order_independence_audit(
    iterations: int = 200,
    seed: int = 20261130,
    bulk_gaba_dissipation: int = 0,
) -> Dict[str, object]:
    """Verify 0/200 deviations across toppling orders and shuffled async worker arrivals."""
    if not _is_strict_int(iterations) or iterations < 1:
        raise ValueError("iterations must be a positive strict int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be a strict int")
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        raise ValueError("bulk_gaba_dissipation must be a non-negative strict int")

    ok, reason = validate_sandpile_graph(N_TOTAL_NODES, TURKIYE_HUB_EDGES, sink=SINK_INDEX)
    if not ok:
        raise RuntimeError(f"Invalid Alpess topology: {reason}")

    rng = random.Random(seed)
    delta_red = reduced_laplacian(
        N_TOTAL_NODES, TURKIYE_HUB_EDGES, sink=SINK_INDEX, bulk_gaba_dissipation=bulk_gaba_dissipation
    )
    det_val = exact_integer_determinant(delta_red)

    deviations = 0
    laplacian_mismatches = 0
    mass_mismatches = 0
    recurrent_count = 0

    for t in range(iterations):
        base_load = [rng.randint(0, 3) for _ in range(N_HUBS)]
        n_workers = rng.randint(4, 12)
        worker_chunks = [(rng.randint(0, N_HUBS - 1), rng.randint(1, 6)) for _ in range(n_workers)]
        combined = list(base_load)
        for hub_idx, units in worker_chunks:
            combined[hub_idx] += units

        ref = evaluate_alpess_hub_overflow_gate(combined, bulk_gaba_dissipation=bulk_gaba_dissipation)
        if ref["verdict"] == "INVALID_DOMAIN":
            deviations += 1
            continue

        ref_load = ref["stable_load"]
        ref_u = ref["toppling_vector"]
        ref_sink = int(ref["dissipated_sink"])  # type: ignore[arg-type]
        ref_bulk = int(ref["dissipated_bulk"])  # type: ignore[arg-type]
        if not bool(ref["mass_conserved"]):
            mass_mismatches += 1
            deviations += 1
        if bool(ref["is_recurrent_dhar"]):
            recurrent_count += 1

        iter_mismatch = False
        for ord_name in ASYNC_WORKER_ORDERS:
            alt = stabilize_sandpile(
                N_TOTAL_NODES,
                TURKIYE_HUB_EDGES,
                combined,
                sink=SINK_INDEX,
                order=ord_name,
                bulk_gaba_dissipation=bulk_gaba_dissipation,
                rng_seed=seed + t * 97 + len(ord_name),
            )
            if (
                alt["stable_load"] != ref_load
                or alt["toppling_vector"] != ref_u
                or int(alt["dissipated_sink"]) != ref_sink  # type: ignore[arg-type]
                or int(alt["dissipated_bulk"]) != ref_bulk  # type: ignore[arg-type]
            ):
                iter_mismatch = True

        perm_a = list(range(n_workers))
        rng.shuffle(perm_a)
        perm_b = list(range(n_workers))
        rng.shuffle(perm_b)
        for p_idx, (perm, t_ord) in enumerate(((perm_a, "random"), (perm_b, "lifo"))):
            async_res = _apply_async_worker_arrival_order(
                base_load,
                worker_chunks,
                perm,
                bulk_gaba_dissipation=bulk_gaba_dissipation,
                topple_order=t_ord,
                rng_seed=seed + t * 131 + p_idx * 19,
            )
            if (
                async_res["stable_load"] != ref_load
                or async_res["toppling_vector"] != ref_u
                or int(async_res["dissipated_sink"]) != ref_sink  # type: ignore[arg-type]
                or int(async_res["dissipated_bulk"]) != ref_bulk  # type: ignore[arg-type]
            ):
                iter_mismatch = True

        for i in range(N_HUBS):
            du_i = sum(delta_red[i][j] * int(ref_u[j]) for j in range(N_HUBS))  # type: ignore[index]
            if int(ref_load[i]) != combined[i] - du_i:  # type: ignore[index]
                laplacian_mismatches += 1
                iter_mismatch = True

        if iter_mismatch:
            deviations += 1

    return {
        "work_item": "EYLEM-892-11301151",
        "iterations": iterations,
        "deviations": deviations,
        "deviation_ratio": f"{deviations}/{iterations}",
        "laplacian_identity_mismatches": laplacian_mismatches,
        "mass_conservation_mismatches": mass_mismatches,
        "reduced_laplacian_det": det_val,
        "recurrent_critical_iterations": recurrent_count,
        "order_independent": deviations == 0,
    }


def run_bulut_os_pitstop_dlq_replay_invariance_audit(
    iterations: int = 200,
    seed: int = 20261130,
    bulk_gaba_dissipation: int = 1,
) -> Dict[str, object]:
    """KONU-1-BULUT-OS audit: 200-iteration Pit-Stop CDP & DLQ retry replay invariance."""
    if not _is_strict_int(iterations) or iterations < 1:
        raise ValueError("iterations must be a positive strict int")
    if not _is_strict_int(seed):
        raise ValueError("seed must be a strict int")
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        raise ValueError("bulk_gaba_dissipation must be a non-negative strict int")

    rng = random.Random(seed)
    deviations = 0
    total_duplicates_suppressed = 0

    for t in range(iterations):
        base_load = [rng.randint(0, 3) for _ in range(N_HUBS)]
        n_unique = rng.randint(5, 10)
        canonical_events: List[Tuple[str, int, int]] = [
            (f"PKT-{t:03d}-{w:02d}", rng.randint(0, N_HUBS - 1), rng.randint(1, 6))
            for w in range(n_unique)
        ]
        stream_a = list(canonical_events)
        stream_b = list(canonical_events)
        n_dups_a = rng.randint(2, 5)
        n_dups_b = rng.randint(2, 5)
        for _ in range(n_dups_a):
            stream_a.append(rng.choice(canonical_events))
        for _ in range(n_dups_b):
            stream_b.append(rng.choice(canonical_events))
        rng.shuffle(stream_a)
        rng.shuffle(stream_b)

        chunks_a, supp_a = deduplicate_dlq_worker_deliveries(stream_a)
        chunks_b, supp_b = deduplicate_dlq_worker_deliveries(stream_b)
        total_duplicates_suppressed += supp_a + supp_b

        if supp_a != n_dups_a or supp_b != n_dups_b or len(chunks_a) != n_unique or len(chunks_b) != n_unique:
            deviations += 1
            continue

        res_a = _apply_async_worker_arrival_order(
            base_load,
            chunks_a,
            list(range(len(chunks_a))),
            bulk_gaba_dissipation=bulk_gaba_dissipation,
            topple_order="random",
            rng_seed=seed + t * 41,
        )
        res_b = _apply_async_worker_arrival_order(
            base_load,
            chunks_b,
            list(range(len(chunks_b))),
            bulk_gaba_dissipation=bulk_gaba_dissipation,
            topple_order="lifo",
            rng_seed=seed + t * 59,
        )
        if (
            res_a["stable_load"] != res_b["stable_load"]
            or res_a["toppling_vector"] != res_b["toppling_vector"]
            or res_a["dissipated_sink"] != res_b["dissipated_sink"]
            or res_a["dissipated_bulk"] != res_b["dissipated_bulk"]
        ):
            deviations += 1

    return {
        "work_item": "KOMUTAN-KURTAR-90b7069a2f",
        "recovered_package": "EYLEM-892-11301151",
        "topic": "KONU-1-BULUT-OS",
        "iterations": iterations,
        "bulk_gaba_dissipation": bulk_gaba_dissipation,
        "deviations": deviations,
        "deviation_ratio": f"{deviations}/{iterations}",
        "total_dlq_duplicates_suppressed": total_duplicates_suppressed,
        "dlq_replay_invariant": deviations == 0,
    }
