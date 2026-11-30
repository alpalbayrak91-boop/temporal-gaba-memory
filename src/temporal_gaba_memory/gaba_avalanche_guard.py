"""Bulk GABA Dissipation Avalanche Guard for Temporal-GABA-Memory Activation Propagation.

Work Item: EYLEM-893-11301151
Topic: KONU-4-ONCU-ARGE-VITRIN
Companion Test Suite: tests/test_gaba_avalanche_guard.py

Primary Literature:
  - Dhar (1990), Phys. Rev. Lett. 64(14), 1613-1616,
    https://doi.org/10.1103/physrevlett.64.1613
  - Tsuchiya & Katori (2000), Phys. Rev. E 61(2), 1183-1188,
    https://doi.org/10.1103/physreve.61.1183

Zero external dependencies (pure Python stdlib). Marginal API cost: 0.0000 USD.
"""

from __future__ import annotations

from collections import deque
import random
from typing import Dict, List, Mapping, Sequence, Set, Tuple

from .sandpile_avalanche import (
    build_adjacency,
    sandpile_avalanche_stability_gate,
)

SINK_VERTEX: int = 0


def _is_strict_int(val: object) -> bool:
    return type(val) is int


def build_activation_sandpile_topology(
    n_nodes: int,
    adj_out: Mapping[int, Sequence[int]],
) -> Tuple[int, List[Tuple[int, int]]]:
    """Convert a causal memory graph (0..n_nodes-1) into a sink-connected sandpile topology.

    Vertex 0 is the ambient forgetting/dissipation sink; episode index i maps to vertex i + 1.
    Terminal episodes (out-degree 0) connect to sink 0, and every remaining disconnected
    component is anchored to sink 0 via its highest-index vertex so Dhar's sandpile
    stabilization is mathematically guaranteed to terminate.
    """
    if not _is_strict_int(n_nodes) or n_nodes < 1:
        raise ValueError("n_nodes must be a positive strict int")

    n_total = n_nodes + 1
    edge_set: Set[Tuple[int, int]] = set()
    out_deg = [0] * n_nodes

    for u, nbrs in adj_out.items():
        if not _is_strict_int(u) or not (0 <= u < n_nodes):
            continue
        for v in nbrs:
            if not _is_strict_int(v) or not (0 <= v < n_nodes) or u == v:
                continue
            out_deg[u] += 1
            a, b = u + 1, v + 1
            edge_set.add((a, b) if a < b else (b, a))

    for i in range(n_nodes):
        if out_deg[i] == 0:
            edge_set.add((SINK_VERTEX, i + 1))

    # Guarantee every connected component reaches sink 0
    adj_undir: List[List[int]] = [[] for _ in range(n_total)]
    for a, b in edge_set:
        adj_undir[a].append(b)
        adj_undir[b].append(a)

    visited = {SINK_VERTEX}
    q: deque[int] = deque([SINK_VERTEX])
    while q:
        curr = q.popleft()
        for nb in adj_undir[curr]:
            if nb not in visited:
                visited.add(nb)
                q.append(nb)

    for v in range(n_total - 1, 0, -1):
        if v not in visited:
            edge_set.add((SINK_VERTEX, v))
            adj_undir[SINK_VERTEX].append(v)
            adj_undir[v].append(SINK_VERTEX)
            visited.add(v)
            q.append(v)
            while q:
                curr = q.popleft()
                for nb in adj_undir[curr]:
                    if nb not in visited:
                        visited.add(nb)
                        q.append(nb)

    return n_total, sorted(edge_set)


def bulk_gaba_avalanche_guard(
    n_nodes: int,
    adj_out: Mapping[int, Sequence[int]],
    activation_loads: Sequence[object],
    bulk_gaba_dissipation: int = 1,
    avalanche_toppling_threshold: int = 25,
) -> Dict[str, object]:
    """Evaluate and bound memory activation avalanche risk using bulk GABA dissipation gamma >= 0.

    For gamma >= 1 (Tsuchiya & Katori 2000), every toppling dissipates gamma units directly
    in the bulk, raising each vertex threshold from deg(v) to deg(v) + gamma and enforcing
    total_topplings * gamma <= sum(activation_loads).
    """
    if not _is_strict_int(n_nodes) or n_nodes < 1:
        raise ValueError("n_nodes must be a positive strict int")
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        raise ValueError("bulk_gaba_dissipation must be a non-negative strict int")
    if not _is_strict_int(avalanche_toppling_threshold) or avalanche_toppling_threshold < 1:
        raise ValueError("avalanche_toppling_threshold must be a positive strict int")
    if not isinstance(activation_loads, (list, tuple)) or len(activation_loads) != n_nodes:
        raise ValueError("activation_loads length must equal n_nodes")
    for val in activation_loads:
        if not _is_strict_int(val) or val < 0:
            raise ValueError("activation_loads entries must be non-negative strict ints")

    n_total, edges = build_activation_sandpile_topology(n_nodes, adj_out)
    gate = sandpile_avalanche_stability_gate(
        n_total=n_total,
        edges=edges,
        initial_load=activation_loads,  # type: ignore[arg-type]
        sink=SINK_VERTEX,
        bulk_gaba_dissipation=bulk_gaba_dissipation,
    )
    if gate["verdict"] == "INVALID_DOMAIN":
        raise ValueError(f"invalid sandpile domain: {gate.get('reason')}")

    total_initial_mass = sum(int(x) for x in activation_loads)  # type: ignore[arg-type]
    stable_load = [int(x) for x in gate["stable_load"]]  # type: ignore[union-attr]
    toppling_vector = [int(x) for x in gate["toppling_vector"]]  # type: ignore[union-attr]
    total_topplings = int(gate["total_topplings"])  # type: ignore[arg-type]
    dissipated_sink = int(gate["dissipated_sink"])  # type: ignore[arg-type]
    dissipated_bulk = int(gate["dissipated_bulk"])  # type: ignore[arg-type]

    mass_conserved = total_initial_mass == (sum(stable_load) + dissipated_sink + dissipated_bulk)
    bulk_bound_satisfied = (
        True
        if bulk_gaba_dissipation == 0
        else (
            dissipated_bulk == total_topplings * bulk_gaba_dissipation
            and total_topplings * bulk_gaba_dissipation <= total_initial_mass
        )
    )

    adj = build_adjacency(n_total, edges)
    damping_factors: List[float] = []
    if bulk_gaba_dissipation == 0:
        damping_factors = [1.0] * n_nodes
    else:
        for i in range(n_nodes):
            deg_i = max(1, len(adj[i + 1]))
            u_i = toppling_vector[i]
            factor = float(deg_i) / float(deg_i + bulk_gaba_dissipation * (1 + u_i))
            damping_factors.append(round(factor, 6))

    return {
        "guard_enabled": bulk_gaba_dissipation >= 1,
        "gamma": bulk_gaba_dissipation,
        "verdict": gate["verdict"],
        "n_nodes": n_nodes,
        "m_edges": len(edges),
        "total_initial_mass": total_initial_mass,
        "total_stable_mass": sum(stable_load),
        "total_topplings": total_topplings,
        "toppling_vector": toppling_vector,
        "stable_load": stable_load,
        "dissipated_sink": dissipated_sink,
        "dissipated_bulk": dissipated_bulk,
        "effective_dissipation_ratio": gate["effective_dissipation_ratio"],
        "mass_conserved": mass_conserved,
        "bulk_bound_satisfied": bulk_bound_satisfied,
        "avalanche_toppling_threshold": avalanche_toppling_threshold,
        "avalanche_triggered": total_topplings >= avalanche_toppling_threshold,
        "damping_factors": damping_factors,
        "is_recurrent_dhar": gate["is_recurrent_dhar"],
    }


def propagate_memory_activation_with_gaba_guard(
    adj_out: Mapping[int, Sequence[int]],
    seed_scores: Mapping[int, float],
    n_nodes: int,
    hop1_boost: float = 0.011,
    hop2_boost: float = 0.009,
    bulk_gaba_dissipation: int = 0,
    load_scale: int = 100,
    avalanche_toppling_threshold: int = 25,
    max_seeds: int = 10,
) -> Tuple[Dict[int, float], Dict[str, object]]:
    """2-hop causal memory activation propagation coupled to the gamma >= 1 bulk GABA avalanche guard.

    When bulk_gaba_dissipation == 0, preserves exact legacy 2-hop monotonic expansion.
    When bulk_gaba_dissipation >= 1, runs bulk_gaba_avalanche_guard on the quantized activation
    load distribution and damps hop-1/hop-2 cascade amplification using the resulting per-node
    bulk GABA damping factors.
    """
    if not _is_strict_int(n_nodes) or n_nodes < 0:
        raise ValueError("n_nodes must be a non-negative strict int")
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        raise ValueError("bulk_gaba_dissipation must be a non-negative strict int")
    if not _is_strict_int(load_scale) or load_scale < 1:
        raise ValueError("load_scale must be a positive strict int")
    if not _is_strict_int(max_seeds) or max_seeds < 1:
        raise ValueError("max_seeds must be a positive strict int")

    cand_scores: Dict[int, float] = dict(seed_scores)
    if n_nodes == 0 or not seed_scores:
        return cand_scores, {
            "guard_enabled": bulk_gaba_dissipation >= 1,
            "gamma": bulk_gaba_dissipation,
            "verdict": "EMPTY_GRAPH",
            "total_topplings": 0,
            "dissipated_bulk": 0,
            "avalanche_triggered": False,
        }

    seeds = sorted(seed_scores.keys(), key=lambda i: seed_scores[i], reverse=True)[:max_seeds]

    if bulk_gaba_dissipation == 0:
        for s in seeds:
            base_s = seed_scores[s]
            for n1 in adj_out.get(s, ()):
                hop1_sc = max(seed_scores.get(n1, 0.0), base_s * 0.72) + hop1_boost
                cand_scores[n1] = max(cand_scores.get(n1, 0.0), hop1_sc)
                for n2 in adj_out.get(n1, ()):
                    hop2_sc = max(seed_scores.get(n2, 0.0), base_s * 0.64) + hop2_boost
                    cand_scores[n2] = max(cand_scores.get(n2, 0.0), hop2_sc)
        return cand_scores, {
            "guard_enabled": False,
            "gamma": 0,
            "verdict": "GUARD_DISABLED",
        }

    # Quantize activation loads across nodes (scaled relative to max seed score so shock
    # intensity maps cleanly onto integer sandpile grain counts)
    max_sc = max(seed_scores.values()) if seed_scores else 1.0
    norm_den = max(max_sc, 1e-12)
    loads = [0] * n_nodes
    for idx, sc in seed_scores.items():
        if 0 <= idx < n_nodes and sc > 0.0:
            loads[idx] = max(1, int(round((sc / norm_den) * float(load_scale))))

    guard_report = bulk_gaba_avalanche_guard(
        n_nodes=n_nodes,
        adj_out=adj_out,
        activation_loads=loads,
        bulk_gaba_dissipation=bulk_gaba_dissipation,
        avalanche_toppling_threshold=avalanche_toppling_threshold,
    )
    damping = guard_report["damping_factors"]
    assert isinstance(damping, list)

    damped_nodes = 0
    for s in seeds:
        base_s = seed_scores[s]
        for n1 in adj_out.get(s, ()):
            f1 = float(damping[n1])
            base_n1 = seed_scores.get(n1, 0.0)
            raw_hop1 = max(base_n1, base_s * 0.72) + hop1_boost
            damped_hop1 = base_n1 + (raw_hop1 - base_n1) * f1
            if damped_hop1 > cand_scores.get(n1, 0.0):
                cand_scores[n1] = damped_hop1
            if f1 < 1.0:
                damped_nodes += 1
            for n2 in adj_out.get(n1, ()):
                f2 = float(damping[n2])
                base_n2 = seed_scores.get(n2, 0.0)
                raw_hop2 = max(base_n2, base_s * 0.64) + hop2_boost
                damped_hop2 = base_n2 + (raw_hop2 - base_n2) * f2
                if damped_hop2 > cand_scores.get(n2, 0.0):
                    cand_scores[n2] = damped_hop2
                if f2 < 1.0:
                    damped_nodes += 1

    guard_report["damped_propagations"] = damped_nodes
    return cand_scores, guard_report


def _build_layered_causal_memory_dag(
    layers: int = 4,
    width: int = 4,
) -> Tuple[int, Dict[int, List[int]]]:
    """Build a deterministic layered causal memory DAG (layers x width nodes)."""
    n_nodes = layers * width
    adj_out: Dict[int, List[int]] = {i: [] for i in range(n_nodes)}
    for layer in range(layers - 1):
        for j in range(width):
            u = layer * width + j
            for dj in (0, 1):
                v = (layer + 1) * width + ((j + dj) % width)
                if v not in adj_out[u]:
                    adj_out[u].append(v)
            v_sib = layer * width + ((j + 1) % width)
            if v_sib != u and v_sib not in adj_out[u]:
                adj_out[u].append(v_sib)
    return n_nodes, adj_out


def simulate_controlled_avalanche_benchmark(
    layers: int = 4,
    width: int = 4,
    trials: int = 120,
    seed: int = 20261130,
    gamma_guard: int = 1,
    avalanche_toppling_threshold: int = 25,
) -> Dict[str, object]:
    """Simulate controlled memory activation shocks comparing gamma=0 vs gamma>=1 bulk GABA guard."""
    if not _is_strict_int(trials) or trials < 1:
        raise ValueError("trials must be a positive strict int")
    if not _is_strict_int(gamma_guard) or gamma_guard < 1:
        raise ValueError("gamma_guard must be a strict int >= 1")
    if not _is_strict_int(avalanche_toppling_threshold) or avalanche_toppling_threshold < 1:
        raise ValueError("avalanche_toppling_threshold must be a positive strict int")

    n_nodes, adj_out = _build_layered_causal_memory_dag(layers=layers, width=width)
    interior_count = (layers - 1) * width
    rng = random.Random(seed)

    baseline_topplings: List[int] = []
    guarded_topplings: List[int] = []
    baseline_avalanches = 0
    guarded_avalanches = 0
    all_mass_conserved = True
    all_bulk_bounds_satisfied = True
    all_guarded_verdicts_bounded = True

    for _ in range(trials):
        loads = [
            rng.randint(3, 7) if i < interior_count else rng.randint(0, 2)
            for i in range(n_nodes)
        ]
        base_res = bulk_gaba_avalanche_guard(
            n_nodes=n_nodes,
            adj_out=adj_out,
            activation_loads=loads,
            bulk_gaba_dissipation=0,
            avalanche_toppling_threshold=avalanche_toppling_threshold,
        )
        guard_res = bulk_gaba_avalanche_guard(
            n_nodes=n_nodes,
            adj_out=adj_out,
            activation_loads=loads,
            bulk_gaba_dissipation=gamma_guard,
            avalanche_toppling_threshold=avalanche_toppling_threshold,
        )
        t0 = int(base_res["total_topplings"])  # type: ignore[arg-type]
        t1 = int(guard_res["total_topplings"])  # type: ignore[arg-type]
        baseline_topplings.append(t0)
        guarded_topplings.append(t1)
        if bool(base_res["avalanche_triggered"]):
            baseline_avalanches += 1
        if bool(guard_res["avalanche_triggered"]):
            guarded_avalanches += 1
        if not (bool(base_res["mass_conserved"]) and bool(guard_res["mass_conserved"])):
            all_mass_conserved = False
        if not bool(guard_res["bulk_bound_satisfied"]):
            all_bulk_bounds_satisfied = False
        if guard_res["verdict"] != "GABA_BULK_DISSIPATIVE_BOUNDED":
            all_guarded_verdicts_bounded = False

    baseline_rate = baseline_avalanches / float(trials)
    guarded_rate = guarded_avalanches / float(trials)
    avalanche_rate_reduction_pct = (
        100.0 * (baseline_rate - guarded_rate) / baseline_rate if baseline_rate > 0.0 else 0.0
    )
    mean_t0 = sum(baseline_topplings) / float(trials)
    mean_t1 = sum(guarded_topplings) / float(trials)
    toppling_reduction_pct = 100.0 * (mean_t0 - mean_t1) / mean_t0 if mean_t0 > 0.0 else 0.0

    return {
        "work_item": "EYLEM-893-11301151",
        "n_nodes": n_nodes,
        "trials": trials,
        "seed": seed,
        "gamma_guard": gamma_guard,
        "avalanche_toppling_threshold": avalanche_toppling_threshold,
        "baseline_avalanches": baseline_avalanches,
        "guarded_avalanches": guarded_avalanches,
        "baseline_avalanche_rate": round(baseline_rate, 6),
        "guarded_avalanche_rate": round(guarded_rate, 6),
        "avalanche_rate_reduction_pct": round(avalanche_rate_reduction_pct, 2),
        "baseline_mean_topplings": round(mean_t0, 2),
        "guarded_mean_topplings": round(mean_t1, 2),
        "toppling_reduction_pct": round(toppling_reduction_pct, 2),
        "all_mass_conserved": all_mass_conserved,
        "all_bulk_bounds_satisfied": all_bulk_bounds_satisfied,
        "all_guarded_verdicts_bounded": all_guarded_verdicts_bounded,
    }
