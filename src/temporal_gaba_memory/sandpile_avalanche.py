"""Temporal-GABA-Memory & Multi-Hub Logistics Abelian Sandpile + Dhar Burning + Vendi Avalanche Gate.

Work Item: IS-AHORTAZ-97DC2B (integrating IS-K10-ABELIAN-SANDPILE-DHAR-AVALANCHE-01)
Topic: KONU-4-ONCU-ARGE-VITRIN
Companion Lean 4.36.0 Module: formal/TemporalGabaSandpileAvalancheSoundness.lean
Companion Pytest Suite: tests/test_temporal_gaba_sandpile_avalanche_gate.py

Primary Literature:
  - Dhar (1990), Phys. Rev. Lett. 64(14), 1613-1616, https://doi.org/10.1103/physrevlett.64.1613
  - Dhar (1999), Physica A 263, 4-25, https://arxiv.org/abs/cond-mat/9808047v2
  - Tsuchiya & Katori (2000), Phys. Rev. E 61(2), 1183-1188, https://doi.org/10.1103/physreve.61.1183
  - Friedman & Dieng (2023), The Vendi Score, https://arxiv.org/abs/2210.02410v2

Zero external dependencies (pure Python stdlib). Marginal API cost: 0.0000 USD.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import deque
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def _is_strict_int(val: object) -> bool:
    return type(val) is int


def validate_sandpile_graph(
    n_total: int,
    edges: Sequence[Tuple[int, int]],
    sink: int = 0,
) -> Tuple[bool, str]:
    """Validate an undirected simple graph with designated dissipative sink vertex."""
    if not _is_strict_int(n_total) or n_total < 2:
        return False, "invalid_n_total"
    if not _is_strict_int(sink) or not (0 <= sink < n_total):
        return False, "invalid_sink"
    if not isinstance(edges, (list, tuple)):
        return False, "invalid_edges_container"
    adj: List[List[int]] = [[] for _ in range(n_total)]
    seen = set()
    for item in edges:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            return False, "malformed_edge"
        u, v = item[0], item[1]
        if not (_is_strict_int(u) and _is_strict_int(v)):
            return False, "non_int_endpoint"
        if not (0 <= u < n_total and 0 <= v < n_total) or u == v:
            return False, "invalid_endpoint_or_self_loop"
        key = (u, v) if u < v else (v, u)
        if key in seen:
            return False, "duplicate_edge"
        seen.add(key)
        adj[u].append(v)
        adj[v].append(u)
    visited = {sink}
    q = deque([sink])
    while q:
        curr = q.popleft()
        for nb in adj[curr]:
            if nb not in visited:
                visited.add(nb)
                q.append(nb)
    if len(visited) != n_total:
        return False, "disconnected_from_sink"
    return True, "ok"


def build_adjacency(n_total: int, edges: Sequence[Tuple[int, int]]) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(n_total)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    for row in adj:
        row.sort()
    return adj


def reduced_laplacian(
    n_total: int,
    edges: Sequence[Tuple[int, int]],
    sink: int = 0,
    bulk_gaba_dissipation: int = 0,
) -> List[List[int]]:
    """Construct the (n_total - 1) x (n_total - 1) reduced Laplacian Delta_red + gamma * I."""
    ok, reason = validate_sandpile_graph(n_total, edges, sink=sink)
    if not ok:
        raise ValueError(f"invalid graph: {reason}")
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        raise ValueError("invalid bulk_gaba_dissipation")
    non_sink = [v for v in range(n_total) if v != sink]
    idx_map = {v: i for i, v in enumerate(non_sink)}
    m = len(non_sink)
    mat = [[0] * m for _ in range(m)]
    for i in range(m):
        mat[i][i] = bulk_gaba_dissipation
    for u, v in edges:
        if u != sink:
            mat[idx_map[u]][idx_map[u]] += 1
        if v != sink:
            mat[idx_map[v]][idx_map[v]] += 1
        if u != sink and v != sink:
            mat[idx_map[u]][idx_map[v]] -= 1
            mat[idx_map[v]][idx_map[u]] -= 1
    return mat


def exact_integer_determinant(mat: Sequence[Sequence[int]]) -> int:
    """Exact fraction-free Bareiss algorithm for integer matrix determinant."""
    n = len(mat)
    if n == 0:
        return 1
    a = [list(row) for row in mat]
    sign = 1
    prev_pivot = 1
    for k in range(n - 1):
        if a[k][k] == 0:
            swap_row = -1
            for r in range(k + 1, n):
                if a[r][k] != 0:
                    swap_row = r
                    break
            if swap_row == -1:
                return 0
            a[k], a[swap_row] = a[swap_row], a[k]
            sign = -sign
        pivot = a[k][k]
        for i in range(k + 1, n):
            for j in range(k + 1, n):
                num = a[i][j] * pivot - a[i][k] * a[k][j]
                assert num % prev_pivot == 0
                a[i][j] = num // prev_pivot
        prev_pivot = pivot
    return sign * a[n - 1][n - 1]


def stabilize_sandpile(
    n_total: int,
    edges: Sequence[Tuple[int, int]],
    initial_load: Sequence[int],
    sink: int = 0,
    order: str = "fifo",
    bulk_gaba_dissipation: int = 0,
    rng_seed: int = 0,
) -> Dict[str, object]:
    """Stabilize an Abelian sandpile with optional bulk GABA dissipation gamma >= 0."""
    ok, reason = validate_sandpile_graph(n_total, edges, sink=sink)
    if not ok:
        raise ValueError(f"invalid graph: {reason}")
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        raise ValueError("invalid_bulk_gaba_dissipation")
    if not isinstance(initial_load, (list, tuple)) or len(initial_load) != n_total - 1:
        raise ValueError("initial_load length must equal n_total - 1")
    for val in initial_load:
        if not _is_strict_int(val) or val < 0:
            raise ValueError("invalid_load_value")

    adj = build_adjacency(n_total, edges)
    non_sink = [v for v in range(n_total) if v != sink]
    idx_map = {v: i for i, v in enumerate(non_sink)}
    m = len(non_sink)

    load = list(initial_load)
    topplings = [0] * m
    thresh = [len(adj[v]) + bulk_gaba_dissipation for v in non_sink]
    dissipated_sink = 0
    dissipated_bulk = 0
    rng = random.Random(rng_seed)

    while True:
        unstable = [i for i in range(m) if load[i] >= thresh[i]]
        if not unstable:
            break
        if order == "fifo":
            pick = unstable[0]
        elif order == "lifo":
            pick = unstable[-1]
        elif order == "max_load":
            pick = max(unstable, key=lambda i: (load[i], i))
        elif order == "random":
            pick = rng.choice(unstable)
        else:
            raise ValueError(f"unknown order: {order}")
        v = non_sink[pick]
        load[pick] -= thresh[pick]
        topplings[pick] += 1
        dissipated_bulk += bulk_gaba_dissipation
        for nb in adj[v]:
            if nb == sink:
                dissipated_sink += 1
            else:
                load[idx_map[nb]] += 1

    total_initial = sum(initial_load)
    total_stable = sum(load)
    total_top = sum(topplings)
    assert total_initial == total_stable + dissipated_sink + dissipated_bulk
    if bulk_gaba_dissipation > 0:
        assert total_top * bulk_gaba_dissipation <= total_initial

    return {
        "stable_load": load,
        "toppling_vector": topplings,
        "total_topplings": total_top,
        "total_initial_mass": total_initial,
        "total_stable_mass": total_stable,
        "dissipated_sink": dissipated_sink,
        "dissipated_bulk": dissipated_bulk,
        "effective_dissipation_ratio": round(
            (dissipated_sink + dissipated_bulk) / max(1, total_initial), 6
        ),
    }


def dhar_burning_is_recurrent(
    n_total: int,
    edges: Sequence[Tuple[int, int]],
    stable_load: Sequence[int],
    sink: int = 0,
) -> Tuple[bool, List[int]]:
    """Dhar's Burning Algorithm (Dhar 1990, PRL 64, 1613) in O(n + m) time."""
    ok, reason = validate_sandpile_graph(n_total, edges, sink=sink)
    if not ok:
        raise ValueError(f"invalid graph: {reason}")
    if not isinstance(stable_load, (list, tuple)) or len(stable_load) != n_total - 1:
        raise ValueError("invalid_stable_load_length")
    for val in stable_load:
        if not _is_strict_int(val):
            raise ValueError("non_int_stable_load")

    adj = build_adjacency(n_total, edges)
    non_sink = [v for v in range(n_total) if v != sink]
    idx_map = {v: i for i, v in enumerate(non_sink)}
    m = len(non_sink)
    for i, v in enumerate(non_sink):
        if stable_load[i] < 0 or stable_load[i] >= len(adj[v]):
            return False, []

    burned = [False] * n_total
    burned[sink] = True
    unburned_deg = [0] * m
    for i, v in enumerate(non_sink):
        unburned_deg[i] = sum(1 for nb in adj[v] if nb != sink)

    q = deque()
    queued = [False] * m
    for i in range(m):
        if stable_load[i] >= unburned_deg[i]:
            q.append(i)
            queued[i] = True

    burn_order: List[int] = []
    while q:
        i = q.popleft()
        v = non_sink[i]
        if burned[v]:
            continue
        burned[v] = True
        burn_order.append(v)
        for nb in adj[v]:
            if nb != sink and not burned[nb]:
                j = idx_map[nb]
                unburned_deg[j] -= 1
                if not queued[j] and stable_load[j] >= unburned_deg[j]:
                    q.append(j)
                    queued[j] = True

    return len(burn_order) == m, burn_order


def enumerate_recurrent_configs(
    n_total: int,
    edges: Sequence[Tuple[int, int]],
    sink: int = 0,
) -> int:
    """Exhaustively count all stable configurations certified recurrent by Dhar Burning."""
    adj = build_adjacency(n_total, edges)
    non_sink = [v for v in range(n_total) if v != sink]
    ranges = [range(len(adj[v])) for v in non_sink]
    count = 0
    for cfg in itertools.product(*ranges):
        ok, _ = dhar_burning_is_recurrent(n_total, edges, cfg, sink=sink)
        if ok:
            count += 1
    return count


def compute_avalanche_vendi_diversity(
    toppling_profiles: Sequence[Sequence[int]],
) -> Dict[str, object]:
    """Compute PSD cosine Gram matrix, exact VS_2, and Jacobi-eigenvalue VS_1 (Friedman & Dieng 2023)."""
    k = len(toppling_profiles)
    if k == 0:
        raise ValueError("toppling_profiles must be non-empty")
    dim = len(toppling_profiles[0])
    if dim == 0:
        raise ValueError("profile dimension must be positive")
    for row in toppling_profiles:
        if len(row) != dim:
            raise ValueError("inconsistent profile dimensions")
        for val in row:
            if not _is_strict_int(val) or val < 0:
                raise ValueError("profile entries must be non-negative strict ints")

    norms = [math.sqrt(sum(v * v for v in row)) for row in toppling_profiles]
    gram = [[0.0] * k for _ in range(k)]
    for i in range(k):
        gram[i][i] = 1.0
        for j in range(i + 1, k):
            if norms[i] > 0.0 and norms[j] > 0.0:
                dot = sum(toppling_profiles[i][d] * toppling_profiles[j][d] for d in range(dim))
                sim = dot / (norms[i] * norms[j])
            else:
                sim = 0.0
            gram[i][j] = sim
            gram[j][i] = sim

    frob_sq = sum(gram[i][j] * gram[i][j] for i in range(k) for j in range(k))
    vs2 = (k * k) / frob_sq

    a = [[gram[i][j] / k for j in range(k)] for i in range(k)]
    for _ in range(max(40, 10 * k * k)):
        max_off = 0.0
        p_idx, q_idx = 0, 1
        for i in range(k):
            for j in range(i + 1, k):
                val = abs(a[i][j])
                if val > max_off:
                    max_off = val
                    p_idx, q_idx = i, j
        if max_off < 1e-13:
            break
        app = a[p_idx][p_idx]
        aqq = a[q_idx][q_idx]
        apq = a[p_idx][q_idx]
        tau = (aqq - app) / (2.0 * apq)
        t = math.copysign(1.0 / (abs(tau) + math.sqrt(1.0 + tau * tau)), tau)
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        for r in range(k):
            if r != p_idx and r != q_idx:
                arp = a[r][p_idx]
                arq = a[r][q_idx]
                a[r][p_idx] = a[p_idx][r] = c * arp - s * arq
                a[r][q_idx] = a[q_idx][r] = s * arp + c * arq
        a[p_idx][p_idx] = c * c * app - 2.0 * s * c * apq + s * s * aqq
        a[q_idx][q_idx] = s * s * app + 2.0 * s * c * apq + c * c * aqq
        a[p_idx][q_idx] = a[q_idx][p_idx] = 0.0

    eigs = [a[i][i] for i in range(k)]
    min_eig = min(eigs)
    entropy = 0.0
    for lam in eigs:
        if lam > 1e-12:
            entropy -= lam * math.log(lam)
    vs1 = math.exp(entropy)
    return {
        "k": k,
        "vs2": round(vs2, 6),
        "vs1": round(vs1, 6),
        "min_normalized_eig": round(min_eig, 10),
        "is_psd": min_eig >= -1e-9,
    }


def certify_sandpile_gaba_gate_bps(
    r0: object,
    r1: object,
    r2: object,
    r3: object,
    r4: object,
    r5: object,
) -> int:
    """Pure-AST zero-call (co_names == ()) 6-ring cyclic supermodular certification gate.

    Returns basis points in [6600..119400] on [60..100]^6; negative sentinel on rejection:
      -35000: bool injection detected
      -31000: None, non-int, or out-of-[0..100] range
      -28500: ring floor (< 60) violation (cliff = 35100 bps at 59 -> 60)
    """
    if (r0 is True or r0 is False or r1 is True or r1 is False
            or r2 is True or r2 is False or r3 is True or r3 is False
            or r4 is True or r4 is False or r5 is True or r5 is False):
        return -35000
    if (r0 is None or r1 is None or r2 is None
            or r3 is None or r4 is None or r5 is None):
        return -31000
    z = 0
    if not ((r0 * z) is z and (r1 * z) is z and (r2 * z) is z
            and (r3 * z) is z and (r4 * z) is z and (r5 * z) is z):
        return -31000
    if (r0 < 0 or r0 > 100 or r1 < 0 or r1 > 100 or r2 < 0 or r2 > 100
            or r3 < 0 or r3 > 100 or r4 < 0 or r4 > 100 or r5 < 0 or r5 > 100):
        return -31000
    if r0 < 60 or r1 < 60 or r2 < 60 or r3 < 60 or r4 < 60 or r5 < 60:
        return -28500
    lin = 150 * (r0 + r1 + r2 + r3 + r4 + r5)
    cyc = 2 * (r0 * r1 + r1 * r2 + r2 * r3 + r3 * r4 + r4 * r5 + r5 * r0)
    return lin + cyc - 90600


def sandpile_avalanche_stability_gate(
    n_total: int,
    edges: Sequence[Tuple[int, int]],
    initial_load: Sequence[int],
    sink: int = 0,
    bulk_gaba_dissipation: int = 0,
) -> Dict[str, object]:
    """Certify Multi-Hub Logistics hub-overflow or Temporal-GABA-Memory state via Abelian Sandpile + Dhar Burning."""
    ok, reason = validate_sandpile_graph(n_total, edges, sink=sink)
    if not ok:
        return {"verdict": "INVALID_DOMAIN", "reason": reason}
    if not _is_strict_int(bulk_gaba_dissipation) or bulk_gaba_dissipation < 0:
        return {"verdict": "INVALID_DOMAIN", "reason": "invalid_bulk_gaba_dissipation"}
    if not isinstance(initial_load, (list, tuple)) or len(initial_load) != n_total - 1:
        return {"verdict": "INVALID_DOMAIN", "reason": "invalid_initial_load_length"}
    for val in initial_load:
        if not _is_strict_int(val) or val < 0:
            return {"verdict": "INVALID_DOMAIN", "reason": "invalid_load_value"}

    stab = stabilize_sandpile(
        n_total, edges, initial_load, sink=sink, order="fifo", bulk_gaba_dissipation=bulk_gaba_dissipation
    )
    stable_load = stab["stable_load"]
    assert isinstance(stable_load, list)
    is_rec = False
    burn_order: List[int] = []
    if bulk_gaba_dissipation == 0:
        is_rec, burn_order = dhar_burning_is_recurrent(n_total, edges, stable_load, sink=sink)
    group_order = exact_integer_determinant(
        reduced_laplacian(n_total, edges, sink=sink, bulk_gaba_dissipation=bulk_gaba_dissipation)
    )
    if bulk_gaba_dissipation > 0:
        verdict = "GABA_BULK_DISSIPATIVE_BOUNDED"
    elif is_rec:
        verdict = "CRITICAL_RECURRENT_AVALANCHE_READY"
    else:
        verdict = "SUBCRITICAL_SAFE"
    return {
        "verdict": verdict,
        "n_total": n_total,
        "m_edges": len(edges),
        "sink": sink,
        "bulk_gaba_dissipation": bulk_gaba_dissipation,
        "reduced_laplacian_det": group_order,
        "stable_load": stable_load,
        "toppling_vector": stab["toppling_vector"],
        "total_topplings": stab["total_topplings"],
        "dissipated_sink": stab["dissipated_sink"],
        "dissipated_bulk": stab["dissipated_bulk"],
        "effective_dissipation_ratio": stab["effective_dissipation_ratio"],
        "is_recurrent_dhar": is_rec,
        "burn_order_len": len(burn_order),
    }


def make_complete_graph(n: int) -> Tuple[int, List[Tuple[int, int]]]:
    return n, [(i, j) for i in range(n) for j in range(i + 1, n)]


def make_wheel_graph(k_rim: int) -> Tuple[int, List[Tuple[int, int]]]:
    n_total = k_rim + 1
    edges = [(0, i) for i in range(1, n_total)]
    for i in range(1, n_total):
        nxt = 1 if i == n_total - 1 else i + 1
        u, v = (i, nxt) if i < nxt else (nxt, i)
        edges.append((u, v))
    return n_total, edges


def make_ladder_graph(n_rungs: int) -> Tuple[int, List[Tuple[int, int]]]:
    n_total = 2 * n_rungs
    edges: List[Tuple[int, int]] = []
    for i in range(n_rungs):
        edges.append((2 * i, 2 * i + 1))
        if i + 1 < n_rungs:
            edges.append((2 * i, 2 * (i + 1)))
            edges.append((2 * i + 1, 2 * (i + 1) + 1))
    return n_total, edges


def run_showcase_benchmark() -> Dict[str, object]:
    """Run full KONU-4 + Temporal-GABA-Memory + Multi-Hub Logistics verification benchmark."""
    kn_seq = [exact_integer_determinant(reduced_laplacian(*make_complete_graph(n), sink=0)) for n in range(2, 9)]
    wheel_seq = [exact_integer_determinant(reduced_laplacian(*make_wheel_graph(k), sink=0)) for k in range(3, 10)]
    ladder_seq = [exact_integer_determinant(reduced_laplacian(*make_ladder_graph(n), sink=0)) for n in range(1, 9)]

    nt_w6, ed_w6 = make_wheel_graph(6)
    diverse_shocks = [
        [10, 0, 0, 0, 0, 0],
        [0, 10, 0, 0, 0, 0],
        [0, 0, 10, 0, 0, 0],
        [0, 0, 0, 10, 0, 0],
        [0, 0, 0, 0, 10, 0],
        [0, 0, 0, 0, 0, 10],
    ]
    collapsed_shocks = [[10, 0, 0, 0, 0, 0] for _ in range(6)]
    div_profiles = [
        stabilize_sandpile(nt_w6, ed_w6, sh, sink=0, bulk_gaba_dissipation=1)["toppling_vector"]
        for sh in diverse_shocks
    ]
    col_profiles = [
        stabilize_sandpile(nt_w6, ed_w6, sh, sink=0, bulk_gaba_dissipation=1)["toppling_vector"]
        for sh in collapsed_shocks
    ]
    div_vendi = compute_avalanche_vendi_diversity(div_profiles)  # type: ignore[arg-type]
    col_vendi = compute_avalanche_vendi_diversity(col_profiles)  # type: ignore[arg-type]

    gate_bps = certify_sandpile_gaba_gate_bps(100, 100, 100, 100, 100, 100)
    py_raw = Path(__file__).read_bytes()
    payload = {
        "work_item": "IS-AHORTAZ-97DC2B",
        "cost_usd": 0.0,
        "file_bytes": len(py_raw),
        "file_sha256": hashlib.sha256(py_raw).hexdigest(),
        "chr36_count": py_raw.decode("utf-8").count(chr(36)),
        "co_names": list(certify_sandpile_gaba_gate_bps.__code__.co_names),
        "oeis_a000272": kn_seq,
        "oeis_a004146": wheel_seq,
        "oeis_a001353": ladder_seq,
        "diverse_hub_shocks_vendi": div_vendi,
        "collapsed_hub_shocks_vendi": col_vendi,
        "gate_max_bps": gate_bps,
    }
    canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    return payload


if __name__ == "__main__":
    print(json.dumps(run_showcase_benchmark(), indent=2))
