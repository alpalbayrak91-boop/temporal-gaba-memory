"""Pytest suite for IS-AHORTAZ-97DC2B (Temporal-GABA-Memory & Multi-Hub Logistics Sandpile Gate)."""

from __future__ import annotations

import ast
import inspect
import random

import pytest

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


def test_oeis_kirchhoff_matrix_tree_exact() -> None:
    kn = [exact_integer_determinant(reduced_laplacian(*make_complete_graph(n), sink=0)) for n in range(2, 9)]
    assert kn == [1, 3, 16, 125, 1296, 16807, 262144]

    wk = [exact_integer_determinant(reduced_laplacian(*make_wheel_graph(k), sink=0)) for k in range(3, 10)]
    assert wk == [16, 45, 121, 320, 841, 2205, 5776]

    ld = [exact_integer_determinant(reduced_laplacian(*make_ladder_graph(n), sink=0)) for n in range(1, 9)]
    assert ld == [1, 4, 15, 56, 209, 780, 2911, 10864]


def test_exhaustive_dhar_burning_kirchhoff_bijection() -> None:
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
        assert rec_cnt == det_val


def test_abelian_confluence_and_generalized_laplacian_identity_200_trials() -> None:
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
                assert alt["stable_load"] == ref["stable_load"]
                assert alt["toppling_vector"] == ref["toppling_vector"]

            dmat = reduced_laplacian(nt, edges, sink=0, bulk_gaba_dissipation=gamma)
            u_vec = ref["toppling_vector"]
            s_prime = ref["stable_load"]
            assert isinstance(u_vec, list) and isinstance(s_prime, list)
            for i in range(nt - 1):
                du_i = sum(dmat[i][j] * u_vec[j] for j in range(nt - 1))
                assert s_prime[i] == init_load[i] - du_i

        t0 = int(stabilize_sandpile(nt, edges, init_load, sink=0, bulk_gaba_dissipation=0)["total_topplings"])
        t1 = int(stabilize_sandpile(nt, edges, init_load, sink=0, bulk_gaba_dissipation=1)["total_topplings"])
        assert t1 <= t0
        if t0 > 0:
            gaba_reductions.append((t0 - t1) / t0)
    assert sum(gaba_reductions) / len(gaba_reductions) > 0.45


def test_vendi_avalanche_diversity_separation_and_psd() -> None:
    nt, ed = make_wheel_graph(6)
    diverse_shocks = [[10 if j == i else 0 for j in range(6)] for i in range(6)]
    collapsed_shocks = [[10, 0, 0, 0, 0, 0] for _ in range(6)]
    div_p = [stabilize_sandpile(nt, ed, sh, sink=0, bulk_gaba_dissipation=1)["toppling_vector"] for sh in diverse_shocks]
    col_p = [stabilize_sandpile(nt, ed, sh, sink=0, bulk_gaba_dissipation=1)["toppling_vector"] for sh in collapsed_shocks]

    div_res = compute_avalanche_vendi_diversity(div_p)  # type: ignore[arg-type]
    col_res = compute_avalanche_vendi_diversity(col_p)  # type: ignore[arg-type]
    assert div_res["is_psd"] is True
    assert col_res["is_psd"] is True
    assert float(div_res["vs2"]) >= 3.0
    assert float(div_res["vs1"]) >= 3.0
    assert abs(float(col_res["vs2"]) - 1.0) < 1e-6
    assert abs(float(col_res["vs1"]) - 1.0) < 1e-6


def test_direct_entrypoint_hostile_domain_rejection() -> None:
    with pytest.raises(ValueError):
        stabilize_sandpile(True, [(0, 1)], [1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        stabilize_sandpile(3, [(0, 1), (1, 2)], [True, 1])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        stabilize_sandpile(4, [(0, 1), (2, 3)], [1, 1, 1])
    with pytest.raises(ValueError):
        dhar_burning_is_recurrent(3, [(0, 1), (1, 2)], [False, 1])  # type: ignore[arg-type]

    res_bool = sandpile_avalanche_stability_gate(3, [(0, 1), (1, 2)], [True, 1])  # type: ignore[arg-type]
    assert res_bool["verdict"] == "INVALID_DOMAIN"
    res_gaba = sandpile_avalanche_stability_gate(4, [(0, 1), (1, 2), (2, 3), (0, 3)], [5, 5, 5], bulk_gaba_dissipation=1)
    assert res_gaba["verdict"] == "GABA_BULK_DISSIPATIVE_BOUNDED"
    assert int(res_gaba["dissipated_bulk"]) == int(res_gaba["total_topplings"])


def test_pure_ast_zero_call_6ring_gate_invariants() -> None:
    assert certify_sandpile_gaba_gate_bps.__code__.co_names == ()
    tree = ast.parse(inspect.getsource(certify_sandpile_gaba_gate_bps))
    forbidden = (ast.Call, ast.Attribute, ast.Subscript, ast.Try, ast.Raise)
    for node in ast.walk(tree):
        assert not isinstance(node, forbidden)

    assert certify_sandpile_gaba_gate_bps(True, 80, 80, 80, 80, 80) == -35000
    assert certify_sandpile_gaba_gate_bps(80, False, 80, 80, 80, 80) == -35000
    assert certify_sandpile_gaba_gate_bps(None, 80, 80, 80, 80, 80) == -31000
    assert certify_sandpile_gaba_gate_bps(80.0, 80, 80, 80, 80, 80) == -31000
    assert certify_sandpile_gaba_gate_bps("80", 80, 80, 80, 80, 80) == -31000
    assert certify_sandpile_gaba_gate_bps(101, 80, 80, 80, 80, 80) == -31000
    assert certify_sandpile_gaba_gate_bps(59, 60, 60, 60, 60, 60) == -28500
    assert certify_sandpile_gaba_gate_bps(60, 60, 60, 60, 60, 60) == 6600
    assert certify_sandpile_gaba_gate_bps(60, 60, 60, 60, 60, 60) - certify_sandpile_gaba_gate_bps(59, 60, 60, 60, 60, 60) == 35100
    assert certify_sandpile_gaba_gate_bps(100, 100, 100, 100, 100, 100) == 119400

    h = (
        certify_sandpile_gaba_gate_bps(71, 71, 70, 70, 70, 70)
        - certify_sandpile_gaba_gate_bps(71, 70, 70, 70, 70, 70)
        - certify_sandpile_gaba_gate_bps(70, 71, 70, 70, 70, 70)
        + certify_sandpile_gaba_gate_bps(70, 70, 70, 70, 70, 70)
    )
    assert h == 2


def test_showcase_benchmark_receipt_and_hygiene() -> None:
    res = run_showcase_benchmark()
    assert res["cost_usd"] == 0.0
    assert res["chr36_count"] == 0
    assert res["co_names"] == []
    assert res["gate_max_bps"] == 119400
    assert len(str(res["receipt_sha256"])) == 64
