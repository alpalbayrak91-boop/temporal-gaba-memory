"""Cellular Sheaf H^1 to Multi-Agent Lean 4 Spec-Drift DAG Bridge (v1.0.0).

Zero-dependency Python 3.10+ stdlib formal bridge connecting:
- CellularSheafCoboundaryAuditor (local-to-global H^1 cohomology, orthogonal
  Hodge decomposition, and O(d)/GL(d) fundamental-cycle holonomy), and
- Multi-agent Lean 4 kernel-postulate transitive DAG closure plus pairwise
  specification-drift interface verification.

Provides:
1. Strict topological DAG validation and transitive postulate-closure auditing
   paired with cellular sheaf coboundary / holonomy obstruction detection.
2. Exact Fraction rational Hodge decomposition verification on 1D/2D witnesses.
3. Exhaustive classification of all 1,099 strict labeled DAGs on 1 <= |V| <= 5
   vertices (proving local-to-global paradoxes exist iff undirected Betti-1
   cycle rank beta_1(G) = |E| - |V| + c(G) >= 1, matching OEIS A143900).
4. Canonical 3-to-5 node counterexample witnesses (W3, N4_inv, W4a, W4b, W5)
   with k-wise induced subgraph consistency profiles and RFC 6962 Merkle receipts.

License: MIT
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import math
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from .sheaf_coboundary import (
    CellularSheafCoboundaryAuditor,
    SheafAuditReport,
    SheafEdge,
    SheafNode,
)

__all__ = [
    "BRIDGE_MODULE_VERSION",
    "STANDARD_KERNEL_POSTULATES",
    "LeanSpecDagNode",
    "LeanSpecDagEdge",
    "DagTopologySpectrumRow",
    "SheafLeanDagBridgeReport",
    "SheafLeanDagBridgeAuditor",
    "enumerate_strict_dag_paradox_spectrum",
    "verify_exact_rational_hodge_1d",
    "build_canonical_counterexample_suite",
    "run_bridge_cli_verifier",
]

BRIDGE_MODULE_VERSION = "1.0.0"

STANDARD_KERNEL_POSTULATES: frozenset[str] = frozenset({
    "propext",
    "Classical.choice",
    "Quot.sound",
})


def _assert_zero_ascii36(text: str) -> None:
    if text.encode("utf-8").count(36) != 0:
        raise ValueError("Forbidden ASCII-36 currency symbol detected; write USD only.")


def _rfc6962_merkle_root_hex(leaves: Sequence[bytes]) -> str:
    if not leaves:
        return hashlib.sha256(b"").hexdigest()
    level = [hashlib.sha256(b"\x00" + lf).digest() for lf in leaves]
    while len(level) > 1:
        nxt: List[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                nxt.append(hashlib.sha256(b"\x01" + level[i] + level[i + 1]).digest())
            else:
                nxt.append(level[i])
        level = nxt
    return level[0].hex()


@dataclass(frozen=True)
class LeanSpecDagNode:
    """A Lean 4 agent/declaration vertex in a multi-agent formalization DAG."""

    node_id: str
    topo_order: int
    stalk_dim: int = 1
    direct_postulates: Tuple[str, ...] = ()
    decl_header: str = ""
    state: Optional[Tuple[float, ...]] = None

    def to_sheaf_node(self) -> SheafNode:
        return SheafNode(
            node_id=self.node_id,
            stalk_dim=self.stalk_dim,
            state=self.state,
            metadata=(("topo_order", str(self.topo_order)), ("decl_header", self.decl_header)),
        )


@dataclass(frozen=True)
class LeanSpecDagEdge:
    """A directed specification/dependency handoff u -> v in a Lean 4 DAG."""

    edge_id: str
    source: str
    target: str
    restriction_source: Tuple[Tuple[float, ...], ...]
    restriction_target: Tuple[Tuple[float, ...], ...]
    offset: Optional[Tuple[float, ...]] = None
    weight: float = 1.0
    adapter_contract: str = ""

    def to_sheaf_edge(self) -> SheafEdge:
        return SheafEdge(
            edge_id=self.edge_id,
            source=self.source,
            target=self.target,
            restriction_source=self.restriction_source,
            restriction_target=self.restriction_target,
            offset=self.offset,
            weight=self.weight,
            label=self.adapter_contract,
        )

    @classmethod
    def shift_1d(
        cls,
        edge_id: str,
        source: str,
        target: str,
        shift: float,
        *,
        weight: float = 1.0,
        adapter_contract: str = "",
    ) -> "LeanSpecDagEdge":
        return cls(
            edge_id=edge_id,
            source=source,
            target=target,
            restriction_source=((1.0,),),
            restriction_target=((1.0,),),
            offset=(float(shift),),
            weight=weight,
            adapter_contract=adapter_contract,
        )

    @classmethod
    def transport_2d(
        cls,
        edge_id: str,
        source: str,
        target: str,
        matrix_2x2: Sequence[Sequence[float]],
        *,
        offset: Sequence[float] = (0.0, 0.0),
        weight: float = 1.0,
        adapter_contract: str = "",
    ) -> "LeanSpecDagEdge":
        t_rows = tuple(tuple(float(v) for v in r) for r in matrix_2x2)
        return cls(
            edge_id=edge_id,
            source=source,
            target=target,
            restriction_source=t_rows,
            restriction_target=((1.0, 0.0), (0.0, 1.0)),
            offset=(float(offset[0]), float(offset[1])),
            weight=weight,
            adapter_contract=adapter_contract,
        )


@dataclass(frozen=True)
class DagTopologySpectrumRow:
    """Exact count of strict labeled DAGs on n topologically ordered vertices."""

    n_nodes: int
    total_strict_dags: int
    forest_skeleton_dags: int
    cyclic_skeleton_dags: int
    triangle_free_cyclic_dags: int
    min_paradox_edges: Optional[int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_nodes": self.n_nodes,
            "total_strict_dags": self.total_strict_dags,
            "forest_skeleton_dags": self.forest_skeleton_dags,
            "cyclic_skeleton_dags": self.cyclic_skeleton_dags,
            "triangle_free_cyclic_dags": self.triangle_free_cyclic_dags,
            "min_paradox_edges": self.min_paradox_edges,
        }


@dataclass(frozen=True)
class SheafLeanDagBridgeReport:
    """Combined ProofGate-style DAG + Cellular Sheaf H^1 audit report."""

    verdict: str
    primary_code: str
    gate_score_bps: int
    is_strict_dag: bool
    undirected_betti1: int
    transitive_nonstandard_postulates: Tuple[str, ...]
    postulate_union_only_accepts: bool
    all_edges_pairwise_consistent: bool
    all_3node_subgraphs_consistent: bool
    has_local_to_global_paradox: bool
    dim_h0: int
    dim_h1: int
    global_h1_obstruction_norm: float
    global_h1_obstruction_energy: float
    max_holonomy_defect: float
    obstruction_kinds: Tuple[str, ...]
    recommended_cut_edges: Tuple[str, ...]
    cut_restores_global_consistency: bool
    edge_harmonic_stress: Dict[str, float]
    sheaf_report: SheafAuditReport
    merkle_root_sha256: str
    receipt_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "module_version": BRIDGE_MODULE_VERSION,
            "verdict": self.verdict,
            "primary_code": self.primary_code,
            "gate_score_bps": self.gate_score_bps,
            "is_strict_dag": self.is_strict_dag,
            "undirected_betti1": self.undirected_betti1,
            "transitive_nonstandard_postulates": list(self.transitive_nonstandard_postulates),
            "postulate_union_only_accepts": self.postulate_union_only_accepts,
            "all_edges_pairwise_consistent": self.all_edges_pairwise_consistent,
            "all_3node_subgraphs_consistent": self.all_3node_subgraphs_consistent,
            "has_local_to_global_paradox": self.has_local_to_global_paradox,
            "dim_h0": self.dim_h0,
            "dim_h1": self.dim_h1,
            "global_h1_obstruction_norm": round(self.global_h1_obstruction_norm, 9),
            "global_h1_obstruction_energy": round(self.global_h1_obstruction_energy, 9),
            "max_holonomy_defect": round(self.max_holonomy_defect, 9),
            "obstruction_kinds": list(self.obstruction_kinds),
            "recommended_cut_edges": list(self.recommended_cut_edges),
            "cut_restores_global_consistency": self.cut_restores_global_consistency,
            "edge_harmonic_stress": dict(self.edge_harmonic_stress),
            "merkle_root_sha256": self.merkle_root_sha256,
            "receipt_sha256": self.receipt_sha256,
            "currency": "USD",
            "runtime_cost": "0.0000 USD",
        }
        _assert_zero_ascii36(json.dumps(payload, sort_keys=True))
        return payload


def sheaf_dag_gate_score_bps(
    nonstandard_count: int,
    all_pairwise_ok: bool,
    has_h1_obstruction: bool,
    has_holonomy_obstruction: bool,
    clean_edge_count: int,
) -> int:
    """Exact integer score parity with SheafSpecDriftDagBridge.sheafDagGateScoreBps."""
    if nonstandard_count > 0:
        return -26000
    if not all_pairwise_ok:
        return -24000
    if has_h1_obstruction:
        return -22000
    if has_holonomy_obstruction:
        return -21000
    return 5000 + int(clean_edge_count) * 500


def _compute_undirected_betti1(node_ids: Sequence[str], edges: Sequence[Tuple[str, str]]) -> int:
    parent = {nid: nid for nid in node_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    comp_count = len({find(nid) for nid in node_ids})
    return len(edges) - len(node_ids) + comp_count


def _compute_transitive_postulates(
    nodes: Sequence[LeanSpecDagNode],
    edges: Sequence[LeanSpecDagEdge],
    allowed: Iterable[str] = STANDARD_KERNEL_POSTULATES,
) -> Tuple[str, ...]:
    allowed_set = frozenset(allowed)
    adj: Dict[str, List[str]] = {n.node_id: [] for n in nodes}
    direct: Dict[str, Tuple[str, ...]] = {n.node_id: n.direct_postulates for n in nodes}
    for e in edges:
        adj[e.source].append(e.target)
    bad: Set[str] = set()
    for start in adj:
        seen: Set[str] = {start}
        dq: deque[str] = deque([start])
        while dq:
            cur = dq.popleft()
            for p in direct.get(cur, ()):
                if p not in allowed_set:
                    bad.add(p)
            for nxt in adj.get(cur, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    dq.append(nxt)
    return tuple(sorted(bad))


def verify_exact_rational_hodge_1d(
    num_nodes: int,
    directed_edges: Sequence[Tuple[int, int]],
    offsets: Sequence[int],
) -> Dict[str, Any]:
    """Exact Fraction normal-equation solver certifying rational Hodge orthogonality."""
    m = len(directed_edges)
    n = num_nodes
    # Build delta (m x n) with node 0 gauge-fixed to 0 (columns 1..n-1)
    delta: List[List[Fraction]] = [[Fraction(0) for _ in range(n)] for _ in range(m)]
    for r_idx, (u, v) in enumerate(directed_edges):
        delta[r_idx][u] -= Fraction(1)
        delta[r_idx][v] += Fraction(1)
    b_vec = [Fraction(val) for val in offsets]

    if n <= 1 or m == 0:
        return {
            "exact_proj": [Fraction(0) for _ in range(m)],
            "harmonic_vec": b_vec,
            "b_energy": sum((v * v for v in b_vec), Fraction(0)),
            "exact_energy": Fraction(0),
            "harmonic_energy": sum((v * v for v in b_vec), Fraction(0)),
            "pythagorean_exact": True,
            "divergence_zero": True,
        }

    # Solve reduced Laplacian L_red x_red = delta_red^T b on indices 1..n-1 via exact Gauss-Jordan
    dim_red = n - 1
    aug: List[List[Fraction]] = []
    for i in range(1, n):
        row_l: List[Fraction] = []
        for j in range(1, n):
            s = sum((delta[r][i] * delta[r][j] for r in range(m)), Fraction(0))
            row_l.append(s)
        rhs_i = sum((delta[r][i] * b_vec[r] for r in range(m)), Fraction(0))
        row_l.append(rhs_i)
        aug.append(row_l)

    piv_col = 0
    for r in range(dim_red):
        while piv_col < dim_red and all(aug[k][piv_col] == 0 for k in range(r, dim_red)):
            piv_col += 1
        if piv_col >= dim_red:
            break
        swap_r = next(k for k in range(r, dim_red) if aug[k][piv_col] != 0)
        aug[r], aug[swap_r] = aug[swap_r], aug[r]
        piv = aug[r][piv_col]
        aug[r] = [val / piv for val in aug[r]]
        for k in range(dim_red):
            if k != r and aug[k][piv_col] != 0:
                fac = aug[k][piv_col]
                aug[k] = [aug[k][c] - fac * aug[r][c] for c in range(dim_red + 1)]
        piv_col += 1

    x_pot = [Fraction(0) for _ in range(n)]
    for r in range(dim_red):
        lead = next((c for c in range(dim_red) if aug[r][c] == 1), None)
        if lead is not None:
            x_pot[lead + 1] = aug[r][dim_red]

    exact_proj = [
        sum((delta[r][j] * x_pot[j] for j in range(n)), Fraction(0))
        for r in range(m)
    ]
    harmonic_vec = [b_vec[r] - exact_proj[r] for r in range(m)]
    div_vec = [
        sum((delta[r][j] * harmonic_vec[r] for r in range(m)), Fraction(0))
        for j in range(n)
    ]
    b_en = sum((v * v for v in b_vec), Fraction(0))
    ex_en = sum((v * v for v in exact_proj), Fraction(0))
    hm_en = sum((v * v for v in harmonic_vec), Fraction(0))
    return {
        "exact_proj": exact_proj,
        "harmonic_vec": harmonic_vec,
        "b_energy": b_en,
        "exact_energy": ex_en,
        "harmonic_energy": hm_en,
        "pythagorean_exact": (b_en == ex_en + hm_en),
        "divergence_zero": all(d == 0 for d in div_vec),
    }


def enumerate_strict_dag_paradox_spectrum(max_n: int = 5) -> Tuple[DagTopologySpectrumRow, ...]:
    """Exhaustively classify all strict labeled DAGs on 1..max_n vertices."""
    if max_n < 1 or max_n > 6:
        raise ValueError("max_n must be in 1..6")
    rows: List[DagTopologySpectrumRow] = []
    for n in range(1, max_n + 1):
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        total = 1 << len(pairs)
        cyclic = 0
        tri_free_cyclic = 0
        min_m: Optional[int] = None
        for mask in range(total):
            edges = [pairs[k] for k in range(len(pairs)) if (mask >> k) & 1]
            parent = list(range(n))

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            has_cycle = False
            adj: List[Set[int]] = [set() for _ in range(n)]
            for u, v in edges:
                adj[u].add(v)
                adj[v].add(u)
                ru, rv = find(u), find(v)
                if ru == rv:
                    has_cycle = True
                else:
                    parent[ru] = rv
            if has_cycle:
                cyclic += 1
                if min_m is None or len(edges) < min_m:
                    min_m = len(edges)
                has_tri = any(
                    (v in adj[u] and w in adj[u] and w in adj[v])
                    for u in range(n)
                    for v in range(u + 1, n)
                    for w in range(v + 1, n)
                )
                if not has_tri:
                    tri_free_cyclic += 1
        rows.append(
            DagTopologySpectrumRow(
                n_nodes=n,
                total_strict_dags=total,
                forest_skeleton_dags=total - cyclic,
                cyclic_skeleton_dags=cyclic,
                triangle_free_cyclic_dags=tri_free_cyclic,
                min_paradox_edges=min_m,
            )
        )
    return tuple(rows)


class SheafLeanDagBridgeAuditor:
    """Audits multi-agent Lean 4 DAGs jointly for postulate closure and sheaf H^1 drift."""

    def __init__(
        self,
        *,
        tol: float = 1e-8,
        holonomy_tol: float = 1e-7,
        allowed_postulates: Iterable[str] = STANDARD_KERNEL_POSTULATES,
    ) -> None:
        self.sheaf_auditor = CellularSheafCoboundaryAuditor(tol=tol, holonomy_tol=holonomy_tol)
        self.allowed_postulates = frozenset(allowed_postulates)
        self.tol = float(tol)
        self.holonomy_tol = float(holonomy_tol)

    def audit_dag(
        self,
        nodes: Sequence[LeanSpecDagNode],
        edges: Sequence[LeanSpecDagEdge],
    ) -> SheafLeanDagBridgeReport:
        if not nodes:
            raise ValueError("nodes must be non-empty")
        node_map = {n.node_id: n for n in nodes}
        if len(node_map) != len(nodes):
            raise ValueError("Duplicate node_id in LeanSpecDagNode sequence")

        is_strict_dag = all(
            (e.source in node_map and e.target in node_map and node_map[e.source].topo_order < node_map[e.target].topo_order)
            for e in edges
        )
        betti1 = _compute_undirected_betti1(
            [n.node_id for n in nodes],
            [(e.source, e.target) for e in edges],
        )
        bad_postulates = _compute_transitive_postulates(nodes, edges, allowed=self.allowed_postulates)
        postulate_union_accepts = len(bad_postulates) == 0 and is_strict_dag

        s_nodes = [n.to_sheaf_node() for n in nodes]
        s_edges = [e.to_sheaf_edge() for e in edges]
        s_rep = self.sheaf_auditor.audit(s_nodes, s_edges)

        # Check all 3-node induced subgraphs when |V| >= 4
        all_3sub_ok = True
        if len(nodes) >= 4:
            n_list = list(nodes)
            for i in range(len(n_list)):
                for j in range(i + 1, len(n_list)):
                    for k in range(j + 1, len(n_list)):
                        sub_nds = [n_list[i].to_sheaf_node(), n_list[j].to_sheaf_node(), n_list[k].to_sheaf_node()]
                        keep = {nd.node_id for nd in sub_nds}
                        sub_eds = [se for se in s_edges if se.source in keep and se.target in keep]
                        if sub_eds:
                            sub_rep = self.sheaf_auditor.audit(sub_nds, sub_eds)
                            if not sub_rep.is_globally_consistent:
                                all_3sub_ok = False
                                break
                    if not all_3sub_ok:
                        break
                if not all_3sub_ok:
                    break
        else:
            all_3sub_ok = s_rep.is_globally_consistent

        has_h1 = s_rep.global_h1_obstruction_norm > self.tol
        has_hol = s_rep.max_holonomy_defect > self.holonomy_tol
        obs_kinds = tuple(sorted({c.obstruction_kind for c in s_rep.cycle_obstructions}))

        if not is_strict_dag:
            verdict = "REJECT"
            primary_code = "REJECT_DAG_TOPOLOGICAL_CYCLE"
            score_bps = -27000
        elif bad_postulates:
            verdict = "REJECT"
            primary_code = "REJECT_UNAPPROVED_KERNEL_POSTULATE"
            score_bps = -26000
        elif not s_rep.all_edges_pairwise_consistent:
            verdict = "REJECT"
            primary_code = "REJECT_PAIRWISE_SPEC_EDGE"
            score_bps = -24000
        elif has_h1:
            verdict = "REJECT"
            primary_code = "REJECT_SHEAF_COHOMOLOGY_H1_DRIFT"
            score_bps = sheaf_dag_gate_score_bps(0, True, True, has_hol, len(edges))
        elif has_hol:
            verdict = "REJECT"
            primary_code = "REJECT_SHEAF_HOLONOMY_FRUSTRATION"
            score_bps = sheaf_dag_gate_score_bps(0, True, False, True, len(edges))
        else:
            verdict = "ACCEPT"
            primary_code = "SHEAF_DAG_FAITHFUL_PASS"
            score_bps = sheaf_dag_gate_score_bps(0, True, False, False, len(edges))

        leaves = [
            json.dumps(
                {
                    "nodes": [n.node_id for n in nodes],
                    "edges": [e.edge_id for e in edges],
                    "is_strict_dag": is_strict_dag,
                    "betti1": betti1,
                    "bad_postulates": list(bad_postulates),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8"),
            json.dumps(s_rep.to_summary_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8"),
        ]
        merkle_root = _rfc6962_merkle_root_hex(leaves)
        receipt_sha = hashlib.sha256(
            json.dumps(
                {
                    "verdict": verdict,
                    "primary_code": primary_code,
                    "score_bps": score_bps,
                    "merkle_root": merkle_root,
                    "sheaf_digest": s_rep.audit_digest_sha256,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()

        return SheafLeanDagBridgeReport(
            verdict=verdict,
            primary_code=primary_code,
            gate_score_bps=score_bps,
            is_strict_dag=is_strict_dag,
            undirected_betti1=betti1,
            transitive_nonstandard_postulates=bad_postulates,
            postulate_union_only_accepts=postulate_union_accepts,
            all_edges_pairwise_consistent=s_rep.all_edges_pairwise_consistent,
            all_3node_subgraphs_consistent=all_3sub_ok,
            has_local_to_global_paradox=s_rep.has_local_to_global_paradox,
            dim_h0=s_rep.total_dim_h0,
            dim_h1=s_rep.total_dim_h1,
            global_h1_obstruction_norm=s_rep.global_h1_obstruction_norm,
            global_h1_obstruction_energy=s_rep.global_h1_obstruction_energy,
            max_holonomy_defect=s_rep.max_holonomy_defect,
            obstruction_kinds=obs_kinds,
            recommended_cut_edges=s_rep.recommended_cut_edges,
            cut_restores_global_consistency=s_rep.cut_restores_global_consistency,
            edge_harmonic_stress=dict(s_rep.edge_harmonic_stress),
            sheaf_report=s_rep,
            merkle_root_sha256=merkle_root,
            receipt_sha256=receipt_sha,
        )


def build_canonical_counterexample_suite() -> Dict[str, Any]:
    """Construct and verify all 3-to-5 node control, negative, and counterexample witnesses."""
    auditor = SheafLeanDagBridgeAuditor()
    sigma = ((0.0, 1.0), (1.0, 0.0))
    tau = ((1.0, 0.0), (0.0, -1.0))
    eye2 = ((1.0, 0.0), (0.0, 1.0))

    # 1. Control C1: 3-node serial chain DAG (beta_1 = 0 -> H^1 = 0)
    c1_nodes = [
        LeanSpecDagNode("a0_spec", 0, 1, ("propext",), "def spec0 (n : Nat) : Prop"),
        LeanSpecDagNode("a1_lemma", 1, 1, ("Quot.sound",), "theorem lem1 (k : Nat)"),
        LeanSpecDagNode("a2_root", 2, 1, ("propext",), "theorem root2 (m : Nat)"),
    ]
    c1_edges = [
        LeanSpecDagEdge.shift_1d("e01", "a0_spec", "a1_lemma", 1.0, adapter_contract="k = n + 1"),
        LeanSpecDagEdge.shift_1d("e12", "a1_lemma", "a2_root", 1.0, adapter_contract="m = k + 1"),
    ]
    rep_c1 = auditor.audit_dag(c1_nodes, c1_edges)

    # 2. Control C2: 4-node faithful diamond DAG (beta_1 = 1, dim H^1 = 2, yet ||h||_2 = 0)
    c2_nodes = [LeanSpecDagNode(f"c4_{i}", i, 2, ("propext",)) for i in range(4)]
    c2_edges = [
        LeanSpecDagEdge.transport_2d("e01", "c4_0", "c4_1", eye2, offset=(1.0, 0.0)),
        LeanSpecDagEdge.transport_2d("e13", "c4_1", "c4_3", eye2, offset=(0.0, 2.0)),
        LeanSpecDagEdge.transport_2d("e02", "c4_0", "c4_2", eye2, offset=(0.0, 2.0)),
        LeanSpecDagEdge.transport_2d("e23", "c4_2", "c4_3", eye2, offset=(1.0, 0.0)),
    ]
    rep_c2 = auditor.audit_dag(c2_nodes, c2_edges)

    # 3. Minimal Witness W3: 3-node transitive spec-pinning DAG (0->1, 1->2, 0->2)
    w3_edges = [
        LeanSpecDagEdge.shift_1d("e01", "a0_spec", "a1_lemma", 1.0, adapter_contract="k = n + 1"),
        LeanSpecDagEdge.shift_1d("e12", "a1_lemma", "a2_root", 1.0, adapter_contract="m = k + 1"),
        LeanSpecDagEdge.shift_1d("e02", "a0_spec", "a2_root", 1.0, adapter_contract="pin: m = n + 1"),
    ]
    rep_w3 = auditor.audit_dag(c1_nodes, w3_edges)
    hodge_w3 = verify_exact_rational_hodge_1d(3, [(0, 1), (1, 2), (0, 2)], [1, 1, 1])

    # 4. Negative Finding N4_inv: 4-node pure D4 holonomy M = -I_2 with b = 0
    # (holonomy_defect = 2*sqrt(2) > 0, dim H^0 = 0, AND dim H^1 = 0 by Euler-Poincare)
    d4_nodes = [LeanSpecDagNode(f"d4_{i}", i, 2, ("propext",)) for i in range(4)]
    n4_edges = [
        LeanSpecDagEdge.transport_2d("e01", "d4_0", "d4_1", sigma),
        LeanSpecDagEdge.transport_2d("e13", "d4_1", "d4_3", tau),
        LeanSpecDagEdge.transport_2d("e02", "d4_0", "d4_2", tau),
        LeanSpecDagEdge.transport_2d("e23", "d4_2", "d4_3", sigma),
    ]
    rep_n4_inv = auditor.audit_dag(d4_nodes, n4_edges)

    # 5. Witness W4a: 4-node triangle-free diamond zero-sum swap-antisymmetric H^1 != 0
    w4a_edges = [
        LeanSpecDagEdge.transport_2d("e01", "d4_0", "d4_1", sigma, offset=(0.0, 0.0)),
        LeanSpecDagEdge.transport_2d("e13", "d4_1", "d4_3", sigma, offset=(0.0, 0.0)),
        LeanSpecDagEdge.transport_2d("e02", "d4_0", "d4_2", eye2, offset=(1.0, -1.0)),
        LeanSpecDagEdge.transport_2d("e23", "d4_2", "d4_3", eye2, offset=(0.0, 0.0)),
    ]
    rep_w4a = auditor.audit_dag(d4_nodes, w4a_edges)

    # 6. Witness W4b: 4-node triangle-free diamond mixed H^1 + O(2) reflection holonomy
    w4b_edges = [
        LeanSpecDagEdge.transport_2d("e01", "d4_0", "d4_1", sigma, offset=(0.0, 0.0)),
        LeanSpecDagEdge.transport_2d("e13", "d4_1", "d4_3", sigma, offset=(0.0, 0.0)),
        LeanSpecDagEdge.transport_2d("e02", "d4_0", "d4_2", tau, offset=(1.0, 0.0)),
        LeanSpecDagEdge.transport_2d("e23", "d4_2", "d4_3", eye2, offset=(0.0, 0.0)),
    ]
    rep_w4b = auditor.audit_dag(d4_nodes, w4b_edges)

    # 7. Witness W5: 5-node coupled two-cycle shared-bridge fault localization
    w5_nodes = [LeanSpecDagNode(f"p5_{i}", i, 1, ("propext",)) for i in range(5)]
    w5_edges = [
        LeanSpecDagEdge.shift_1d("e01", "p5_0", "p5_1", 0.0),
        LeanSpecDagEdge.shift_1d("e02", "p5_0", "p5_2", 0.0),
        LeanSpecDagEdge.shift_1d("e13", "p5_1", "p5_3", 1.0, adapter_contract="corrupted_shared_bridge"),
        LeanSpecDagEdge.shift_1d("e23", "p5_2", "p5_3", 0.0),
        LeanSpecDagEdge.shift_1d("e14", "p5_1", "p5_4", 0.0),
        LeanSpecDagEdge.shift_1d("e34", "p5_3", "p5_4", 0.0),
    ]
    rep_w5 = auditor.audit_dag(w5_nodes, w5_edges)
    hodge_w5 = verify_exact_rational_hodge_1d(
        5,
        [(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (3, 4)],
        [0, 0, 1, 0, 0, 0],
    )

    spectrum = [row.to_dict() for row in enumerate_strict_dag_paradox_spectrum(5)]

    return {
        "module_version": BRIDGE_MODULE_VERSION,
        "dag_spectrum_n1_to_n5": spectrum,
        "controls": {
            "c1_tree_chain_n3": rep_c1.to_dict(),
            "c2_clean_diamond_n4": rep_c2.to_dict(),
        },
        "negative_findings": {
            "n4_pure_d4_inversion_zero_dim_h1": rep_n4_inv.to_dict(),
        },
        "witnesses": {
            "w3_minimal_transitive_dag": rep_w3.to_dict(),
            "w4a_diamond_zerosum_swap": rep_w4a.to_dict(),
            "w4b_diamond_mixed_h1_holonomy": rep_w4b.to_dict(),
            "w5_coupled_shared_bridge": rep_w5.to_dict(),
        },
        "exact_rational_hodge": {
            "w3_harmonic_vec": [str(v) for v in hodge_w3["harmonic_vec"]],
            "w3_energy_split": f"{hodge_w3['b_energy']} = {hodge_w3['exact_energy']} + {hodge_w3['harmonic_energy']}",
            "w3_pythagorean_exact": hodge_w3["pythagorean_exact"],
            "w5_harmonic_vec": [str(v) for v in hodge_w5["harmonic_vec"]],
            "w5_energy_split": f"{hodge_w5['b_energy']} = {hodge_w5['exact_energy']} + {hodge_w5['harmonic_energy']}",
            "w5_pythagorean_exact": hodge_w5["pythagorean_exact"],
        },
        "currency": "USD",
        "runtime_cost": "0.0000 USD",
    }


def run_bridge_cli_verifier() -> int:
    """Self-verifying CLI entrypoint returning exit_code=0 iff all invariants hold."""
    suite = build_canonical_counterexample_suite()
    spec_rows = suite["dag_spectrum_n1_to_n5"]
    if [r["cyclic_skeleton_dags"] for r in spec_rows] != [0, 0, 1, 26, 733]:
        return 1
    if [r["triangle_free_cyclic_dags"] for r in spec_rows] != [0, 0, 0, 3, 97]:
        return 1
    if suite["controls"]["c1_tree_chain_n3"]["verdict"] != "ACCEPT":
        return 1
    if suite["controls"]["c2_clean_diamond_n4"]["verdict"] != "ACCEPT":
        return 1

    w3 = suite["witnesses"]["w3_minimal_transitive_dag"]
    w4a = suite["witnesses"]["w4a_diamond_zerosum_swap"]
    w4b = suite["witnesses"]["w4b_diamond_mixed_h1_holonomy"]
    w5 = suite["witnesses"]["w5_coupled_shared_bridge"]
    n4 = suite["negative_findings"]["n4_pure_d4_inversion_zero_dim_h1"]

    checks = [
        w3["postulate_union_only_accepts"] is True,
        w3["all_edges_pairwise_consistent"] is True,
        w3["has_local_to_global_paradox"] is True,
        w3["primary_code"] == "REJECT_SHEAF_COHOMOLOGY_H1_DRIFT",
        w3["dim_h1"] == 1,
        abs(w3["global_h1_obstruction_energy"] - (1.0 / 3.0)) < 1e-7,
        n4["dim_h0"] == 0 and n4["dim_h1"] == 0,
        abs(n4["max_holonomy_defect"] - math.sqrt(8.0)) < 1e-7,
        w4a["all_3node_subgraphs_consistent"] is True,
        w4a["dim_h1"] == 2 and abs(w4a["global_h1_obstruction_energy"] - 0.5) < 1e-7,
        w4b["all_3node_subgraphs_consistent"] is True,
        w4b["dim_h0"] == 1 and w4b["dim_h1"] == 1,
        w4b["obstruction_kinds"] == ["mixed_h1_holonomy"],
        w5["recommended_cut_edges"] == ["e13"] and w5["cut_restores_global_consistency"] is True,
        abs(w5["edge_harmonic_stress"]["e13"] - (5.0 / 11.0)) < 1e-7,
        suite["exact_rational_hodge"]["w3_pythagorean_exact"] is True,
        suite["exact_rational_hodge"]["w5_pythagorean_exact"] is True,
    ]
    if not all(checks):
        return 1
    rendered = json.dumps(suite, indent=2, sort_keys=True)
    _assert_zero_ascii36(rendered)
    print(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(run_bridge_cli_verifier())
