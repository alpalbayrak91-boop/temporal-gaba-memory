# SPDX-License-Identifier: MIT
"""Exact-rational Weighted Law of Total Covariance & Simpson Sign-Reversal Guard.

Zero-dependency Python companion to ``formal/Konu10GeneralWeightedSimpsonCovDecomp.lean``.
Detects composition-driven Simpson sign reversals when heterogeneous memory strata
(branches, time horizons, or epistemic contexts) are pooled under non-uniform
GABA inhibitory weights w_i > 0:

  1. Exact SXY & Cov conservation: Cov_total = Cov_between + Cov_within
  2. Exact SXX & Var conservation: Var_total = Var_between + Var_within
  3. Exact OLS slope convex combination:
       b_total = (Var_between / Var_total) * b_between
               + (Var_within  / Var_total) * b_within
  4. Necessary & sufficient Simpson sign-reversal test:
       Cov_total < 0  <=>  Cov_between < -Cov_within
     forcing between_share = Cov_between / Cov_total >= 1 (and > 1 if Cov_within > 0).
  5. Stratum-deconfounded Incumbent-as-Ingredient (IaI) candidate selection for
     branch-stratified evolutionary AST synthesis pools.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Dict, List, Mapping, Sequence, Tuple, Union

NumericInput = Union[int, float, str, Fraction]


@dataclass(frozen=True)
class WeightedObs:
    """Single weighted bivariate observation (w, x, y) over exact rationals."""

    w: Fraction
    x: Fraction
    y: Fraction


@dataclass(frozen=True)
class IncumbentCandidate:
    """Branch-stratified evolutionary AST candidate with GABA weight, Vendi score, and fitness."""

    candidate_id: str
    stratum_id: str
    gaba_weight: NumericInput
    vendi_diversity_x: NumericInput
    verified_fitness_y: NumericInput


@dataclass(frozen=True)
class StratumIncumbentSelection:
    """Comparison between naive pooled ranking and Simpson-safe stratum-centered IaI selection."""

    audit_report: "SimpsonAuditReport"
    pooled_top_id: str
    deconfounded_top_id: str
    selection_changed: bool
    deconfounded_scores: Tuple[Tuple[str, Fraction], ...]


@dataclass(frozen=True)
class SimpsonAuditReport:
    """Exact-rational covariance/variance decomposition and Simpson audit report."""

    group_count: int
    observation_count: int
    total_weight: Fraction
    mean_x: Fraction
    mean_y: Fraction
    sxy_total: Fraction
    sxy_between: Fraction
    sxy_within: Fraction
    sxx_total: Fraction
    sxx_between: Fraction
    sxx_within: Fraction
    cov_total: Fraction
    cov_between: Fraction
    cov_within: Fraction
    var_total: Fraction
    var_between: Fraction
    var_within: Fraction
    per_group_sxy: Tuple[Fraction, ...]
    per_group_sxx: Tuple[Fraction, ...]
    b_total: Fraction | None
    b_between: Fraction | None
    b_within: Fraction | None
    between_share: Fraction | None
    simpson_reversal_neg_pooled: bool
    simpson_reversal_pos_pooled: bool
    stratum_confounding_alert: bool

    def to_summary_dict(self) -> Dict[str, object]:
        """Serialize exact rational strings and rounded floats for JSON/CLI output."""
        return {
            "group_count": self.group_count,
            "observation_count": self.observation_count,
            "total_weight": str(self.total_weight),
            "sxy_total": str(self.sxy_total),
            "sxy_between": str(self.sxy_between),
            "sxy_within": str(self.sxy_within),
            "cov_total": str(self.cov_total),
            "cov_between": str(self.cov_between),
            "cov_within": str(self.cov_within),
            "var_total": str(self.var_total),
            "var_between": str(self.var_between),
            "var_within": str(self.var_within),
            "per_group_sxy": [str(v) for v in self.per_group_sxy],
            "b_total": str(self.b_total) if self.b_total is not None else None,
            "b_between": str(self.b_between) if self.b_between is not None else None,
            "b_within": str(self.b_within) if self.b_within is not None else None,
            "between_share": str(self.between_share) if self.between_share is not None else None,
            "between_share_float": (
                round(float(self.between_share), 6) if self.between_share is not None else None
            ),
            "simpson_reversal_neg_pooled": self.simpson_reversal_neg_pooled,
            "simpson_reversal_pos_pooled": self.simpson_reversal_pos_pooled,
            "stratum_confounding_alert": self.stratum_confounding_alert,
        }


def _to_exact_fraction(value: NumericInput, *, float_scale: int = 1_000_000) -> Fraction:
    """Convert numeric input to exact Fraction, rejecting bool and non-finite floats."""
    if isinstance(value, bool):
        raise TypeError("bool is not a valid numeric value for exact rational arithmetic")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, str):
        return Fraction(value.strip())
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float is not permitted: {value!r}")
        return Fraction(round(value * float_scale), float_scale)
    raise TypeError(f"Unsupported numeric type: {type(value).__name__}")


def decompose_weighted_groups(
    groups: Sequence[Sequence[Union[WeightedObs, Tuple[NumericInput, NumericInput, NumericInput]]]],
    *,
    float_scale: int = 1_000_000,
) -> SimpsonAuditReport:
    """Compute exact-rational Law of Total Covariance & Simpson diagnostics for arbitrary K groups."""
    if not groups:
        raise ValueError("groups must be non-empty")
    if isinstance(float_scale, bool) or not isinstance(float_scale, int):
        raise TypeError("float_scale must be a positive int")
    if float_scale <= 0:
        raise ValueError("float_scale must be strictly positive")

    parsed: List[List[WeightedObs]] = []
    obs_count = 0
    for gi, grp in enumerate(groups):
        if not grp:
            raise ValueError(f"group {gi} is empty")
        rows: List[WeightedObs] = []
        for item in grp:
            if isinstance(item, WeightedObs):
                raw_w, raw_x, raw_y = item.w, item.x, item.y
            else:
                if len(item) != 3:
                    raise ValueError(f"observation in group {gi} must have length 3")
                raw_w, raw_x, raw_y = item[0], item[1], item[2]
            w = _to_exact_fraction(raw_w, float_scale=float_scale)
            x = _to_exact_fraction(raw_x, float_scale=float_scale)
            y = _to_exact_fraction(raw_y, float_scale=float_scale)
            if w <= 0:
                raise ValueError(f"weight must be strictly positive, got {w} in group {gi}")
            rows.append(WeightedObs(w=w, x=x, y=y))
            obs_count += 1
        parsed.append(rows)

    w_tot = sum((o.w for g in parsed for o in g), Fraction(0))
    x_tot = sum((o.w * o.x for g in parsed for o in g), Fraction(0))
    y_tot = sum((o.w * o.y for g in parsed for o in g), Fraction(0))
    mx = x_tot / w_tot
    my = y_tot / w_tot

    sxy_total = sum((o.w * (o.x - mx) * (o.y - my) for g in parsed for o in g), Fraction(0))
    sxx_total = sum((o.w * (o.x - mx) * (o.x - mx) for g in parsed for o in g), Fraction(0))

    sxy_within = Fraction(0)
    sxx_within = Fraction(0)
    sxy_between = Fraction(0)
    sxx_between = Fraction(0)
    per_group_sxy: List[Fraction] = []
    per_group_sxx: List[Fraction] = []

    for g in parsed:
        wg = sum((o.w for o in g), Fraction(0))
        xg = sum((o.w * o.x for o in g), Fraction(0))
        yg = sum((o.w * o.y for o in g), Fraction(0))
        mxg = xg / wg
        myg = yg / wg
        gsxy = sum((o.w * (o.x - mxg) * (o.y - myg) for o in g), Fraction(0))
        gsxx = sum((o.w * (o.x - mxg) * (o.x - mxg) for o in g), Fraction(0))
        per_group_sxy.append(gsxy)
        per_group_sxx.append(gsxx)
        sxy_within += gsxy
        sxx_within += gsxx
        sxy_between += wg * (mxg - mx) * (myg - my)
        sxx_between += wg * (mxg - mx) * (mxg - mx)

    if sxy_total != sxy_between + sxy_within:
        raise AssertionError("Exact SXY conservation violated")
    if sxx_total != sxx_between + sxx_within:
        raise AssertionError("Exact SXX conservation violated")

    cov_total = sxy_total / w_tot
    cov_between = sxy_between / w_tot
    cov_within = sxy_within / w_tot
    var_total = sxx_total / w_tot
    var_between = sxx_between / w_tot
    var_within = sxx_within / w_tot

    b_total = (sxy_total / sxx_total) if sxx_total != 0 else None
    b_between = (sxy_between / sxx_between) if sxx_between != 0 else None
    b_within = (sxy_within / sxx_within) if sxx_within != 0 else None

    if b_total is not None and b_between is not None and b_within is not None:
        lam_b = var_between / var_total
        lam_w = var_within / var_total
        if lam_b + lam_w != Fraction(1, 1):
            raise AssertionError("Exact variance-weight convex sum violated")
        if b_total != lam_b * b_between + lam_w * b_within:
            raise AssertionError("Exact OLS slope convex decomposition violated")

    between_share = (cov_between / cov_total) if cov_total != 0 else None
    simpson_neg = (cov_within >= 0) and (cov_total < 0)
    simpson_pos = (cov_within <= 0) and (cov_total > 0)

    if simpson_neg:
        if not (cov_between < -cov_within):
            raise AssertionError("Theorem 6 (simpson_sign_reversal_iff) violated")
        if between_share is None or between_share < Fraction(1, 1):
            raise AssertionError("Theorem 8a (simpson_between_share_ge_one) violated")
        if cov_within > 0 and between_share <= Fraction(1, 1):
            raise AssertionError("Theorem 8b (simpson_between_share_gt_one) violated")
    if simpson_pos:
        if not (cov_between > -cov_within):
            raise AssertionError("Positive-pooled Simpson reversal invariant violated")
        if between_share is None or between_share < Fraction(1, 1):
            raise AssertionError("Positive-pooled between_share >= 1 violated")

    return SimpsonAuditReport(
        group_count=len(parsed),
        observation_count=obs_count,
        total_weight=w_tot,
        mean_x=mx,
        mean_y=my,
        sxy_total=sxy_total,
        sxy_between=sxy_between,
        sxy_within=sxy_within,
        sxx_total=sxx_total,
        sxx_between=sxx_between,
        sxx_within=sxx_within,
        cov_total=cov_total,
        cov_between=cov_between,
        cov_within=cov_within,
        var_total=var_total,
        var_between=var_between,
        var_within=var_within,
        per_group_sxy=tuple(per_group_sxy),
        per_group_sxx=tuple(per_group_sxx),
        b_total=b_total,
        b_between=b_between,
        b_within=b_within,
        between_share=between_share,
        simpson_reversal_neg_pooled=simpson_neg,
        simpson_reversal_pos_pooled=simpson_pos,
        stratum_confounding_alert=simpson_neg or simpson_pos,
    )


def audit_stratified_memory_pool(
    strata: Mapping[str, Sequence[Tuple[NumericInput, NumericInput, NumericInput]]],
    *,
    float_scale: int = 1_000_000,
) -> SimpsonAuditReport:
    """Audit a branch/epoch-stratified memory retrieval pool for weighted Simpson reversals.

    Each stratum maps a stratum key (e.g. ``branch_id`` or ``epoch``) to a sequence of
    ``(gaba_weight, predictor_score_x, verified_utility_y)`` triples.
    """
    if not strata:
        raise ValueError("strata mapping must be non-empty")
    ordered_groups = [strata[key] for key in sorted(strata.keys())]
    return decompose_weighted_groups(ordered_groups, float_scale=float_scale)


def select_simpson_safe_incumbent_stratum(
    candidates: Sequence[IncumbentCandidate],
    *,
    vendi_bonus_lambda: NumericInput = Fraction(1, 2),
    float_scale: int = 1_000_000,
) -> StratumIncumbentSelection:
    """Select an Incumbent-as-Ingredient AST candidate immune to inter-branch Simpson confounding.

    Centers both fitness ``y`` and Vendi diversity ``x`` around each stratum's GABA-weighted
    centroid ``(mean_x_g, mean_y_g)`` before ranking, preventing easy-stratum baseline inflation
    from masking high-diversity frontier incumbents when ``stratum_confounding_alert`` holds.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")
    lam = _to_exact_fraction(vendi_bonus_lambda, float_scale=float_scale)
    if lam < 0:
        raise ValueError("vendi_bonus_lambda must be non-negative")

    by_stratum: Dict[str, List[Tuple[str, WeightedObs]]] = {}
    seen_ids: set[str] = set()
    for cand in candidates:
        if not cand.candidate_id or cand.candidate_id in seen_ids:
            raise ValueError(f"duplicate or empty candidate_id: {cand.candidate_id!r}")
        if not cand.stratum_id:
            raise ValueError("stratum_id must be non-empty")
        seen_ids.add(cand.candidate_id)
        obs = WeightedObs(
            w=_to_exact_fraction(cand.gaba_weight, float_scale=float_scale),
            x=_to_exact_fraction(cand.vendi_diversity_x, float_scale=float_scale),
            y=_to_exact_fraction(cand.verified_fitness_y, float_scale=float_scale),
        )
        if obs.w <= 0:
            raise ValueError(f"gaba_weight must be strictly positive for {cand.candidate_id!r}")
        by_stratum.setdefault(cand.stratum_id, []).append((cand.candidate_id, obs))

    ordered_keys = sorted(by_stratum.keys())
    audit = decompose_weighted_groups([[obs for _, obs in by_stratum[k]] for k in ordered_keys])

    pooled_ranked: List[Tuple[Fraction, str]] = []
    deconfounded_ranked: List[Tuple[Fraction, str]] = []
    for k in ordered_keys:
        entries = by_stratum[k]
        wg = sum((obs.w for _, obs in entries), Fraction(0))
        mxg = sum((obs.w * obs.x for _, obs in entries), Fraction(0)) / wg
        myg = sum((obs.w * obs.y for _, obs in entries), Fraction(0)) / wg
        for cid, obs in entries:
            pooled_score = obs.w * (obs.y + lam * obs.x)
            centered_score = obs.w * ((obs.y - myg) + lam * (obs.x - mxg))
            pooled_ranked.append((pooled_score, cid))
            deconfounded_ranked.append((centered_score, cid))

    pooled_ranked.sort(key=lambda item: (-item[0], item[1]))
    deconfounded_ranked.sort(key=lambda item: (-item[0], item[1]))
    pooled_top = pooled_ranked[0][1]
    deconf_top = deconfounded_ranked[0][1]
    return StratumIncumbentSelection(
        audit_report=audit,
        pooled_top_id=pooled_top,
        deconfounded_top_id=deconf_top,
        selection_changed=(pooled_top != deconf_top),
        deconfounded_scores=tuple((cid, sc) for sc, cid in deconfounded_ranked),
    )


def matlach_weighted_3group_witness() -> SimpsonAuditReport:
    """Lean-parity 3-group unequal-size (3, 2, 4), w=1/x weighted Simpson reversal witness."""
    g1 = [(Fraction(1, 1), 1, 20), (Fraction(1, 2), 2, 22), (Fraction(1, 3), 3, 25)]
    g2 = [(Fraction(1, 4), 4, 10), (Fraction(1, 6), 6, 12)]
    g3 = [
        (Fraction(1, 8), 8, 4),
        (Fraction(1, 10), 10, 5),
        (Fraction(1, 12), 12, 6),
        (Fraction(1, 15), 15, 7),
    ]
    return decompose_weighted_groups([g1, g2, g3])


def zero_within_pure_composition_witness() -> SimpsonAuditReport:
    """Lean-parity pure composition witness: SXY_within == 0 and between_share == 1."""
    g1 = [(1, 1, 280), (1, 2, 280), (1, 3, 280)]
    g2 = [(1, 5, 38), (1, 10, 38)]
    return decompose_weighted_groups([g1, g2])

def center_weighted_groups(
    groups: Sequence[Sequence[Union[WeightedObs, Tuple[NumericInput, NumericInput, NumericInput]]]],
    *,
    float_scale: int = 1_000_000,
) -> List[List[WeightedObs]]:
    """Center each stratum around its own weighted centroid (Python companion to Lean centerPart).

    Guarantees exact zero centroids per stratum, cov_between == 0, and cov_total == cov_within,
    eliminating bidirectional Simpson sign reversals (Lean Theorems 17-20).
    """
    if not groups:
        raise ValueError("groups must be non-empty")
    if isinstance(float_scale, bool) or not isinstance(float_scale, int):
        raise TypeError("float_scale must be a positive int")
    if float_scale <= 0:
        raise ValueError("float_scale must be strictly positive")

    centered: List[List[WeightedObs]] = []
    for gi, grp in enumerate(groups):
        if not grp:
            raise ValueError(f"group {gi} is empty")
        rows: List[WeightedObs] = []
        for item in grp:
            if isinstance(item, WeightedObs):
                raw_w, raw_x, raw_y = item.w, item.x, item.y
            else:
                if len(item) != 3:
                    raise ValueError(f"observation in group {gi} must have length 3")
                raw_w, raw_x, raw_y = item[0], item[1], item[2]
            w = _to_exact_fraction(raw_w, float_scale=float_scale)
            x = _to_exact_fraction(raw_x, float_scale=float_scale)
            y = _to_exact_fraction(raw_y, float_scale=float_scale)
            if w <= 0:
                raise ValueError(f"weight must be strictly positive, got {w} in group {gi}")
            rows.append(WeightedObs(w=w, x=x, y=y))
        wg = sum((o.w for o in rows), Fraction(0))
        mxg = sum((o.w * o.x for o in rows), Fraction(0)) / wg
        myg = sum((o.w * o.y for o in rows), Fraction(0)) / wg
        centered.append([WeightedObs(w=o.w, x=o.x - mxg, y=o.y - myg) for o in rows])
    return centered
