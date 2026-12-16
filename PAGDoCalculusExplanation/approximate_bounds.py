"""
Approximate causal-effect bounds for PAG queries.

This module adds a pragmatic partial-identification layer on top of CIDP:

1. Try exact identification with the current PAG algorithm.
2. If identification fails, report conservative natural bounds.
3. Optionally tighten intuition with approximate completion-based bounds by
   sampling MAG-like completions of the PAG and evaluating the query on each
   completion whenever it becomes identifiable.

The completion-based interval is heuristic and should be interpreted as an
approximate interval induced by the sampled compatible completions, not as a
provably tight PAG bound. The natural bounds remain the conservative fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch

from .CIDP import cidp
from .PAGUtils import (
    ARROW,
    CIRCLE,
    NONE,
    TAIL,
    PAGMatrix,
    get_possible_ancestors,
    get_possible_descendants,
    set_dag_mode,
)
from .probUtils import evaluate_matrix
from .utils import DistributionMetric, distribution_distance, max_distribution_distance


@dataclass(frozen=True)
class CompletionEstimate:
    completion_id: int
    estimate: float
    graph_signature: str
    oriented_edges: Tuple[str, ...]
    payload: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class BoundResult:
    query: str
    identified: bool
    point_estimate: Optional[float]
    lower_bound: float
    upper_bound: float
    natural_lower_bound: float
    natural_upper_bound: float
    approximate_lower_bound: Optional[float]
    approximate_upper_bound: Optional[float]
    treatment_values_seen: Tuple[Any, ...]
    outcome_values_seen: Tuple[Any, ...]
    sampled_completion_count: int
    accepted_completion_count: int
    identifiable_completion_count: int
    unresolved_completion_count: int
    notes: Tuple[str, ...]
    sampled_estimates: Tuple[CompletionEstimate, ...]


@dataclass(frozen=True)
class ScoreBoundResult:
    identified: bool
    point_score: Optional[float]
    lower_bound: Optional[float]
    upper_bound: Optional[float]
    sampled_completion_count: int
    accepted_completion_count: int
    identifiable_completion_count: int
    unresolved_completion_count: int
    notes: Tuple[str, ...]
    sampled_scores: Tuple[CompletionEstimate, ...]
    lower_payload: Optional[Dict[str, Any]] = None
    upper_payload: Optional[Dict[str, Any]] = None


def _ensure_dict(value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {} if value is None else dict(value)


def _filter_data(data: pd.DataFrame, evidence: Dict[str, Any]) -> pd.DataFrame:
    filtered = data.copy()
    for node, value in evidence.items():
        if node not in filtered.columns:
            return filtered.iloc[0:0]
        filtered = filtered[filtered[node] == value]
    return filtered


def _natural_bounds(
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    treatment_value: Any,
    outcome_value: Any,
    evidence: Optional[Dict[str, Any]] = None,
) -> Tuple[float, float]:
    evidence = _ensure_dict(evidence)
    filtered = _filter_data(data, evidence)
    if filtered.empty:
        return np.nan, np.nan

    p_x = float((filtered[treatment] == treatment_value).mean())
    p_xy = float(
        ((filtered[treatment] == treatment_value) & (filtered[outcome] == outcome_value)).mean()
    )
    lower = max(0.0, min(1.0, p_xy))
    upper = max(lower, min(1.0, p_xy + 1.0 - p_x))
    return lower, upper


def _matrix_point_estimate(
    matrix: pd.DataFrame,
    treatment_value: Any,
    outcome_value: Any,
) -> float:
    if outcome_value not in matrix.index:
        raise KeyError(
            f"Outcome state {outcome_value!r} not found in matrix index {list(matrix.index)!r}."
        )
    if treatment_value not in matrix.columns:
        raise KeyError(
            f"Treatment value {treatment_value!r} not found in matrix columns {list(matrix.columns)!r}."
        )
    return float(matrix.loc[outcome_value, treatment_value])


def _evaluate_identifiable_query(
    G: PAGMatrix,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    treatment_value: Any,
    outcome_value: Any,
    evidence: Optional[Dict[str, Any]] = None,
    variable_types: Optional[Dict[str, str]] = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
) -> Optional[float]:
    evidence = _ensure_dict(evidence)
    id_result = cidp(
        G,
        x=treatment,
        y=outcome,
        z=list(evidence.keys()) if evidence else None,
        verbose=False,
    )
    if not id_result.get("id"):
        return None

    matrix = evaluate_matrix(
        id_result,
        data,
        y=outcome,
        x=treatment,
        z=list(evidence.keys()) if evidence else None,
        z_val=evidence if evidence else None,
        amat=G,
        variable_types=variable_types,
        continuous_bins=continuous_bins,
        continuous_strategy=continuous_strategy,
    ).fillna(0.0)
    return _matrix_point_estimate(matrix, treatment_value, outcome_value)


def _evaluate_identifiable_matrix(
    G: PAGMatrix,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    evidence: Optional[Dict[str, Any]] = None,
    variable_types: Optional[Dict[str, str]] = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
) -> Optional[pd.DataFrame]:
    evidence = _ensure_dict(evidence)
    id_result = cidp(
        G,
        x=treatment,
        y=outcome,
        z=list(evidence.keys()) if evidence else None,
        verbose=False,
    )
    if not id_result.get("id"):
        return None
    return evaluate_matrix(
        id_result,
        data,
        y=outcome,
        x=treatment,
        z=list(evidence.keys()) if evidence else None,
        z_val=evidence if evidence else None,
        amat=G,
        variable_types=variable_types,
        continuous_bins=continuous_bins,
        continuous_strategy=continuous_strategy,
    ).fillna(0.0)


def _gci_score_payload_from_matrix(
    matrix: pd.DataFrame,
    *,
    distance_metric: DistributionMetric = "auto",
    fallback_metric: str = "hellinger",
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    if matrix is None or matrix.empty or matrix.shape[1] < 2:
        return None, None
    try:
        score, xa, xb, metric_debug = max_distribution_distance(
            matrix,
            metric=distance_metric,
            fallback_metric=fallback_metric,
            return_debug=True,
        )
        return float(score), {"best_pair": [xa, xb], "metric": metric_debug}
    except Exception:
        return None, None


def _erca_score_payload_from_matrix(
    matrix: pd.DataFrame,
    target_state: Any,
    *,
    distance_metric: DistributionMetric = "auto",
    fallback_metric: str = "hellinger",
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    if matrix is None or matrix.empty or matrix.shape[1] < 2:
        return None, None
    if target_state not in matrix.index:
        return None, None

    target_row = matrix.loc[target_state]
    intervention_vectors: Dict[Any, np.ndarray] = {}
    for value in matrix.columns:
        p_target = float(target_row[value])
        if np.isnan(p_target):
            continue
        intervention_vectors[value] = np.array([p_target, 1.0 - p_target], dtype=float)

    keys = list(intervention_vectors.keys())
    if len(keys) < 2:
        return None, None

    best = None
    best_pair: Optional[Tuple[Any, Any]] = None
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            dist = distribution_distance(
                intervention_vectors[keys[i]],
                intervention_vectors[keys[j]],
                metric=distance_metric,
                support=[1.0, 0.0],
                fallback_metric=fallback_metric,
            )
            if best is None or dist > best:
                best = dist
                best_pair = (keys[i], keys[j])

    values_arr = np.array([intervention_vectors[key] for key in keys], dtype=float)

    upper_cluster: List[Any] = []
    lower_cluster: List[Any] = []
    if len(values_arr) >= 2:
        Z_link = sch.linkage(values_arr, method="average")
        n_samples = Z_link.shape[0] + 1
        step_index = n_samples - 2 - 1
        threshold = np.inf if step_index < 0 else float(Z_link[step_index, 2])
        cluster_labels = sch.fcluster(Z_link, threshold, criterion="distance")
        clustered_data = {key: int(cluster_labels[i]) for i, key in enumerate(keys)}

        ranked = sorted(keys, key=lambda item: intervention_vectors[item][0])
        lower_key = ranked[0]
        upper_key = ranked[-1]
        lower_cluster = [
            key for key, cluster in clustered_data.items() if cluster == clustered_data[lower_key]
        ]
        upper_cluster = [
            key for key, cluster in clustered_data.items() if cluster == clustered_data[upper_key]
        ]
        if len(lower_cluster) == len(keys):
            lower_cluster = []
        if len(upper_cluster) == len(keys):
            upper_cluster = []

    payload = {
        "best_pair": list(best_pair) if best_pair is not None else [],
        "upper_best_explanation": list(upper_cluster),
        "lower_best_explanation": list(lower_cluster),
    }
    return (None if best is None else float(best)), payload


def _iter_ambiguous_edges(G: PAGMatrix) -> List[Tuple[str, str]]:
    edges: List[Tuple[str, str]] = []
    nodes = list(G.columns)
    for i, u in enumerate(nodes):
        for v in nodes[i + 1 :]:
            uv = int(G.loc[u, v])
            vu = int(G.loc[v, u])
            if uv == NONE and vu == NONE:
                continue
            if CIRCLE in (uv, vu):
                edges.append((u, v))
    return edges


def _completion_options(
    G: PAGMatrix,
    u: str,
    v: str,
) -> List[Tuple[int, int, str]]:
    uv = int(G.loc[u, v])
    vu = int(G.loc[v, u])

    if uv == CIRCLE and vu == CIRCLE:
        return [
            (ARROW, TAIL, f"{u}->{v}"),
            (TAIL, ARROW, f"{v}->{u}"),
            (ARROW, ARROW, f"{u}<->{v}"),
        ]
    if uv == ARROW and vu == CIRCLE:
        return [
            (ARROW, TAIL, f"{u}->{v}"),
            (ARROW, ARROW, f"{u}<->{v}"),
        ]
    if uv == CIRCLE and vu == ARROW:
        return [
            (TAIL, ARROW, f"{v}->{u}"),
            (ARROW, ARROW, f"{u}<->{v}"),
        ]
    if uv == TAIL and vu == CIRCLE:
        return [
            (TAIL, ARROW, f"{v}->{u}"),
        ]
    if uv == CIRCLE and vu == TAIL:
        return [
            (ARROW, TAIL, f"{u}->{v}"),
        ]
    return []


def _directed_graph_from_completion(G: PAGMatrix) -> nx.DiGraph:
    digraph = nx.DiGraph()
    digraph.add_nodes_from(G.columns)
    for u in G.columns:
        for v in G.columns:
            if u == v:
                continue
            if int(G.loc[u, v]) == ARROW and int(G.loc[v, u]) == TAIL:
                digraph.add_edge(u, v)
    return digraph


def _is_structural_dag(G: PAGMatrix) -> bool:
    for i, u in enumerate(G.columns):
        for v in G.columns[i + 1 :]:
            uv = int(G.loc[u, v])
            vu = int(G.loc[v, u])
            if uv == NONE and vu == NONE:
                continue
            if not ((uv == ARROW and vu == TAIL) or (uv == TAIL and vu == ARROW)):
                return False
    return True


def _has_directed_path_between(digraph: nx.DiGraph, source: str, target: str) -> bool:
    try:
        return nx.has_path(digraph, source, target)
    except nx.NetworkXError:
        return False


def _is_valid_completion(G: PAGMatrix) -> bool:
    digraph = _directed_graph_from_completion(G)
    if not nx.is_directed_acyclic_graph(digraph):
        return False

    for i, u in enumerate(G.columns):
        for v in G.columns[i + 1 :]:
            uv = int(G.loc[u, v])
            vu = int(G.loc[v, u])
            if uv == ARROW and vu == ARROW:
                if _has_directed_path_between(digraph, u, v):
                    return False
                if _has_directed_path_between(digraph, v, u):
                    return False
    return True


def _graph_signature(G: PAGMatrix) -> str:
    tokens: List[str] = []
    for i, u in enumerate(G.columns):
        for v in G.columns[i + 1 :]:
            uv = int(G.loc[u, v])
            vu = int(G.loc[v, u])
            if uv == NONE and vu == NONE:
                continue
            tokens.append(f"{u}:{uv}|{vu}:{v}")
    return ";".join(tokens)


def _relevance_nodes(
    G: PAGMatrix,
    treatment: str,
    outcome: str,
    evidence: Optional[Dict[str, Any]] = None,
) -> set[str]:
    evidence = _ensure_dict(evidence)
    desc_t = set(get_possible_descendants(G, treatment))
    anc_yz = set(get_possible_ancestors(G, [outcome, *evidence.keys()]))
    rel = desc_t & anc_yz
    rel.update([treatment, outcome])
    rel.update(evidence.keys())
    return rel


def sample_pag_completions(
    G: PAGMatrix,
    *,
    treatment: str,
    outcome: str,
    evidence: Optional[Dict[str, Any]] = None,
    max_graphs: int = 64,
    exhaustive_limit: int = 512,
    random_seed: int = 0,
) -> Tuple[List[Tuple[PAGMatrix, Tuple[str, ...]]], Dict[str, Any]]:
    """
    Sample MAG-like completions of a PAG by orienting all circle endpoints.

    This is an approximation layer inspired by enumeration strategies discussed
    in Bellot (2024). It does not guarantee exhaustive coverage unless the
    number of completions is small enough to enumerate fully.
    """

    ambiguous_edges = _iter_ambiguous_edges(G)
    relevant = _relevance_nodes(G, treatment, outcome, evidence)
    relevant_edges = [edge for edge in ambiguous_edges if edge[0] in relevant or edge[1] in relevant]
    if relevant_edges:
        ambiguous_edges = relevant_edges

    options_per_edge = [_completion_options(G, u, v) for u, v in ambiguous_edges]
    if any(not options for options in options_per_edge):
        raise ValueError("Found an ambiguous edge with no completion options.")

    total_candidates = 1
    for options in options_per_edge:
        total_candidates *= max(1, len(options))

    rng = np.random.default_rng(random_seed)
    completions: List[Tuple[PAGMatrix, Tuple[str, ...]]] = []
    seen_signatures: set[str] = set()
    attempts = 0
    mode = "exhaustive" if total_candidates <= exhaustive_limit else "random"

    def build_completion(choice_vector: Sequence[int]) -> Optional[Tuple[PAGMatrix, Tuple[str, ...]]]:
        G_new = G.copy()
        oriented_labels: List[str] = []
        for edge_idx, (u, v) in enumerate(ambiguous_edges):
            uv, vu, label = options_per_edge[edge_idx][choice_vector[edge_idx]]
            G_new.loc[u, v] = uv
            G_new.loc[v, u] = vu
            oriented_labels.append(label)

        if any(CIRCLE in (int(G_new.loc[u, v]), int(G_new.loc[v, u])) for u, v in _iter_ambiguous_edges(G_new)):
            return None
        if not _is_valid_completion(G_new):
            return None

        set_dag_mode(G_new, _is_structural_dag(G_new))
        signature = _graph_signature(G_new)
        if signature in seen_signatures:
            return None
        seen_signatures.add(signature)
        return G_new, tuple(oriented_labels)

    if not ambiguous_edges:
        G_new = G.copy()
        set_dag_mode(G_new, _is_structural_dag(G_new))
        return [(G_new, tuple())], {
            "mode": "degenerate",
            "total_candidates": 1,
            "ambiguous_edge_count": 0,
            "sampled_completion_count": 1,
            "accepted_completion_count": 1,
            "relevant_node_count": len(relevant),
        }

    if mode == "exhaustive":
        iterables = [range(len(options)) for options in options_per_edge]
        for choice_vector in product(*iterables):
            attempts += 1
            built = build_completion(choice_vector)
            if built is not None:
                completions.append(built)
    else:
        max_attempts = max(5 * max_graphs, 250)
        while len(completions) < max_graphs and attempts < max_attempts:
            attempts += 1
            choice_vector = [int(rng.integers(0, len(options))) for options in options_per_edge]
            built = build_completion(choice_vector)
            if built is not None:
                completions.append(built)

    metadata = {
        "mode": mode,
        "total_candidates": total_candidates,
        "ambiguous_edge_count": len(ambiguous_edges),
        "sampled_completion_count": attempts,
        "accepted_completion_count": len(completions),
        "relevant_node_count": len(relevant),
    }
    return completions, metadata


def get_pag_explanation_score_bounds(
    G: PAGMatrix,
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    score_type: str = "gci",
    target_state: Any = None,
    evidence: Optional[Dict[str, Any]] = None,
    max_graphs: int = 64,
    exhaustive_limit: int = 512,
    random_seed: int = 0,
    variable_types: Optional[Dict[str, str]] = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
    distance_metric: DistributionMetric = "auto",
    fallback_metric: str = "hellinger",
) -> ScoreBoundResult:
    """
    Approximate lower/upper bounds for explanation scores across PAG completions.

    The returned score interval is over the sampled compatible completions of the
    PAG. It is therefore an approximation to the variability induced by the PAG
    ambiguity, not an exact analytical bound.
    """

    evidence = _ensure_dict(evidence)
    notes: List[str] = []

    def score_graph(graph: PAGMatrix) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
        matrix = _evaluate_identifiable_matrix(
            graph,
            data,
            treatment=treatment,
            outcome=outcome,
            evidence=evidence,
            variable_types=variable_types,
            continuous_bins=continuous_bins,
            continuous_strategy=continuous_strategy,
        )
        if score_type == "gci":
            return _gci_score_payload_from_matrix(
                matrix,
                distance_metric=distance_metric,
                fallback_metric=fallback_metric,
            )
        if score_type == "erca":
            return _erca_score_payload_from_matrix(
                matrix,
                target_state=target_state,
                distance_metric=distance_metric,
                fallback_metric=fallback_metric,
            )
        raise ValueError(f"Unsupported score_type: {score_type!r}")

    point_score, _ = score_graph(G)
    identified = point_score is not None

    completions, meta = sample_pag_completions(
        G,
        treatment=treatment,
        outcome=outcome,
        evidence=evidence,
        max_graphs=max_graphs,
        exhaustive_limit=exhaustive_limit,
        random_seed=random_seed,
    )

    sampled_scores: List[CompletionEstimate] = []
    unresolved_completion_count = 0
    for idx, (G_completion, oriented_edges) in enumerate(completions, start=1):
        score, payload = score_graph(G_completion)
        if score is None:
            unresolved_completion_count += 1
            continue
        sampled_scores.append(
            CompletionEstimate(
                completion_id=idx,
                estimate=float(score),
                graph_signature=_graph_signature(G_completion),
                oriented_edges=tuple(oriented_edges),
                payload=payload,
            )
        )

    if sampled_scores:
        values = np.asarray([item.estimate for item in sampled_scores], dtype=float)
        lower_bound = float(np.min(values))
        upper_bound = float(np.max(values))
        lower_item = min(sampled_scores, key=lambda item: item.estimate)
        upper_item = max(sampled_scores, key=lambda item: item.estimate)
        lower_payload = lower_item.payload
        upper_payload = upper_item.payload
        notes.append(
            f"approximate {score_type} score bounds from {len(sampled_scores)} identifiable sampled completions"
        )
    else:
        lower_bound = None
        upper_bound = None
        lower_payload = None
        upper_payload = None
        notes.append(f"no sampled completion produced an identifiable {score_type} score")

    notes.insert(0, f"completion_sampling={meta['mode']} over {meta['ambiguous_edge_count']} ambiguous edges")

    return ScoreBoundResult(
        identified=identified,
        point_score=None if point_score is None else float(point_score),
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        sampled_completion_count=int(meta["sampled_completion_count"]),
        accepted_completion_count=int(meta["accepted_completion_count"]),
        identifiable_completion_count=len(sampled_scores),
        unresolved_completion_count=unresolved_completion_count,
        notes=tuple(notes),
        sampled_scores=tuple(sampled_scores),
        lower_payload=lower_payload,
        upper_payload=upper_payload,
    )


def get_pag_causal_effect_bounds(
    G: PAGMatrix,
    data: pd.DataFrame,
    *,
    treatment: str,
    outcome: str,
    treatment_value: Any,
    outcome_value: Any,
    evidence: Optional[Dict[str, Any]] = None,
    max_graphs: int = 64,
    exhaustive_limit: int = 512,
    random_seed: int = 0,
    variable_types: Optional[Dict[str, str]] = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
) -> BoundResult:
    """
    Compute a point estimate when identifiable, otherwise report bounds.

    The returned interval uses:
    - `lower_bound` / `upper_bound`: recommended conservative interval
      (exact point if identified, otherwise natural bounds)
    - `approximate_lower_bound` / `approximate_upper_bound`: interval across
      identifiable sampled completions of the PAG.
    """

    evidence = _ensure_dict(evidence)
    notes: List[str] = []

    point_estimate = _evaluate_identifiable_query(
        G,
        data,
        treatment=treatment,
        outcome=outcome,
        treatment_value=treatment_value,
        outcome_value=outcome_value,
        evidence=evidence,
        variable_types=variable_types,
        continuous_bins=continuous_bins,
        continuous_strategy=continuous_strategy,
    )
    identified = point_estimate is not None

    natural_lower, natural_upper = _natural_bounds(
        data,
        treatment=treatment,
        outcome=outcome,
        treatment_value=treatment_value,
        outcome_value=outcome_value,
        evidence=evidence,
    )

    sampled_completion_count = 0
    accepted_completion_count = 0
    identifiable_completion_count = 0
    unresolved_completion_count = 0
    estimates: List[CompletionEstimate] = []
    approximate_lower = None
    approximate_upper = None

    if not identified:
        completions, meta = sample_pag_completions(
            G,
            treatment=treatment,
            outcome=outcome,
            evidence=evidence,
            max_graphs=max_graphs,
            exhaustive_limit=exhaustive_limit,
            random_seed=random_seed,
        )
        sampled_completion_count = int(meta["sampled_completion_count"])
        accepted_completion_count = int(meta["accepted_completion_count"])
        notes.append(
            f"completion_sampling={meta['mode']} over {meta['ambiguous_edge_count']} ambiguous edges"
        )

        for idx, (G_completion, oriented_edges) in enumerate(completions, start=1):
            estimate = _evaluate_identifiable_query(
                G_completion,
                data,
                treatment=treatment,
                outcome=outcome,
                treatment_value=treatment_value,
                outcome_value=outcome_value,
                evidence=evidence,
                variable_types=variable_types,
                continuous_bins=continuous_bins,
                continuous_strategy=continuous_strategy,
            )
            if estimate is None:
                unresolved_completion_count += 1
                continue
            identifiable_completion_count += 1
            estimates.append(
                CompletionEstimate(
                    completion_id=idx,
                    estimate=float(estimate),
                    graph_signature=_graph_signature(G_completion),
                    oriented_edges=tuple(oriented_edges),
                )
            )

        if estimates:
            estimate_values = np.asarray([item.estimate for item in estimates], dtype=float)
            approximate_lower = float(np.min(estimate_values))
            approximate_upper = float(np.max(estimate_values))
            notes.append(
                f"approximate interval from {len(estimates)} identifiable sampled completions"
            )
        else:
            notes.append("no sampled completion produced an identifiable point estimate")

    if identified:
        lower_bound = float(point_estimate)
        upper_bound = float(point_estimate)
        notes.append("query point-identified by CIDP")
    else:
        lower_bound = float(natural_lower)
        upper_bound = float(natural_upper)
        notes.append("reported conservative bounds are natural bounds")

    treatment_values_seen = tuple(pd.unique(data[treatment].dropna()).tolist()) if treatment in data.columns else tuple()
    outcome_values_seen = tuple(pd.unique(data[outcome].dropna()).tolist()) if outcome in data.columns else tuple()
    query = f"P({outcome}={outcome_value!r} | do({treatment}={treatment_value!r}))"
    if evidence:
        ev_text = ", ".join(f"{k}={v!r}" for k, v in evidence.items())
        query = f"{query}, {ev_text}"

    return BoundResult(
        query=query,
        identified=identified,
        point_estimate=None if point_estimate is None else float(point_estimate),
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        natural_lower_bound=float(natural_lower),
        natural_upper_bound=float(natural_upper),
        approximate_lower_bound=approximate_lower,
        approximate_upper_bound=approximate_upper,
        treatment_values_seen=treatment_values_seen,
        outcome_values_seen=outcome_values_seen,
        sampled_completion_count=sampled_completion_count,
        accepted_completion_count=accepted_completion_count,
        identifiable_completion_count=identifiable_completion_count,
        unresolved_completion_count=unresolved_completion_count,
        notes=tuple(notes),
        sampled_estimates=tuple(estimates),
    )


def plot_pag_causal_effect_bounds(
    result: BoundResult,
    *,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 3.8),
):
    """
    Plot conservative and approximate bounds together with sampled completions.
    """

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["Conservative", "Approximate", "Sampled completions"])
    ax.grid(axis="x", linestyle=":", alpha=0.35)

    ax.hlines(2, result.natural_lower_bound, result.natural_upper_bound, color="#4E7A8A", linewidth=8, alpha=0.9)
    ax.scatter([result.natural_lower_bound, result.natural_upper_bound], [2, 2], color="#28536B", s=50, zorder=3)

    if result.approximate_lower_bound is not None and result.approximate_upper_bound is not None:
        ax.hlines(1, result.approximate_lower_bound, result.approximate_upper_bound, color="#D07A2D", linewidth=8, alpha=0.9)
        ax.scatter([result.approximate_lower_bound, result.approximate_upper_bound], [1, 1], color="#9E4B12", s=50, zorder=3)
    else:
        ax.text(0.02, 1, "not available", va="center", ha="left", fontsize=10, color="#666666")

    if result.sampled_estimates:
        xs = [item.estimate for item in result.sampled_estimates]
        ys = np.linspace(-0.1, 0.1, len(xs))
        ax.scatter(xs, ys, color="#2F9C67", s=46, alpha=0.85, edgecolor="white", linewidth=0.7, zorder=4)
    else:
        ax.text(0.02, 0, "no identifiable sampled completion", va="center", ha="left", fontsize=10, color="#666666")

    if result.identified and result.point_estimate is not None:
        ax.axvline(result.point_estimate, color="#1F1F1F", linestyle="--", linewidth=1.5, alpha=0.8)
        ax.text(result.point_estimate, 2.28, f"point = {result.point_estimate:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("Effect probability")
    ax.set_title(title or result.query)

    note_lines = []
    if result.notes:
        note_lines.extend(result.notes[:2])
    note_lines.append(
        f"accepted={result.accepted_completion_count}, identifiable sampled={result.identifiable_completion_count}"
    )
    ax.text(
        0.0,
        -0.42,
        "\n".join(note_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#444444",
    )
    plt.tight_layout()
    return fig, ax


__all__ = [
    "BoundResult",
    "CompletionEstimate",
    "ScoreBoundResult",
    "get_pag_causal_effect_bounds",
    "get_pag_explanation_score_bounds",
    "plot_pag_causal_effect_bounds",
    "sample_pag_completions",
]
