"""
Path-specific causal impact (PSCI) helpers.

This module keeps the original PSCI behaviour as the default ("preserve")
while exposing three PAG-aware variants for ambiguous first edges:

1. preserve   : legacy behaviour, keep the PAG ambiguity untouched.
2. confounded : model X o-o M as X <-> M only inside the PSCI graph.
3. strict     : only allow PSCI when the first edge is definitely X -> M.

It also provides modelling bounds across these variants. These are not
identification bounds over all MAGs in the equivalence class; they are
modelling bounds across local PSCI assumptions.
"""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap

from .PAGUtils import ARROW, CIRCLE, PAGMatrix, TAIL, get_directed_edge_visibility, get_possible_children, make_path_specific_graph
from .continuous_explanation import get_continuous_node_impact
from .do_explanation import do_explanation_node
from .do_explanation_over_target_state import get_node_impact_over_state
from .plot_utils import (
    add_guidance_overlay,
    apply_layout_margins,
    build_plot_guidance_lines,
    bounds_are_collapsed,
    classify_edges,
    draw_bound_box,
    draw_edge_with_impact,
    draw_nonidentifiable_node_box,
    draw_nonidentifiable_marker,
    draw_wrapped_networkx_labels,
    edge_badge_base_offset,
    edge_centered_side_offset,
    edge_fraction_point,
    edge_midpoint,
    get_bounds_legend_handles,
    get_pag_layout,
    is_temporal_pag,
    resolve_badge_offset,
    style_table_text,
)

try:
    from networkx.drawing.nx_agraph import graphviz_layout
except ImportError:
    from networkx.drawing.nx_pydot import graphviz_layout

PSCIMode = Literal["preserve", "confounded", "strict"]
ScoreType = Literal["gci", "erca"]
DataMode = Literal["discrete", "continuous"]


def _edge_marks(G: PAGMatrix, x: str, mediator: str) -> tuple[int, int]:
    return int(G.loc[x, mediator]), int(G.loc[mediator, x])


def _is_directed_out_of_x(G: PAGMatrix, x: str, mediator: str) -> bool:
    mark_x_m, mark_m_x = _edge_marks(G, x, mediator)
    return mark_x_m == ARROW and mark_m_x == TAIL


def _is_circle_arrow_out_of_x(G: PAGMatrix, x: str, mediator: str) -> bool:
    mark_x_m, mark_m_x = _edge_marks(G, x, mediator)
    return mark_x_m == ARROW and mark_m_x == CIRCLE


def _is_circle_circle(G: PAGMatrix, x: str, mediator: str) -> bool:
    mark_x_m, mark_m_x = _edge_marks(G, x, mediator)
    return mark_x_m == CIRCLE and mark_m_x == CIRCLE


def _score_total_effect(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    score_type: ScoreType,
    evidence_nodes: Optional[Dict[str, Any]] = None,
    target_state: Any = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> tuple[float, Any, Dict[str, Any]]:
    evidence_nodes = evidence_nodes or {}
    continuous_options = continuous_options or {}

    if data_mode == "continuous":
        result = get_continuous_node_impact(
            G,
            data,
            target_node=target_node,
            intervention_node=intervention_node,
            evidences=evidence_nodes,
            target_interval=target_state if score_type == "erca" else None,
            score_type=score_type,
            **continuous_options,
        )
        return result.score, result.best_explanation, {
            "best_pair_values": result.best_pair_values,
            "best_pair_intervals": result.best_pair_intervals,
            "objective_value": result.objective_value,
            "optimization_method": result.optimization_method,
            "metric_name": result.metric_name,
            "interval_mass": result.interval_mass,
        }

    if score_type == "gci":
        detail = do_explanation_node(
            G,
            data,
            intervention_node,
            target_node,
            evidence_nodes,
            return_details=True,
            bounds_max_graphs=4,
            bounds_exhaustive_limit=12,
        )
        return (
            float(detail["score"]),
            None,
            {"bounds": detail.get("bounds")},
        )

    impact, cluster = get_node_impact_over_state(
        G,
        data,
        target_node,
        intervention_node,
        target_state,
        evidence_nodes,
    )
    return float(impact.get(intervention_node, np.nan)), cluster, {}


def _score_psci_graph(
    G_new: PAGMatrix,
    data_new: pd.DataFrame,
    intervention_node_new: str,
    target_node: str,
    score_type: ScoreType,
    evidence_nodes: Optional[Dict[str, Any]] = None,
    target_state: Any = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> tuple[float, Any, Dict[str, Any]]:
    evidence_nodes = evidence_nodes or {}
    continuous_options = continuous_options or {}

    if data_mode == "continuous":
        result = get_continuous_node_impact(
            G_new,
            data_new,
            target_node=target_node,
            intervention_node=intervention_node_new,
            evidences=evidence_nodes,
            target_interval=target_state if score_type == "erca" else None,
            score_type=score_type,
            **continuous_options,
        )
        return result.score, result.best_explanation, {
            "best_pair_values": result.best_pair_values,
            "best_pair_intervals": result.best_pair_intervals,
            "objective_value": result.objective_value,
            "optimization_method": result.optimization_method,
            "metric_name": result.metric_name,
            "interval_mass": result.interval_mass,
        }

    if score_type == "gci":
        detail = do_explanation_node(
            G_new,
            data_new,
            intervention_node_new,
            target_node,
            evidence_nodes,
            return_details=True,
            bounds_max_graphs=4,
            bounds_exhaustive_limit=12,
        )
        return (
            float(detail["score"]),
            None,
            {"bounds": detail.get("bounds")},
        )

    impact, cluster = get_node_impact_over_state(
        G_new,
        data_new,
        target_node,
        intervention_node_new,
        target_state,
        evidence_nodes,
    )
    return float(impact.get(intervention_node_new, np.nan)), cluster, {}


def _as_list_if_needed(value: Any) -> Any:
    if value is None:
        return []
    return value


def _build_psci_graph(
    G: PAGMatrix,
    data: pd.DataFrame,
    intervention_node: str,
    mediator_node: str,
    mode: PSCIMode,
) -> tuple[Optional[PAGMatrix], Optional[pd.DataFrame], Optional[str], str]:
    if mode == "strict" and not _is_directed_out_of_x(G, intervention_node, mediator_node):
        return None, None, None, "strict mode requires a definite edge X -> M."

    G_new, data_new, intervention_node_new = make_path_specific_graph(
        G,
        intervention_node,
        mediator_node,
        data,
    )

    note = "legacy preserve mode"

    if mode == "confounded":
        if _is_circle_circle(G, intervention_node, mediator_node):
            G_new.loc[intervention_node, mediator_node] = ARROW
            G_new.loc[mediator_node, intervention_node] = ARROW
            note = "modelled X o-o M as X <-> M in the original branch"
        elif _is_circle_arrow_out_of_x(G, intervention_node, mediator_node):
            note = "X o-> M already becomes X <-> M under the path-specific graph"
        else:
            note = "directed X -> M kept under the standard path-specific graph"

    return G_new, data_new, intervention_node_new, note


def _failure_result(
    mediator_node: str,
    mode: PSCIMode,
    score_type: ScoreType,
    note: str,
    total_score: float = np.nan,
    total_cluster: Any = None,
) -> Dict[str, Any]:
    return {
        "mediator": mediator_node,
        "mode": mode,
        "score_type": score_type,
        "path_score": np.nan,
        "total_score": total_score,
        "path_share": np.nan,
        "drop_from_total": np.nan,
        "best_explanation": [],
        "total_best_explanation": total_cluster if total_cluster is not None else [],
        "best_pair_values": None,
        "best_pair_intervals": None,
        "total_best_pair_values": None,
        "total_best_pair_intervals": None,
        "objective_value": np.nan,
        "total_objective_value": np.nan,
        "optimization_method": None,
        "metric_name": None,
        "identifiable": False,
        "note": note,
    }


def _extract_bounds_from_detail(detail: Dict[str, Any]) -> Optional[Dict[str, float]]:
    objective_value = detail.get("objective_value")
    bounds = None
    if detail.get("identifiable", True):
        return None
    if objective_value is not None and not (isinstance(objective_value, float) and np.isnan(objective_value)):
        lower = detail.get("path_score")
        if lower is None or (isinstance(lower, float) and np.isnan(lower)):
            lower = objective_value
        bounds = {"lower": float(lower), "upper": float(objective_value)}
    return bounds


def get_indirect_impact_mode(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
    return_details: bool = False,
) -> Dict[str, float]:
    """
    PSCI in the same spirit as get_indirect_impact(), but with PAG-mode control.
    """
    evidences = evidences or {}
    continuous_options = continuous_options or {}

    G_new, data_new, intervention_node_new, _ = _build_psci_graph(
        G,
        data,
        intervention_node,
        mediator_node,
        mode,
    )
    if G_new is None:
        details = {
            mediator_node: {
                "score": np.nan,
                "identifiable": False,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("psci graph could not be built",),
            }
        }
        return ({mediator_node: np.nan}, details) if return_details else {mediator_node: np.nan}

    if data_mode == "continuous":
        result = get_continuous_node_impact(
            G_new,
            data_new,
            target_node=target_node,
            intervention_node=intervention_node_new,
            evidences=evidences,
            score_type="gci",
            **continuous_options,
        )
        details = {
            mediator_node: {
                "score": float(result.score),
                "identifiable": True,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("continuous PSCI score",),
            }
        }
        return ({mediator_node: float(result.score)}, details) if return_details else {mediator_node: float(result.score)}

    detail = do_explanation_node(
        G_new,
        data_new,
        intervention_node_new,
        target_node,
        evidences,
        return_details=True,
        bounds_max_graphs=4,
        bounds_exhaustive_limit=12,
    )
    scores = {mediator_node: float(detail["score"]) if detail["score"] is not None else np.nan}
    remapped_details = {mediator_node: detail}
    return (scores, remapped_details) if return_details else scores


def calculate_edges_impact_mode(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
    return_details: bool = False,
) -> Dict[str, float]:
    """
    PSCI aggregation in the same spirit as calculate_edges_impact().
    """
    evidences = evidences or {}
    continuous_options = continuous_options or {}
    distances: Dict[str, float] = {}
    details: Dict[str, Dict[str, Any]] = {}

    for child in get_possible_children(G, intervention_node):
        score_map, detail_map = get_indirect_impact_mode(
            G.copy(),
            data.copy(),
            target_node,
            intervention_node,
            child,
            evidences.copy(),
            mode=mode,
            data_mode=data_mode,
            continuous_options=continuous_options,
            return_details=True,
        )
        distances = {**distances, **score_map}
        details = {**details, **detail_map}
    return (distances, details) if return_details else distances


def get_indirect_impact_over_state_mode(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    target_state: Any,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
    return_details: bool = False,
) -> tuple[Dict[str, float], Any]:
    """
    ERCA-style PSCI following the get_indirect_impact_over_state() pattern.
    """
    evidences = evidences or {}
    continuous_options = continuous_options or {}

    G_new, data_new, intervention_node_new, _ = _build_psci_graph(
        G,
        data,
        intervention_node,
        mediator_node,
        mode,
    )
    if G_new is None:
        details = {
            mediator_node: {
                "score": np.nan,
                "identifiable": False,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("psci graph could not be built",),
            }
        }
        return ({mediator_node: np.nan}, [], details) if return_details else ({mediator_node: np.nan}, [])

    if data_mode == "continuous":
        result = get_continuous_node_impact(
            G_new,
            data_new,
            target_node=target_node,
            intervention_node=intervention_node_new,
            evidences=evidences,
            target_interval=target_state,
            score_type="erca",
            **continuous_options,
        )
        details = {
            mediator_node: {
                "score": float(result.score),
                "identifiable": True,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("continuous PSCI ERCA score",),
            }
        }
        return ({mediator_node: float(result.score)}, _as_list_if_needed(result.best_explanation), details) if return_details else ({mediator_node: float(result.score)}, _as_list_if_needed(result.best_explanation))

    impact, cluster, details = get_node_impact_over_state(
        G_new,
        data_new,
        target_node,
        intervention_node_new,
        target_state,
        evidences,
        return_details=True,
        bounds_max_graphs=4,
        bounds_exhaustive_limit=12,
    )
    score_map = {mediator_node: float(impact.get(intervention_node_new, np.nan))}
    remapped = {mediator_node: details.get(intervention_node_new, {})}
    return (score_map, cluster, remapped) if return_details else (score_map, cluster)


def calculate_edges_impact_over_state_mode(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    target_state: Any,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
    return_details: bool = False,
) -> Dict[str, float]:
    """
    ERCA-style PSCI aggregation following calculate_edges_impact_over_state().
    """
    evidences = evidences or {}
    continuous_options = continuous_options or {}
    distances: Dict[str, float] = {}
    details: Dict[str, Dict[str, Any]] = {}

    for child in get_possible_children(G, intervention_node):
        impact, _, detail = get_indirect_impact_over_state_mode(
            G.copy(),
            data.copy(),
            target_node,
            intervention_node,
            child,
            target_state,
            evidences.copy(),
            mode=mode,
            data_mode=data_mode,
            continuous_options=continuous_options,
            return_details=True,
        )
        distances = {**distances, **impact}
        details = {**details, **detail}
    return (distances, details) if return_details else distances


def get_psci_details(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    score_type: ScoreType = "gci",
    target_state: Any = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Compute a PSCI variant for a specific mediator.

    Returns a rich dictionary so the caller can inspect both the path score and
    the corresponding total node-level explanation.

    Notes
    -----
    `path_score` is the retained explanatory score through the selected path.
    Higher `path_score` means a more important path.

    `drop_from_total = total_score - path_score` is only descriptive.
    It should not be interpreted as "importance" by itself, because a path can
    have high importance while still accounting for most of the total score.
    """
    evidences = evidences or {}
    continuous_options = continuous_options or {}

    if mediator_node not in get_possible_children(G, intervention_node):
        raise ValueError(
            f"'{mediator_node}' is not a possible child of '{intervention_node}'."
        )

    try:
        total_score, total_cluster, total_meta = _score_total_effect(
            G,
            data,
            target_node,
            intervention_node,
            score_type,
            evidences,
            target_state,
            data_mode,
            continuous_options,
        )
    except Exception as exc:
        return _failure_result(
            mediator_node=mediator_node,
            mode=mode,
            score_type=score_type,
            note=f"total score failed: {type(exc).__name__}: {exc}",
        )

    G_new, data_new, intervention_node_new, note = _build_psci_graph(
        G,
        data,
        intervention_node,
        mediator_node,
        mode,
    )

    if G_new is None:
        return _failure_result(
            mediator_node=mediator_node,
            mode=mode,
            score_type=score_type,
            note=note,
            total_score=total_score,
            total_cluster=total_cluster,
        )

    try:
        if score_type == "gci":
            path_dict, path_details = get_indirect_impact_mode(
                G,
                data,
                target_node,
                intervention_node,
                mediator_node,
                evidences=evidences,
                mode=mode,
                data_mode=data_mode,
                continuous_options=continuous_options,
                return_details=True,
            )
            path_score = float(path_dict.get(mediator_node, np.nan))
            best_explanation = None
            path_meta: Dict[str, Any] = {}
            path_meta["bounds"] = (path_details.get(mediator_node) or {}).get("bounds")
        else:
            path_dict, best_explanation, path_details = get_indirect_impact_over_state_mode(
                G,
                data,
                target_node,
                intervention_node,
                mediator_node,
                target_state,
                evidences=evidences,
                mode=mode,
                data_mode=data_mode,
                continuous_options=continuous_options,
                return_details=True,
            )
            path_score = float(path_dict.get(mediator_node, np.nan))
            path_meta = {"bounds": (path_details.get(mediator_node) or {}).get("bounds")}
        if data_mode == "continuous":
            _, _, path_meta = _score_psci_graph(
                G_new,
                data_new,
                intervention_node_new,
                target_node,
                score_type,
                evidences,
                target_state,
                data_mode,
                continuous_options,
            )
    except Exception as exc:
        return _failure_result(
            mediator_node=mediator_node,
            mode=mode,
            score_type=score_type,
            note=f"{note}; path score failed: {type(exc).__name__}: {exc}",
            total_score=total_score,
            total_cluster=total_cluster,
        )

    if np.isnan(total_score) or np.isnan(path_score) or total_score == 0:
        path_share = np.nan
    else:
        path_share = float(path_score) / float(total_score)

    return {
        "mediator": mediator_node,
        "mode": mode,
        "score_type": score_type,
        "edge_visible": get_directed_edge_visibility(G, intervention_node, mediator_node),
        "edge_type": (
            "directed"
            if G.loc[intervention_node, mediator_node] == ARROW and G.loc[mediator_node, intervention_node] == TAIL
            else "bidirected"
            if G.loc[intervention_node, mediator_node] == ARROW and G.loc[mediator_node, intervention_node] == ARROW
            else "circle_arrow"
            if G.loc[intervention_node, mediator_node] == ARROW and G.loc[mediator_node, intervention_node] == CIRCLE
            else "circle_circle"
            if G.loc[intervention_node, mediator_node] == CIRCLE and G.loc[mediator_node, intervention_node] == CIRCLE
            else "other"
        ),
        "path_score": path_score,
        "total_score": total_score,
        "path_share": path_share,
        "drop_from_total": (
            np.nan if np.isnan(total_score) or np.isnan(path_score) else total_score - path_score
        ),
        "best_explanation": best_explanation if best_explanation is not None else [],
        "total_best_explanation": total_cluster if total_cluster is not None else [],
        "best_pair_values": path_meta.get("best_pair_values"),
        "best_pair_intervals": path_meta.get("best_pair_intervals"),
        "total_best_pair_values": total_meta.get("best_pair_values"),
        "total_best_pair_intervals": total_meta.get("best_pair_intervals"),
        "objective_value": path_meta.get("objective_value", path_score),
        "total_objective_value": total_meta.get("objective_value", total_score),
        "optimization_method": path_meta.get("optimization_method") or total_meta.get("optimization_method"),
        "metric_name": path_meta.get("metric_name") or total_meta.get("metric_name"),
        "interval_mass": path_meta.get("interval_mass"),
        "total_interval_mass": total_meta.get("interval_mass"),
        "identifiable": not np.isnan(path_score),
        "bounds": path_meta.get("bounds") or _extract_bounds_from_detail({"path_score": path_score, "objective_value": path_meta.get("objective_value"), "identifiable": not np.isnan(path_score)}),
        "note": note,
    }


def get_psci(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Backward-compatible PSCI entry point for GCI-style scores.

    Returns
    -------
    {mediator_node: path_score}
    """
    details = get_psci_details(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode=mode,
        score_type="gci",
        data_mode=data_mode,
        continuous_options=continuous_options,
    )
    return {mediator_node: details["path_score"]}


def plot_psci(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    score_type: ScoreType = "gci",
    target_state: Any = None,
    figsize: Tuple[int, int] = (10, 10),
    print_table: bool = True,
    show_guidance: bool = True,
    show_edge_bounds: bool = False,
    show_edge_visibility: bool = False,
) -> plt.Figure:
    evidences = evidences or {}
    mediators = get_possible_children(G, intervention_node)
    details_by_mediator = {
        mediator: get_psci_details(
            G,
            data,
            target_node,
            intervention_node,
            mediator,
            evidences=evidences,
            mode=mode,
            score_type=score_type,
            target_state=target_state,
        )
        for mediator in mediators
    }
    bounds_by_mediator = get_psci_bounds_by_source(
        G,
        data,
        target_node,
        intervention_node,
        evidences=evidences,
        score_type=score_type,
        target_state=target_state,
        data_mode="discrete",
        continuous_options=None,
    )

    nodes = list(G.columns)
    edge_map = classify_edges(G)
    all_edges = edge_map["directed"] + edge_map["bidirected"] + edge_map["circle_arrow"] + edge_map["circle_circle"]
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(nodes)
    nx_graph.add_edges_from(all_edges)

    pos = get_pag_layout(G)

    if print_table:
        fig = plt.figure(figsize=(figsize[0] + 3, figsize[1]))
        gs = gridspec.GridSpec(
            3,
            3,
            height_ratios=[30, 1, 1],
            width_ratios=[8.5, 8.5, 5.5],
            hspace=0.3,
            wspace=0.15,
        )
        fig.subplots_adjust(bottom=0.18, left=0.04, right=0.98)
        ax = fig.add_subplot(gs[0, :2])
        ax_table = fig.add_subplot(gs[0, 2])
        ax_table.axis("off")
    else:
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(3, 2, height_ratios=[30, 1, 1], hspace=0.3)
        fig.subplots_adjust(bottom=0.18)
        ax = fig.add_subplot(gs[0, :])
        ax_table = None

    node_size = 900
    node_cmap = LinearSegmentedColormap.from_list("psci_nodes", ["#F4F1DE", "#81B29A"])
    norm = mcolors.Normalize(vmin=0, vmax=1)
    simplify_temporal_marks = is_temporal_pag(G)
    nonident_nodes = [node for node, detail in details_by_mediator.items() if not detail.get("identifiable")]
    temporal_nonident_nodes = [node for node in nonident_nodes if simplify_temporal_marks]
    used_badge_positions: list[tuple[float, float]] = []
    temporal_bound_badge = {"width": 28.0, "height": 18.0, "base_offset": (-12.0, -10.0)}

    base_nodes = [node for node in nodes if node not in nonident_nodes]
    nx.draw_networkx_nodes(
        nx_graph,
        pos,
        ax=ax,
        nodelist=base_nodes,
        node_size=node_size,
        node_color="#F4F1DE",
        node_shape="s",
    )
    identifiable_nodes = [
        mediator
        for mediator, detail in details_by_mediator.items()
        if detail.get("identifiable") and not np.isnan(detail.get("path_score", np.nan))
    ]
    if identifiable_nodes:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=identifiable_nodes,
            node_size=node_size,
            node_shape="s",
            cmap=node_cmap,
            vmin=0,
            vmax=1,
            node_color=[details_by_mediator[node]["path_score"] for node in identifiable_nodes],
        )

    nx.draw_networkx_nodes(
        nx_graph,
        pos,
        ax=ax,
        nodelist=[target_node],
        node_size=node_size,
        node_color="#6E73A2",
        node_shape="s",
    )
    nx.draw_networkx_nodes(
        nx_graph,
        pos,
        ax=ax,
        nodelist=[intervention_node],
        node_size=node_size,
        node_color="#E07A5F",
        node_shape="s",
    )
    if evidences:
        extra_context = [node for node in evidences if node not in {target_node, intervention_node}]
        if extra_context:
            nx.draw_networkx_nodes(
                nx_graph,
                pos,
                ax=ax,
                nodelist=extra_context,
                node_size=node_size,
                node_color="#D9D9D9",
                node_shape="s",
            )

    display_labels = {node: node for node in nodes}
    for node, value in evidences.items():
        if node in display_labels:
            display_labels[node] = f"{node}\n{value}"
    draw_wrapped_networkx_labels(
        ax=ax,
        pos=pos,
        labels={node: label for node, label in display_labels.items() if node not in nonident_nodes},
    )
    fig.canvas.draw()

    if temporal_nonident_nodes:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=temporal_nonident_nodes,
            node_size=node_size,
            node_color="#BEBEBE",
            node_shape="s",
        )
        draw_wrapped_networkx_labels(
            ax=ax,
            pos=pos,
            labels={node: display_labels.get(node, node) for node in temporal_nonident_nodes},
        )

    def _visibility_linestyle(u: str, v: str) -> Optional[str]:
        if not show_edge_visibility:
            return None
        visibility = get_directed_edge_visibility(G, u, v)
        if visibility is None:
            return None
        return "solid" if visibility else "--"

    for edge_type, edges in edge_map.items():
        for u, v in edges:
            detail = None
            if u == intervention_node and v in details_by_mediator:
                detail = details_by_mediator[v]
            elif v == intervention_node and u in details_by_mediator:
                detail = details_by_mediator[u]

            if detail is None:
                color = "#C0C0C0"
                lw = 1.6
            elif detail.get("identifiable") and not np.isnan(detail.get("path_score", np.nan)):
                color = mcolors.to_hex(node_cmap(norm(float(detail["path_score"]))))
                lw = 1.8 + 3.0 * float(detail["path_score"])
            else:
                color = "#AAAAAA"
                lw = 1.8

            draw_edge_with_impact(
                ax,
                pos,
                u,
                v,
                edge_type,
                color,
                lw,
                node_size,
                simplify_marks=simplify_temporal_marks,
                linestyle=_visibility_linestyle(u, v),
            )

    for mediator, detail in details_by_mediator.items():
        if detail.get("identifiable"):
            continue
        if mediator in pos:
            mediator_bounds = detail.get("bounds")
            if simplify_temporal_marks:
                if mediator_bounds and not (
                    np.isnan(mediator_bounds.get("lower", np.nan))
                    or np.isnan(mediator_bounds.get("upper", np.nan))
                ):
                    draw_bound_box(
                        ax,
                        pos[mediator],
                        mediator_bounds,
                        title="",
                        main_text="",
                        subtext="",
                        width=30.0 if bounds_are_collapsed(mediator_bounds) else 34.0,
                        height=20.0 if bounds_are_collapsed(mediator_bounds) else 24.0,
                        offset=(24.0, 6.0),
                        connector=False,
                        cmap=node_cmap,
                        norm=norm,
                        show_values=True,
                        layout="ul_only",
                    )
                continue
            collapsed_bounds = bounds_are_collapsed(mediator_bounds)
            draw_nonidentifiable_node_box(
                ax,
                pos[mediator],
                mediator,
                mediator_bounds,
                width=(50.0 if collapsed_bounds else 56.0) if simplify_temporal_marks else (82.0 if collapsed_bounds else 92.0),
                height=(26.0 if collapsed_bounds else 30.0) if simplify_temporal_marks else (34.0 if collapsed_bounds else 38.0),
                label_width=16.0 if simplify_temporal_marks else 28.0,
                cmap=node_cmap,
                norm=norm,
                layout="stacked" if simplify_temporal_marks else "side",
                offset=(0.0, 0.0),
                connector=False,
            )
    if show_edge_bounds:
        for mediator in mediators:
            bounds_info = bounds_by_mediator.get(mediator) or {}
            if intervention_node not in pos or mediator not in pos:
                continue
            if np.isnan(bounds_info.get("lower", np.nan)) or np.isnan(bounds_info.get("upper", np.nan)):
                continue
            midpoint = edge_fraction_point(pos, intervention_node, mediator, fraction=0.50)
            if simplify_temporal_marks:
                draw_ul_edge_marker(
                    ax,
                    midpoint,
                    {"lower": bounds_info.get("lower"), "upper": bounds_info.get("upper")},
                    pos=pos,
                    u=intervention_node,
                    v=mediator,
                    cmap=node_cmap,
                    norm=norm,
                )
            else:
                badge_offset = resolve_badge_offset(
                    ax,
                    midpoint,
                    used_badge_positions,
                    base_offset=(-23.0, -16.0),
                    min_dist_px=34.0,
                )
                draw_bound_box(
                    ax,
                    midpoint,
                    {"lower": bounds_info.get("lower"), "upper": bounds_info.get("upper")},
                    title="",
                    main_text="",
                    subtext="",
                    width=34.0 if bounds_are_collapsed(bounds_info) else 40.0,
                    height=22.0 if bounds_are_collapsed(bounds_info) else 28.0,
                    offset=badge_offset,
                    connector=False,
                    cmap=node_cmap,
                    norm=norm,
                    show_values=True,
                    layout="ul_only",
                )

    if show_guidance:
        non_identifiable_count = sum(
            1 for detail in details_by_mediator.values() if not detail.get("identifiable")
        )
        bounds_count = sum(
            1
            for detail in details_by_mediator.values()
            if (detail.get("bounds") or {}).get("upper") is not None
        )
        guidance_lines = build_plot_guidance_lines(
            method_name=f"PSCI plot ({score_type})",
            data=data,
            target_node=target_node,
            focus_nodes=[intervention_node, *list(details_by_mediator.keys())],
            evidence=evidences,
            target_state=target_state,
            non_identifiable_count=non_identifiable_count,
            bounds_count=bounds_count,
            uses_event_state=(score_type == "erca"),
        )
        print("\n".join(guidance_lines))
        if non_identifiable_count:
            print("Non-identifiable PSCI bounds:")
            for mediator, detail in sorted(details_by_mediator.items()):
                bounds = detail.get("bounds") or {}
                if bounds.get("lower") is None or bounds.get("upper") is None:
                    continue
                print(f"  {intervention_node} -> {mediator}: [{bounds['lower']:.3f}, {bounds['upper']:.3f}]")
        print("PSCI modelling bounds by edge:")
        for mediator, bounds in sorted(bounds_by_mediator.items()):
            if np.isnan(bounds.get("lower", np.nan)) or np.isnan(bounds.get("upper", np.nan)):
                continue
            print(f"  {intervention_node} -> {mediator}: [{bounds['lower']:.3f}, {bounds['upper']:.3f}]")

    apply_layout_margins(ax, pos)
    ax.axis("off")
    ax.set_title(f"PSCI ({score_type.upper()}, mode={mode})")

    legend_handles = [
        mpatches.Patch(color="#6E73A2", label="Target node"),
        mpatches.Patch(color="#E07A5F", label="Source intervention"),
        mpatches.Patch(color="#81B29A", label="High path score"),
        mpatches.Patch(color="#F4F1DE", label="Low / no impact"),
        mpatches.Patch(color="#AAAAAA", label="Not identifiable"),
        mpatches.Patch(facecolor="none", edgecolor="#555555", linewidth=1.5, label=r"$\rightarrow$  directed"),
        mpatches.Patch(facecolor="none", edgecolor="#E07A5F", linewidth=1.5, linestyle="--", label=r"$\leftrightarrow$  bidirected"),
        mpatches.Patch(facecolor="none", edgecolor="#3A86FF", linewidth=1.5, label=r"$\circ\!\rightarrow$  circle-arrow"),
        mpatches.Patch(facecolor="none", edgecolor="#888888", linewidth=1.5, linestyle=":", label=r"$\circ\!-\!\circ$  circle-circle"),
    ]
    legend_handles.extend(get_bounds_legend_handles())
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=9,
        frameon=False,
        handletextpad=0.8,
        columnspacing=1.5,
        bbox_to_anchor=(0.5, 0.0),
    )

    if print_table:
        rows = []
        for mediator, detail in details_by_mediator.items():
            bounds = detail.get("bounds") or {}
            if detail.get("identifiable") and not np.isnan(detail.get("path_score", np.nan)):
                score_text = f"{detail['path_score']:.3f}"
            elif bounds.get("lower") is not None and bounds.get("upper") is not None:
                score_text = f"N/I [{bounds['lower']:.3f}, {bounds['upper']:.3f}]"
            else:
                score_text = "N/I"
            rows.append([mediator, score_text, detail.get("note", "")])
        if rows:
            target_table_ax = ax_table if ax_table is not None else ax
            table = target_table_ax.table(
                cellText=rows,
                colLabels=["Mediator", "Path score", "Note"],
                loc="center" if ax_table is not None else "lower left",
                cellLoc="left",
                colColours=["#F4F1DE", "#81B29A", "#F4F1DE"],
            )
            table.set_fontsize(8.5)
            table.auto_set_font_size(False)
            table.scale(1.0, 1.55 if ax_table is not None else 1.8)
            style_table_text(
                table,
                base_fontsize=7.5 if ax_table is not None else 8,
                min_fontsize=6,
                default_max_chars=14 if ax_table is not None else 16,
                col_max_chars={0: 12, 1: 18, 2: 18} if ax_table is not None else {0: 14, 1: 20, 2: 24},
            )
        else:
            ax.text(
                0.02,
                0.02,
                "No possible mediators for PSCI.",
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "#FAFAFA", "edgecolor": "#D0D0D0"},
            )

    return fig


def get_psci_over_state(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    target_state: Any,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    ERCA-style PSCI for a specific target state.
    """
    details = get_psci_details(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode=mode,
        score_type="erca",
        target_state=target_state,
        data_mode=data_mode,
        continuous_options=continuous_options,
    )
    return {mediator_node: details["path_score"]}


def get_psci_confounded(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    return get_psci(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode="confounded",
        data_mode=data_mode,
        continuous_options=continuous_options,
    )


def get_psci_strict(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    return get_psci(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode="strict",
        data_mode=data_mode,
        continuous_options=continuous_options,
    )


def get_psci_bounds(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    mediator_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    score_type: ScoreType = "gci",
    target_state: Any = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Modelling bounds across PSCI variants.

    These are not formal identification bounds over all MAGs in the PAG. They
    summarize the spread induced by the local PSCI modelling choices:
    preserve, confounded, and strict.
    """
    preserve = get_psci_details(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode="preserve",
        score_type=score_type,
        target_state=target_state,
        data_mode=data_mode,
        continuous_options=continuous_options,
    )
    confounded = get_psci_details(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode="confounded",
        score_type=score_type,
        target_state=target_state,
        data_mode=data_mode,
        continuous_options=continuous_options,
    )
    strict = get_psci_details(
        G,
        data,
        target_node,
        intervention_node,
        mediator_node,
        evidences=evidences,
        mode="strict",
        score_type=score_type,
        target_state=target_state,
        data_mode=data_mode,
        continuous_options=continuous_options,
    )

    valid_scores = [
        score
        for score in (
            preserve["path_score"],
            confounded["path_score"],
            strict["path_score"],
        )
        if not np.isnan(score)
    ]

    lower = min(valid_scores) if valid_scores else np.nan
    upper = max(valid_scores) if valid_scores else np.nan

    return {
        "mediator": mediator_node,
        "score_type": score_type,
        "lower": lower,
        "upper": upper,
        "range": np.nan if not valid_scores else upper - lower,
        "preserve": preserve,
        "confounded": confounded,
        "strict": strict,
        "note": "These are modelling bounds across PSCI assumptions, not exact PAG identification bounds.",
    }


def get_psci_by_source(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    mode: PSCIMode = "preserve",
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """
    Compute PSCI scores for all candidate mediators of one source node.
    """
    return calculate_edges_impact_mode(
        G,
        data,
        target_node,
        intervention_node,
        evidences=evidences,
        mode=mode,
        data_mode=data_mode,
        continuous_options=continuous_options,
    )


def get_psci_bounds_by_source(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    score_type: ScoreType = "gci",
    target_state: Any = None,
    data_mode: DataMode = "discrete",
    continuous_options: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    evidences = evidences or {}
    return {
        child: get_psci_bounds(
            G,
            data,
            target_node,
            intervention_node,
            child,
            evidences=evidences,
            score_type=score_type,
            target_state=target_state,
            data_mode=data_mode,
            continuous_options=continuous_options,
        )
        for child in get_possible_children(G, intervention_node)
    }


__all__ = [
    "get_psci",
    "plot_psci",
    "get_psci_by_source",
    "get_psci_confounded",
    "get_psci_strict",
    "get_psci_bounds",
    "get_psci_bounds_by_source",
    "get_psci_details",
    "get_psci_over_state",
    "get_indirect_impact_mode",
    "calculate_edges_impact_mode",
    "get_indirect_impact_over_state_mode",
    "calculate_edges_impact_over_state_mode",
]
