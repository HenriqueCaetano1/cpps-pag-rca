from pgmpy.inference import VariableElimination
import networkx as nx
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import matplotlib.gridspec as gridspec
from networkx.drawing.nx_agraph import graphviz_layout
import matplotlib.colors as mcolors
import copy
import pandas as pd
from numpy.typing import NDArray
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from .utils import *
from .CIDP import cidp
from .approximate_bounds import get_pag_explanation_score_bounds
from .PAGUtils import *
from .qop_computing import *
from .probUtils import *
from .probInferenceEngines import *
from .plot_utils import *
from .probUtilsSafe import *


def do_explanation_node(
    G: PAGMatrix,
    data: pd.DataFrame,
    do_var,
    target_var,
    evidence_nodes=None,
    verbose: bool = False,
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
):
    evidence_nodes = evidence_nodes or {}

    selected_metric = metric_callback if metric_callback is not None else distance_metric

    id_result = cidp(
        G, [do_var], [target_var], list(evidence_nodes.keys()), verbose=False
    )

    if verbose:
        print(id_result)

    if not id_result["id"]:
        bounds_result = get_pag_explanation_score_bounds(
            G,
            data,
            treatment=do_var,
            outcome=target_var,
            score_type="gci",
            evidence=evidence_nodes,
            max_graphs=bounds_max_graphs,
            exhaustive_limit=bounds_exhaustive_limit,
            random_seed=bounds_random_seed,
            distance_metric=selected_metric,
            fallback_metric=fallback_metric,
        )
        details = {
            "score": np.nan,
            "identifiable": False,
            "bounds": {
                "lower": bounds_result.lower_bound,
                "upper": bounds_result.upper_bound,
                "note": "Approximate score bounds across sampled PAG completions.",
                "sampled_completion_count": bounds_result.sampled_completion_count,
                "identifiable_completion_count": bounds_result.identifiable_completion_count,
                "unresolved_completion_count": bounds_result.unresolved_completion_count,
            },
            "sampled_scores": bounds_result.sampled_scores,
            "notes": bounds_result.notes,
        }
        return details if return_details else np.nan

    # 1. Ver o grafo de computação
    if verbose:
        try:
            print_qop(id_result["Qop"], query_key=id_result["query_key"])
        except UnicodeEncodeError:
            pass

    # 2. Verificar ciclos
    cycles = check_qop_cycles(id_result["Qop"])

    if cycles:
        if verbose:
            print("Error: Found cycles!!!!")
            for c in cycles:
                print("  ", [str(set(k)) for k in c])
                continue

    result = evaluate_matrix(
        id_result,
        data,
        [target_var],
        [do_var],
        list(evidence_nodes.keys()),
        evidence_nodes,
        amat=G,
    )
    result = result.fillna(0.0)
    if verbose:
        print(result)

    score, do_xa, do_xb, metric_debug = max_distribution_distance(
        result,
        metric=selected_metric,
        fallback_metric=fallback_metric,
        return_debug=True,
    )
    score = float(score)
    details = {
        "score": score,
        "identifiable": True,
        "bounds": None,
        "sampled_scores": (),
        "notes": ("query point-identified by CIDP",),
        "metric": metric_debug,
        "best_pair": [do_xa, do_xb],
    }
    if debug_mode:
        details["debug"] = {
            "id_result": id_result,
            "evaluate_matrix": result,
            "metric": metric_debug,
        }
    return details if return_details else score


def get_do_explanation(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_var,
    evidence_nodes=None,
    verbose: bool = False,
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
):
    if evidence_nodes is None:
        evidence_nodes = {}

    assert target_var in G.columns
    assert target_var not in evidence_nodes

    active_nodes = get_active_nodes(G, target_var, evidence=list(evidence_nodes.keys()))

    if verbose:
        print(f"### Nodes with active paths: {active_nodes}")

    do_distributions = {}
    details_dict = {}

    for node in active_nodes:
        node_details = do_explanation_node(
            G,
            data,
            node,
            target_var,
            evidence_nodes,
            verbose=verbose,
            return_details=True,
            bounds_max_graphs=bounds_max_graphs,
            bounds_exhaustive_limit=bounds_exhaustive_limit,
            bounds_random_seed=bounds_random_seed,
            distance_metric=distance_metric,
            metric_callback=metric_callback,
            fallback_metric=fallback_metric,
            debug_mode=debug_mode,
        )
        do_distributions[node] = node_details["score"]
        details_dict[node] = node_details

    if verbose:
        print("####Do  distributions")
        print(do_distributions)

    # agregação (max)
    return (do_distributions, details_dict) if return_details else do_distributions


def get_indirect_impact(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node,
    intervention_node,
    mediator_node,
    evidences={},
    verbose: bool = False,
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
):
    G_new, data_new, intervention_node_new = make_path_specific_graph(
        G, intervention_node, mediator_node, data
    )

    if verbose:
        print(intervention_node_new)
        print(G_new)
    details = do_explanation_node(
        G_new,
        data_new,
        intervention_node_new,
        target_node,
        evidences,
        verbose=verbose,
        return_details=True,
        bounds_max_graphs=bounds_max_graphs,
        bounds_exhaustive_limit=bounds_exhaustive_limit,
        bounds_random_seed=bounds_random_seed,
        distance_metric=distance_metric,
        metric_callback=metric_callback,
        fallback_metric=fallback_metric,
        debug_mode=debug_mode,
    )
    scores = {mediator_node: details["score"]}
    return (scores, {mediator_node: details}) if return_details else scores


def calculate_edges_impact(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node,
    intervention_node,
    evidences={},
    verbose: bool = False,
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
):
    # assert that the target node is not the intervention node
    distances = {}
    details = {}

    for child in get_possible_children(G, intervention_node):
        edge_scores, edge_details = get_indirect_impact(
            G.copy(),
            data.copy(),
            target_node,
            intervention_node,
            child,
            evidences.copy(),
            verbose=verbose,
            return_details=True,
            bounds_max_graphs=bounds_max_graphs,
            bounds_exhaustive_limit=bounds_exhaustive_limit,
            bounds_random_seed=bounds_random_seed,
            distance_metric=distance_metric,
            metric_callback=metric_callback,
            fallback_metric=fallback_metric,
            debug_mode=debug_mode,
        )
        distances = {**distances, **edge_scores}
        child_detail = (edge_details or {}).get(child, {})
        child_detail = {
            **child_detail,
            "edge_visible": get_directed_edge_visibility(G, intervention_node, child),
            "edge_type": (
                "directed"
                if G.loc[intervention_node, child] == ARROW and G.loc[child, intervention_node] == TAIL
                else "bidirected"
                if G.loc[intervention_node, child] == ARROW and G.loc[child, intervention_node] == ARROW
                else "circle_arrow"
                if G.loc[intervention_node, child] == ARROW and G.loc[child, intervention_node] == CIRCLE
                else "circle_circle"
                if G.loc[intervention_node, child] == CIRCLE and G.loc[child, intervention_node] == CIRCLE
                else "other"
            ),
        }
        details[child] = child_detail
    return (distances, details) if return_details else distances


# ============================
# MAIN FUNCTION
# ============================


def plot_do_explanation(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    evidence_nodes: Optional[Dict[str, str]] = None,
    node_labels: Optional[Dict[str, str]] = None,
    best_n: int = 5,
    print_table: bool = True,
    print_table_only: bool = True,
    plot_edge_impact: bool = False,
    show_edge_bounds: bool = False,
    show_edge_visibility: bool = False,
    table_loc: str = "lower left",
    figsize: Tuple[int, int] = (10, 10),
    show_guidance: bool = True,
):
    """
    Plot the PAG with causal impact (Hellinger distance) overlay.

    Parameters
    ----------
    amat : pd.DataFrame  (PAGMatrix)
        Adjacency matrix from PAGUtils.  index == columns == variable names.
    hellinger_df : pd.DataFrame
        Output of hellinger_per_node().  Must have columns: node, max_h.
    target_node : str
        The outcome node — coloured differently.
    evidence_nodes : dict {node: displayed_value}, optional
        Observed/fixed nodes — coloured differently, value shown under label.
    node_labels : dict {node: display_name}, optional
        Custom display names.  Defaults to variable names.
    best_n : int
        Number of top nodes shown in the table.
    print_table : bool
        Whether to draw the ranking table.
    print_table_only : bool
        If True, table gets its own subplot column.
    plot_edge_impact : bool
        Reserved for future edge-level Hellinger impact (not implemented yet).
    table_loc : str
        Matplotlib table location string.
    figsize : tuple
        Figure size in inches.
    """
    evidence_nodes = evidence_nodes or {}
    node_labels = node_labels or {}

    h_dict, node_details = get_do_explanation(
        G,
        data,
        target_node,
        evidence_nodes,
        return_details=True,
    )
    non_id = {k: v for k, v in h_dict.items() if isinstance(v, float) and math.isnan(v)}
    h_dict = {
        k: v for k, v in h_dict.items() if not (isinstance(v, float) and math.isnan(v))
    }

    if plot_edge_impact:
        edge_impact = {}
        edge_details = {}
        for node in set(h_dict.keys()) | set(non_id.keys()):
            scores, details = calculate_edges_impact(
                G,
                data,
                target_node,
                node,
                evidence_nodes,
                return_details=True,
            )
            edge_impact[node] = scores
            edge_details[node] = details
    else:
        edge_details = {}

    nodes    = list(G.columns)
    edge_map = classify_edges(G)
 
    all_edges = (
        edge_map["directed"] + edge_map["bidirected"]
        + edge_map["circle_arrow"] + edge_map["circle_circle"]
    )
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(nodes)
    nx_graph.add_edges_from(all_edges)
 
    pos = get_pag_layout(G)
 
    # ------------------------------------------------------------------
    # 4. Labels
    # ------------------------------------------------------------------
    display_labels = {n: node_labels.get(n, n) for n in nodes}
    for n, val in evidence_nodes.items():
        if n in display_labels:
            display_labels[n] = display_labels[n] + f"\n{val}"

    def _has_valid_bounds(bounds: Optional[Dict[str, Any]]) -> bool:
        if not bounds:
            return False
        lower = bounds.get("lower")
        upper = bounds.get("upper")
        if lower is None or upper is None:
            return False
        try:
            return not math.isnan(float(lower)) and not math.isnan(float(upper))
        except Exception:
            return False

    def _visibility_linestyle(u: str, v: str) -> Optional[str]:
        if not show_edge_visibility:
            return None
        visibility = get_directed_edge_visibility(G, u, v)
        if visibility is None:
            return None
        return "solid" if visibility else "--"
 
    # ------------------------------------------------------------------
    # 5. Figure layout
    # ------------------------------------------------------------------
    node_size = 900
 
    if print_table and print_table_only:
        fig = plt.figure(figsize=(figsize[0] + 4, figsize[1]))
        gs  = gridspec.GridSpec(3, 3, height_ratios=[30, 1, 1],
                                width_ratios=[5, 10, 10], hspace=0.3)
        ax  = fig.add_subplot(gs[0, 1:])
    else:
        fig = plt.figure(figsize=figsize)
        gs  = gridspec.GridSpec(3, 2, height_ratios=[30, 1, 1], hspace=0.3)
        fig.subplots_adjust(bottom=0.18)
        ax  = fig.add_subplot(gs[0, :])
 
    # ------------------------------------------------------------------
    # 6. Colormaps
    # ------------------------------------------------------------------
    node_cmap = LinearSegmentedColormap.from_list("causal", ["#F4F1DE", "#81B29A"])
    edge_cmap = LinearSegmentedColormap.from_list("edge",   ["#C0C0C0", "#81B29A"])
    norm      = mcolors.Normalize(vmin=0, vmax=1)
 
    COLOR_NO_INFO   = "#C0C0C0"   # edge not in dict
    COLOR_NON_ID    = "#AAAAAA"   # edge impact is NaN
    LW_DEFAULT      = 1.8
    LW_MAX          = 6.0
 
    # ------------------------------------------------------------------
    # 7. Draw nodes
    # ------------------------------------------------------------------
    simplify_temporal_marks = is_temporal_pag(G)
    boxed_non_id_nodes = [
        node
        for node in non_id
        if simplify_temporal_marks and _has_valid_bounds((node_details.get(node) or {}).get("bounds"))
    ]
    temporal_node_box_overrides = {
        node: temporal_nonident_box_size((node_details.get(node) or {}).get("bounds"))
        for node in boxed_non_id_nodes
    } if simplify_temporal_marks else None
    temporal_node_span_overrides = {
        node: max(temporal_node_box_overrides[node])
        for node in boxed_non_id_nodes
    } if simplify_temporal_marks else None
    simple_non_id_nodes = [
        node for node in non_id if simplify_temporal_marks and node not in boxed_non_id_nodes
    ]
    base_nodes = [node for node in nodes if node not in non_id]
    nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                           nodelist=base_nodes,
                           node_size=node_size, node_color="#F4F1DE", node_shape="s")

    if simple_non_id_nodes:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=simple_non_id_nodes,
            node_size=node_size,
            node_color="#BEBEBE",
            node_shape="s",
        )
 
    if h_dict:
        nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                               nodelist=list(h_dict.keys()),
                               node_size=node_size, node_shape="s",
                               cmap=node_cmap, vmin=0, vmax=1,
                               node_color=list(h_dict.values()),
                               label="Causal impact")
 
    nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                           nodelist=[target_node], node_size=node_size,
                           node_color="#6E73A2", node_shape="s", label="Target node")
 
    if evidence_nodes:
        nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                               nodelist=list(evidence_nodes.keys()),
                               node_size=node_size, node_color="#E07A5F",
                               node_shape="s", label="Evidence nodes")
 
    draw_wrapped_networkx_labels(
        ax=ax,
        pos=pos,
        labels={node: label for node, label in display_labels.items() if node not in non_id},
        max_chars=14,
        base_fontsize=11,
        min_fontsize=6,
        font_weight="bold",
        font_color="black",
        va="center",
    )

    # ------------------------------------------------------------------
    # 8. Draw edges
    # ------------------------------------------------------------------
    fig.canvas.draw()   # needed for pixel-coordinate helpers
    used_badge_positions: List[Tuple[float, float]] = []
    temporal_score_badge = {"width": 20.0, "height": 14.0, "base_offset": (-10.0, -8.0)}
    temporal_bound_badge = {"width": 28.0, "height": 18.0, "base_offset": (-12.0, -10.0)}
    edge_node_size = node_size
    avoid_disp_positions = [tuple(ax.transData.transform(pos[node])) for node in pos] if simplify_temporal_marks else []

    def _edge_style(u: str, v: str) -> Tuple[str, float]:
        """Return (color, linewidth) for edge u-v based on edge_impact."""
        if not plot_edge_impact:
            return COLOR_NO_INFO, LW_DEFAULT
 
        impact_u = edge_impact.get(u, {})
        impact_v = edge_impact.get(v, {})
 
        val = impact_u.get(v, impact_v.get(u, None))
 
        if val is None:
            return COLOR_NO_INFO, LW_DEFAULT
        if isinstance(val, float) and math.isnan(val):
            return COLOR_NON_ID, LW_DEFAULT
 
        # Map value [0,1] → color and linewidth
        color = mcolors.to_hex(edge_cmap(norm(val)))
        lw    = LW_DEFAULT + (LW_MAX - LW_DEFAULT) * float(val)
        return color, lw
 
    # Draw each edge type, coloured individually when plot_edge_impact=True
    if plot_edge_impact:
        # Draw every edge individually so each gets its own colour/width
        for u, v in edge_map["directed"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "directed", color, lw, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides, linestyle=_visibility_linestyle(u, v))
 
        for u, v in edge_map["bidirected"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "bidirected", color, lw, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides)
 
        for u, v in edge_map["circle_arrow"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "circle_arrow", color, lw, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides)
 
        for u, v in edge_map["circle_circle"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "circle_circle", color, lw, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides)

        if show_edge_bounds:
            for source, source_scores in edge_impact.items():
                for mediator, score in source_scores.items():
                    details = edge_details.get(source, {}).get(mediator, {})
                    if not details:
                        continue
                    midpoint = edge_fraction_point(
                        pos,
                        source,
                        mediator,
                        fraction=0.50,
                    )
                    if isinstance(score, float) and not math.isnan(score):
                        badge_offset = resolve_badge_offset(
                            ax,
                            midpoint,
                            used_badge_positions,
                            base_offset=(0.0, 0.0) if simplify_temporal_marks else (-14.0, -10.0),
                            min_dist_px=16.0 if simplify_temporal_marks else 28.0,
                        )
                        draw_score_badge(
                            ax,
                            midpoint,
                            float(score),
                            width=temporal_score_badge["width"] if simplify_temporal_marks else 24.0,
                            height=temporal_score_badge["height"] if simplify_temporal_marks else 16.0,
                            offset=badge_offset,
                            cmap=edge_cmap,
                            norm=norm,
                        )
                    else:
                        if simplify_temporal_marks:
                            draw_ul_edge_marker(
                                ax,
                                midpoint,
                                details.get("bounds"),
                                pos=pos,
                                u=source,
                                v=mediator,
                                cmap=node_cmap,
                                norm=norm,
                            )
                        else:
                            badge_offset = resolve_badge_offset(
                                ax,
                                midpoint,
                                used_badge_positions,
                                base_offset=(-18.0, -12.0),
                                min_dist_px=34.0,
                            )
                            draw_bound_box(
                                ax,
                                midpoint,
                                details.get("bounds"),
                                title="",
                                main_text="",
                                subtext="",
                                width=34.0 if bounds_are_collapsed(details.get("bounds")) else 40.0,
                                height=22.0 if bounds_are_collapsed(details.get("bounds")) else 28.0,
                                offset=badge_offset,
                                connector=False,
                                cmap=node_cmap,
                                norm=norm,
                                show_values=True,
                                layout="ul_only",
                            )

    if show_guidance:
        bounds_count = sum(
            1
            for details in node_details.values()
            if (details.get("bounds") or {}).get("upper") is not None
        )
        guidance_lines = build_plot_guidance_lines(
            method_name="GCI plot",
            data=data,
            target_node=target_node,
            focus_nodes=list(set(h_dict.keys()) | set(non_id.keys())),
            evidence=evidence_nodes,
            non_identifiable_count=len(non_id),
            bounds_count=bounds_count,
            uses_event_state=False,
        )
        print("\n".join(guidance_lines))
        if non_id:
            print("Non-identifiable node bounds:")
            for node in sorted(non_id):
                bounds = (node_details.get(node) or {}).get("bounds") or {}
                if bounds.get("lower") is None or bounds.get("upper") is None:
                    continue
                print(f"  {node}: [{bounds['lower']:.3f}, {bounds['upper']:.3f}]")

    else:
        # No edge impact: draw all at once with default styling
        if edge_map["directed"]:
            for u, v in edge_map["directed"]:
                draw_edge_with_impact(
                    ax,
                    pos,
                    u,
                    v,
                    "directed",
                    COLOR_NO_INFO,
                    LW_DEFAULT,
                    edge_node_size,
                    simplify_marks=simplify_temporal_marks,
                    node_span_overrides=temporal_node_span_overrides,
                    node_box_overrides=temporal_node_box_overrides,
                    linestyle=_visibility_linestyle(u, v),
                )
 
        for u, v in edge_map["bidirected"]:
            draw_bidirected_edge(ax, pos, u, v, node_size)
        for u, v in edge_map["circle_arrow"]:
            draw_circle_arrow_edge(ax, pos, u, v, node_size)
        for u, v in edge_map["circle_circle"]:
            draw_circle_circle_edge(ax, pos, u, v, node_size=node_size)

    fig.canvas.draw()
    for node in non_id:
        if simplify_temporal_marks:
            bounds = (node_details.get(node) or {}).get("bounds")
            if _has_valid_bounds(bounds):
                draw_nonidentifiable_node_box(
                    ax,
                    pos[node],
                    node_labels.get(node, node),
                    bounds,
                    width=temporal_node_box_overrides[node][0],
                    height=temporal_node_box_overrides[node][1],
                    label_width=18.0,
                    cmap=node_cmap,
                    norm=norm,
                    layout="stacked",
                    offset=(0.0, 0.0),
                    connector=False,
                )
            continue
        details = node_details.get(node, {})
        draw_nonidentifiable_node_box(
            ax,
            pos[node],
            node_labels.get(node, node),
            details.get("bounds"),
            width=54.0 if simplify_temporal_marks else 82.0,
            height=30.0 if simplify_temporal_marks else 38.0,
            label_width=16.0 if simplify_temporal_marks else 26.0,
            cmap=node_cmap,
            norm=norm,
            layout="stacked" if simplify_temporal_marks else "side",
            offset=(0.0, 0.0),
            connector=False,
        )

    if simple_non_id_nodes:
        draw_wrapped_networkx_labels(
            ax=ax,
            pos=pos,
            labels={node: display_labels.get(node, node) for node in simple_non_id_nodes},
            max_chars=14,
            base_fontsize=11,
            min_fontsize=6,
            font_weight="bold",
            font_color="black",
            va="center",
        )

    apply_layout_margins(ax, pos)
 
    ax.axis("off")
 
    # ------------------------------------------------------------------
    # 9. Table
    # ------------------------------------------------------------------
    if print_table:
        ax_table = fig.add_subplot(gs[0, 0]) if print_table_only else ax
 
        all_display = {**h_dict, **{k: float("nan") for k in non_id}}
        best_n_actual = min(best_n, len(all_display))
        best_nodes = sorted(
            all_display,
            key=lambda n: -1.0 if n in non_id else all_display[n],
            reverse=True,
        )[:best_n_actual]
 
        table_vals = []
        for n in best_nodes:
            if n in non_id:
                bounds = (node_details.get(n) or {}).get("bounds") or {}
                if bounds.get("lower") is not None and bounds.get("upper") is not None:
                    value_text = f"N/I [{bounds['lower']:.3f}, {bounds['upper']:.3f}]"
                else:
                    value_text = "N/I"
            else:
                value_text = f"{all_display[n]:.3f}"
            row = [n, value_text]
            if plot_edge_impact:
                node_edge_scores = edge_impact.get(n, {})
                node_edge_details = edge_details.get(n, {})
                identifiable_scores = [
                    float(score)
                    for score in node_edge_scores.values()
                    if score is not None and not (isinstance(score, float) and math.isnan(score))
                ]
                if identifiable_scores:
                    psci_text = f"{max(identifiable_scores):.3f}"
                else:
                    bound_candidates = []
                    for detail in node_edge_details.values():
                        bounds = (detail or {}).get("bounds") or {}
                        lower = bounds.get("lower")
                        upper = bounds.get("upper")
                        if lower is None or upper is None:
                            continue
                        bound_candidates.append((float(lower), float(upper)))
                    if bound_candidates:
                        best_lower, best_upper = max(bound_candidates, key=lambda item: item[1])
                        psci_text = f"N/I [{best_lower:.3f}, {best_upper:.3f}]"
                    else:
                        psci_text = "-"
                row.append(psci_text)
            table_vals.append(row)
        colors = []
        for n in best_nodes:
            row_colors = ["#F4F1DE", "#CCCCCC" if n in non_id else node_cmap(h_dict.get(n, 0))]
            if plot_edge_impact:
                row_colors.append("#F4F1DE")
            colors.append(row_colors)
 
        table = ax_table.table(
            cellText=table_vals,
            colWidths=None if print_table_only else ([0.11, 0.12, 0.14] if plot_edge_impact else [0.115] * 2),
            rowLabels=["Node"] * best_n_actual,
            colLabels=["Variable", "GCI", "PSCI"] if plot_edge_impact else ["Variable", "Causal\nStrength"],
            loc="center left" if print_table_only else table_loc,
            colColours=["#F4F1DE", "#81B29A", "#DCE8C8"] if plot_edge_impact else ["#F4F1DE", "#81B29A"],
            cellColours=colors,
            rowColours=["#F4F1DE"] * best_n_actual,
        )
        table.set_fontsize(8)
        table.auto_set_font_size(False)
        table.scale(1.05, 2.15)
        style_table_text(
            table,
            base_fontsize=8,
            min_fontsize=5,
            default_max_chars=14,
            col_max_chars={-1: 8, 0: 14, 1: 11, 2: 11},
        )
        ax_table.axis("off")
 
    # ------------------------------------------------------------------
    # 10. Legend — 2 columns at the bottom
    # ------------------------------------------------------------------
    legend_handles = [
        mpatches.Patch(color="#6E73A2", label="Target node"),
        mpatches.Patch(color="#E07A5F", label="Evidence nodes"),
        mpatches.Patch(color="#81B29A", label="High causal impact"),
        mpatches.Patch(color="#F4F1DE", label="Low / no impact"),
        mpatches.Patch(color="#AAAAAA", label="Not identifiable"),
        mpatches.Patch(facecolor="none", edgecolor="#555555", linewidth=1.5,
                       label=r"$\rightarrow$  directed"),
        mpatches.Patch(facecolor="none", edgecolor="#E07A5F", linewidth=1.5,
                       linestyle="--", label=r"$\leftrightarrow$  bidirected"),
        mpatches.Patch(facecolor="none", edgecolor="#3A86FF", linewidth=1.5,
                       label=r"$\circ\!\rightarrow$  circle-arrow"),
        mpatches.Patch(facecolor="none", edgecolor="#888888", linewidth=1.5,
                       linestyle=":", label=r"$\circ\!-\!\circ$  circle-circle"),
    ]
    legend_handles.extend(get_bounds_legend_handles())
    fig.legend(
        handles=legend_handles,
        loc="lower center", ncol=4, fontsize=9, frameon=False,
        handletextpad=0.8, columnspacing=1.5,
        bbox_to_anchor=(0.5, 0.0),
    )
 
    # ------------------------------------------------------------------
    # 11. Colorbars
    # ------------------------------------------------------------------
    sm_node = ScalarMappable(cmap=node_cmap, norm=norm)
    sm_node.set_array([])
    sm_edge = ScalarMappable(cmap=edge_cmap, norm=norm)
    sm_edge.set_array([])
 
    ax3 = fig.add_subplot(gs[-2, :])
    ax3.axis("off")
    ax4 = fig.add_subplot(gs[-1, :])
    ax4.axis("off")
 
    cax1 = inset_axes(ax3, width="40%", height="60%", loc="center left")
    cbar1 = plt.colorbar(sm_node, cax=cax1, orientation="horizontal")
    cbar1.ax.set_title("Node causal impact", fontsize=10, pad=6)
    cbar1.ax.tick_params(labelsize=8)
 
    cax2 = inset_axes(ax4, width="40%", height="60%", loc="center left")
    cbar2 = plt.colorbar(sm_edge, cax=cax2, orientation="horizontal")
    cbar2.ax.set_title("Edge causal impact", fontsize=10, pad=6)
    cbar2.ax.tick_params(labelsize=8)
 
    plt.tight_layout()
    return fig
