"""
Plot helpers for Root Tracing Causal Analysis (RTCA).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

try:
    from networkx.drawing.nx_agraph import graphviz_layout
except ImportError:
    from networkx.drawing.nx_pydot import graphviz_layout

from .PAGUtils import PAGMatrix, get_directed_edge_visibility
from .plot_utils import (
    add_guidance_overlay,
    apply_layout_margins,
    build_plot_guidance_lines,
    bounds_are_collapsed,
    classify_edges,
    draw_bound_box,
    draw_edge_with_impact,
    draw_nonidentifiable_node_box,
    draw_ul_edge_marker,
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
    temporal_nonident_box_size,
)
from .rtca import RTCAMode, get_rtca


def plot_rtca(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    evidence_nodes: Optional[Dict[str, Any]] = None,
    node_labels: Optional[Dict[str, str]] = None,
    max_depth: int = 4,
    mode: RTCAMode = "bounded",
    figsize: Tuple[int, int] = (10, 10),
    show_guidance: bool = True,
    show_edge_bounds: bool = False,
    show_edge_visibility: bool = False,
    print_table: bool = True,
    print_table_only: bool = True,
    best_n: int = 5,
) -> plt.Figure:
    evidence_nodes = evidence_nodes or {}
    node_labels = node_labels or {}

    trace = get_rtca(
        G,
        data,
        target_node=target_node,
        evidence_nodes=evidence_nodes,
        max_depth=max_depth,
        mode=mode,
    )

    nodes = list(G.columns)
    edge_map = classify_edges(G)
    all_edges = (
        edge_map["directed"] + edge_map["bidirected"] + edge_map["circle_arrow"] + edge_map["circle_circle"]
    )

    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(nodes)
    nx_graph.add_edges_from(all_edges)

    pos = get_pag_layout(G)

    edge_cmap = LinearSegmentedColormap.from_list("rtca_edges", ["#C0C0C0", "#81B29A"])
    edge_norm = mcolors.Normalize(vmin=0, vmax=1)

    if print_table and print_table_only:
        fig = plt.figure(figsize=(figsize[0] + 4, figsize[1]))
        gs = gridspec.GridSpec(3, 3, height_ratios=[30, 1, 1], width_ratios=[5, 10, 10], hspace=0.3)
        ax = fig.add_subplot(gs[0, 1:])
    else:
        fig = plt.figure(figsize=figsize)
        gs = gridspec.GridSpec(3, 2, height_ratios=[30, 1, 1], hspace=0.3)
        fig.subplots_adjust(bottom=0.18)
        ax = fig.add_subplot(gs[0, :])

    node_size = 900
    node_cmap = LinearSegmentedColormap.from_list("rtca_nodes", ["#F4F1DE", "#81B29A"])
    norm = mcolors.Normalize(vmin=0, vmax=1)
    bound_norm = mcolors.Normalize(vmin=0, vmax=1)
    simplify_temporal_marks = is_temporal_pag(G)
    used_badge_positions: list[tuple[float, float]] = []
    temporal_bound_badge = {"width": 28.0, "height": 18.0, "base_offset": (-12.0, -10.0)}

    chain = trace.get("chain", [])
    depth_by_node = {target_node: 0}
    node_scores: Dict[str, float] = {}
    edge_scores: Dict[Tuple[str, str], float] = {}
    edge_bounds: Dict[Tuple[str, str], Dict[str, Any]] = {}
    node_bounds: Dict[str, Dict[str, Any]] = {}
    nonident_nodes = set()
    nonident_edges = set()
    for step in chain:
        depth_by_node[step["source"]] = step["depth"]
        depth_by_node.setdefault(step["target"], step["depth"] - 1)
        selection_score = float(step.get("selection_score", step.get("score", 0.0)))
        edge_scores[(step["source"], step["target"])] = selection_score
        if not math.isnan(selection_score):
            node_scores[step["source"]] = selection_score
        if not step.get("identifiable", False):
            nonident_nodes.add(step["source"])
            nonident_edges.add((step["source"], step["target"]))
            if step.get("bounds"):
                node_bounds[step["source"]] = step["bounds"]
                edge_bounds[(step["source"], step["target"])] = step["bounds"]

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

    if node_scores:
        colored_nodes = [node for node in node_scores.keys() if node not in nonident_nodes]
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=colored_nodes,
            node_size=node_size,
            node_shape="s",
            cmap=node_cmap,
            vmin=0,
            vmax=1,
            node_color=[node_scores[node] for node in colored_nodes],
        )

    nx.draw_networkx_nodes(
        nx_graph,
        pos,
        ax=ax,
        nodelist=[target_node],
        node_size=node_size,
        node_color="#6E73A2",
        node_shape="s",
        label="Target node",
    )

    if evidence_nodes:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=list(evidence_nodes.keys()),
            node_size=node_size,
            node_color="#E07A5F",
            node_shape="s",
            label="Evidence nodes",
        )

    display_labels = {n: node_labels.get(n, n) for n in nodes}
    draw_wrapped_networkx_labels(
        ax=ax,
        pos=pos,
        labels={node: label for node, label in display_labels.items() if node not in nonident_nodes},
    )
    fig.canvas.draw()

    boxed_nonident_nodes = [
        node
        for node in sorted(nonident_nodes)
        if simplify_temporal_marks and node in pos and node_bounds.get(node)
    ]
    temporal_node_box_overrides = {
        node: temporal_nonident_box_size(node_bounds.get(node))
        for node in boxed_nonident_nodes
    } if simplify_temporal_marks else None
    temporal_node_span_overrides = {
        node: max(temporal_node_box_overrides[node])
        for node in boxed_nonident_nodes
    } if simplify_temporal_marks else None
    simple_nonident_nodes = [
        node
        for node in sorted(nonident_nodes)
        if simplify_temporal_marks and node in pos and node not in boxed_nonident_nodes
    ]
    edge_node_size = node_size
    avoid_disp_positions = [tuple(ax.transData.transform(pos[node])) for node in pos] if simplify_temporal_marks else []
    def _visibility_linestyle(u: str, v: str) -> Optional[str]:
        if not show_edge_visibility:
            return None
        visibility = get_directed_edge_visibility(G, u, v)
        if visibility is None:
            return None
        return "solid" if visibility else "--"
    if simple_nonident_nodes:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=simple_nonident_nodes,
            node_size=node_size,
            node_color="#BEBEBE",
            node_shape="s",
        )

    highlighted = set(edge_scores.keys())
    for edge_type, edges in edge_map.items():
        for u, v in edges:
            score = edge_scores.get((u, v), edge_scores.get((v, u), None))
            if score is None:
                color = "#D0D0D0"
                lw = 1.6
            else:
                color = "#E07A5F"
                lw = 1.8 + 3.0 * score
            draw_edge_with_impact(ax, pos, u, v, edge_type, color, lw, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides, linestyle=_visibility_linestyle(u, v))

    if show_edge_bounds:
        for u, v in sorted(nonident_edges):
            midpoint = edge_fraction_point(pos, u, v, fraction=0.50)
            collapsed_bounds = bounds_are_collapsed(edge_bounds.get((u, v)))
            if simplify_temporal_marks:
                draw_ul_edge_marker(
                    ax,
                    midpoint,
                    edge_bounds.get((u, v)),
                    pos=pos,
                    u=u,
                    v=v,
                    cmap=node_cmap,
                    norm=bound_norm,
                )
            else:
                badge_offset = resolve_badge_offset(
                    ax,
                    midpoint,
                    used_badge_positions,
                    base_offset=(-22.0, -16.0),
                    min_dist_px=34.0,
                )
                draw_bound_box(
                    ax,
                    midpoint,
                    edge_bounds.get((u, v)),
                    title="",
                    main_text="",
                    subtext="",
                    width=34.0 if collapsed_bounds else 40.0,
                    height=22.0 if collapsed_bounds else 28.0,
                    offset=badge_offset,
                    connector=False,
                    cmap=node_cmap,
                    norm=bound_norm,
                    show_values=True,
                    layout="ul_only",
                )

    for node in sorted(nonident_nodes):
        if node not in pos:
            continue
        node_bound = node_bounds.get(node)
        if simplify_temporal_marks:
            if node_bound:
                draw_nonidentifiable_node_box(
                    ax,
                    pos[node],
                    node_labels.get(node, node),
                    node_bound,
                    width=temporal_node_box_overrides[node][0],
                    height=temporal_node_box_overrides[node][1],
                    label_width=18.0,
                    cmap=node_cmap,
                    norm=bound_norm,
                    layout="stacked",
                    offset=(0.0, 0.0),
                    connector=False,
                )
            continue
        collapsed_bounds = bounds_are_collapsed(node_bound)
        draw_nonidentifiable_node_box(
            ax,
            pos[node],
            node_labels.get(node, node),
            node_bound,
            width=(50.0 if collapsed_bounds else 56.0) if simplify_temporal_marks else (86.0 if collapsed_bounds else 96.0),
            height=(26.0 if collapsed_bounds else 30.0) if simplify_temporal_marks else (36.0 if collapsed_bounds else 40.0),
            label_width=16.0 if simplify_temporal_marks else 28.0,
            cmap=node_cmap,
            norm=bound_norm,
            layout="stacked" if simplify_temporal_marks else "side",
            offset=(0.0, 0.0),
            connector=False,
        )

    if simple_nonident_nodes:
        draw_wrapped_networkx_labels(
            ax=ax,
            pos=pos,
            labels={node: display_labels.get(node, node) for node in simple_nonident_nodes},
        )

    ax.set_title(f"Root Tracing Causal Analysis ({mode})")
    apply_layout_margins(ax, pos)
    ax.set_axis_off()

    if print_table:
        ax_table = fig.add_subplot(gs[0, 0]) if print_table_only else ax
        chain_sources = [step["source"] for step in chain]
        ordered_nodes = list(dict.fromkeys(chain_sources))[:best_n]
        if ordered_nodes:
            table_vals = []
            colors = []
            for node in ordered_nodes:
                bounds = node_bounds.get(node) or {}
                if node in nonident_nodes and bounds.get("lower") is not None and bounds.get("upper") is not None:
                    rtca_text = f"N/I [{bounds['lower']:.3f}, {bounds['upper']:.3f}]"
                else:
                    rtca_score = next((step["selection_score"] for step in chain if step["source"] == node), np.nan)
                    rtca_text = "-" if rtca_score is None or (isinstance(rtca_score, float) and np.isnan(rtca_score)) else f"{float(rtca_score):.3f}"

                edge_bounds_for_node = next((edge_bounds.get((step["source"], step["target"])) for step in chain if step["source"] == node), None)
                edge_score_for_node = next((edge_scores.get((step["source"], step["target"])) for step in chain if step["source"] == node), None)
                if edge_score_for_node is not None and not np.isnan(edge_score_for_node):
                    psci_text = f"{float(edge_score_for_node):.3f}"
                elif edge_bounds_for_node and edge_bounds_for_node.get("lower") is not None and edge_bounds_for_node.get("upper") is not None:
                    psci_text = f"N/I [{edge_bounds_for_node['lower']:.3f}, {edge_bounds_for_node['upper']:.3f}]"
                else:
                    psci_text = "-"
                table_vals.append([node, rtca_text, psci_text])
                colors.append(["#F4F1DE", "#CCCCCC" if node in nonident_nodes else node_cmap(node_scores.get(node, 0.0)), "#F4F1DE"])

            table = ax_table.table(
                cellText=table_vals,
                rowLabels=["Node"] * len(table_vals),
                colLabels=["Variable", "RTCA", "PSCI"],
                loc="center left" if print_table_only else "lower left",
                colColours=["#F4F1DE", "#81B29A", "#DCE8C8"],
                cellColours=colors,
                rowColours=["#F4F1DE"] * len(table_vals),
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

    legend_handles = [
        mpatches.Patch(color="#6E73A2", label="Target node"),
        mpatches.Patch(color="#E07A5F", label="Evidence nodes"),
        mpatches.Patch(color="#81B29A", label="Selected upstream node"),
        mpatches.Patch(color="#F4F1DE", label="Unselected node"),
        mpatches.Patch(color="#D0D0D0", label="Background edge"),
        mpatches.Patch(color="#E07A5F", label="Selected edge"),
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

    sm_node = ScalarMappable(cmap=node_cmap, norm=norm)
    sm_node.set_array([])
    sm_edge = ScalarMappable(cmap=edge_cmap, norm=edge_norm)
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

    if show_guidance:
        guidance_lines = build_plot_guidance_lines(
            method_name="RTCA plot",
            data=data,
            target_node=target_node,
            focus_nodes=[step["source"] for step in chain],
            evidence=evidence_nodes,
            non_identifiable_count=len(nonident_nodes),
            bounds_count=len(edge_bounds),
            uses_event_state=False,
        )
        print("\n".join(guidance_lines))
        if edge_bounds:
            print("RTCA bounds used for selection:")
            for (source, target), bounds in sorted(edge_bounds.items()):
                if bounds.get("lower") is None or bounds.get("upper") is None:
                    continue
                print(f"  {source} -> {target}: [{bounds['lower']:.3f}, {bounds['upper']:.3f}]")
    return fig


__all__ = ["plot_rtca"]
