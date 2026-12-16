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
from .PAGUtils import *
from .qop_computing import *
from .probUtils import *
from .probInferenceEngines import *
from .plot_utils import *
from .probUtilsSafe import *
from .do_explanation import do_explanation_node, get_indirect_impact


def get_do_explanation(
    G: PAGMatrix, data: pd.DataFrame, target_var, evidence_nodes=None
):
    if evidence_nodes is None:
        evidence_nodes = {}

    assert target_var in G.columns
    assert target_var not in evidence_nodes

    active_nodes = get_active_nodes(G, target_var, evidence=list(evidence_nodes.keys()))

    print(f"### Nodes with active paths: {active_nodes}")

    do_distributions = {}

    for node in active_nodes:

        do_distributions[node] = do_explanation_node(
            G, data, node, target_var, evidence_nodes
        )

    print("####Do  distributions")
    print(do_distributions)

    # agregação (max)
    return do_distributions

def calculate_edges_impact(
    G: PAGMatrix, data: pd.DataFrame, target_node, intervention_node, evidences={}
):
    # assert that the target node is not the intervention node
    distances = {}

    for child in get_possible_children(G, intervention_node):
        distances = {
            **distances,
            **get_indirect_impact(
                G.copy(),
                data.copy(),
                target_node,
                intervention_node,
                child,
                evidences.copy(),
            ),
        }
    return distances


def get_do_explanation_trace(
    G: PAGMatrix, data: pd.DataFrame, target_node, evidences={}
):
    # assert that the target node is not the intervention node
    distances = {}
    parents = []
    impacts = []

    parents = get_possible_parents(G, target_node)
    #Not get the evidences that are conditioning on colliders


    for parent in parents:

        impact = get_indirect_impact(
                G.copy(),
                data.copy(),
                target_node,
                parent,
                target_node,
                evidences.copy(),
            )
        if impact:
            impacts.append(impact)
            parents.append(parent)
    
    if impacts:
        max_index = np.argmax(impacts)
        if impacts[max_index]:  
            distances = {parents[max_index]: {target_node: impacts[max_index]}}
            return {
                    **distances,
                    **get_do_explanation_trace(G, data, parents[max_index], evidences)
                }
    return distances



# ============================
# MAIN FUNCTION
# ============================


def plot_do_explanation_trace(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    evidence_nodes: Optional[Dict[str, str]] = None,
    node_labels: Optional[Dict[str, str]] = None,
    best_n: int = 5,
    print_table: bool = True,
    print_table_only: bool = False,
    plot_edge_impact: bool = False,
    table_loc: str = "lower left",
    figsize: Tuple[int, int] = (10, 10),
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

    h_dict = get_do_explanation(G, data, target_node, evidence_nodes)
    non_id = {k: v for k, v in h_dict.items() if isinstance(v, float) and math.isnan(v)}
    h_dict = {
        k: v for k, v in h_dict.items() if not (isinstance(v, float) and math.isnan(v))
    }

    edge_impact = get_do_explanation_trace(G, data, target_node, evidence_nodes)

    nodes    = list(G.columns)
    edge_map = classify_edges(G)
 
    all_edges = (
        edge_map["directed"] + edge_map["bidirected"]
        + edge_map["circle_arrow"] + edge_map["circle_circle"]
    )
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(nodes)
    nx_graph.add_edges_from(all_edges)
 
    pos = graphviz_layout(
        nx_graph, prog="dot",
        args="-Grankdir=TB -Gnodesep=1.2 -Granksep=1.8 -Gmargin=0.5",
    )
 
    # ------------------------------------------------------------------
    # 4. Labels
    # ------------------------------------------------------------------
    display_labels = {n: node_labels.get(n, n) for n in nodes}
    for n, val in evidence_nodes.items():
        if n in display_labels:
            display_labels[n] = display_labels[n] + f"\n{val}"
 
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
    nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                           node_size=node_size, node_color="#F4F1DE", node_shape="s")
 
    if h_dict:
        nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                               nodelist=list(h_dict.keys()),
                               node_size=node_size, node_shape="s",
                               cmap=node_cmap, vmin=0, vmax=1,
                               node_color=list(h_dict.values()),
                               label="Causal impact")
 
    if non_id:
        nx.draw_networkx_nodes(nx_graph, pos, ax=ax,
                               nodelist=list(non_id),
                               node_size=node_size, node_color="#AAAAAA",
                               node_shape="s", label="Not identifiable")
 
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
        labels=display_labels,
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
            draw_edge_with_impact(ax, pos, u, v, "directed", color, lw, node_size)
 
        for u, v in edge_map["bidirected"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "bidirected", color, lw, node_size)
 
        for u, v in edge_map["circle_arrow"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "circle_arrow", color, lw, node_size)
 
        for u, v in edge_map["circle_circle"]:
            color, lw = _edge_style(u, v)
            draw_edge_with_impact(ax, pos, u, v, "circle_circle", color, lw, node_size)
 
    else:
        # No edge impact: draw all at once with default styling
        if edge_map["directed"]:
            nx.draw_networkx_edges(nx_graph, pos, ax=ax,
                                   edgelist=edge_map["directed"],
                                   edge_color=COLOR_NO_INFO, arrows=True,
                                   arrowsize=15, width=LW_DEFAULT,
                                   node_size=node_size, node_shape="s")
 
        for u, v in edge_map["bidirected"]:
            draw_bidirected_edge(ax, pos, u, v, node_size)
        for u, v in edge_map["circle_arrow"]:
            draw_circle_arrow_edge(ax, pos, u, v, node_size)
        for u, v in edge_map["circle_circle"]:
            draw_circle_circle_edge(ax, pos, u, v, node_size=node_size)
 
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
 
        table_vals = [
            [n, "N/A" if n in non_id else f"{all_display[n]:.3f}"]
            for n in best_nodes
        ]
        colors = [
            ["#F4F1DE", "#CCCCCC" if n in non_id else node_cmap(h_dict.get(n, 0))]
            for n in best_nodes
        ]
 
        table = ax_table.table(
            cellText=table_vals,
            colWidths=None if print_table_only else [0.115] * 2,
            rowLabels=["Node"] * best_n_actual,
            colLabels=["Variable", "Causal\nStrength"],
            loc="center left" if print_table_only else table_loc,
            colColours=["#F4F1DE", "#81B29A"],
            cellColours=colors,
            rowColours=["#F4F1DE"] * best_n_actual,
        )
        table.set_fontsize(9)
        table.auto_set_font_size(False)
        table.scale(1, 2)
        style_table_text(
            table,
            base_fontsize=9,
            min_fontsize=6,
            default_max_chars=16,
            col_max_chars={-1: 10, 0: 18, 1: 14},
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
    fig.legend(
        handles=legend_handles,
        loc="lower center", ncol=3, fontsize=9, frameon=False,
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
