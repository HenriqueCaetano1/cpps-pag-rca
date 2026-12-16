"""
Adjacency-matrix visualisations for PAGs and DAGs encoded as PAGMatrix.

This view is useful when the graph drawing becomes crowded or when we want a
representation that makes endpoint marks explicit. The figure exposes two
complementary panels:

- Endpoint mark matrix:
  cell (i, j) shows the mark stored in `amat.loc[i, j]`, i.e. the mark at the
  column endpoint on the edge between row node i and column node j.
- Pairwise PAG edge matrix:
  the upper triangle summarises each unordered pair as `->`, `<->`, `o->`,
  `o-o`, or empty.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Set, Tuple

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap

from .PAGUtils import ARROW, CIRCLE, NONE, PAGMatrix, TAIL


_ENDPOINT_SYMBOLS: Dict[int, str] = {
    NONE: "",
    TAIL: "-",
    ARROW: ">",
    CIRCLE: "o",
}


def pag_endpoint_symbol_matrix(amat: PAGMatrix) -> pd.DataFrame:
    return amat.applymap(lambda value: _ENDPOINT_SYMBOLS.get(int(value), "?"))


def _pair_label_and_category(amat: PAGMatrix, u: str, v: str) -> Tuple[str, int]:
    uv = int(amat.loc[u, v])
    vu = int(amat.loc[v, u])
    if uv == NONE and vu == NONE:
        return "", 0
    if uv == ARROW and vu == TAIL:
        return "->", 1
    if uv == TAIL and vu == ARROW:
        return "<-", 1
    if uv == ARROW and vu == ARROW:
        return "<->", 2
    if uv == ARROW and vu == CIRCLE:
        return "o->", 3
    if uv == CIRCLE and vu == ARROW:
        return "<-o", 3
    if uv == CIRCLE and vu == CIRCLE:
        return "o-o", 4
    if uv == TAIL and vu == TAIL:
        return "--", 5
    return f"{_ENDPOINT_SYMBOLS.get(vu, '?')}-{_ENDPOINT_SYMBOLS.get(uv, '?')}", 5


def pag_pair_label_matrix(amat: PAGMatrix) -> pd.DataFrame:
    nodes = list(amat.columns)
    labels = pd.DataFrame("", index=nodes, columns=nodes, dtype=object)
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i >= j:
                continue
            label, _ = _pair_label_and_category(amat, u, v)
            labels.loc[u, v] = label
    return labels


def _build_axis_label_text(
    node: str,
    *,
    node_scores: Optional[Dict[str, float]] = None,
    node_bounds: Optional[Dict[str, Dict[str, Any]]] = None,
    target_node: Optional[str] = None,
    evidence_nodes: Optional[Set[str]] = None,
    show_bound_values: bool = False,
    bound_decimals: int = 2,
) -> str:
    node_scores = node_scores or {}
    node_bounds = node_bounds or {}
    evidence_nodes = evidence_nodes or set()
    if node == target_node or node in evidence_nodes or node in node_scores:
        return node
    bounds = node_bounds.get(node) or {}
    lower = bounds.get("lower")
    upper = bounds.get("upper")
    if lower is not None and upper is not None:
        if show_bound_values:
            return f"{node}\nU:{float(upper):.{bound_decimals}f}\nL:{float(lower):.{bound_decimals}f}"
        return f"{node}\nN/I"
    return node


def _apply_tick_label_colors(
    ax: plt.Axes,
    nodes: list[str],
    node_label_colors: Optional[Dict[str, Any]] = None,
) -> None:
    if not node_label_colors:
        return
    color_lookup: Dict[str, Any] = {}
    for node, value in node_label_colors.items():
        if isinstance(value, dict):
            color_lookup[node] = value
        else:
            color_lookup[node] = {"color": value if isinstance(value, str) else mcolors.to_hex(value)}
    for tick in ax.get_xticklabels():
        text = tick.get_text()
        if text in color_lookup:
            style = color_lookup[text]
            tick.set_color(style.get("color", "#222222"))
            tick.set_fontweight("bold")
            if style.get("facecolor"):
                tick.set_bbox(
                    {
                        "boxstyle": "round,pad=0.18",
                        "facecolor": style["facecolor"],
                        "edgecolor": style.get("edgecolor", style["facecolor"]),
                        "linewidth": 0.8,
                    }
                )
    for tick in ax.get_yticklabels():
        text = tick.get_text()
        if text in color_lookup:
            style = color_lookup[text]
            tick.set_color(style.get("color", "#222222"))
            tick.set_fontweight("bold")
            if style.get("facecolor"):
                tick.set_bbox(
                    {
                        "boxstyle": "round,pad=0.18",
                        "facecolor": style["facecolor"],
                        "edgecolor": style.get("edgecolor", style["facecolor"]),
                        "linewidth": 0.8,
                    }
                )


def _build_node_label_styles(
    nodes: list[str],
    *,
    node_label_colors: Optional[Dict[str, Any]] = None,
    node_scores: Optional[Dict[str, float]] = None,
    node_bounds: Optional[Dict[str, Dict[str, Any]]] = None,
    target_node: Optional[str] = None,
    evidence_nodes: Optional[Set[str]] = None,
    score_cmap: Optional[Any] = None,
    score_norm: Optional[Any] = None,
) -> Dict[str, Dict[str, Any]]:
    node_scores = node_scores or {}
    node_bounds = node_bounds or {}
    evidence_nodes = evidence_nodes or set()
    style_map: Dict[str, Dict[str, Any]] = {}

    def _style_from_fill(fill: Any, *, text_color: str = "#222222", edge: str = "#999999") -> Dict[str, Any]:
        fill_hex = mcolors.to_hex(fill)
        return {"color": text_color, "facecolor": fill_hex, "edgecolor": edge}

    if node_label_colors:
        for node, value in node_label_colors.items():
            if isinstance(value, dict):
                base = style_map.get(node, {})
                base.update(value)
                style_map[node] = base
            else:
                base = style_map.get(node, {})
                fill = value if isinstance(value, str) else mcolors.to_hex(value)
                rgb = mcolors.to_rgb(fill)
                luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
                base.update(
                    {
                        "facecolor": fill,
                        "edgecolor": base.get("edgecolor", "#999999"),
                        "color": "#111111" if luminance > 0.6 else "#FFFFFF",
                    }
                )
                style_map[node] = base

    for node in nodes:
        if node == target_node:
            style_map[node] = _style_from_fill("#6E73A2", text_color="#FFFFFF", edge="#4B5078")
            continue
        if node in evidence_nodes:
            style_map[node] = _style_from_fill("#E07A5F", text_color="#111111", edge="#B25C43")
            continue
        if node in node_scores:
            node_value = float(node_scores[node])
            fill = score_cmap(score_norm(node_value)) if score_cmap is not None and score_norm is not None else "#DCE8C8"
            style_map[node] = _style_from_fill(fill)
            continue
        bounds = node_bounds.get(node) or {}
        lower = bounds.get("lower")
        upper = bounds.get("upper")
        if lower is not None and upper is not None:
            midpoint = 0.5 * (float(lower) + float(upper))
            fill = score_cmap(score_norm(midpoint)) if score_cmap is not None and score_norm is not None else "#D9D9D9"
            style_map[node] = _style_from_fill(fill, edge="#666666")
        else:
            style_map.setdefault(node, _style_from_fill("#F4F1DE"))

    return style_map


def _draw_endpoint_panel(
    ax: plt.Axes,
    amat: PAGMatrix,
    *,
    node_label_colors: Optional[Dict[str, Any]] = None,
) -> None:
    nodes = list(amat.columns)
    tick_styles = _build_node_label_styles(
        nodes,
        node_label_colors=node_label_colors,
    )
    marks = amat.loc[nodes, nodes].astype(int).to_numpy()
    category_map = {NONE: 0, TAIL: 1, ARROW: 2, CIRCLE: 3}
    panel = np.vectorize(lambda value: category_map.get(int(value), 0))(marks)
    cmap = ListedColormap(["#FFFFFF", "#E2E8D5", "#D8E8C8", "#F4F1DE"])
    ax.imshow(panel, cmap=cmap, vmin=0, vmax=3, aspect="equal")

    for i, row in enumerate(nodes):
        for j, col in enumerate(nodes):
            symbol = _ENDPOINT_SYMBOLS.get(int(amat.loc[row, col]), "")
            if not symbol:
                continue
            ax.text(j, i, symbol, ha="center", va="center", fontsize=11, fontweight="bold", color="#222222")

    ax.set_xticks(np.arange(len(nodes)))
    ax.set_yticks(np.arange(len(nodes)))
    ax.set_xticklabels(nodes, rotation=35, ha="right")
    ax.set_yticklabels(nodes)
    _apply_tick_label_colors(ax, nodes, tick_styles)
    ax.set_title("Endpoint Marks", fontsize=12, fontweight="bold")
    ax.set_xlabel("Column endpoint")
    ax.set_ylabel("Row node")
    ax.set_xticks(np.arange(-0.5, len(nodes), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(nodes), 1), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)


def _draw_pair_panel(
    ax: plt.Axes,
    amat: PAGMatrix,
    *,
    node_label_colors: Optional[Dict[str, Any]] = None,
    pair_scores: Optional[Dict[Tuple[str, str], float]] = None,
    pair_bounds: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    highlight_pairs: Optional[Set[Tuple[str, str]]] = None,
    score_cmap: Optional[Any] = None,
    score_norm: Optional[Any] = None,
    node_scores: Optional[Dict[str, float]] = None,
    node_bounds: Optional[Dict[str, Dict[str, Any]]] = None,
    target_node: Optional[str] = None,
    evidence_nodes: Optional[Set[str]] = None,
    node_score_cmap: Optional[Any] = None,
    node_score_norm: Optional[Any] = None,
    show_axis_bound_values: bool = False,
    bound_decimals: int = 2,
) -> None:
    nodes = list(amat.columns)
    n = len(nodes)
    tick_styles = _build_node_label_styles(
        nodes,
        node_label_colors=node_label_colors,
        node_scores=node_scores,
        node_bounds=node_bounds,
        target_node=target_node,
        evidence_nodes=evidence_nodes,
        score_cmap=node_score_cmap or score_cmap,
        score_norm=node_score_norm or score_norm,
    )
    values = np.full((n, n), np.nan, dtype=float)
    labels = np.full((n, n), "", dtype=object)
    pair_scores = pair_scores or {}
    pair_bounds = pair_bounds or {}
    highlight_pairs = highlight_pairs or set()
    node_scores = node_scores or {}
    node_bounds = node_bounds or {}
    evidence_nodes = evidence_nodes or set()
    node_score_cmap = node_score_cmap or score_cmap
    node_score_norm = node_score_norm or score_norm

    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i >= j:
                continue
            label, category = _pair_label_and_category(amat, u, v)
            labels[i, j] = label
            pair_key = (u, v)
            rev_key = (v, u)
            score = pair_scores.get(pair_key, pair_scores.get(rev_key, None))
            bounds = pair_bounds.get(pair_key, pair_bounds.get(rev_key, None))
            if score is not None:
                values[i, j] = float(score)
            elif bounds and bounds.get("lower") is not None and bounds.get("upper") is not None:
                values[i, j] = 0.5 * (float(bounds["lower"]) + float(bounds["upper"]))
            else:
                values[i, j] = np.nan if not label else float(category)

    if score_cmap is None:
        score_cmap = ListedColormap(["#FFFFFF", "#DCE8C8", "#D9D9D9", "#E2E8D5", "#F4F1DE", "#E3E3E3"])
        score_cmap.set_bad("#FFFFFF")
        score_vmin, score_vmax = 0, 5
    else:
        score_vmin = 0 if score_norm is None else score_norm.vmin
        score_vmax = 1 if score_norm is None else score_norm.vmax
    ax.imshow(values, cmap=score_cmap, vmin=score_vmin, vmax=score_vmax, aspect="equal")

    for i, node in enumerate(nodes):
        if node == target_node:
            ax.add_patch(
                mpatches.Rectangle((i - 0.5, i - 0.5), 1.0, 1.0, facecolor="#6E73A2", edgecolor="#444444", linewidth=1.0)
            )
        elif node in evidence_nodes:
            ax.add_patch(
                mpatches.Rectangle((i - 0.5, i - 0.5), 1.0, 1.0, facecolor="#E07A5F", edgecolor="#444444", linewidth=1.0)
            )
        elif node in node_scores:
            node_value = float(node_scores[node])
            fill = node_score_cmap(node_score_norm(node_value)) if node_score_norm is not None else "#DCE8C8"
            ax.add_patch(
                mpatches.Rectangle((i - 0.5, i - 0.5), 1.0, 1.0, facecolor=fill, edgecolor="#444444", linewidth=1.0)
            )
        elif node in node_bounds and node_bounds[node].get("lower") is not None and node_bounds[node].get("upper") is not None:
            lower = float(node_bounds[node]["lower"])
            upper = float(node_bounds[node]["upper"])
            fill = node_score_cmap(node_score_norm(0.5 * (lower + upper))) if node_score_norm is not None else "#D9D9D9"
            ax.add_patch(
                mpatches.Rectangle((i - 0.5, i - 0.5), 1.0, 1.0, facecolor=fill, edgecolor="#444444", linewidth=1.0)
            )

    for i in range(n):
        for j in range(n):
            if i == j:
                node = nodes[i]
                if node in node_scores:
                    ax.text(
                        j,
                        i,
                        f"{float(node_scores[node]):.2f}",
                        ha="center",
                        va="center",
                        fontsize=10,
                        fontweight="bold",
                        color="#111111",
                    )
                bounds = node_bounds.get(node)
                if bounds and bounds.get("lower") is not None and bounds.get("upper") is not None:
                    upper = float(bounds["upper"])
                    lower = float(bounds["lower"])
                    upper_color = node_score_cmap(node_score_norm(upper)) if node_score_norm is not None else "#DCE8C8"
                    lower_color = node_score_cmap(node_score_norm(lower)) if node_score_norm is not None else "#F4F1DE"
                    ax.add_patch(mpatches.Rectangle((j + 0.24, i - 0.46), 0.20, 0.20, facecolor=upper_color, edgecolor="#444444", linewidth=0.8))
                    ax.add_patch(mpatches.Rectangle((j + 0.24, i + 0.26), 0.20, 0.20, facecolor=lower_color, edgecolor="#444444", linewidth=0.8))
                    ax.text(j + 0.34, i - 0.36, "U", ha="center", va="center", fontsize=6, fontweight="bold")
                    ax.text(j + 0.34, i + 0.36, "L", ha="center", va="center", fontsize=6, fontweight="bold")
                continue
            label = labels[i, j]
            if not label:
                continue
            ax.text(j, i, label, ha="center", va="center", fontsize=10, fontweight="bold", color="#222222")
            pair_key = (nodes[i], nodes[j])
            rev_key = (nodes[j], nodes[i])
            score = pair_scores.get(pair_key, pair_scores.get(rev_key, None))
            if score is not None:
                ax.text(
                    j,
                    i + 0.22,
                    f"{float(score):.2f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    fontweight="bold",
                    color="#222222",
                )
            bounds = pair_bounds.get(pair_key, pair_bounds.get(rev_key, None))
            if bounds and bounds.get("lower") is not None and bounds.get("upper") is not None:
                upper = float(bounds["upper"])
                lower = float(bounds["lower"])
                upper_color = score_cmap(score_norm(upper)) if score_norm is not None else "#DCE8C8"
                lower_color = score_cmap(score_norm(lower)) if score_norm is not None else "#F4F1DE"
                ax.add_patch(
                    mpatches.Rectangle(
                        (j + 0.30, i - 0.46),
                        0.18,
                        0.18,
                        facecolor=upper_color,
                        edgecolor="#444444",
                        linewidth=0.8,
                    )
                )
                ax.add_patch(
                    mpatches.Rectangle(
                        (j + 0.30, i + 0.28),
                        0.18,
                        0.18,
                        facecolor=lower_color,
                        edgecolor="#444444",
                        linewidth=0.8,
                    )
                )
                ax.text(j + 0.39, i - 0.37, "U", ha="center", va="center", fontsize=6, fontweight="bold")
                ax.text(j + 0.39, i + 0.37, "L", ha="center", va="center", fontsize=6, fontweight="bold")
            edge_key = tuple(sorted((nodes[i], nodes[j])))
            if edge_key in highlight_pairs:
                ax.add_patch(
                    mpatches.Rectangle(
                        (j - 0.5, i - 0.5),
                        1.0,
                        1.0,
                        fill=False,
                        edgecolor="#C0392B",
                        linewidth=2.0,
                    )
                )

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    axis_labels = [
        _build_axis_label_text(
            node,
            node_scores=node_scores,
            node_bounds=node_bounds,
            target_node=target_node,
            evidence_nodes=evidence_nodes,
            show_bound_values=show_axis_bound_values,
            bound_decimals=bound_decimals,
        )
        for node in nodes
    ]
    ax.set_xticklabels(axis_labels, rotation=35, ha="right")
    ax.set_yticklabels(axis_labels)
    _apply_tick_label_colors(ax, nodes, tick_styles)
    ax.set_title("Pairwise PAG Edges", fontsize=12, fontweight="bold")
    ax.set_xlabel("Second node")
    ax.set_ylabel("First node")
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#CCCCCC", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)


def plot_pag_adjacency_matrix(
    amat: PAGMatrix,
    *,
    figsize: Tuple[float, float] = (12.0, 5.4),
    title: str | None = None,
    show_endpoint_panel: bool = False,
    show_pair_panel: bool = True,
    node_label_colors: Optional[Dict[str, Any]] = None,
    pair_scores: Optional[Dict[Tuple[str, str], float]] = None,
    pair_bounds: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    highlight_pairs: Optional[Set[Tuple[str, str]]] = None,
    score_cmap: Optional[Any] = None,
    score_norm: Optional[Any] = None,
    node_score_cmap: Optional[Any] = None,
    node_score_norm: Optional[Any] = None,
    show_axis_bound_values: bool = False,
    bound_decimals: int = 2,
    node_scores: Optional[Dict[str, float]] = None,
    node_bounds: Optional[Dict[str, Dict[str, Any]]] = None,
    target_node: Optional[str] = None,
    evidence_nodes: Optional[Set[str]] = None,
) -> plt.Figure:
    if not show_endpoint_panel and not show_pair_panel:
        raise ValueError("At least one matrix panel must be enabled.")

    panels = int(show_endpoint_panel) + int(show_pair_panel)
    fig, axes = plt.subplots(1, panels, figsize=figsize, squeeze=False)
    axes_list = axes[0].tolist()
    panel_idx = 0

    if show_endpoint_panel:
        _draw_endpoint_panel(axes_list[panel_idx], amat, node_label_colors=node_label_colors)
        panel_idx += 1
    if show_pair_panel:
        _draw_pair_panel(
            axes_list[panel_idx],
            amat,
            node_label_colors=node_label_colors,
            pair_scores=pair_scores,
            pair_bounds=pair_bounds,
            highlight_pairs=highlight_pairs,
            score_cmap=score_cmap,
            score_norm=score_norm,
            node_score_cmap=node_score_cmap,
            node_score_norm=node_score_norm,
            show_axis_bound_values=show_axis_bound_values,
            bound_decimals=bound_decimals,
            node_scores=node_scores,
            node_bounds=node_bounds,
            target_node=target_node,
            evidence_nodes=evidence_nodes,
        )

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    legend_handles = [
        mpatches.Patch(facecolor="#6E73A2", edgecolor="#999999", label="Target node"),
        mpatches.Patch(facecolor="#E07A5F", edgecolor="#999999", label="Evidence node"),
    ]
    if pair_scores or pair_bounds:
        legend_handles.extend(
            [
                mpatches.Patch(facecolor="#DCE8C8", edgecolor="#999999", label="PSCI pair score"),
                mpatches.Patch(facecolor="#D9D9D9", edgecolor="#666666", label="N/I node (U/L on diagonal)"),
                mpatches.Patch(facecolor="#FFFFFF", edgecolor="#C0392B", label="RTCA/root path"),
            ]
        )
    else:
        legend_handles.extend(
            [
                mpatches.Patch(facecolor="#DCE8C8", edgecolor="#999999", label="directed pair"),
                mpatches.Patch(facecolor="#D9D9D9", edgecolor="#999999", label="bidirected pair"),
                mpatches.Patch(facecolor="#E2E8D5", edgecolor="#999999", label="circle-arrow pair"),
                mpatches.Patch(facecolor="#F4F1DE", edgecolor="#999999", label="circle-circle pair"),
            ]
        )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, -0.02),
    )
    plt.tight_layout(rect=(0.02, 0.08, 0.98, 0.95))
    return fig


__all__ = [
    "pag_endpoint_symbol_matrix",
    "pag_pair_label_matrix",
    "plot_pag_adjacency_matrix",
]
