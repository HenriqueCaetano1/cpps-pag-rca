"""
plot_pag_explanation.py  –  Visualise PAG structure with causal impact overlay.

Replaces plot_do_explanation() (which expected a pgmpy BayesianNetwork) with a
version that accepts a PAGMatrix and the output of hellinger_per_node().

Edge types rendered:
    ->    directed          solid arrow
    <->   bidirected        dashed curved arc, arrowheads at both ends
    o->   circle-arrow      solid arrow + hollow circle at source
    o-o   circle-circle     line + hollow circles at both ends
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap

try:
    from networkx.drawing.nx_agraph import graphviz_layout
except ImportError:
    from networkx.drawing.nx_pydot import graphviz_layout

# causal-learn mark constants
ARROW  =  1
TAIL   = -1
CIRCLE =  2
NONE   =  0


def _greedy_wrap_parts(parts: List[str], max_chars: int, joiner: str) -> List[str]:
    lines: List[str] = []
    current = ""
    for part in parts:
        if not current:
            current = part
            continue
        candidate = f"{current}{joiner}{part}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            lines.append(current)
            current = part
    if current:
        lines.append(current)
    return lines


def _split_on_camel_case(text: str) -> List[str]:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text).split()


def _wrap_single_line(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text

    if " " in text:
        wrapped = _greedy_wrap_parts(text.split(), max_chars, " ")
        if max(len(line) for line in wrapped) < len(text):
            text = "\n".join(wrapped)
            if max(len(line) for line in text.splitlines()) <= max_chars:
                return text

    if "_" in text:
        wrapped = _greedy_wrap_parts(text.split("_"), max_chars, "_")
        if len(wrapped) > 1:
            text = "\n".join(wrapped)
            if max(len(line) for line in text.splitlines()) <= max_chars:
                return text

    camel_parts = _split_on_camel_case(text.replace("\n", ""))
    if len(camel_parts) > 1:
        wrapped = _greedy_wrap_parts(camel_parts, max_chars, " ")
        text = "\n".join(wrapped)

    return text


def format_plot_text(
    text: object,
    max_chars: int = 14,
    base_fontsize: int = 11,
    min_fontsize: int = 6,
) -> tuple[str, int]:
    """
    Format text to fit inside nodes/cells.

    Order of adaptation:
      1. break on spaces
      2. break on underscores
      3. break camelCase / PascalCase
      4. reduce font size
    """
    raw = "" if text is None else str(text)
    paragraphs = raw.splitlines() or [raw]
    wrapped_lines: List[str] = []

    for paragraph in paragraphs:
        wrapped = _wrap_single_line(paragraph, max_chars)
        wrapped_lines.extend(wrapped.splitlines() if wrapped else [""])

    formatted = "\n".join(wrapped_lines)
    longest = max((len(line) for line in formatted.splitlines()), default=0)
    fontsize = base_fontsize

    if longest > max_chars and longest > 0:
        ratio = max_chars / longest
        fontsize = max(min_fontsize, int(math.floor(base_fontsize * ratio)))

    return formatted, fontsize


def draw_wrapped_networkx_labels(
    ax: plt.Axes,
    pos: Dict[str, Tuple[float, float]],
    labels: Dict[str, object],
    max_chars: int = 14,
    base_fontsize: int = 11,
    min_fontsize: int = 6,
    font_weight: str = "bold",
    font_color: str = "black",
    ha: str = "center",
    va: str = "center",
    zorder: int = 20,
) -> None:
    for node, label in labels.items():
        x_pos, y_pos = pos[node]
        formatted, fontsize = format_plot_text(
            label,
            max_chars=max_chars,
            base_fontsize=base_fontsize,
            min_fontsize=min_fontsize,
        )
        ax.text(
            x_pos,
            y_pos,
            formatted,
            fontsize=fontsize,
            fontweight=font_weight,
            color=font_color,
            ha=ha,
            va=va,
            zorder=zorder,
            clip_on=False,
        )


def get_pag_layout(
    amat: pd.DataFrame,
    *,
    rankdir: str = "TB",
    seed: int = 7,
) -> Dict[str, Tuple[float, float]]:
    requested = amat.attrs.get("preferred_layout")
    nodes = list(amat.columns)

    if requested == "jaber_example1_diamond" or set(nodes) == {"X", "Z1", "Z2", "Y"}:
        return {
            "X": (0.0, 1.5),
            "Z1": (-1.3, 0.2),
            "Z2": (1.3, 0.2),
            "Y": (0.0, -1.2),
        }

    temporal_match = [_parse_temporal_node_label(node) for node in nodes]
    if nodes and all(match is not None for match in temporal_match):
        return _build_temporal_pag_layout(nodes, temporal_match)

    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(nodes)
    for edge_group in classify_edges(amat).values():
        nx_graph.add_edges_from(edge_group)

    try:
        return graphviz_layout(
            nx_graph,
            prog="dot",
            args=f"-Grankdir={rankdir} -Gnodesep=1.0 -Granksep=1.4 -Gmargin=0.4",
        )
    except Exception:
        return nx.spring_layout(nx_graph, seed=seed)


def _parse_temporal_node_label(node: str) -> Optional[Tuple[str, int]]:
    text = str(node)
    match = re.match(r"^(?P<base>.+?)@t(?:-(?P<lag>\d+))?$", text)
    if not match:
        return None
    base = match.group("base")
    lag = int(match.group("lag") or 0)
    return base, lag


def _natural_sort_key(text: str) -> Tuple[Any, ...]:
    parts = re.split(r"(\d+)", text)
    key: List[Any] = []
    for part in parts:
        if not part:
            continue
        key.append(int(part) if part.isdigit() else part.lower())
    return tuple(key)


def _build_temporal_pag_layout(
    nodes: List[str],
    temporal_info: List[Tuple[str, int]],
) -> Dict[str, Tuple[float, float]]:
    base_names = sorted({base for base, _ in temporal_info}, key=_natural_sort_key)
    lags = sorted({lag for _, lag in temporal_info}, reverse=True)
    base_to_row = {base: idx for idx, base in enumerate(base_names)}
    lag_to_col = {lag: idx for idx, lag in enumerate(lags)}
    x_spacing = 3.4
    y_spacing = 2.4
    positions: Dict[str, Tuple[float, float]] = {}
    center_y = 0.5 * (len(base_names) - 1)
    for node, (base, lag) in zip(nodes, temporal_info):
        x_pos = lag_to_col[lag] * x_spacing
        y_pos = (center_y - base_to_row[base]) * y_spacing
        positions[node] = (x_pos, y_pos)
    return positions


def is_temporal_pag(amat: pd.DataFrame) -> bool:
    nodes = list(amat.columns)
    return bool(nodes) and all(_parse_temporal_node_label(node) is not None for node in nodes)


def temporal_nonident_box_size(bounds: Optional[Dict[str, Any]]) -> Tuple[float, float]:
    """Shared temporal node-box size for non-identifiable nodes."""
    if bounds_are_collapsed(bounds):
        return (34.0, 46.0)
    return (38.0, 50.0)


def apply_layout_margins(
    ax: plt.Axes,
    pos: Dict[str, Tuple[float, float]],
    *,
    x_frac: float = 0.10,
    y_frac: float = 0.18,
    min_pad: float = 0.6,
) -> None:
    if not pos:
        return
    x_vals = [coords[0] for coords in pos.values()]
    y_vals = [coords[1] for coords in pos.values()]
    span_x = max(x_vals) - min(x_vals)
    span_y = max(y_vals) - min(y_vals)
    x_pad = max(min_pad, span_x * x_frac)
    y_pad = max(min_pad, span_y * y_frac)
    ax.set_xlim(min(x_vals) - x_pad, max(x_vals) + x_pad)
    ax.set_ylim(min(y_vals) - y_pad, max(y_vals) + y_pad)


def resolve_badge_offset(
    ax: plt.Axes,
    anchor: Tuple[float, float],
    used_positions: List[Tuple[float, float]],
    *,
    base_offset: Tuple[float, float] = (-14.0, -12.0),
    min_dist_px: float = 28.0,
    step_px: float = 16.0,
    max_tries: int = 12,
    avoid_positions: Optional[List[Tuple[float, float]]] = None,
    avoid_dist_px: float = 0.0,
) -> Tuple[float, float]:
    px_per_point = ax.figure.dpi / 72.0
    anchor_disp = ax.transData.transform(anchor)
    candidate_offsets = [base_offset]
    for idx in range(1, max_tries):
        direction = -1 if idx % 2 else 1
        band = (idx + 1) // 2
        candidate_offsets.append((base_offset[0], base_offset[1] + direction * band * step_px / px_per_point))
    for offset in candidate_offsets:
        x_disp = anchor_disp[0] + offset[0] * px_per_point
        y_disp = anchor_disp[1] + offset[1] * px_per_point
        far_from_badges = all(math.hypot(x_disp - ux, y_disp - uy) >= min_dist_px for ux, uy in used_positions)
        far_from_nodes = True
        if avoid_positions and avoid_dist_px > 0:
            far_from_nodes = all(math.hypot(x_disp - vx, y_disp - vy) >= avoid_dist_px for vx, vy in avoid_positions)
        if far_from_badges and far_from_nodes:
            used_positions.append((x_disp, y_disp))
            return offset
    fallback = candidate_offsets[-1]
    used_positions.append(
        (
            anchor_disp[0] + fallback[0] * px_per_point,
            anchor_disp[1] + fallback[1] * px_per_point,
        )
    )
    return fallback


def sorted_score_items(
    scores: Dict[str, Any],
    *,
    descending: bool = True,
) -> List[Tuple[str, float, bool]]:
    items: List[Tuple[str, float, bool]] = []
    for key, value in scores.items():
        if value is None or (isinstance(value, float) and math.isnan(value)):
            items.append((str(key), 0.0, True))
        else:
            items.append((str(key), float(value), False))
    return sorted(items, key=lambda item: item[1], reverse=descending)


def draw_score_bar_panel(
    ax: plt.Axes,
    scores: Dict[str, Any],
    *,
    title: str,
    xlabel: str,
    top_n: int = 8,
    positive_color: str = "#81B29A",
    nan_color: str = "#B8B8B8",
) -> None:
    items = sorted_score_items(scores)[:top_n]
    if not items:
        ax.axis("off")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.text(0.5, 0.5, "No scores available", ha="center", va="center", fontsize=10.5)
        return

    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    missing = [item[2] for item in items]
    colors = [nan_color if is_missing else positive_color for is_missing in missing]
    y_pos = np.arange(len(items))

    ax.barh(y_pos, values, color=colors, edgecolor="#4A4A4A", linewidth=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)

    max_val = max(values) if values else 0.0
    offset = 0.02 * max(1.0, max_val)
    for idx, (value, is_missing) in enumerate(zip(values, missing)):
        label = "N/A" if is_missing else f"{value:.3f}"
        ax.text(value + offset, idx, label, va="center", ha="left", fontsize=9)


def draw_context_box(
    ax: plt.Axes,
    *,
    title: str,
    lines: List[str],
) -> None:
    ax.axis("off")
    text = "\n".join(lines)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFA", "edgecolor": "#D0D0D0"},
    )


def infer_plot_variable_kind(series: Optional[pd.Series]) -> str:
    if series is None:
        return "unknown"
    non_null = series.dropna()
    if non_null.empty:
        return "unknown"
    if pd.api.types.is_bool_dtype(series):
        return "binary"
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_categorical_dtype(series):
        return "categorical"
    nunique = non_null.nunique(dropna=True)
    if pd.api.types.is_integer_dtype(series):
        return "discrete" if nunique <= 12 else "count-like"
    if pd.api.types.is_float_dtype(series):
        return "continuous" if nunique > 12 else "discrete-like numeric"
    return "continuous" if nunique > 12 else "discrete"


def build_plot_guidance_lines(
    *,
    method_name: str,
    data: pd.DataFrame,
    target_node: str,
    focus_nodes: Optional[List[str]] = None,
    evidence: Optional[Dict[str, Any]] = None,
    target_state: Any = None,
    non_identifiable_count: int = 0,
    bounds_count: int = 0,
    uses_event_state: bool = False,
) -> List[str]:
    evidence = evidence or {}
    focus_nodes = list(focus_nodes or [])
    target_kind = infer_plot_variable_kind(data[target_node]) if target_node in data.columns else "unknown"
    focus_kinds = []
    for node in focus_nodes:
        if node in data.columns:
            focus_kinds.append(f"{node}: {infer_plot_variable_kind(data[node])}")

    lines = [
        f"Method: {method_name}",
        f"Target type: {target_kind}",
    ]

    if focus_kinds:
        lines.append("Focus types: " + "; ".join(focus_kinds[:3]))
    if evidence:
        lines.append("Evidence fixed: " + ", ".join(f"{k}={v}" for k, v in evidence.items()))
    if uses_event_state and target_state is not None:
        lines.append(f"Event/state: {target_state}")

    if target_kind in {"continuous", "count-like"}:
        lines.append("Recommended estimator: continuous mode with Wasserstein-1.")
    else:
        lines.append("Recommended estimator: discrete table mode with Hellinger.")

    if non_identifiable_count == 0:
        lines.append("Identification status: point-identifiable in the plotted items.")
    elif bounds_count > 0:
        lines.append("Identification status: some items are not identifiable; bounds are shown.")
        lines.append("If you want strict reporting, state 'non-identifiable' and hide the bounds.")
    else:
        lines.append("Identification status: some items are not identifiable.")
        lines.append("Recommendation: report 'non-identifiable' rather than a point score.")

    if uses_event_state and target_kind in {"continuous", "count-like"}:
        lines.append("For continuous Y, prefer intervals/states rather than exact values.")

    return lines


def add_guidance_overlay(
    ax: plt.Axes,
    *,
    lines: List[str],
    loc: Tuple[float, float] = (0.02, 0.98),
) -> None:
    ax.text(
        loc[0],
        loc[1],
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="#333333",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FAFAFA", "edgecolor": "#D0D0D0", "alpha": 0.95},
        zorder=35,
    )


def style_table_text(
    table,
    base_fontsize: int = 9,
    min_fontsize: int = 6,
    default_max_chars: int = 16,
    col_max_chars: Optional[Dict[int, int]] = None,
) -> None:
    col_max_chars = col_max_chars or {}
    for (row, col), cell in table.get_celld().items():
        max_chars = col_max_chars.get(col, default_max_chars)
        text_artist = cell.get_text()
        formatted, fontsize = format_plot_text(
            text_artist.get_text(),
            max_chars=max_chars,
            base_fontsize=base_fontsize,
            min_fontsize=min_fontsize,
        )
        text_artist.set_text(formatted)
        text_artist.set_fontsize(fontsize)


# ---------------------------------------------------------------------------
# PAGMatrix → edge classification
# ---------------------------------------------------------------------------

def classify_edges(
    amat: pd.DataFrame,
) -> Dict[str, List[Tuple[str, str]]]:
    """
    Return edges grouped by type from a PAGMatrix.

    Returns
    -------
    dict with keys: 'directed', 'bidirected', 'circle_arrow', 'circle_circle'
    Each value is a list of (u, v) node pairs.
    For directed and circle_arrow, u is the source (tail/circle side).
    Bidirected and circle_circle are undirected — stored once as (u, v) with u < v.
    """
    nodes = list(amat.columns)
    edges: Dict[str, List] = {
        "directed":      [],   # u -> v
        "bidirected":    [],   # u <-> v
        "circle_arrow":  [],   # u o-> v
        "circle_circle": [],   # u o-o v
    }
    seen: set = set()

    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            pair = tuple(sorted([u, v]))
            if pair in seen:
                continue

            uv = amat.loc[u, v]   # mark at v on edge u–v
            vu = amat.loc[v, u]   # mark at u on edge v–u

            if uv == NONE and vu == NONE:
                continue

            seen.add(pair)

            if uv == ARROW and vu == TAIL:       # u -> v
                edges["directed"].append((u, v))
            elif uv == TAIL and vu == ARROW:     # v -> u
                edges["directed"].append((v, u))
            elif uv == ARROW and vu == ARROW:    # u <-> v
                edges["bidirected"].append((u, v))
            elif uv == ARROW and vu == CIRCLE:   # u o-> v  (circle at u)
                edges["circle_arrow"].append((u, v))
            elif uv == CIRCLE and vu == ARROW:   # v o-> u  (circle at v)
                edges["circle_arrow"].append((v, u))
            elif uv == CIRCLE and vu == CIRCLE:  # u o-o v
                edges["circle_circle"].append((u, v))

    return edges


# ---------------------------------------------------------------------------
# Edge drawing helpers
# ---------------------------------------------------------------------------

def node_half_size(node_size: int) -> float:
    """Approximate half-width of a square node marker in data coordinates."""
    # node_size is in pts², so side ≈ sqrt(node_size) pts
    # matplotlib scatter marker size is area in pts², side = sqrt(pts²)
    return math.sqrt(node_size) * 0.5


def _points_to_pixels(ax: plt.Axes, value_pts: float) -> float:
    """Convert lengths from points to display pixels for transform-based offsets."""
    return value_pts * ax.figure.dpi / 72.0


def draw_bidirected_edge(
    ax: plt.Axes,
    pos: dict,
    u: str,
    v: str,
    node_size: int,
    color: str = "#E07A5F",
    lw: float = 1.8,
    node_box_u_pts: Optional[Tuple[float, float]] = None,
    node_box_v_pts: Optional[Tuple[float, float]] = None,
) -> None:
    """Draw a bidirected edge u <-> v as a dashed curved arc."""
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    trans = ax.transData
    disp0 = trans.transform((x0, y0))
    disp1 = trans.transform((x1, y1))
    ddx, ddy = disp1[0] - disp0[0], disp1[1] - disp0[1]
    disp_len = math.hypot(ddx, ddy) or 1.0
    udx, udy = ddx / disp_len, ddy / disp_len

    def _endpoint_shrink(node_box_pts: Optional[Tuple[float, float]]) -> float:
        if node_box_pts is None:
            return math.sqrt(node_size) * 0.72
        half_w_pts = node_box_pts[0] / 2.0
        half_h_pts = node_box_pts[1] / 2.0
        tx = half_w_pts / max(abs(udx), 1e-9)
        ty = half_h_pts / max(abs(udy), 1e-9)
        return min(tx, ty) + 4.2

    arrow = mpatches.FancyArrowPatch(
        posA=(x0, y0), posB=(x1, y1),
        arrowstyle="<->",
        color=color,
        linewidth=lw,
        linestyle="dashed",
        connectionstyle="arc3,rad=0.25",
        mutation_scale=14,
        shrinkA=_endpoint_shrink(node_box_u_pts),
        shrinkB=_endpoint_shrink(node_box_v_pts),
    )
    ax.add_patch(arrow)


def draw_circle_arrow_edge(
    ax: plt.Axes,
    pos: dict,
    u: str,   # circle end
    v: str,   # arrowhead end
    node_size: int,
    color: str = "#3A86FF",
    lw: float = 1.8,
) -> None:
    """Draw a circle-arrow edge  u o-> v."""
    x0, y0 = pos[u]
    x1, y1 = pos[v]

    # shrink in display points to stop at node boundary
    shrink       = math.sqrt(node_size) * 0.88
    circle_r_pts = 8
    shrink_src   = shrink + circle_r_pts * 2.7

    arrow = mpatches.FancyArrowPatch(
        posA=(x0, y0), posB=(x1, y1),
        arrowstyle="-|>",
        color=color,
        linewidth=lw,
        mutation_scale=14,
        connectionstyle="arc3,rad=0.0",
        shrinkA=shrink_src,
        shrinkB=shrink,
    )
    ax.add_patch(arrow)

    # Place the circle at the point where the arrow LINE starts (after shrinkA).
    # FancyArrowPatch applies shrink along the DISPLAY-space direction of the edge,
    # so we replicate that: convert the full edge to display coords, walk shrink pts
    # along it, then convert back to data coords.
    trans = ax.transData
    disp0 = trans.transform((x0, y0))   # source centre in display px
    disp1 = trans.transform((x1, y1))   # target centre in display px
    ddx, ddy = disp1[0] - disp0[0], disp1[1] - disp0[1]
    disp_len  = math.hypot(ddx, ddy) or 1.0
    udx, udy  = ddx / disp_len, ddy / disp_len   # unit vector in display space

    shrink_px = _points_to_pixels(ax, shrink)
    circle_r_px = _points_to_pixels(ax, circle_r_pts)

    # Walk shrink pts from source toward target in display space
    cx_disp = disp0[0] + (shrink_px + circle_r_px * 1.25) * udx
    cy_disp = disp0[1] + (shrink_px + circle_r_px * 1.25) * udy
    cx, cy  = trans.inverted().transform((cx_disp, cy_disp))

    ax.scatter([cx], [cy], s=circle_r_pts ** 2 * 3.8, marker="o",
               facecolors="white", edgecolors=color,
               linewidths=lw, zorder=42)


def draw_circle_circle_edge(
    ax: plt.Axes,
    pos: dict,
    u: str,
    v: str,
    node_size: int = 900,
    color: str = "#888888",
    lw: float = 1.5,
) -> None:
    """Draw a circle-circle edge  u o-o v  (line + circles at both ends)."""
    x0, y0 = pos[u]
    x1, y1 = pos[v]

    shrink     = math.sqrt(node_size) * 0.88
    circle_r   = 8
    shrink_end = shrink + circle_r * 2.85

    # Work entirely in display space so anisotropic axes don't skew the offset
    trans  = ax.transData
    disp0  = trans.transform((x0, y0))
    disp1  = trans.transform((x1, y1))
    ddx, ddy = disp1[0] - disp0[0], disp1[1] - disp0[1]
    disp_len = math.hypot(ddx, ddy) or 1.0
    udx, udy = ddx / disp_len, ddy / disp_len

    shrink_end_px = _points_to_pixels(ax, shrink_end)

    # Move each endpoint inward by shrink_end pts in display space
    s0_disp = (disp0[0] + shrink_end_px * udx, disp0[1] + shrink_end_px * udy)
    s1_disp = (disp1[0] - shrink_end_px * udx, disp1[1] - shrink_end_px * udy)

    inv = trans.inverted()
    sx0, sy0 = inv.transform(s0_disp)
    sx1, sy1 = inv.transform(s1_disp)

    ax.plot([sx0, sx1], [sy0, sy1], color=color, linewidth=lw,
            linestyle=":", zorder=2)

    ax.scatter([sx0, sx1], [sy0, sy1], s=circle_r**2 * 3.8, marker="o",
               facecolors="white", edgecolors=color,
               linewidths=lw, zorder=42)


def draw_small_circle_endpoint(
    ax: plt.Axes,
    pos: dict,
    u: str,
    v: str,
    *,
    place_at: str,
    node_size: int,
    color: str,
    lw: float,
    circle_r_pts: float = 5.2,
    node_span_pts: Optional[float] = None,
    node_box_pts: Optional[Tuple[float, float]] = None,
    side_shift_pts: float = 0.0,
) -> None:
    """Draw a compact PAG circle endpoint for simplified temporal layouts."""
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    trans = ax.transData
    disp0 = trans.transform((x0, y0))
    disp1 = trans.transform((x1, y1))
    ddx, ddy = disp1[0] - disp0[0], disp1[1] - disp0[1]
    disp_len = math.hypot(ddx, ddy) or 1.0
    udx, udy = ddx / disp_len, ddy / disp_len

    if node_box_pts is not None:
        half_w_pts = node_box_pts[0] / 2.0
        half_h_pts = node_box_pts[1] / 2.0
        tx = half_w_pts / max(abs(udx), 1e-9)
        ty = half_h_pts / max(abs(udy), 1e-9)
        # Keep the circle just outside the visible node box using box-relative
        # geometry instead of a fixed pixel gap.
        offset_pts = min(tx, ty) + circle_r_pts * 1.95
    else:
        side_pts = node_span_pts if node_span_pts is not None else math.sqrt(node_size)
        half_side_pts = side_pts / 2.0
        extra_gap_pts = circle_r_pts * (0.45 if node_span_pts is not None else 0.55)
        offset_pts = half_side_pts + extra_gap_pts
    offset_px = _points_to_pixels(ax, offset_pts)

    if place_at == "source":
        cx_disp = disp0[0] + offset_px * udx
        cy_disp = disp0[1] + offset_px * udy
    else:
        cx_disp = disp1[0] - offset_px * udx
        cy_disp = disp1[1] - offset_px * udy

    if node_box_pts is not None and abs(side_shift_pts) <= 1e-9:
        if abs(udy) > 0.08:
            side_shift_pts = circle_r_pts * (0.95 if abs(udx) >= abs(udy) else 0.75) * (-1 if udy < 0 else 1)

    if node_box_pts is not None and abs(side_shift_pts) > 1e-9:
        px, py = -udy, udx
        side_offset_px = _points_to_pixels(ax, side_shift_pts)
        cx_disp += px * side_offset_px
        cy_disp += py * side_offset_px

    if node_box_pts is not None:
        node_center_disp = disp0 if place_at == "source" else disp1
        half_w_px = _points_to_pixels(ax, node_box_pts[0] / 2.0)
        half_h_px = _points_to_pixels(ax, node_box_pts[1] / 2.0)
        circle_margin_px = _points_to_pixels(ax, circle_r_pts * 0.95)

        # If a perpendicular shift pulls the circle back into the visible box,
        # keep pushing it outward along the edge direction until it clears the
        # box with a small margin.
        for _ in range(10):
            inside_x = abs(cx_disp - node_center_disp[0]) <= (half_w_px + circle_margin_px)
            inside_y = abs(cy_disp - node_center_disp[1]) <= (half_h_px + circle_margin_px)
            if not (inside_x and inside_y):
                break
            push_px = _points_to_pixels(ax, 1.25)
            if place_at == "source":
                cx_disp += push_px * udx
                cy_disp += push_px * udy
            else:
                cx_disp -= push_px * udx
                cy_disp -= push_px * udy

    cx, cy = trans.inverted().transform((cx_disp, cy_disp))
    ax.scatter(
        [cx],
        [cy],
        s=circle_r_pts**2 * 3.4,
        marker="o",
        facecolors="white",
        edgecolors=color,
        linewidths=max(1.0, lw * 0.9),
        zorder=42,
    )


def draw_edge_with_impact(
    ax: plt.Axes,
    pos: dict,
    u: str,
    v: str,
    edge_type: str,          # 'directed', 'bidirected', 'circle_arrow', 'circle_circle'
    color: str,
    lw: float,
    node_size: int,
    simplify_marks: bool = False,
    node_span_overrides: Optional[Dict[str, float]] = None,
    node_box_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
    linestyle: Optional[str] = None,
) -> None:
    """Draw a single edge with a given colour and width, dispatching by type."""
    import matplotlib.patches as mp
 
    if edge_type == "directed":
        nx_graph_tmp = nx.DiGraph()
        nx_graph_tmp.add_nodes_from([u, v])
        nx_graph_tmp.add_edge(u, v)
        nx.draw_networkx_edges(
            nx_graph_tmp, pos, ax=ax,
            edgelist=[(u, v)],
            edge_color=color,
            style=linestyle or "solid",
            arrows=True,
            arrowsize=15,
            width=lw,
            node_size=node_size,
            node_shape="s",
        )
 
    elif edge_type == "bidirected":
        draw_bidirected_edge(
            ax,
            pos,
            u,
            v,
            node_size,
            color=color,
            lw=lw,
            node_box_u_pts=(node_box_overrides or {}).get(u),
            node_box_v_pts=(node_box_overrides or {}).get(v),
        )
 
    elif edge_type == "circle_arrow":
        if simplify_marks:
            nx_graph_tmp = nx.DiGraph()
            nx_graph_tmp.add_nodes_from([u, v])
            nx_graph_tmp.add_edge(u, v)
            nx.draw_networkx_edges(
                nx_graph_tmp, pos, ax=ax,
                edgelist=[(u, v)],
                edge_color=color,
                style="solid",
                alpha=0.95,
                arrows=True,
                arrowsize=15,
                width=lw,
                node_size=node_size,
                node_shape="s",
            )
            draw_small_circle_endpoint(
                ax,
                pos,
                u,
                v,
                place_at="source",
                node_size=node_size,
                node_span_pts=(node_span_overrides or {}).get(u),
                node_box_pts=(node_box_overrides or {}).get(u),
                color=color,
                lw=lw,
                side_shift_pts=0.0,
            )
        else:
            draw_circle_arrow_edge(ax, pos, u, v, node_size, color=color, lw=lw)
 
    elif edge_type == "circle_circle":
        if simplify_marks:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            ax.plot([x0, x1], [y0, y1], color=color, linewidth=lw, linestyle=":", zorder=2)
            draw_small_circle_endpoint(
                ax,
                pos,
                u,
                v,
                place_at="source",
                node_size=node_size,
                node_span_pts=(node_span_overrides or {}).get(u),
                node_box_pts=(node_box_overrides or {}).get(u),
                color=color,
                lw=lw,
                side_shift_pts=1.6,
            )
            draw_small_circle_endpoint(
                ax,
                pos,
                u,
                v,
                place_at="target",
                node_size=node_size,
                node_span_pts=(node_span_overrides or {}).get(v),
                node_box_pts=(node_box_overrides or {}).get(v),
                color=color,
                lw=lw,
                side_shift_pts=-1.6,
            )
        else:
            draw_circle_circle_edge(ax, pos, u, v, node_size=node_size, color=color, lw=lw)


def edge_midpoint(
    pos: Dict[str, Tuple[float, float]],
    u: str,
    v: str,
    *,
    curvature: float = 0.0,
) -> Tuple[float, float]:
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    mx = 0.5 * (x0 + x1)
    my = 0.5 * (y0 + y1)
    if curvature == 0.0:
        return mx, my
    dx = x1 - x0
    dy = y1 - y0
    norm = math.hypot(dx, dy) or 1.0
    nx_perp = -dy / norm
    ny_perp = dx / norm
    return mx + curvature * nx_perp, my + curvature * ny_perp


def edge_fraction_point(
    pos: Dict[str, Tuple[float, float]],
    u: str,
    v: str,
    *,
    fraction: float = 0.32,
) -> Tuple[float, float]:
    x0, y0 = pos[u]
    x1, y1 = pos[v]
    return x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)


def edge_badge_base_offset(
    ax: plt.Axes,
    pos: Dict[str, Tuple[float, float]],
    u: str,
    v: str,
    *,
    backward_pts: float = 6.0,
    normal_pts: float = 14.0,
) -> Tuple[float, float]:
    """
    Offset a badge slightly back toward the source and perpendicular to the edge,
    which usually avoids covering downstream nodes.
    """
    px_per_point = ax.figure.dpi / 72.0
    disp0 = ax.transData.transform(pos[u])
    disp1 = ax.transData.transform(pos[v])
    dx = disp1[0] - disp0[0]
    dy = disp1[1] - disp0[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    if py < 0:
        px, py = -px, -py
    offset_px_x = px * normal_pts * px_per_point - ux * backward_pts * px_per_point
    offset_px_y = py * normal_pts * px_per_point - uy * backward_pts * px_per_point
    return offset_px_x / px_per_point, offset_px_y / px_per_point


def edge_centered_side_offset(
    ax: plt.Axes,
    pos: Dict[str, Tuple[float, float]],
    u: str,
    v: str,
    *,
    normal_pts: float = 6.0,
) -> Tuple[float, float]:
    """
    Keep the badge centered on the edge, but push it to one side of the line
    according to the intervention direction so the flow remains easier to track.
    """
    px_per_point = ax.figure.dpi / 72.0
    disp0 = ax.transData.transform(pos[u])
    disp1 = ax.transData.transform(pos[v])
    dx = disp1[0] - disp0[0]
    dy = disp1[1] - disp0[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    px, py = -uy, ux

    # Flip the side depending on the intervention direction so badges on
    # opposite flows tend to land on opposite sides of the edge.
    if dx < 0:
        px, py = -px, -py
    elif abs(dx) < 1e-9 and dy > 0:
        px, py = -px, -py

    offset_px_x = px * normal_pts * px_per_point
    offset_px_y = py * normal_pts * px_per_point
    return offset_px_x / px_per_point, offset_px_y / px_per_point


def bounds_are_collapsed(bounds: Optional[Dict[str, Any]], *, tol: float = 1e-9) -> bool:
    if not bounds:
        return False
    lower = bounds.get("lower")
    upper = bounds.get("upper")
    try:
        if lower is None or upper is None:
            return False
        if math.isnan(float(lower)) or math.isnan(float(upper)):
            return False
        return abs(float(upper) - float(lower)) <= tol
    except Exception:
        return False


def format_bound_strings(
    lower: Any,
    upper: Any,
    *,
    min_decimals: int = 2,
    max_decimals: int = 4,
) -> Tuple[str, str]:
    try:
        lower_f = float(lower)
        upper_f = float(upper)
    except Exception:
        return str(lower), str(upper)

    if math.isnan(lower_f) or math.isnan(upper_f):
        return str(lower), str(upper)

    if abs(upper_f - lower_f) <= 1e-9:
        collapsed = f"{upper_f:.{min_decimals}f}"
        return collapsed, collapsed

    for decimals in range(min_decimals, max_decimals + 1):
        lower_text = f"{lower_f:.{decimals}f}"
        upper_text = f"{upper_f:.{decimals}f}"
        if lower_text != upper_text:
            return lower_text, upper_text

    return f"{lower_f:.{max_decimals}f}", f"{upper_f:.{max_decimals}f}"


def draw_score_badge(
    ax: plt.Axes,
    anchor: Tuple[float, float],
    value: float,
    *,
    width: float = 24.0,
    height: float = 16.0,
    offset: Tuple[float, float] = (-14.0, -12.0),
    cmap: Optional[Any] = None,
    norm: Optional[Any] = None,
    edgecolor: str = "#333333",
    zorder: int = 30,
) -> None:
    if value is None or math.isnan(float(value)):
        return
    fig = ax.figure
    px_per_point = fig.dpi / 72.0
    anchor_disp = ax.transData.transform(anchor)
    x0_disp = anchor_disp[0] + offset[0] * px_per_point
    y0_disp = anchor_disp[1] + offset[1] * px_per_point
    x1_disp = x0_disp + width * px_per_point
    y1_disp = y0_disp + height * px_per_point
    x0, y0 = ax.transData.inverted().transform((x0_disp, y0_disp))
    x1, y1 = ax.transData.inverted().transform((x1_disp, y1_disp))
    width_data = x1 - x0
    height_data = y1 - y0
    fill = cmap(norm(value)) if cmap is not None and norm is not None else "#DCE8C8"
    rect = mpatches.Rectangle(
        (x0, y0),
        width_data,
        height_data,
        facecolor=fill,
        edgecolor=edgecolor,
        linewidth=1.0,
        zorder=zorder,
        clip_on=False,
    )
    ax.add_patch(rect)
    label, font = format_plot_text(
        f"{float(value):.2f}",
        max_chars=6,
        base_fontsize=6.2,
        min_fontsize=4,
    )
    ax.text(
        x0 + width_data / 2.0,
        y0 + height_data / 2.0,
        label,
        ha="center",
        va="center",
        fontsize=font,
        fontweight="bold",
        color="#111111",
        zorder=zorder + 2,
        clip_on=False,
    )


def draw_bound_box(
    ax: plt.Axes,
    anchor: Tuple[float, float],
    bounds: Optional[Dict[str, Any]],
    *,
    upper_color: str = "#D95F02",
    lower_color: str = "#1B9E77",
    title: str = "Bounds",
    main_text: str = "N/I",
    subtext: Optional[str] = None,
    width: float = 70.0,
    height: float = 46.0,
    offset: Tuple[float, float] = (28.0, 6.0),
    connector: bool = True,
    cmap: Optional[Any] = None,
    norm: Optional[Any] = None,
    main_facecolor: str = "#D9D9D9",
    main_edgecolor: str = "#333333",
    show_values: bool = True,
    layout: str = "standard",
    zorder: int = 30,
) -> None:
    if not bounds:
        return
    lower = bounds.get("lower")
    upper = bounds.get("upper")
    if lower is None or upper is None:
        return
    if isinstance(lower, float) and math.isnan(lower):
        return
    if isinstance(upper, float) and math.isnan(upper):
        return
    collapsed = bounds_are_collapsed(bounds)
    lower_display, upper_display = format_bound_strings(lower, upper)

    fig = ax.figure
    px_per_point = fig.dpi / 72.0
    anchor_disp = ax.transData.transform(anchor)
    x0_disp = anchor_disp[0] + offset[0] * px_per_point
    y0_disp = anchor_disp[1] + offset[1] * px_per_point
    x1_disp = x0_disp + width * px_per_point
    y1_disp = y0_disp + height * px_per_point
    x0, y0 = ax.transData.inverted().transform((x0_disp, y0_disp))
    x1, y1 = ax.transData.inverted().transform((x1_disp, y1_disp))
    width_data = x1 - x0
    height_data = y1 - y0
    if layout == "ul_only":
        upper_fill = cmap(norm(upper)) if cmap is not None and norm is not None else upper_color
        lower_fill = cmap(norm(lower)) if cmap is not None and norm is not None else lower_color
        lane_width = width_data * 0.32
        value_width = width_data - lane_width

        if connector:
            connector_y = y0 + height_data * 0.5
            ax.plot(
                [anchor[0], x0],
                [anchor[1], connector_y],
                color="#666666",
                linewidth=1.0,
                solid_capstyle="round",
                zorder=zorder - 1,
                clip_on=False,
            )

        rects = [
            mpatches.Rectangle(
                (x0, y0 + height_data / 2),
                lane_width,
                height_data / 2,
                facecolor=upper_fill,
                edgecolor=main_edgecolor,
                linewidth=1.0,
                zorder=zorder,
                clip_on=False,
            ),
            mpatches.Rectangle(
                (x0 + lane_width, y0 + height_data / 2),
                value_width,
                height_data / 2,
                facecolor=upper_fill,
                edgecolor=main_edgecolor,
                linewidth=1.0,
                zorder=zorder,
                clip_on=False,
            ),
            mpatches.Rectangle(
                (x0, y0),
                lane_width,
                height_data / 2,
                facecolor=lower_fill,
                edgecolor=main_edgecolor,
                linewidth=1.0,
                zorder=zorder,
                clip_on=False,
            ),
            mpatches.Rectangle(
                (x0 + lane_width, y0),
                value_width,
                height_data / 2,
                facecolor=lower_fill,
                edgecolor=main_edgecolor,
                linewidth=1.0,
                zorder=zorder,
                clip_on=False,
            ),
        ]
        for rect in rects:
            ax.add_patch(rect)
        upper_text = upper_display if show_values else ""
        lower_text = lower_display if show_values else ""
        ax.text(
            x0 + lane_width / 2,
            y0 + height_data * 0.75,
            "U",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_width + value_width / 2,
            y0 + height_data * 0.75,
            upper_text,
            ha="center",
            va="center",
            fontsize=6.0 if collapsed else 6.3,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_width / 2,
            y0 + height_data * 0.25,
            "L",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_width + value_width / 2,
            y0 + height_data * 0.25,
            lower_text,
            ha="center",
            va="center",
            fontsize=6.0 if collapsed else 6.3,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        return

    main_width = width_data * 0.72
    strip_width = width_data - main_width
    upper_fill = cmap(norm(upper)) if cmap is not None and norm is not None else upper_color
    lower_fill = cmap(norm(lower)) if cmap is not None and norm is not None else lower_color

    if connector:
        connector_y = y0 + height_data * 0.5
        ax.plot(
            [anchor[0], x0],
            [anchor[1], connector_y],
            color="#666666",
            linewidth=1.2,
            solid_capstyle="round",
            zorder=zorder - 1,
            clip_on=False,
        )

    main_rect = mpatches.Rectangle(
        (x0, y0),
        main_width,
        height_data,
        facecolor=main_facecolor,
        edgecolor=main_edgecolor,
        linewidth=1.1,
        zorder=zorder,
        clip_on=False,
    )
    if collapsed:
        upper_rect = mpatches.Rectangle(
            (x0 + main_width, y0),
            strip_width,
            height_data,
            facecolor=upper_fill,
            edgecolor=main_edgecolor,
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
        lower_rect = None
    else:
        upper_rect = mpatches.Rectangle(
            (x0 + main_width, y0 + height_data / 2),
            strip_width,
            height_data / 2,
            facecolor=upper_fill,
            edgecolor=main_edgecolor,
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
        lower_rect = mpatches.Rectangle(
            (x0 + main_width, y0),
            strip_width,
            height_data / 2,
            facecolor=lower_fill,
            edgecolor=main_edgecolor,
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
    ax.add_patch(main_rect)
    ax.add_patch(upper_rect)
    if lower_rect is not None:
        ax.add_patch(lower_rect)

    if title:
        caption_y = y0 + height_data - 0.02
        ax.text(
            x0 + 0.02,
            caption_y,
            title,
            ha="left",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color="#333333",
            zorder=zorder + 1,
            clip_on=False,
        )

    if subtext is None:
        subtext = f"[{lower_display}, {upper_display}]"
    if collapsed and subtext == f"[{lower_display}, {upper_display}]":
        subtext = "sampled bounds collapsed"

    ax.text(
        x0 + main_width / 2,
        y0 + height_data * 0.58,
        main_text,
        ha="center",
        va="center",
        fontsize=9,
        fontweight="bold",
        color="#1F1F1F",
        zorder=zorder + 2,
        clip_on=False,
    )
    if subtext:
        ax.text(
            x0 + main_width / 2,
            y0 + height_data * 0.26,
            subtext,
            ha="center",
            va="center",
            fontsize=6.7,
            color="#303030",
            zorder=zorder + 2,
            clip_on=False,
        )

    if collapsed:
        ax.text(
            x0 + main_width + strip_width / 2,
            y0 + height_data * 0.5,
            f"U=L\n{upper_display}" if show_values else "U=L",
            ha="center",
            va="center",
            fontsize=6.5,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
    else:
        ax.text(
            x0 + main_width + strip_width / 2,
            y0 + height_data * 0.75,
            f"U\n{upper_display}" if show_values else "U",
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + main_width + strip_width / 2,
            y0 + height_data * 0.25,
            f"L\n{lower_display}" if show_values else "L",
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )


def draw_ul_edge_marker(
    ax: plt.Axes,
    anchor: Tuple[float, float],
    bounds: Optional[Dict[str, Any]],
    *,
    pos: Optional[Dict[str, Tuple[float, float]]] = None,
    u: Optional[str] = None,
    v: Optional[str] = None,
    cmap: Optional[Any] = None,
    norm: Optional[Any] = None,
    size_pts: float = 9.0,
    zorder: int = 30,
) -> None:
    if not bounds:
        return
    lower = bounds.get("lower")
    upper = bounds.get("upper")
    if lower is None or upper is None:
        return
    try:
        lower_f = float(lower)
        upper_f = float(upper)
        if math.isnan(lower_f) or math.isnan(upper_f):
            return
    except Exception:
        return

    horizontal = True
    if pos is not None and u in pos and v in pos:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        horizontal = abs(x1 - x0) >= abs(y1 - y0)

    fig = ax.figure
    px_per_point = fig.dpi / 72.0
    anchor_disp = ax.transData.transform(anchor)

    upper_fill = cmap(norm(upper_f)) if cmap is not None and norm is not None else "#D95F02"
    lower_fill = cmap(norm(lower_f)) if cmap is not None and norm is not None else "#1B9E77"

    border_color = "#333333"

    if horizontal:
        total_w_pts = 15.0
        total_h_pts = 18.0
        x0_disp = anchor_disp[0] - (total_w_pts * px_per_point) / 2.0
        y0_disp = anchor_disp[1] - (total_h_pts * px_per_point) / 2.0
        x1_disp = x0_disp + total_w_pts * px_per_point
        y1_disp = y0_disp + total_h_pts * px_per_point
        x0, y0 = ax.transData.inverted().transform((x0_disp, y0_disp))
        x1, y1 = ax.transData.inverted().transform((x1_disp, y1_disp))
        width_data = x1 - x0
        height_data = y1 - y0
        row_h = height_data / 2.0

        upper_rect = mpatches.Rectangle(
            (x0, y0 + row_h),
            width_data,
            row_h,
            facecolor=upper_fill,
            edgecolor="none",
            linewidth=0.0,
            zorder=zorder,
            clip_on=False,
        )
        lower_rect = mpatches.Rectangle(
            (x0, y0),
            width_data,
            row_h,
            facecolor=lower_fill,
            edgecolor="none",
            linewidth=0.0,
            zorder=zorder,
            clip_on=False,
        )
        ax.add_patch(upper_rect)
        ax.add_patch(lower_rect)
        outer_rect = mpatches.Rectangle(
            (x0, y0),
            width_data,
            height_data,
            facecolor="none",
            edgecolor=border_color,
            linewidth=1.0,
            zorder=zorder + 0.2,
            clip_on=False,
        )
        ax.add_patch(outer_rect)
        ax.plot(
            [x0, x0 + width_data],
            [anchor[1], anchor[1]],
            color=border_color,
            linewidth=1.0,
            zorder=zorder + 0.3,
            solid_capstyle="butt",
            clip_on=False,
        )
        ax.text(
            x0 + width_data / 2.0,
            y0 + row_h * 1.5,
            "U",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 1,
            clip_on=False,
        )
        ax.text(
            x0 + width_data / 2.0,
            y0 + row_h * 0.5,
            "L",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 1,
            clip_on=False,
        )
    else:
        total_w_pts = 18.0
        total_h_pts = 15.0
        x0_disp = anchor_disp[0] - (total_w_pts * px_per_point) / 2.0
        y0_disp = anchor_disp[1] - (total_h_pts * px_per_point) / 2.0
        x1_disp = x0_disp + total_w_pts * px_per_point
        y1_disp = y0_disp + total_h_pts * px_per_point
        x0, y0 = ax.transData.inverted().transform((x0_disp, y0_disp))
        x1, y1 = ax.transData.inverted().transform((x1_disp, y1_disp))
        width_data = x1 - x0
        height_data = y1 - y0
        col_w = width_data / 2.0

        upper_rect = mpatches.Rectangle(
            (x0, y0),
            col_w,
            height_data,
            facecolor=upper_fill,
            edgecolor="none",
            linewidth=0.0,
            zorder=zorder,
            clip_on=False,
        )
        lower_rect = mpatches.Rectangle(
            (x0 + col_w, y0),
            col_w,
            height_data,
            facecolor=lower_fill,
            edgecolor="none",
            linewidth=0.0,
            zorder=zorder,
            clip_on=False,
        )
        ax.add_patch(upper_rect)
        ax.add_patch(lower_rect)
        outer_rect = mpatches.Rectangle(
            (x0, y0),
            width_data,
            height_data,
            facecolor="none",
            edgecolor=border_color,
            linewidth=1.0,
            zorder=zorder + 0.2,
            clip_on=False,
        )
        ax.add_patch(outer_rect)
        ax.plot(
            [anchor[0], anchor[0]],
            [y0, y0 + height_data],
            color=border_color,
            linewidth=1.0,
            zorder=zorder + 0.3,
            solid_capstyle="butt",
            clip_on=False,
        )
        ax.text(
            x0 + col_w / 2.0,
            y0 + height_data / 2.0,
            "U",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 1,
            clip_on=False,
        )
        ax.text(
            x0 + col_w * 1.5,
            y0 + height_data / 2.0,
            "L",
            ha="center",
            va="center",
            fontsize=6.6,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 1,
            clip_on=False,
        )


def draw_nonidentifiable_node_box(
    ax: plt.Axes,
    anchor: Tuple[float, float],
    node_name: str,
    bounds: Optional[Dict[str, Any]],
    *,
    upper_color: str = "#D95F02",
    lower_color: str = "#1B9E77",
    width: float = 108.0,
    height: float = 48.0,
    label_width: float = 34.0,
    cmap: Optional[Any] = None,
    norm: Optional[Any] = None,
    body_text: str = "",
    upper_text: Optional[str] = None,
    lower_text: Optional[str] = None,
    layout: str = "side",
    offset: Tuple[float, float] = (0.0, 0.0),
    connector: bool = False,
    zorder: int = 31,
) -> None:
    fig = ax.figure
    px_per_point = fig.dpi / 72.0
    anchor_disp = ax.transData.transform(anchor)

    label_w_px = label_width * px_per_point
    total_w_px = width * px_per_point
    h_px = height * px_per_point

    if layout == "stacked":
        x0_disp = anchor_disp[0] + offset[0] * px_per_point - total_w_px / 2.0
    else:
        x0_disp = anchor_disp[0] + offset[0] * px_per_point - label_w_px / 2.0
    y0_disp = anchor_disp[1] + offset[1] * px_per_point - h_px / 2.0
    x1_disp = x0_disp + total_w_px
    y1_disp = y0_disp + h_px

    x0, y0 = ax.transData.inverted().transform((x0_disp, y0_disp))
    x1, y1 = ax.transData.inverted().transform((x1_disp, y1_disp))
    width_data = x1 - x0
    height_data = y1 - y0
    label_width_data = width_data * (label_width / width)
    main_plus_strip = width_data - label_width_data

    if connector and (abs(offset[0]) > 1e-9 or abs(offset[1]) > 1e-9):
        box_center_x = x0 + width_data / 2.0
        box_center_y = y0 + height_data / 2.0
        ax.plot(
            [anchor[0], box_center_x],
            [anchor[1], box_center_y],
            color="#666666",
            linewidth=0.8,
            solid_capstyle="round",
            zorder=zorder - 1,
            clip_on=False,
        )

    if not bounds:
        simple_rect = mpatches.Rectangle(
            (anchor[0] - width_data / 2.0, anchor[1] - height_data / 2.0),
            width_data,
            height_data,
            facecolor="#BEBEBE",
            edgecolor="#333333",
            linewidth=1.2,
            zorder=zorder,
            clip_on=False,
        )
        ax.add_patch(simple_rect)
        label_text, label_font = format_plot_text(
            node_name,
            max_chars=12,
            base_fontsize=10,
            min_fontsize=6,
        )
        ax.text(
            anchor[0],
            anchor[1],
            label_text,
            ha="center",
            va="center",
            fontsize=label_font,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 1,
            clip_on=False,
        )
        return

    lower = bounds.get("lower")
    upper = bounds.get("upper")
    if lower is None or upper is None:
        return draw_nonidentifiable_node_box(
            ax,
            anchor,
            node_name,
            None,
            upper_color=upper_color,
            lower_color=lower_color,
            width=width,
            height=height,
            label_width=label_width,
            cmap=cmap,
            norm=norm,
            body_text=body_text,
            upper_text=upper_text,
            lower_text=lower_text,
            layout=layout,
            zorder=zorder,
        )
    if isinstance(lower, float) and math.isnan(lower):
        return draw_nonidentifiable_node_box(
            ax,
            anchor,
            node_name,
            None,
            upper_color=upper_color,
            lower_color=lower_color,
            width=width,
            height=height,
            label_width=label_width,
            cmap=cmap,
            norm=norm,
            body_text=body_text,
            upper_text=upper_text,
            lower_text=lower_text,
            layout=layout,
            zorder=zorder,
        )
    if isinstance(upper, float) and math.isnan(upper):
        return draw_nonidentifiable_node_box(
            ax,
            anchor,
            node_name,
            None,
            upper_color=upper_color,
            lower_color=lower_color,
            width=width,
            height=height,
            label_width=label_width,
            cmap=cmap,
            norm=norm,
            body_text=body_text,
            upper_text=upper_text,
            lower_text=lower_text,
            layout=layout,
            zorder=zorder,
        )
    collapsed = bounds_are_collapsed(bounds)
    lower_display, upper_display = format_bound_strings(lower, upper)
    if layout == "stacked":
        upper_fill = cmap(norm(upper)) if cmap is not None and norm is not None else upper_color
        lower_fill = cmap(norm(lower)) if cmap is not None and norm is not None else lower_color

        header_h = height_data * 0.36
        row_h = (height_data - header_h) / 2.0
        lane_w = width_data * 0.24
        value_w = width_data - lane_w

        outer_rect = mpatches.Rectangle(
            (x0, y0),
            width_data,
            height_data,
            facecolor="none",
            edgecolor="#111111",
            linewidth=1.2,
            zorder=zorder,
            clip_on=False,
        )
        header_rect = mpatches.Rectangle(
            (x0, y0 + 2.0 * row_h),
            width_data,
            header_h,
            facecolor="#BEBEBE",
            edgecolor="#111111",
            linewidth=1.0,
            zorder=zorder,
            clip_on=False,
        )
        upper_lane = mpatches.Rectangle(
            (x0, y0 + row_h),
            lane_w,
            row_h,
            facecolor=upper_fill,
            edgecolor="#111111",
            linewidth=1.0,
            zorder=zorder,
            clip_on=False,
        )
        upper_value = mpatches.Rectangle(
            (x0 + lane_w, y0 + row_h),
            value_w,
            row_h,
            facecolor=upper_fill,
            edgecolor="#111111",
            linewidth=1.0,
            zorder=zorder,
            clip_on=False,
        )
        lower_lane = mpatches.Rectangle(
            (x0, y0),
            lane_w,
            row_h,
            facecolor=lower_fill,
            edgecolor="#111111",
            linewidth=1.0,
            zorder=zorder,
            clip_on=False,
        )
        lower_value = mpatches.Rectangle(
            (x0 + lane_w, y0),
            value_w,
            row_h,
            facecolor=lower_fill,
            edgecolor="#111111",
            linewidth=1.0,
            zorder=zorder,
            clip_on=False,
        )
        for patch in [outer_rect, header_rect, upper_lane, upper_value, lower_lane, lower_value]:
            ax.add_patch(patch)

        header_text, header_font = format_plot_text(
            node_name,
            max_chars=12,
            base_fontsize=7.6,
            min_fontsize=5,
        )
        upper_value_text, upper_value_font = format_plot_text(
            upper_text or upper_display,
            max_chars=7,
            base_fontsize=7.0,
            min_fontsize=4,
        )
        lower_value_text, lower_value_font = format_plot_text(
            lower_text or lower_display,
            max_chars=7,
            base_fontsize=7.0,
            min_fontsize=4,
        )

        ax.text(
            x0 + width_data / 2.0,
            y0 + 2.0 * row_h + header_h / 2.0,
            header_text,
            ha="center",
            va="center",
            fontsize=header_font,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_w / 2.0,
            y0 + row_h + row_h / 2.0,
            "U",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_w + value_w / 2.0,
            y0 + row_h + row_h / 2.0,
            upper_value_text,
            ha="center",
            va="center",
            fontsize=upper_value_font,
            fontweight="normal",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_w / 2.0,
            y0 + row_h / 2.0,
            "L",
            ha="center",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + lane_w + value_w / 2.0,
            y0 + row_h / 2.0,
            lower_value_text,
            ha="center",
            va="center",
            fontsize=lower_value_font,
            fontweight="normal",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        return

    has_body = bool(body_text and str(body_text).strip())
    if has_body:
        main_width = main_plus_strip * 0.72
        strip_width = main_plus_strip - main_width
    else:
        main_width = 0.0
        strip_width = main_plus_strip

    upper_fill = cmap(norm(upper)) if cmap is not None and norm is not None else upper_color
    lower_fill = cmap(norm(lower)) if cmap is not None and norm is not None else lower_color

    label_rect = mpatches.Rectangle(
        (x0, y0),
        label_width_data,
        height_data,
        facecolor="#AAAAAA",
        edgecolor="#333333",
        linewidth=1.1,
        zorder=zorder,
        clip_on=False,
    )
    if collapsed:
        upper_rect = mpatches.Rectangle(
            (x0 + label_width_data + main_width, y0),
            strip_width,
            height_data,
            facecolor=upper_fill,
            edgecolor="#333333",
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
        lower_rect = None
    else:
        upper_rect = mpatches.Rectangle(
            (x0 + label_width_data + main_width, y0 + height_data / 2.0),
            strip_width,
            height_data / 2.0,
            facecolor=upper_fill,
            edgecolor="#333333",
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
        lower_rect = mpatches.Rectangle(
            (x0 + label_width_data + main_width, y0),
            strip_width,
            height_data / 2.0,
            facecolor=lower_fill,
            edgecolor="#333333",
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
    ax.add_patch(label_rect)
    if has_body:
        main_rect = mpatches.Rectangle(
            (x0 + label_width_data, y0),
            main_width,
            height_data,
            facecolor="#D9D9D9",
            edgecolor="#333333",
            linewidth=1.1,
            zorder=zorder,
            clip_on=False,
        )
        ax.add_patch(main_rect)
    ax.add_patch(upper_rect)
    if lower_rect is not None:
        ax.add_patch(lower_rect)

    formatted_label, label_font = format_plot_text(
        node_name,
        max_chars=10,
        base_fontsize=9,
        min_fontsize=6,
    )
    ax.text(
        x0 + label_width_data / 2.0,
        y0 + height_data / 2.0,
        formatted_label,
        ha="center",
        va="center",
        fontsize=label_font,
        fontweight="bold",
        color="#111111",
        zorder=zorder + 2,
        clip_on=False,
    )
    if has_body:
        formatted_body, body_font = format_plot_text(
            body_text,
            max_chars=14,
            base_fontsize=6,
            min_fontsize=4,
        )
        ax.text(
            x0 + label_width_data + main_width / 2.0,
            y0 + height_data * 0.52,
            formatted_body,
            ha="center",
            va="center",
            fontsize=body_font,
            fontweight="normal",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
    if collapsed:
        collapsed_value = upper_text or upper_display
        collapsed_fmt, collapsed_font = format_plot_text(
            f"U=L\n{collapsed_value}",
            max_chars=10,
            base_fontsize=6.5,
            min_fontsize=4,
        )
        ax.text(
            x0 + label_width_data + main_width + strip_width / 2.0,
            y0 + height_data * 0.5,
            collapsed_fmt,
            ha="center",
            va="center",
            fontsize=collapsed_font,
            fontweight="normal",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
    else:
        upper_display = f"U\n{upper_text or upper_display}"
        lower_display = f"L\n{lower_text or lower_display}"
        upper_fmt, upper_font = format_plot_text(
            upper_display,
            max_chars=10 if upper_text else 8,
            base_fontsize=7 if upper_text else 7,
            min_fontsize=4,
        )
        lower_fmt, lower_font = format_plot_text(
            lower_display,
            max_chars=10 if lower_text else 8,
            base_fontsize=7 if lower_text else 7,
            min_fontsize=4,
        )
        ax.text(
            x0 + label_width_data + main_width + strip_width / 2.0,
            y0 + height_data * 0.75,
            upper_fmt,
            ha="center",
            va="center",
            fontsize=upper_font,
            fontweight="bold" if not upper_text else "normal",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )
        ax.text(
            x0 + label_width_data + main_width + strip_width / 2.0,
            y0 + height_data * 0.25,
            lower_fmt,
            ha="center",
            va="center",
            fontsize=lower_font,
            fontweight="bold" if not lower_text else "normal",
            color="#111111",
            zorder=zorder + 2,
            clip_on=False,
        )


def draw_nonidentifiable_marker(
    ax: plt.Axes,
    anchor: Tuple[float, float],
    *,
    text: str = "N/I",
    facecolor: str = "#F6E27A",
    edgecolor: str = "#666666",
    offset: Tuple[float, float] = (-0.02, -0.28),
    zorder: int = 28,
) -> None:
    x0 = anchor[0] + offset[0]
    y0 = anchor[1] + offset[1]
    ax.text(
        x0,
        y0,
        text,
        ha="center",
        va="center",
        fontsize=7,
        fontweight="bold",
        color="#333333",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": facecolor, "edgecolor": edgecolor, "linewidth": 0.8},
        zorder=zorder,
        clip_on=False,
    )


def get_bounds_legend_handles(
    *,
    upper_color: str = "#D95F02",
    lower_color: str = "#1B9E77",
) -> List[mpatches.Patch]:
    return [
        mpatches.Patch(facecolor="#F6E27A", edgecolor="#666666", label="N/I marker"),
        mpatches.Patch(facecolor="#D9D9D9", edgecolor="#333333", label="Main bounds box"),
        mpatches.Patch(facecolor=upper_color, edgecolor="#333333", alpha=0.75, label="Upper bound strip"),
        mpatches.Patch(facecolor=lower_color, edgecolor="#333333", alpha=0.75, label="Lower bound strip"),
    ]
