"""
Temporal table plots for lagged explanations.

These plots summarize explanations on lag-unrolled graphs in a matrix form:
  - rows: base variables
  - columns: lags from t-k to t
  - cell color: explanation strength
  - cell annotation: representative state/value information
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plot_utils import format_plot_text


LAGGED_NAME_RE = re.compile(r"^(?P<base>.+)@t(?:-(?P<lag>\d+))?$")


def parse_lagged_node_name(node_name: str) -> Tuple[str, int]:
    match = LAGGED_NAME_RE.match(str(node_name))
    if not match:
        return str(node_name), 0
    base = match.group("base")
    lag = match.group("lag")
    return base, int(lag) if lag is not None else 0


def summarize_cell_annotation(
    node_name: str,
    lagged_data: Optional[pd.DataFrame] = None,
    best_explanations: Optional[Dict[str, Any]] = None,
    max_items: int = 2,
) -> str:
    if best_explanations is not None and node_name in best_explanations:
        cluster = best_explanations[node_name]
        if isinstance(cluster, list) and cluster:
            text = ", ".join(str(v) for v in cluster[:max_items])
            if len(cluster) > max_items:
                text += ", ..."
            return text

    if lagged_data is not None and node_name in lagged_data.columns:
        try:
            mode = lagged_data[node_name].mode(dropna=False)
            if not mode.empty:
                return str(mode.iloc[0])
        except Exception:
            return ""

    return ""


def explanation_scores_to_matrix(
    scores: Dict[str, Any],
    lagged_data: Optional[pd.DataFrame] = None,
    best_explanations: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    clean_scores: Dict[Tuple[str, int], float] = {}
    annotations: Dict[Tuple[str, int], str] = {}

    for node_name, value in scores.items():
        if isinstance(value, dict):
            continue
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(score):
            continue
        base, lag = parse_lagged_node_name(node_name)
        clean_scores[(base, lag)] = score
        annotations[(base, lag)] = summarize_cell_annotation(
            node_name=node_name,
            lagged_data=lagged_data,
            best_explanations=best_explanations,
        )

    bases = sorted({base for base, _ in clean_scores.keys()})
    lags = sorted({lag for _, lag in clean_scores.keys()}, reverse=True)
    score_df = pd.DataFrame(np.nan, index=bases, columns=lags)
    anno_df = pd.DataFrame("", index=bases, columns=lags)

    for key, score in clean_scores.items():
        base, lag = key
        score_df.loc[base, lag] = score
        anno_df.loc[base, lag] = annotations.get(key, "")

    score_df.columns = [f"t-{lag}" if lag > 0 else "t" for lag in score_df.columns]
    anno_df.columns = score_df.columns
    return score_df, anno_df


def plot_temporal_explanation_table(
    scores: Dict[str, Any],
    lagged_data: Optional[pd.DataFrame] = None,
    best_explanations: Optional[Dict[str, Any]] = None,
    title: str = "Temporal Explanation Table",
    cmap: str = "YlOrRd",
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    score_df, anno_df = explanation_scores_to_matrix(
        scores=scores,
        lagged_data=lagged_data,
        best_explanations=best_explanations,
    )

    fig, ax = plt.subplots(figsize=figsize)
    matrix = score_df.fillna(0.0).to_numpy(dtype=float)
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=max(1.0, np.nanmax(matrix) if matrix.size else 1.0))

    ax.set_xticks(np.arange(score_df.shape[1]))
    ax.set_yticks(np.arange(score_df.shape[0]))
    ax.set_xticklabels(score_df.columns)
    ax.set_yticklabels(score_df.index)
    ax.set_title(title)

    for i, row_name in enumerate(score_df.index):
        for j, col_name in enumerate(score_df.columns):
            score = score_df.loc[row_name, col_name]
            text = anno_df.loc[row_name, col_name]
            label = ""
            if not np.isnan(score):
                label = f"{score:.2f}"
            if text:
                label = f"{label}\n{text}" if label else text
            if label:
                formatted, fontsize = format_plot_text(label, max_chars=14, base_fontsize=9, min_fontsize=5)
                ax.text(j, i, formatted, ha="center", va="center", fontsize=fontsize, color="black")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Explanation strength")
    fig.tight_layout()
    return fig


def plot_temporal_gci_table(
    gci_scores: Dict[str, Any],
    lagged_data: Optional[pd.DataFrame] = None,
    title: str = "Temporal GCI Table",
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    return plot_temporal_explanation_table(
        scores=gci_scores,
        lagged_data=lagged_data,
        best_explanations=None,
        title=title,
        figsize=figsize,
    )


def plot_temporal_erca_table(
    erca_scores: Dict[str, Any],
    best_explanations: Optional[Dict[str, Any]] = None,
    lagged_data: Optional[pd.DataFrame] = None,
    title: str = "Temporal ERCA Table",
    figsize: Tuple[int, int] = (10, 6),
) -> plt.Figure:
    return plot_temporal_explanation_table(
        scores=erca_scores,
        lagged_data=lagged_data,
        best_explanations=best_explanations,
        title=title,
        figsize=figsize,
    )


__all__ = [
    "parse_lagged_node_name",
    "explanation_scores_to_matrix",
    "plot_temporal_explanation_table",
    "plot_temporal_gci_table",
    "plot_temporal_erca_table",
]
