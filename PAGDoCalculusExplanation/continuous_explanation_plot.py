"""
Diagnostic plots for continuous GCI/ERCA interval searches.

The continuous explanation layer returns the selected intervention intervals,
representative values, target samples, and target interval.  This module turns
those results into the compact visual panels used in the notebooks:

- left: intervention variable versus target, with selected intervention windows;
- right: target distributions induced by the two selected windows.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .continuous_explanation import ContinuousImpactResult


def _plot_kde_or_hist(
    ax: plt.Axes,
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    label_a: str,
    label_b: str,
    color_a: str = "#4C78A8",
    color_b: str = "#F58518",
    bins: int = 24,
) -> None:
    values = np.concatenate([samples_a, samples_b])
    if len(values) == 0:
        ax.text(0.5, 0.5, "No samples", ha="center", va="center", transform=ax.transAxes)
        return

    grid = np.linspace(float(values.min()), float(values.max()), 240)
    for samples, label, color in [
        (samples_a, label_a, color_a),
        (samples_b, label_b, color_b),
    ]:
        samples = np.asarray(samples, dtype=float)
        ax.hist(samples, bins=bins, density=True, alpha=0.18, color=color)
        if len(samples) > 2 and len(np.unique(samples)) > 1:
            try:
                kde = gaussian_kde(samples)
                ax.plot(grid, kde(grid), color=color, lw=2.0, label=label)
            except Exception:
                ax.hist(samples, bins=bins, density=True, histtype="step", color=color, lw=2.0, label=label)
        else:
            ax.hist(samples, bins=bins, density=True, histtype="step", color=color, lw=2.0, label=label)
    ax.legend(loc="upper left", fontsize=8)


def plot_continuous_impact_diagnostic(
    data: pd.DataFrame,
    *,
    intervention_node: str,
    target_node: str,
    result: ContinuousImpactResult,
    title: str,
    output_path: Optional[str | Path] = None,
    high_label: str = "high mass",
    low_label: str = "low mass",
    target_interval_alpha: float = 0.12,
) -> plt.Figure:
    """
    Plot one continuous GCI/ERCA result as a two-panel diagnostic.

    Parameters
    ----------
    data:
        DataFrame containing the intervention and target variables.
    intervention_node, target_node:
        Column names used on the scatter plot.
    result:
        Output of `get_continuous_node_impact`.
    title:
        Figure title.
    output_path:
        Optional path where the figure is saved.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.2))
    ax_scatter, ax_dist = axes

    ax_scatter.scatter(
        data[intervention_node],
        data[target_node],
        s=9,
        alpha=0.20,
        color="#6B7280",
        edgecolors="none",
    )

    if result.best_pair_intervals:
        for interval, color in zip(result.best_pair_intervals, ["#4C78A8", "#F58518"]):
            ax_scatter.axvspan(float(interval.left), float(interval.right), color=color, alpha=0.22)

    if result.interval is not None:
        ax_scatter.axhspan(
            float(result.interval.left),
            float(result.interval.right),
            color="#54A24B",
            alpha=target_interval_alpha,
        )
        ax_dist.axvspan(
            float(result.interval.left),
            float(result.interval.right),
            color="#54A24B",
            alpha=target_interval_alpha,
        )

    objective = result.objective_value if result.objective_value is not None else np.nan
    ax_scatter.text(
        0.02,
        0.98,
        f"score={result.score:.3f}; objective={objective:.3f}",
        transform=ax_scatter.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#D8D8D8", "alpha": 0.92},
    )
    ax_scatter.set_xlabel(intervention_node)
    ax_scatter.set_ylabel(target_node)
    ax_scatter.set_title(title, fontsize=12, fontweight="bold")

    if result.total_groups:
        labels = list(result.total_groups.keys())
        if len(labels) >= 2:
            _plot_kde_or_hist(
                ax_dist,
                np.asarray(result.total_groups[labels[0]], dtype=float),
                np.asarray(result.total_groups[labels[1]], dtype=float),
                label_a=high_label,
                label_b=low_label,
            )
    ax_dist.set_xlabel(target_node)
    ax_dist.set_ylabel("density")
    ax_dist.set_title(f"{target_node} distributions for selected intervals", fontsize=12, fontweight="bold")

    fig.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig


def plot_continuous_gci_erca_diagnostics(
    data: pd.DataFrame,
    *,
    intervention_node: str,
    target_node: str,
    gci_result: ContinuousImpactResult,
    erca_result: ContinuousImpactResult,
    output_path: Optional[str | Path] = None,
) -> plt.Figure:
    """
    Plot GCI and ERCA continuous diagnostics in the four-panel notebook style.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.suptitle(
        f"Continuous explanation: {intervention_node} -> {target_node}",
        fontsize=15,
        fontweight="bold",
    )

    for ax_scatter, ax_dist, result, title, labels in [
        (
            axes[0, 0],
            axes[0, 1],
            gci_result,
            "GCI: search for max EMD between target distributions",
            ("GCI interval A", "GCI interval B"),
        ),
        (
            axes[1, 0],
            axes[1, 1],
            erca_result,
            "ERCA: search for max target-interval contrast",
            ("ERCA high mass", "ERCA low mass"),
        ),
    ]:
        ax_scatter.scatter(
            data[intervention_node],
            data[target_node],
            s=9,
            alpha=0.20,
            color="#6B7280",
            edgecolors="none",
        )
        if result.best_pair_intervals:
            for interval, color in zip(result.best_pair_intervals, ["#4C78A8", "#F58518"]):
                ax_scatter.axvspan(float(interval.left), float(interval.right), color=color, alpha=0.22)
        if result.interval is not None:
            ax_scatter.axhspan(float(result.interval.left), float(result.interval.right), color="#54A24B", alpha=0.12)
            ax_dist.axvspan(float(result.interval.left), float(result.interval.right), color="#54A24B", alpha=0.10)
        objective = result.objective_value if result.objective_value is not None else np.nan
        ax_scatter.text(
            0.02,
            0.98,
            f"score={result.score:.3f}; objective={objective:.3f}",
            transform=ax_scatter.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#D8D8D8", "alpha": 0.92},
        )
        ax_scatter.set_xlabel(intervention_node)
        ax_scatter.set_ylabel(target_node)
        ax_scatter.set_title(title, fontsize=12, fontweight="bold")

        if result.total_groups:
            group_labels = list(result.total_groups.keys())
            if len(group_labels) >= 2:
                _plot_kde_or_hist(
                    ax_dist,
                    np.asarray(result.total_groups[group_labels[0]], dtype=float),
                    np.asarray(result.total_groups[group_labels[1]], dtype=float),
                    label_a=labels[0],
                    label_b=labels[1],
                )
        ax_dist.set_xlabel(target_node)
        ax_dist.set_ylabel("density")
        ax_dist.set_title(f"{target_node} distributions for selected intervals", fontsize=12, fontweight="bold")

    fig.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=180, bbox_inches="tight")
    return fig


__all__ = [
    "plot_continuous_impact_diagnostic",
    "plot_continuous_gci_erca_diagnostics",
]
