from pgmpy.inference import VariableElimination
import networkx as nx
from itertools import combinations
import numpy as np
import math
import matplotlib.pyplot as plt

from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from scipy.stats import wasserstein_distance
except Exception:  # pragma: no cover - scipy is an optional runtime dependency in some installs
    wasserstein_distance = None

def separate_uppercase(name):
    result = []
    current = ''
    for c in name:
        if c.isupper():
            result.append(current)
            current = c
        else:
            current += c
    result.append(current)
    result = result[1:]
    return '\n'.join(result)

"""
hellinger.py  –  Hellinger distance between interventional distributions.

Works directly with the DataFrame produced by evaluate_matrix():
    rows    = Y values
    columns = do(X) values  (one distribution per column)

Main functions
--------------
hellinger(p, q)
    Hellinger distance between two 1-D distributions.

max_hellinger(matrix)
    Maximum Hellinger distance over all pairs of do(X) columns.
    Returns the distance and the pair (xa, xb) that achieves it.

hellinger_matrix(matrix)
    Full pairwise Hellinger distance matrix between all do(X) columns.

hellinger_per_node(matrices)
    Given a dict {node: evaluate_matrix output}, returns for each node
    the max Hellinger distance and the pair achieving it.
    Drop-in replacement for the old get_hellinger_matrix() workflow.
"""

# ---------------------------------------------------------------------------
# Core distance
# ---------------------------------------------------------------------------

def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    """
    Hellinger distance between two discrete distributions p and q.

    H(p,q) = (1/√2) ‖√p - √q‖₂  ∈ [0, 1]

    Both arrays are normalised internally so they do not need to sum to 1
    exactly (handles floating-point drift from the evaluator).
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)

    # Normalise — guard against all-zero columns
    p_sum = p.sum()
    q_sum = q.sum()
    if p_sum > 0:
        p = p / p_sum
    if q_sum > 0:
        q = q / q_sum

    return float(np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)) / np.sqrt(2))


DistributionMetric = str | Callable[[np.ndarray, np.ndarray], float] | Callable[..., float]


def _normalise_distribution(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    arr[arr < 0] = 0.0
    total = float(arr.sum())
    if total > 0:
        return arr / total
    return arr


def _support_to_numeric(support: Optional[List[Any]], n: int) -> Tuple[Optional[np.ndarray], str]:
    if support is None:
        return np.arange(n, dtype=float), "position"

    numeric: List[float] = []
    for idx, value in enumerate(support):
        if isinstance(value, pd.Interval):
            numeric.append(float(value.mid))
            continue
        try:
            numeric.append(float(value))
            continue
        except (TypeError, ValueError):
            pass
        if hasattr(value, "mid"):
            try:
                numeric.append(float(value.mid))
                continue
            except (TypeError, ValueError):
                pass
        return None, "categorical"
    return np.asarray(numeric, dtype=float), "numeric"


def resolve_distribution_metric(
    metric: DistributionMetric = "auto",
    *,
    support: Optional[List[Any]] = None,
    fallback_metric: str = "hellinger",
) -> Tuple[DistributionMetric, Dict[str, Any]]:
    """
    Resolve a distribution-distance metric.

    `auto` chooses Earth Mover's Distance/Wasserstein-1 when the target support
    has numeric or ordered interval meaning, and Hellinger for nominal
    categorical support. This avoids silently imposing an arbitrary category
    order while still allowing EMD for binary, ordinal, and binned continuous
    targets.
    """
    debug = {
        "requested_metric": getattr(metric, "__name__", metric),
        "resolved_metric": None,
        "fallback_metric": fallback_metric,
        "support_kind": None,
        "notes": [],
    }

    if callable(metric):
        debug["resolved_metric"] = "callback"
        debug["notes"].append("custom metric callback")
        return metric, debug

    metric_name = str(metric).lower().replace("-", "_")
    if metric_name in {"emd", "earth_moving", "earth_movers_distance"}:
        metric_name = "wasserstein"
    if metric_name in {"wasserstein_distance", "wasserstein_1", "w1"}:
        metric_name = "wasserstein"

    support_values, support_kind = _support_to_numeric(support, len(support or []))
    debug["support_kind"] = support_kind

    if metric_name == "auto":
        if support_kind in {"numeric", "position"} and wasserstein_distance is not None:
            debug["resolved_metric"] = "wasserstein"
            debug["notes"].append("auto selected Wasserstein/EMD for ordered support")
            return "wasserstein", debug
        debug["resolved_metric"] = fallback_metric
        debug["notes"].append("auto fell back to Hellinger for nominal or unsupported support")
        return fallback_metric, debug

    if metric_name == "wasserstein" and wasserstein_distance is None:
        debug["resolved_metric"] = fallback_metric
        debug["notes"].append("scipy Wasserstein unavailable; fell back to Hellinger")
        return fallback_metric, debug

    if metric_name == "wasserstein" and support_kind == "categorical":
        debug["notes"].append(
            "Wasserstein requested for nominal categories; using category positions as support"
        )

    debug["resolved_metric"] = metric_name
    return metric_name, debug


def distribution_distance(
    p: np.ndarray,
    q: np.ndarray,
    *,
    metric: DistributionMetric = "auto",
    support: Optional[List[Any]] = None,
    fallback_metric: str = "hellinger",
    return_debug: bool = False,
) -> float | Tuple[float, Dict[str, Any]]:
    """
    Distance between two probability vectors with metric fallback.

    Supported built-ins: `auto`, `hellinger`, `wasserstein`/`emd`,
    `total_variation`, `l1`, `l2`. A callable can be supplied as a callback.
    """
    p_arr = _normalise_distribution(np.asarray(p, dtype=float))
    q_arr = _normalise_distribution(np.asarray(q, dtype=float))
    if p_arr.shape != q_arr.shape:
        raise ValueError("p and q must have the same shape.")
    if not np.isfinite(p_arr).all() or not np.isfinite(q_arr).all():
        return (np.nan, {"metric": "invalid", "reason": "non-finite"}) if return_debug else np.nan
    if float(p_arr.sum()) <= 0.0 or float(q_arr.sum()) <= 0.0:
        return (
            np.nan,
            {"metric": "invalid", "reason": "zero-mass distribution"},
        ) if return_debug else np.nan

    resolved_metric, debug = resolve_distribution_metric(
        metric,
        support=support,
        fallback_metric=fallback_metric,
    )

    if callable(resolved_metric):
        try:
            value = float(resolved_metric(p_arr, q_arr, support=support))
        except TypeError:
            value = float(resolved_metric(p_arr, q_arr))
    elif resolved_metric == "hellinger":
        value = hellinger(p_arr, q_arr)
    elif resolved_metric == "wasserstein":
        support_values, support_kind = _support_to_numeric(support, len(p_arr))
        if support_values is None:
            support_values = np.arange(len(p_arr), dtype=float)
            debug["support_kind"] = support_kind
        value = float(wasserstein_distance(support_values, support_values, p_arr, q_arr))
    elif resolved_metric in {"total_variation", "tv"}:
        value = float(0.5 * np.abs(p_arr - q_arr).sum())
    elif resolved_metric == "l1":
        value = float(np.abs(p_arr - q_arr).sum())
    elif resolved_metric == "l2":
        value = float(np.linalg.norm(p_arr - q_arr))
    else:
        raise ValueError(f"Unsupported distribution metric: {metric!r}")

    return (value, debug) if return_debug else value


def distribution_distance_matrix(
    matrix: pd.DataFrame,
    *,
    metric: DistributionMetric = "auto",
    support: Optional[List[Any]] = None,
    fallback_metric: str = "hellinger",
    return_debug: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, Dict[str, Any]]:
    cols = matrix.columns.tolist()
    support = matrix.index.tolist() if support is None else support
    n = len(cols)
    dist = np.zeros((n, n), dtype=float)
    metric_debug: Dict[str, Any] = {}

    for i, j in combinations(range(n), 2):
        value, current_debug = distribution_distance(
            matrix.iloc[:, i].values,
            matrix.iloc[:, j].values,
            metric=metric,
            support=support,
            fallback_metric=fallback_metric,
            return_debug=True,
        )
        dist[i, j] = value
        dist[j, i] = value
        if not metric_debug:
            metric_debug = current_debug

    result = pd.DataFrame(dist, index=cols, columns=cols)
    if return_debug:
        return result, metric_debug
    return result


def max_distribution_distance(
    matrix: pd.DataFrame,
    *,
    metric: DistributionMetric = "auto",
    support: Optional[List[Any]] = None,
    fallback_metric: str = "hellinger",
    return_debug: bool = False,
) -> Tuple[float, Any, Any] | Tuple[float, Any, Any, Dict[str, Any]]:
    cols = matrix.columns.tolist()
    if len(cols) < 2:
        raise ValueError("Need at least 2 do(X) columns to compare.")

    support = matrix.index.tolist() if support is None else support
    best_dist = -1.0
    best_xa = None
    best_xb = None
    metric_debug: Dict[str, Any] = {}

    for xa, xb in combinations(cols, 2):
        value, current_debug = distribution_distance(
            matrix[xa].values,
            matrix[xb].values,
            metric=metric,
            support=support,
            fallback_metric=fallback_metric,
            return_debug=True,
        )
        if not metric_debug:
            metric_debug = current_debug
        if value > best_dist:
            best_dist = value
            best_xa = xa
            best_xb = xb

    if return_debug:
        return best_dist, best_xa, best_xb, metric_debug
    return best_dist, best_xa, best_xb


# ---------------------------------------------------------------------------
# Pairwise matrix
# ---------------------------------------------------------------------------

def hellinger_matrix(matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise Hellinger distances between all do(X) columns.

    Parameters
    ----------
    matrix : pd.DataFrame
        Output of evaluate_matrix().
        Rows = Y values, columns = do(X) values.

    Returns
    -------
    pd.DataFrame
        Square symmetric DataFrame indexed and columned by do(X) values.
        Diagonal = 0.

    Example
    -------
        mat = evaluate_matrix(result, data, y='Y', x='X')
        hmat = hellinger_matrix(mat)
        #            do(X)=0  do(X)=1  do(X)=2
        # do(X)=0      0.00     0.18     0.31
        # do(X)=1      0.18     0.00     0.14
        # do(X)=2      0.31     0.14     0.00
    """
    cols = matrix.columns.tolist()
    n = len(cols)
    dist = np.zeros((n, n))

    for i, j in combinations(range(n), 2):
        d = hellinger(matrix.iloc[:, i].values, matrix.iloc[:, j].values)
        dist[i, j] = d
        dist[j, i] = d

    return pd.DataFrame(dist, index=cols, columns=cols)


# ---------------------------------------------------------------------------
# Maximum Hellinger distance
# ---------------------------------------------------------------------------

def max_hellinger(
    matrix: pd.DataFrame,
) -> Tuple[float, Any, Any]:
    """
    Maximum Hellinger distance over all pairs of do(X) columns.

    Parameters
    ----------
    matrix : pd.DataFrame
        Output of evaluate_matrix().

    Returns
    -------
    (distance, xa, xb)
        distance : float  — maximum Hellinger distance found
        xa, xb   : column labels of the most-different pair

    Example
    -------
        mat = evaluate_matrix(result, data, y='Y', x='X')
        dist, xa, xb = max_hellinger(mat)
        print(f"Max H = {dist:.3f}  between do(X={xa}) and do(X={xb})")
    """
    cols = matrix.columns.tolist()

    if len(cols) < 2:
        raise ValueError("Need at least 2 do(X) columns to compare.")

    best_dist = -1.0
    best_xa   = None
    best_xb   = None

    for xa, xb in combinations(cols, 2):
        d = hellinger(matrix[xa].values, matrix[xb].values)
        if d > best_dist:
            best_dist = d
            best_xa   = xa
            best_xb   = xb

    return best_dist, best_xa, best_xb


# ---------------------------------------------------------------------------
# Per-node summary  (replaces get_hellinger_matrix)
# ---------------------------------------------------------------------------

def hellinger_per_node(
    matrices: Dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """
    For each node/treatment variable, compute the maximum Hellinger distance
    between its interventional distributions P(Y | do(X=xa)) and P(Y | do(X=xb)).

    Drop-in replacement for the old get_hellinger_matrix() workflow, but now
    takes evaluate_matrix() DataFrames directly instead of raw dicts.

    Parameters
    ----------
    matrices : dict  {node_name: evaluate_matrix_output}
        Each value is a DataFrame as returned by evaluate_matrix().

    Returns
    -------
    pd.DataFrame
        One row per node with columns:
            node       – variable name
            max_h      – maximum Hellinger distance
            do_xa      – column label of first distribution in the best pair
            do_xb      – column label of second distribution in the best pair
            all_pairs  – list of (xa, xb, distance) for all pairs, sorted desc

    Example
    -------
        matrices = {
            'X1': evaluate_matrix(result1, data, y='Y', x='X1'),
            'X2': evaluate_matrix(result2, data, y='Y', x='X2'),
        }
        df = hellinger_per_node(matrices)
        print(df[['node', 'max_h', 'do_xa', 'do_xb']])
    """
    rows = []
    for node, mat in matrices.items():
        cols = mat.columns.tolist()
        pairs = list(combinations(cols, 2))

        pair_distances = sorted(
            [(xa, xb, hellinger(mat[xa].values, mat[xb].values))
             for xa, xb in pairs],
            key=lambda t: t[2],
            reverse=True,
        )

        if pair_distances:
            best_xa, best_xb, best_dist = pair_distances[0]
        else:
            best_dist, best_xa, best_xb = 0.0, None, None

        rows.append({
            "node":      node,
            "max_h":     best_dist,
            "do_xa":     best_xa,
            "do_xb":     best_xb,
            "all_pairs": pair_distances,
        })

    return pd.DataFrame(rows).sort_values("max_h", ascending=False).reset_index(drop=True)

def plot_do_explanation_matrices(model, do_vars, target_var: str, color_hsv = 240):
    for node in do_vars.keys():
        #create a plot for each node in form of a table performing the difference between each pair of values
        node_values = do_vars[node]
        #Create all combinations of the values
        pairs = list(combinations(node_values.keys(), 2))
        diff_matrix = np.array([np.array(node_values[xa]) - np.array(node_values[xb]) for xa, xb in pairs])
        hellingermatrix = np.array([hellinger(np.array(node_values[xa]), np.array(node_values[xb])) for xa, xb in pairs])
        # Plotting the heatmap of differences in two subfigure side by side
        #Put the figures closer together
        fig, axs = plt.subplots(1, 2, figsize=(20, 6) , gridspec_kw={'width_ratios': [9, 1]}, sharey=True, squeeze=True, constrained_layout=True)
        y_values = model.get_cpds(target_var).state_names[target_var]
        #Create a costom color map that goes from blue to white to blue again
        cmap = sns.diverging_palette(color_hsv, color_hsv, as_cmap=True)
        sns.heatmap(diff_matrix, cmap=cmap, annot=True, xticklabels=y_values, yticklabels=[f'{xa} - {xb}' for xa, xb in pairs],vmax=1, vmin=-1, ax=axs[0])
        axs[0].set_xlabel(f'{target_var} values')
        axs[0].set_ylabel('Pairs (x_1, x_2)')
        axs[0].set_title(f'Differences P({target_var}|do({node} = x_1)) - P({target_var}|do({node} = x_2))')
        #second graph

        #Create a custom color map that goes from white to blue
        cmap = sns.light_palette((color_hsv, 60, 50), as_cmap=True, input="husl")

        sns.heatmap(hellingermatrix.reshape(-1, 1), cmap=cmap, annot=True, yticklabels=[f'{xa} - {xb}' for xa, xb in pairs], ax=axs[1], vmax=1, vmin=0,)
        #axs[1].set_ylabel(f'{node} values')
        #axs[1].set_xlabel(f'{target_var} values')
        #Disable ticks
        axs[1].set_xticks([])
        #axs[1].set_yticks([])
        axs[1].set_title(f'Jensen-Shannon distance')

        plt.show()

