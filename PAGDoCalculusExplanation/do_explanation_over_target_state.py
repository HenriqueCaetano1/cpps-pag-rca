from pgmpy.inference import VariableElimination
import networkx as nx
import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import scipy.cluster.hierarchy as sch
from scipy.spatial.distance import squareform
import copy
from networkx.drawing.nx_agraph import graphviz_layout

from .utils import *
from .CIDP import cidp
from .approximate_bounds import get_pag_explanation_score_bounds
from .PAGUtils import *
from .qop_computing import *
from .probUtils import *
from .probInferenceEngines import *
from .plot_utils import *
from .probUtilsSafe import *


def get_difference_over_state(do_vars, target_var, target_state):
    # Order the values of the target variable for the target state
    target_values = do_vars[target_var][target_state]
    # Order the values by its probability
    target_values = {
        key: value
        for key, value in sorted(target_values.items(), key=lambda item: item[1])
    }
    # Get the JSD between the greatest and the smallest value
    # jsd = hellinger(list(target_values.values())[0], list(target_values.values())[-1])
    # Calculate the hellinger distance between the greatest and the smallest value

    hd = hellinger(list(target_values.values())[0], list(target_values.values())[-1])
    return hd


def get_node_impact_over_state(
    G,  # PAGMatrix
    data,  # pd.DataFrame
    target_node: str,
    intervention_node: str,
    target_state,  # specific value of target_node to focus on
    evidences: Dict[str, Any] = {},
    verbose: bool = False,
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
) -> Tuple[Dict[str, float], List]:
    """
    Compute the causal impact of intervening on `intervention_node`
    on a specific state `target_state` of `target_node`.

    Replaces the pgmpy-based version: uses IDP/CIDP + evaluate_matrix
    instead of pgmpy do-calculus and VariableElimination.

    Parameters
    ----------
    G : PAGMatrix
        The causal graph.
    data : pd.DataFrame
        Observational data.
    target_node : str
        The outcome variable Y.
    intervention_node : str
        The treatment variable X being intervened on.
    target_state : any
        The specific value of Y to focus on (e.g. '(-0.001, 0.2]').
    evidences : dict {node: value}
        Observed evidence nodes Z and their values.
    verbose : bool
        Print Qop debug info.

    Returns
    -------
    ({intervention_node: hellinger_distance}, clustered_data)
        hellinger_distance : float
            Max Hellinger distance between any two interventional distributions
            P(Y=target_state | do(X=xa)) vs P(Y=target_state | do(X=xb)).
        clustered_data : list
            Values of X in the cluster most associated with high P(Y=target_state).
            Empty if all X values produce the same effect.
    """
    selected_metric = metric_callback if metric_callback is not None else distance_metric

    assert (
        target_node != intervention_node
    ), "target_node and intervention_node must be different"
    assert target_node not in evidences, "target_node cannot be in evidences"
    assert (
        target_state in data[target_node].unique()
    ), f"target_state {target_state!r} not found in data['{target_node}']"

    # ------------------------------------------------------------------
    # 1. Identify P(target_node | do(intervention_node), evidences)
    # ------------------------------------------------------------------
    id_result = cidp(
        G,
        x=intervention_node,
        y=target_node,
        z=list(evidences.keys()) if evidences else None,
        verbose=verbose,
    )

    if not id_result["id"]:
        if verbose:
            print(
                f"Effect of {intervention_node} on {target_node} is not identifiable."
            )
        if return_details:
            bounds_result = get_pag_explanation_score_bounds(
                G,
                data,
                treatment=intervention_node,
                outcome=target_node,
                score_type="erca",
                target_state=target_state,
                evidence=evidences,
                max_graphs=bounds_max_graphs,
                exhaustive_limit=bounds_exhaustive_limit,
                random_seed=bounds_random_seed,
                distance_metric=selected_metric,
                fallback_metric=fallback_metric,
            )
            details = {
                intervention_node: {
                    "score": np.nan,
                    "identifiable": False,
                    "bounds": {
                        "lower": bounds_result.lower_bound,
                        "upper": bounds_result.upper_bound,
                        "note": "Approximate ERCA score bounds across sampled PAG completions.",
                        "sampled_completion_count": bounds_result.sampled_completion_count,
                        "identifiable_completion_count": bounds_result.identifiable_completion_count,
                        "unresolved_completion_count": bounds_result.unresolved_completion_count,
                        "lower_best_explanation": (bounds_result.lower_payload or {}).get("lower_best_explanation", []),
                        "upper_best_explanation": (bounds_result.upper_payload or {}).get("upper_best_explanation", []),
                        "lower_best_pair": (bounds_result.lower_payload or {}).get("best_pair", []),
                        "upper_best_pair": (bounds_result.upper_payload or {}).get("best_pair", []),
                    },
                    "sampled_scores": bounds_result.sampled_scores,
                    "notes": bounds_result.notes,
                }
            }
            return {intervention_node: np.nan}, [], details
        return {intervention_node: np.nan}, []

    if verbose:
        print_qop(id_result["Qop"], query_key=id_result["query_key"])

    cycles = check_qop_cycles(id_result["Qop"])
    if cycles:
        print(f"Error: cycles found in Qop for {intervention_node} -> {target_node}")
        for c in cycles:
            print("  ", [str(set(k)) for k in c])
        return {intervention_node: np.nan}, []

    # ------------------------------------------------------------------
    # 2. Evaluate the matrix P(Y | do(X=x), Z=z_val) for each X value
    # ------------------------------------------------------------------
    z_val = evidences if evidences else None

    matrix = evaluate_matrix(
        id_result,
        data,
        y=target_node,
        x=intervention_node,
        z=list(evidences.keys()) if evidences else None,
        z_val=z_val,
        amat=G,
    )
    matrix = matrix.fillna(0.0)

    # ------------------------------------------------------------------
    # 3. Extract P(Y=target_state | do(X=x)) for each X value
    #    matrix: rows = Y values, columns = do(X) values
    # ------------------------------------------------------------------
    if target_state not in matrix.index:
        if verbose:
            print(
                f"target_state {target_state!r} not found in matrix index: {list(matrix.index)}"
            )
        details = {
            intervention_node: {
                "score": np.nan,
                "identifiable": False,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("target_state not found in evaluated matrix",),
            }
        }
        if return_details:
            return {intervention_node: np.nan}, [], details
        return {intervention_node: np.nan}, []

    # For each X value: [P(Y=target_state), P(Y≠target_state)]
    target_row = matrix.loc[target_state]  # Series: do(X) -> prob
    other_probs = 1.0 - target_row  # complement

    y_do_x_state: Dict[Any, np.ndarray] = {}
    for x_val in matrix.columns:
        p_target = float(target_row[x_val])
        p_other = float(other_probs[x_val])
        if np.isnan(p_target):
            continue
        y_do_x_state[x_val] = np.array([p_target, p_other])

    if len(y_do_x_state) < 2:
        details = {
            intervention_node: {
                "score": 0.0,
                "identifiable": True,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("only one intervention value available after conditioning",),
            }
        }
        if return_details:
            return {intervention_node: 0.0}, [], details
        return {intervention_node: 0.0}, []

    # Sort by P(Y=target_state) ascending (same as original)
    y_do_x_state = dict(sorted(y_do_x_state.items(), key=lambda item: item[1][0]))

    # ------------------------------------------------------------------
    # 4. Distance between most extreme interventions
    # ------------------------------------------------------------------
    keys = list(y_do_x_state.keys())
    erca_support = [1.0, 0.0]
    jsd, metric_debug = distribution_distance(
        y_do_x_state[keys[0]],
        y_do_x_state[keys[-1]],
        metric=selected_metric,
        support=erca_support,
        fallback_metric=fallback_metric,
        return_debug=True,
    )

    # ------------------------------------------------------------------
    # 5. Hierarchical clustering over intervention values
    # ------------------------------------------------------------------
    values_arr = np.array(list(y_do_x_state.values()))

    if len(values_arr) < 2:
        details = {
            intervention_node: {
                "score": float(jsd),
                "identifiable": True,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("insufficient support for ERCA clustering",),
                "metric": metric_debug,
            }
        }
        if return_details:
            return {intervention_node: jsd}, [], details
        return {intervention_node: jsd}, []

    pairwise_dist = np.zeros((len(values_arr), len(values_arr)), dtype=float)
    for i in range(len(values_arr)):
        for j in range(i + 1, len(values_arr)):
            pairwise_dist[i, j] = distribution_distance(
                values_arr[i],
                values_arr[j],
                metric=selected_metric,
                support=erca_support,
                fallback_metric=fallback_metric,
            )
            pairwise_dist[j, i] = pairwise_dist[i, j]

    Z_link = sch.linkage(squareform(pairwise_dist, checks=False), method="average")

    def _threshold_for_min_clusters(Z_link: np.ndarray, min_clusters: int) -> float:
        n_samples = Z_link.shape[0] + 1
        step_index = n_samples - min_clusters - 1
        if step_index < 0:
            return np.inf
        return float(Z_link[step_index, 2])

    threshold = _threshold_for_min_clusters(Z_link, min_clusters=2)
    cluster_labels = sch.fcluster(Z_link, threshold, criterion="distance")

    clustered_data = {k: cluster_labels[i] for i, k in enumerate(y_do_x_state)}

    # Find cluster with highest P(Y=target_state)
    best_key = keys[np.argmax([v[0] for v in y_do_x_state.values()])]
    best_cluster = clustered_data[best_key]
    result_cluster = [k for k, c in clustered_data.items() if c == best_cluster]

    # If all X values are in the same cluster → no meaningful split
    if len(result_cluster) == len(y_do_x_state):
        result_cluster = []

    details = {
        intervention_node: {
            "score": float(jsd),
            "identifiable": True,
            "bounds": None,
            "sampled_scores": (),
            "notes": ("query point-identified by CIDP",),
            "metric": metric_debug,
            "best_pair": [keys[0], keys[-1]],
            "cluster_distance_matrix": pairwise_dist if debug_mode else None,
        }
    }
    if debug_mode:
        details[intervention_node]["debug"] = {
            "id_result": id_result,
            "evaluate_matrix": matrix,
            "event_vectors": y_do_x_state,
            "linkage": Z_link,
            "cluster_labels": clustered_data,
            "metric": metric_debug,
        }
    if return_details:
        return {intervention_node: jsd}, result_cluster, details
    return {intervention_node: jsd}, result_cluster


def get_do_explanation_over_state(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_var,
    target_state,
    evidence_nodes={},
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
):
    ##Assert that the target variable is in the graph
    # assert target_var in model.nodes(), f"The target variable {target_var} is not in the graph"
    ##assert that the evidence nodes are in the graph
    # assert all([node in model.nodes() for node in evidence_nodes.keys()]), f"The evidence nodes are not in the graph"
    ##assert that the target variable is not in the evidence nodes
    # assert target_var not in evidence_nodes.keys(), f"The target variable is in the evidence nodes"
    ##assert that the target state is in the target node
    # assert target_state in model.get_cpds(target_var).state_names[target_var]

    active_nodes = get_active_nodes(G, target_var, evidence=list(evidence_nodes.keys()))
    do_vars = {}
    best_explanations = {}
    details_dict = {}
    for node in active_nodes:
        if node in [target_var]:
            continue
        jsd, clustered_data, details = get_node_impact_over_state(
            G.copy(),
            data,
            target_var,
            node,
            target_state,
            evidence_nodes.copy(),
            return_details=True,
            bounds_max_graphs=bounds_max_graphs,
            bounds_exhaustive_limit=bounds_exhaustive_limit,
            bounds_random_seed=bounds_random_seed,
            distance_metric=distance_metric,
            metric_callback=metric_callback,
            fallback_metric=fallback_metric,
            debug_mode=debug_mode,
        )
        do_vars = {**do_vars, **jsd}
        best_explanations[node] = clustered_data
        details_dict[node] = details.get(node, {})

    return (do_vars, best_explanations, details_dict) if return_details else (do_vars, best_explanations)


def get_indirect_impact_over_state(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node,
    intervention_node,
    mediator_node,
    target_state,
    evidences={},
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
    impact_result = get_node_impact_over_state(
        G_new,
        data_new,
        target_node,
        intervention_node_new,
        target_state,
        evidences,
        return_details=return_details,
        bounds_max_graphs=bounds_max_graphs,
        bounds_exhaustive_limit=bounds_exhaustive_limit,
        bounds_random_seed=bounds_random_seed,
        distance_metric=distance_metric,
        metric_callback=metric_callback,
        fallback_metric=fallback_metric,
        debug_mode=debug_mode,
    )
    if return_details:
        scores, cluster, details = impact_result
        remapped_scores = {mediator_node: scores.get(intervention_node_new, np.nan)}
        remapped_details = {mediator_node: details.get(intervention_node_new, {})}
        return remapped_scores, cluster, remapped_details
    scores, cluster = impact_result
    return {mediator_node: scores.get(intervention_node_new, np.nan)}, cluster

def calculate_edges_impact_over_state(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node,
    intervention_node,
    target_state,
    evidences={},
    return_details: bool = False,
    bounds_max_graphs: int = 12,
    bounds_exhaustive_limit: int = 64,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
):
    distances = {}
    details = {}
    for child in get_possible_children(G, intervention_node):
        jsd, clustered_data, child_details = get_indirect_impact_over_state(
            G,
            data,
            target_node,
            intervention_node,
            child,
            target_state,
            evidences.copy(),
            return_details=True,
            bounds_max_graphs=bounds_max_graphs,
            bounds_exhaustive_limit=bounds_exhaustive_limit,
            bounds_random_seed=bounds_random_seed,
            distance_metric=distance_metric,
            metric_callback=metric_callback,
            fallback_metric=fallback_metric,
            debug_mode=debug_mode,
        )
        distances = {**distances, **jsd}
        child_detail = next(iter(child_details.values())) if child_details else {}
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


"""
plot_pag_explanation_state.py  –  PAG causal explanation plot focused on a specific target state.

Replaces plot_do_explanation_over_target_state() (pgmpy) with a version that
accepts a PAGMatrix (pd.DataFrame) and uses IDP/CIDP + get_active_nodes.

Visual is identical to the original:
  - Nodes coloured by Hellinger causal strength
  - Best intervention values shown below each node label
  - Target node shows the focused state
  - Evidence nodes highlighted in orange
  - Colorbars for node and edge causal impact
"""


import copy
import math
import re
from typing import Any, Dict, List, Optional, Tuple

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


# ---------------------------------------------------------------------------
# Main computation helper
# ---------------------------------------------------------------------------


def get_do_explanation_over_state(
    G: pd.DataFrame,
    data: pd.DataFrame,
    target_node: str,
    target_state: Any,
    evidences: Dict[str, Any] = {},
    verbose: bool = False,
    return_details: bool = False,
    bounds_max_graphs: int = 64,
    bounds_exhaustive_limit: int = 512,
    bounds_random_seed: int = 0,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
) -> Tuple[Dict[str, float], Dict[str, List]]:
    """
    Compute causal impact of every active node on P(target_node=target_state).

    Returns
    -------
    hellinger_dict : {node: hellinger_distance}
    best_explanations : {node: list_of_x_values_in_high_impact_cluster}
    """
    candidates = get_active_nodes(
        G,
        target_node,
        evidence=list(evidences.keys()),
    )

    hellinger_dict: Dict[str, float] = {}
    best_explanations: Dict[str, List] = {}
    details_dict: Dict[str, Dict[str, Any]] = {}

    for node in candidates:
        impact, cluster, details = get_node_impact_over_state(
            G=G,
            data=data,
            target_node=target_node,
            intervention_node=node,
            target_state=target_state,
            evidences=evidences,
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
        h_val = impact.get(node, np.nan)
        # Keep NaN — it signals "active path exists but effect not identifiable"
        # The plot will render these nodes in gray
        hellinger_dict[node] = h_val
        best_explanations[node] = cluster if not np.isnan(h_val) else []
        details_dict[node] = details.get(node, {})

    return (hellinger_dict, best_explanations, details_dict) if return_details else (hellinger_dict, best_explanations)


# ---------------------------------------------------------------------------
# Plot formatting helpers
# ---------------------------------------------------------------------------


def _format_explanation_items(items: List[Any]) -> str:
    if not items:
        return "-"
    return ", ".join(str(item) for item in items)


def _format_numeric_token(value: float) -> str:
    return f"{float(value):.2f}".rstrip("0").rstrip(".")


def _coerce_scalar_number(item: Any) -> Optional[float]:
    if isinstance(item, (int, float, np.integer, np.floating)):
        return float(item)
    text = str(item).strip()
    if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        try:
            return float(text)
        except Exception:
            return None
    return None


def _is_interval_like_item(item: Any) -> bool:
    if isinstance(item, pd.Interval):
        return True
    if isinstance(item, (tuple, list)) and len(item) == 2:
        try:
            float(item[0])
            float(item[1])
            return True
        except Exception:
            return False
    text = str(item).strip()
    return bool(re.search(r"[\[\(].*,.*[\]\)]", text))


def _extract_item_bounds(item: Any) -> Optional[Tuple[float, float]]:
    if isinstance(item, pd.Interval):
        return float(item.left), float(item.right)
    if isinstance(item, (tuple, list)) and len(item) == 2:
        try:
            return float(item[0]), float(item[1])
        except Exception:
            return None
    text = str(item)
    numbers = re.findall(r"-?\d+(?:\.\d+)?", text)
    if len(numbers) >= 2:
        try:
            return float(numbers[0]), float(numbers[1])
        except Exception:
            return None
    return None


def _compact_box_items(items: List[Any]) -> str:
    if not items:
        return "-"
    if all(_is_interval_like_item(item) for item in items):
        bounds = [_extract_item_bounds(item) for item in items]
        if all(bound is not None for bound in bounds):
            left = min(bound[0] for bound in bounds if bound is not None)
            right = max(bound[1] for bound in bounds if bound is not None)
            if math.isclose(left, right):
                return _format_numeric_token(left)
            return f"{_format_numeric_token(left)}..{_format_numeric_token(right)}"

    numeric_scalars = [_coerce_scalar_number(item) for item in items]
    if all(value is not None for value in numeric_scalars):
        values = [float(value) for value in numeric_scalars if value is not None]
        unique_values = []
        for value in sorted(values):
            if not any(math.isclose(value, seen) for seen in unique_values):
                unique_values.append(value)
        if not unique_values:
            return "-"
        if len(unique_values) <= 3:
            return ",".join(_format_numeric_token(value) for value in unique_values)
        preview = ",".join(_format_numeric_token(value) for value in unique_values[:2])
        return f"{preview},..."

    compact = [str(item) for item in items[:2]]
    if len(items) > 2:
        compact.append("...")
    return " | ".join(compact)


def _get_nonidentifiable_explanation_lines(bounds: Dict[str, Any]) -> Tuple[str, str]:
    upper_items = bounds.get("upper_best_explanation") or bounds.get("upper_best_pair") or []
    lower_items = bounds.get("lower_best_explanation") or bounds.get("lower_best_pair") or []
    return _compact_box_items(upper_items), _compact_box_items(lower_items)


def _get_erca_table_explanation(
    node: str,
    best_explanations: Dict[str, List],
    node_details: Dict[str, Dict[str, Any]],
    non_identifiable: set[str],
) -> str:
    if node in non_identifiable:
        bounds = (node_details.get(node) or {}).get("bounds") or {}
        upper_text, lower_text = _get_nonidentifiable_explanation_lines(bounds)
        return f"U: {upper_text}\nL: {lower_text}"
    return _format_explanation_items(best_explanations.get(node) or [])


# ---------------------------------------------------------------------------
# Main plot function
# ---------------------------------------------------------------------------
def plot_do_explanation_over_target_state(
    G: pd.DataFrame,
    data: pd.DataFrame,
    target_node: str,
    target_state: Any,
    evidences: Dict[str, Any] = {},
    node_labels: Optional[Dict[str, str]] = None,
    print_table: bool = True,
    best_n: int = 5,
    plot_edge_impact: bool = False,
    show_edge_bounds: bool = False,
    show_edge_visibility: bool = False,
    figsize: Tuple[int, int] = (9, 9),
    verbose: bool = False,
    show_guidance: bool = True,
    distance_metric: DistributionMetric = "auto",
    metric_callback: Optional[Callable[..., float]] = None,
    fallback_metric: str = "hellinger",
    debug_mode: bool = False,
) -> plt.Figure:
    """
    PAG version of plot_do_explanation_over_target_state.

    Parameters
    ----------
    G : pd.DataFrame  (PAGMatrix)
        Causal graph — index == columns == variable names.
    data : pd.DataFrame
        Observational data.
    target_node : str
        Outcome variable Y.
    target_state : any
        The specific value of Y to focus on.
    evidences : dict {node: value}
        Observed evidence nodes and their values.
    node_labels : dict {node: display_name}, optional
        Custom display names for nodes.
    print_table : bool
        Whether to show the ranking table.
    best_n : int
        Number of top nodes in the table.
    plot_edge_impact : bool
        Reserved — not yet implemented for PAGs.
    figsize : tuple
        Figure size in inches.
    verbose : bool
        Print CIDP debug info.
    """
    # --- Assertions ---
    assert target_node in G.columns, f"target_node '{target_node}' not in graph"
    assert all(
        n in G.columns for n in evidences
    ), f"Some evidence nodes not in graph: {set(evidences) - set(G.columns)}"
    assert target_node not in evidences, "target_node cannot be in evidences"
    assert (
        target_state in data[target_node].unique()
    ), f"target_state {target_state!r} not found in data['{target_node}']"

    node_labels = node_labels or {}

    # --- Compute causal impacts ---
    hellinger_dict, best_explanations, node_details = get_do_explanation_over_state(
        G,
        data,
        target_node,
        target_state,
        evidences,
        verbose=verbose,
        return_details=True,
        distance_metric=distance_metric,
        metric_callback=metric_callback,
        fallback_metric=fallback_metric,
        debug_mode=debug_mode,
    )

    # Separate identifiable vs non-identifiable nodes
    # NaN = effect exists but is NOT identifiable from the PAG
    non_identifiable = {
        k
        for k, v in hellinger_dict.items()
        if v is None or (isinstance(v, float) and math.isnan(v))
    }
    # For display: keep NaN nodes in the dict but set to 0 for colormap
    hellinger_display = {
        k: 0.0 if k in non_identifiable else v for k, v in hellinger_dict.items()
    }

    # --- Build networkx graph for layout ---
    nodes = list(G.columns)
    edge_map = classify_edges(G)

    all_edges = (
        edge_map["directed"]
        + edge_map["bidirected"]
        + edge_map["circle_arrow"]
        + edge_map["circle_circle"]
    )
    nx_graph = nx.DiGraph()
    nx_graph.add_nodes_from(nodes)
    nx_graph.add_edges_from(all_edges)

    pos = get_pag_layout(G)

    # --- Display labels ---
    display_labels = {n: node_labels.get(n, n) for n in nodes}
    for n, val in evidences.items():
        if n in display_labels:
            display_labels[n] = f"{display_labels[n]}\n{val}"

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

    # --- Colormaps ---
    node_size = 900
    node_cmap = LinearSegmentedColormap.from_list("causal", ["#F4F1DE", "#81B29A"])
    edge_cmap = LinearSegmentedColormap.from_list("edge", ["#C0C0C0", "#81B29A"])
    norm = mcolors.Normalize(vmin=0, vmax=1)

    # --- Figure layout ---
    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(
        3,
        2,
        height_ratios=[24, 1, 1],
        width_ratios=[4.2, 1.35],
        hspace=0.28,
        wspace=0.08,
    )
    fig.subplots_adjust(left=0.04, right=0.98, top=0.97, bottom=0.18)
    ax = fig.add_subplot(gs[0, 0] if print_table else gs[0, :])
    ax_table = fig.add_subplot(gs[0, 1]) if print_table else None
    if ax_table is not None:
        ax_table.axis("off")

    # ----------------------------------------------------------------
    # Draw nodes
    # ----------------------------------------------------------------
    simplify_temporal_marks = is_temporal_pag(G)
    boxed_nonident_nodes = [
        node
        for node in non_identifiable
        if simplify_temporal_marks and _has_valid_bounds((node_details.get(node) or {}).get("bounds"))
    ]
    temporal_node_box_overrides = {
        node: (
            34.0 if bounds_are_collapsed((node_details.get(node) or {}).get("bounds")) else 38.0,
            46.0 if bounds_are_collapsed((node_details.get(node) or {}).get("bounds")) else 50.0,
        )
        for node in boxed_nonident_nodes
    } if simplify_temporal_marks else None
    temporal_node_span_overrides = {
        node: max(temporal_node_box_overrides[node])
        for node in boxed_nonident_nodes
    } if simplify_temporal_marks else None
    simple_nonident_nodes = [
        node for node in non_identifiable if simplify_temporal_marks and node not in boxed_nonident_nodes
    ]

    # Base layer: all nodes neutral
    base_nodes = [node for node in nodes if node not in non_identifiable]
    nx.draw_networkx_nodes(
        nx_graph,
        pos,
        ax=ax,
        nodelist=base_nodes,
        node_size=node_size,
        node_color="#F4F1DE",
        node_shape="s",
    )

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

    # Causal impact nodes (identifiable — coloured by Hellinger)
    identifiable_nodes = [n for n in hellinger_display if n not in non_identifiable]
    if identifiable_nodes:
        h_values = [hellinger_display[n] for n in identifiable_nodes]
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
            node_color=h_values,
            label="Causal impact",
        )

    # Target node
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

    # Evidence nodes
    if evidences:
        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=list(evidences.keys()),
            node_size=node_size,
            node_color="#E07A5F",
            node_shape="s",
            label="Evidence nodes",
        )

    # ----------------------------------------------------------------
    # Draw edges by type
    # ----------------------------------------------------------------
    fig.canvas.draw()  # needed for get_window_extent in circle helpers
    used_badge_positions: List[Tuple[float, float]] = []
    temporal_score_badge = {"width": 20.0, "height": 14.0, "base_offset": (-10.0, -8.0)}
    temporal_bound_badge = {"width": 28.0, "height": 18.0, "base_offset": (-12.0, -10.0)}
    edge_node_size = node_size
    avoid_disp_positions = [tuple(ax.transData.transform(pos[node])) for node in pos] if simplify_temporal_marks else []

    if plot_edge_impact:
        edge_impact = {}
        edge_details = {}
        candidate_sources = [n for n in hellinger_dict if n != target_node]
        for node in candidate_sources:
            scores, details = calculate_edges_impact_over_state(
                G,
                data,
                target_node,
                node,
                target_state,
                evidences.copy(),
                return_details=True,
            )
            edge_impact[node] = scores
            edge_details[node] = details
    else:
        edge_impact, edge_details = {}, {}

    if edge_map["directed"]:
        for u, v in edge_map["directed"]:
            draw_edge_with_impact(
                ax,
                pos,
                u,
                v,
                "directed",
                "#555555",
                1.8,
                edge_node_size,
                simplify_marks=simplify_temporal_marks,
                node_span_overrides=temporal_node_span_overrides,
                node_box_overrides=temporal_node_box_overrides,
                linestyle=_visibility_linestyle(u, v),
            )
    for u, v in edge_map["bidirected"]:
        draw_edge_with_impact(ax, pos, u, v, "bidirected", "#555555", 1.8, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides)
    for u, v in edge_map["circle_arrow"]:
        draw_edge_with_impact(ax, pos, u, v, "circle_arrow", "#3A86FF", 1.8, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides)
    for u, v in edge_map["circle_circle"]:
        draw_edge_with_impact(ax, pos, u, v, "circle_circle", "#888888", 1.5, edge_node_size, simplify_marks=simplify_temporal_marks, node_span_overrides=temporal_node_span_overrides, node_box_overrides=temporal_node_box_overrides)

    if plot_edge_impact and show_edge_bounds:
        for source, source_scores in edge_impact.items():
            for mediator, score in source_scores.items():
                midpoint = edge_fraction_point(
                    pos,
                    source,
                    mediator,
                    fraction=0.50,
                )
                detail_bounds = (edge_details.get(source, {}).get(mediator) or {}).get("bounds")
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
                            detail_bounds,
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
                            detail_bounds,
                            title="",
                            main_text="",
                            subtext="",
                            width=34.0 if bounds_are_collapsed(detail_bounds) else 40.0,
                            height=22.0 if bounds_are_collapsed(detail_bounds) else 28.0,
                            offset=badge_offset,
                            connector=False,
                            cmap=node_cmap,
                            norm=norm,
                            show_values=True,
                            layout="ul_only",
                        )

    fig.canvas.draw()
    for node in non_identifiable:
        if simplify_temporal_marks:
            bounds = (node_details.get(node) or {}).get("bounds") or {}
            if _has_valid_bounds(bounds):
                upper_text, lower_text = _get_nonidentifiable_explanation_lines(bounds)
                draw_nonidentifiable_node_box(
                    ax,
                    pos[node],
                    node_labels.get(node, node),
                    bounds,
                    width=34.0 if bounds_are_collapsed(bounds) else 38.0,
                    height=46.0 if bounds_are_collapsed(bounds) else 50.0,
                    label_width=18.0,
                    cmap=node_cmap,
                    norm=norm,
                    upper_text=upper_text,
                    lower_text=lower_text,
                    layout="stacked",
                    offset=(0.0, 0.0),
                    connector=False,
                )
            continue
        bounds = (node_details.get(node) or {}).get("bounds") or {}
        upper_text, lower_text = _get_nonidentifiable_explanation_lines(bounds)
        draw_nonidentifiable_node_box(
            ax,
            pos[node],
            node_labels.get(node, node),
            bounds,
            width=56.0 if simplify_temporal_marks else 82.0,
            height=32.0 if simplify_temporal_marks else 66.0,
            label_width=16.0 if simplify_temporal_marks else 26.0,
            cmap=node_cmap,
            norm=norm,
            upper_text=upper_text,
            lower_text=lower_text,
            layout="stacked" if simplify_temporal_marks else "stacked",
            offset=(0.0, 0.0),
            connector=False,
        )

    if simple_nonident_nodes:
        draw_wrapped_networkx_labels(
            ax=ax,
            pos=pos,
            labels={node: display_labels.get(node, node) for node in simple_nonident_nodes},
            max_chars=14,
            base_fontsize=11,
            min_fontsize=6,
            font_weight="bold",
            font_color="black",
            va="center",
        )

    if show_guidance:
        bounds_count = sum(
            1
            for details in node_details.values()
            if (details.get("bounds") or {}).get("upper") is not None
        )
        guidance_lines = build_plot_guidance_lines(
            method_name="ERCA plot",
            data=data,
            target_node=target_node,
            focus_nodes=list(hellinger_dict.keys()),
            evidence=evidences,
            target_state=target_state,
            non_identifiable_count=len(non_identifiable),
            bounds_count=bounds_count,
            uses_event_state=True,
        )
        print("\n".join(guidance_lines))
        if non_identifiable:
            print("Non-identifiable ERCA bounds:")
            for node in sorted(non_identifiable):
                bounds = (node_details.get(node) or {}).get("bounds") or {}
                if bounds.get("lower") is None or bounds.get("upper") is None:
                    continue
                upper_expl = bounds.get("upper_best_explanation") or []
                lower_expl = bounds.get("lower_best_explanation") or []
                upper_pair = bounds.get("upper_best_pair") or []
                lower_pair = bounds.get("lower_best_pair") or []
                print(f"  {node}: [{bounds['lower']:.3f}, {bounds['upper']:.3f}]")
                if upper_expl or lower_expl:
                    print(
                        f"    upper best explanation: {upper_expl if upper_expl else '-'} | "
                        f"lower best explanation: {lower_expl if lower_expl else '-'}"
                    )
                elif upper_pair or lower_pair:
                    print(
                        f"    upper pair: {upper_pair if upper_pair else '-'} | "
                        f"lower pair: {lower_pair if lower_pair else '-'}"
                    )

    # ----------------------------------------------------------------
    # Custom text labels (node name + best intervention values)
    # ----------------------------------------------------------------
    for node in nx_graph.nodes():
        if node in non_identifiable:
            continue
        x_pos, y_pos = pos[node]
        label = display_labels.get(node, node)
        formatted_label, label_fontsize = format_plot_text(
            label,
            max_chars=14,
            base_fontsize=11,
            min_fontsize=6,
        )

        if node == target_node:
            ax.text(
                x_pos,
                y_pos,
                formatted_label,
                fontsize=label_fontsize,
                fontweight="bold",
                color="black",
                ha="center",
                va="bottom",
                zorder=20,
            )
            target_state_text, target_state_font = format_plot_text(
                target_state,
                max_chars=14,
                base_fontsize=8,
                min_fontsize=6,
            )
            ax.text(
                x_pos,
                y_pos - 1.10,
                target_state_text,
                fontsize=target_state_font,
                color="black",
                ha="center",
                va="top",
                zorder=20,
            )

        elif node in best_explanations:
            cluster = best_explanations[node]
            ax.text(
                x_pos,
                y_pos,
                formatted_label,
                fontsize=label_fontsize,
                fontweight="bold",
                color="black",
                ha="center",
                va="bottom",
                zorder=20,
            )
            if cluster:
                cluster_str = ", ".join(str(e) for e in cluster)
                cluster_text, cluster_font = format_plot_text(
                    cluster_str,
                    max_chars=16,
                    base_fontsize=8,
                    min_fontsize=6,
                )
                ax.text(
                    x_pos,
                    y_pos - 1.10,
                    cluster_text,
                    fontsize=cluster_font,
                    color="black",
                    ha="center",
                    va="top",
                    zorder=20,
                )

        else:
            ax.text(
                x_pos,
                y_pos,
                formatted_label,
                fontsize=label_fontsize,
                fontweight="bold",
                color="black",
                ha="center",
                va="center",
                zorder=20,
            )

    apply_layout_margins(ax, pos)

    ax.axis("off")

    # ----------------------------------------------------------------
    # Table of top-n causal nodes
    # ----------------------------------------------------------------
    if print_table:
        best_n_actual = min(best_n, len(hellinger_display))
        best_nodes = sorted(
            hellinger_display,
            key=lambda n: -1.0 if n in non_identifiable else hellinger_display[n],
            reverse=True,
        )[:best_n_actual]
        table_vals = []
        for n in best_nodes:
            if n in non_identifiable:
                bounds = (node_details.get(n) or {}).get("bounds") or {}
                if bounds.get("lower") is not None and bounds.get("upper") is not None:
                    value_text = f"N/I [{bounds['lower']:.2f}, {bounds['upper']:.2f}]"
                else:
                    value_text = "N/I"
            else:
                value_text = f"{hellinger_display[n]:.2f}"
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
                    psci_text = f"{max(identifiable_scores):.2f}"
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
                        psci_text = f"N/I [{best_lower:.2f}, {best_upper:.2f}]"
                    else:
                        psci_text = "-"
                row.append(psci_text)
            table_vals.append(row)
        colors = []
        for n in best_nodes:
            row_colors = [
                "#F4F1DE",
                "#CCCCCC" if n in non_identifiable else node_cmap(hellinger_display[n]),
            ]
            if plot_edge_impact:
                row_colors.append("#F4F1DE")
            colors.append(row_colors)

        table = (ax_table if ax_table is not None else ax).table(
            cellText=table_vals,
            colWidths=[0.34, 0.32, 0.34] if (ax_table is not None and plot_edge_impact) else ([0.48, 0.52] if ax_table is not None else ([0.13, 0.14, 0.15] if plot_edge_impact else [0.15, 0.19])),
            rowLabels=["Node"] * best_n_actual,
            colLabels=["Variable", "ERCA", "PSCI"] if plot_edge_impact else ["Variable", "Causal\nStrength"],
            loc="center" if ax_table is not None else "lower left",
            colColours=["#F4F1DE", "#81B29A", "#DCE8C8"] if plot_edge_impact else ["#F4F1DE", "#81B29A"],
            cellColours=colors,
            rowColours=["#F4F1DE"] * best_n_actual,
        )
        table.set_fontsize(9)
        table.auto_set_font_size(False)
        table.scale(1.0, 1.65 if ax_table is not None else 2.0)
        for (row, col), cell in table.get_celld().items():
            if ax_table is not None:
                if col == -1:
                    cell.set_width(0.20)
                elif col == 0:
                    cell.set_width(0.28 if plot_edge_impact else 0.40)
                elif col == 1:
                    cell.set_width(0.28 if plot_edge_impact else 0.44)
                elif col == 2:
                    cell.set_width(0.30)
            else:
                if col == -1:
                    cell.set_width(0.10)
                elif col == 0:
                    cell.set_width(0.13 if plot_edge_impact else 0.15)
                elif col == 1:
                    cell.set_width(0.14 if plot_edge_impact else 0.19)
                elif col == 2:
                    cell.set_width(0.15)
        style_table_text(
            table,
            base_fontsize=7.5 if ax_table is not None else 8,
            min_fontsize=5,
            default_max_chars=12 if ax_table is not None else 14,
            col_max_chars={-1: 7, 0: 9, 1: 10, 2: 10} if ax_table is not None else {-1: 8, 0: 12, 1: 10, 2: 12},
        )

    # ----------------------------------------------------------------
    # Legend — 2 columns at the bottom of the figure, outside graph area
    # ----------------------------------------------------------------
    legend_handles = [
        mpatches.Patch(color="#6E73A2", label="Target node"),
        mpatches.Patch(color="#E07A5F", label="Evidence nodes"),
        mpatches.Patch(color="#81B29A", label="High causal impact"),
        mpatches.Patch(color="#F4F1DE", label="Low / no impact"),
        mpatches.Patch(color="#AAAAAA", label="Not identifiable"),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#555555",
            linewidth=1.5,
            label=r"$\rightarrow$  directed",
        ),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#E07A5F",
            linewidth=1.5,
            linestyle="--",
            label=r"$\leftrightarrow$  bidirected",
        ),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#3A86FF",
            linewidth=1.5,
            label=r"$\circ\!\rightarrow$  circle-arrow",
        ),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#888888",
            linewidth=1.5,
            linestyle=":",
            label=r"$\circ\!-\!\circ$  circle-circle",
        ),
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

    # ----------------------------------------------------------------
    # Colorbars — side by side in the bottom strip
    # ----------------------------------------------------------------
    sm_node = ScalarMappable(cmap=node_cmap, norm=norm)
    sm_node.set_array([])
    sm_edge = ScalarMappable(cmap=edge_cmap, norm=norm)
    sm_edge.set_array([])

    ax3 = fig.add_subplot(gs[-2, :])
    ax3.axis("off")
    ax4 = fig.add_subplot(gs[-1, :])
    ax4.axis("off")

    cax1 = inset_axes(ax3, width="80%", height="40%", loc="center")
    cbar1 = plt.colorbar(sm_node, cax=cax1, orientation="horizontal")
    cbar1.ax.set_title("Node causal impact", fontsize=11, pad=8)
    cbar1.ax.tick_params(labelsize=9)

    cax2 = inset_axes(ax4, width="80%", height="40%", loc="center")
    cbar2 = plt.colorbar(sm_edge, cax=cax2, orientation="horizontal")
    cbar2.ax.set_title("Edge causal path", fontsize=11, pad=8)
    cbar2.ax.tick_params(labelsize=9)

    plt.tight_layout()
    return fig
