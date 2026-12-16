"""
PAGDoCalculusExplanation package.
"""

from .CIDP import cidp
from .IDP import idp
from .erca import get_erca, plot_erca
from .gci import gci_node, get_gci, plot_gci
from .pag_estimation import (
    estimate_pag_fci,
    estimate_pag_fci_cached,
    estimate_lagged_pag_fci_from_wide,
    estimate_pag_lpcmci,
    estimate_pag_lpcmci_cached,
    estimate_pag_lpcmci_from_wide,
    estimate_pag_lpcmci_from_wide_cached,
    graph_cache_exists,
    lpcmci_graph_to_pagmatrix,
    load_graph_cache,
    make_lagged_dataframe,
    make_lagged_dataframe_from_multiple,
    save_graph_cache,
    wide_panel_to_multiple_time_series,
)
from .pag_matrix_plot import (
    pag_endpoint_symbol_matrix,
    pag_pair_label_matrix,
    plot_pag_adjacency_matrix,
)
from .continuous_explanation import get_continuous_node_impact
from .continuous_explanation_plot import (
    plot_continuous_gci_erca_diagnostics,
    plot_continuous_impact_diagnostic,
)
from .approximate_bounds import (
    get_pag_causal_effect_bounds,
    get_pag_explanation_score_bounds,
    plot_pag_causal_effect_bounds,
    sample_pag_completions,
)
from .do_explanation import (
    do_explanation_node,
    get_do_explanation,
    get_indirect_impact,
    plot_do_explanation,
)
from .do_explanation_over_target_state import (
    get_do_explanation_over_state,
    plot_do_explanation_over_target_state,
)
from .psci import (
    calculate_edges_impact_mode,
    calculate_edges_impact_over_state_mode,
    get_psci,
    get_psci_bounds,
    get_psci_bounds_by_source,
    get_psci_by_source,
    get_psci_confounded,
    get_psci_details,
    get_indirect_impact_mode,
    get_indirect_impact_over_state_mode,
    get_psci_over_state,
    plot_psci,
    get_psci_strict,
)
from .rtca import RTCAMode, get_rtca, score_rtca_parents
from .rtca_plot import plot_rtca
from .temporal_explanation_plot import plot_temporal_erca_table, plot_temporal_gci_table
from .do_explanation_trace import plot_do_explanation_trace
from .probUtils import evaluate, evaluate_matrix
from .probUtilsSafe import diagnose_crash, safe_evaluate_matrix
from .utils import (
    distribution_distance,
    distribution_distance_matrix,
    max_distribution_distance,
    resolve_distribution_metric,
)

__all__ = [
    "cidp",
    "idp",
    "evaluate",
    "evaluate_matrix",
    "diagnose_crash",
    "safe_evaluate_matrix",
    "distribution_distance",
    "distribution_distance_matrix",
    "max_distribution_distance",
    "resolve_distribution_metric",
    "gci_node",
    "get_gci",
    "plot_gci",
    "estimate_pag_fci",
    "estimate_pag_fci_cached",
    "estimate_lagged_pag_fci_from_wide",
    "estimate_pag_lpcmci",
    "estimate_pag_lpcmci_cached",
    "estimate_pag_lpcmci_from_wide",
    "estimate_pag_lpcmci_from_wide_cached",
    "graph_cache_exists",
    "lpcmci_graph_to_pagmatrix",
    "load_graph_cache",
    "make_lagged_dataframe",
    "make_lagged_dataframe_from_multiple",
    "save_graph_cache",
    "wide_panel_to_multiple_time_series",
    "pag_endpoint_symbol_matrix",
    "pag_pair_label_matrix",
    "plot_pag_adjacency_matrix",
    "get_continuous_node_impact",
    "plot_continuous_gci_erca_diagnostics",
    "plot_continuous_impact_diagnostic",
    "get_pag_causal_effect_bounds",
    "get_pag_explanation_score_bounds",
    "plot_pag_causal_effect_bounds",
    "sample_pag_completions",
    "get_psci",
    "plot_psci",
    "get_psci_details",
    "get_psci_by_source",
    "get_indirect_impact_mode",
    "calculate_edges_impact_mode",
    "get_indirect_impact_over_state_mode",
    "calculate_edges_impact_over_state_mode",
    "get_psci_confounded",
    "get_psci_strict",
    "get_psci_bounds",
    "get_psci_bounds_by_source",
    "get_psci_over_state",
    "get_erca",
    "plot_erca",
    "RTCAMode",
    "get_rtca",
    "score_rtca_parents",
    "plot_rtca",
    "plot_temporal_gci_table",
    "plot_temporal_erca_table",
    "do_explanation_node",
    "get_do_explanation",
    "get_indirect_impact",
    "get_do_explanation_over_state",
    "plot_do_explanation",
    "plot_do_explanation_over_target_state",
    "plot_do_explanation_trace",
]
