from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(r"C:\Users\rafar\Documents\2026")
TESTS_DIR = ROOT / "PAGDoCalculusExplanation" / "tests"


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def build_notebook() -> dict:
    out_dir = ROOT / "notebook_outputs" / "pag_ellucidative_example"
    cells = [
        md_cell(
            "# Step-by-step GCI and ERCA on a simple PAG / MAG\n\n"
            "This notebook is a didactic continuous-data version of the older elucidative example. "
            "The idea is to expose the whole pipeline in small steps:\n\n"
            "1. define a small PAG or DAG/MAG-like graph\n"
            "2. generate synthetic continuous data\n"
            "3. choose the target interval for ERCA\n"
            "4. run the continuous GCI / ERCA scoring layer\n"
            "5. inspect selected intervention intervals and resulting target distributions\n"
            "6. compare optimization methods (`grid`, `coarse_to_fine`, `cmaes`)\n\n"
            "The continuous layer here is distribution-based: it compares induced target distributions under intervention regions. "
            "It is not fitting a full continuous SEM of the form `Y := f(X, U)`."
        ),
        md_cell(
            "## Practical note\n\n"
            "- If `graph_kind='pag'`, we use a simple ambiguous structure with `X o-o M`, `M -> Y`, and `X -> Y`.\n"
            "- If `graph_kind='dag'`, we use the fully directed version `X -> M -> Y` and `X -> Y`.\n"
            "- To really test `coarse_to_fine` and `cmaes`, use `intervention_search='window_search'`.\n"
            "- If you use `intervention_search='bin_pairs'`, the current implementation collapses `coarse_to_fine` to a grid search."
        ),
        code_cell(
            "import os\n"
            "import sys\n"
            "from pathlib import Path\n\n"
            "sys.path.insert(0, r\"C:\\Users\\rafar\\Documents\\2026\")\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "from IPython.display import display\n\n"
            "from PAGDoCalculusExplanation import (\n"
            "    plot_erca,\n"
            "    plot_gci,\n"
            "    plot_psci,\n"
            "    get_continuous_node_impact,\n"
            "    plot_continuous_gci_erca_diagnostics,\n"
            "    plot_continuous_impact_diagnostic,\n"
            "    plot_pag_adjacency_matrix,\n"
            ")\n"
            "from PAGDoCalculusExplanation.PAGUtils import ARROW, CIRCLE, NONE, TAIL\n"
        ),
        code_cell(
            "FAST_NOTEBOOK_TEST = os.environ.get('PAG_NOTEBOOK_TEST_FAST', '0') == '1'\n\n"
            "params = {\n"
            "    'graph_kind': 'latent_mag',   # latent_mag | pag_oo | dag\n"
            "    'sample_size': 250 if FAST_NOTEBOOK_TEST else 600,\n"
            "    'seed': 7,\n"
            "    'bins': 5,\n"
            "    'strategy': 'quantile',\n"
            "    'min_bin_size': 20,\n"
            "    'intervention_search': 'window_search',\n"
            "    'max_window_bins': 2,\n"
            "    'optimization_method': 'grid',  # grid | coarse_to_fine | cmaes\n"
            "    'score_estimator': 'wasserstein_distance',\n"
            "    'require_identifiable': False,\n"
            "    'compare_methods': ['grid', 'coarse_to_fine', 'cmaes'],\n"
            "    'erca_interval_quantiles': (0.75, 0.90),\n"
            "    'refine_levels': 2,\n"
            "    'refine_factor': 3,\n"
            "    'cma_sigma': 0.16,\n"
            "    'cma_max_evals': 20 if FAST_NOTEBOOK_TEST else 45,\n"
            "    'output_dir': Path(r\"C:\\Users\\rafar\\Documents\\2026\\notebook_outputs\\pag_ellucidative_example\"),\n"
            "}\n"
            "params\n"
        ),
        code_cell(
            "def discretize_for_graph_plots(df: pd.DataFrame, bins: int = 4) -> pd.DataFrame:\n"
            "    out = pd.DataFrame(index=df.index)\n"
            "    for col in df.columns:\n"
            "        series = df[col]\n"
            "        if pd.api.types.is_numeric_dtype(series):\n"
            "            out[col] = pd.qcut(series, q=min(bins, max(2, series.nunique())), duplicates='drop').astype(str)\n"
            "        else:\n"
            "            out[col] = series.astype(str)\n"
            "    return out\n\n"
            "def build_graph(kind: str = 'latent_mag'):\n"
            "    G = pd.DataFrame(NONE, index=['X', 'M', 'Y'], columns=['X', 'M', 'Y'], dtype=int)\n"
            "    if kind == 'pag_oo':\n"
            "        G.loc['X', 'M'] = CIRCLE\n"
            "        G.loc['M', 'X'] = CIRCLE\n"
            "    elif kind == 'latent_mag':\n"
            "        G.loc['X', 'M'] = ARROW\n"
            "        G.loc['M', 'X'] = ARROW\n"
            "    else:\n"
            "        G.loc['X', 'M'] = ARROW\n"
            "        G.loc['M', 'X'] = TAIL\n"
            "        G.attrs['dag_mode'] = True\n"
            "    G.loc['M', 'Y'] = ARROW\n"
            "    G.loc['Y', 'M'] = TAIL\n"
            "    G.loc['X', 'Y'] = ARROW\n"
            "    G.loc['Y', 'X'] = TAIL\n"
            "    return G\n\n"
            "def build_data(kind: str = 'latent_mag', n: int = 1800, seed: int = 7):\n"
            "    rng = np.random.default_rng(seed)\n"
            "    if kind == 'latent_mag':\n"
            "        U = rng.normal(0.0, 1.0, size=n)\n"
            "        X = 0.85 * U + rng.normal(0.0, 0.55, size=n)\n"
            "        M = 0.70 * U + 0.35 * np.sin(1.2 * X) + rng.normal(0.0, 0.40, size=n)\n"
            "        Y = 1.05 * M + 0.28 * X + rng.normal(0.0, 0.45, size=n)\n"
            "        full = pd.DataFrame({'U': U, 'X': X, 'M': M, 'Y': Y})\n"
            "        observed = full[['X', 'M', 'Y']].copy()\n"
            "        return full, observed\n"
            "    X = rng.normal(0.0, 1.0, size=n)\n"
            "    M = 0.75 * np.sin(1.4 * X) + 0.30 * X + rng.normal(0.0, 0.35, size=n)\n"
            "    Y = 1.10 * M + 0.35 * np.cos(2.0 * X) + 0.18 * (X ** 2) + rng.normal(0.0, 0.45, size=n)\n"
            "    observed = pd.DataFrame({'X': X, 'M': M, 'Y': Y})\n"
            "    return observed.copy(), observed\n\n"
            "params['output_dir'].mkdir(parents=True, exist_ok=True)\n"
            "G = build_graph(params['graph_kind'])\n"
            "full_data, data = build_data(params['graph_kind'], params['sample_size'], params['seed'])\n"
            "graph_data = discretize_for_graph_plots(data, bins=4)\n"
            "target_interval = tuple(data['Y'].quantile(list(params['erca_interval_quantiles'])).tolist())\n"
            "target_interval\n"
        ),
        code_cell(
            "if params['graph_kind'] == 'latent_mag':\n"
            "    display(full_data.head())\n"
            "    print('Observed graph uses only X, M, Y. U is latent and is not passed to the explanation methods.')\n"
            "display(data.head())\n"
            "display(data.describe().T)\n"
            "matrix_fig = plot_pag_adjacency_matrix(G, figsize=(8, 4.6), title=f\"Example {params['graph_kind'].upper()} / PAG structure\")\n"
            "matrix_fig\n"
        ),
        code_cell(
            "common = {\n"
            "    'bins': params['bins'],\n"
            "    'strategy': params['strategy'],\n"
            "    'min_bin_size': params['min_bin_size'],\n"
            "    'intervention_search': params['intervention_search'],\n"
            "    'max_window_bins': params['max_window_bins'],\n"
            "    'optimization_method': params['optimization_method'],\n"
            "    'refine_levels': params['refine_levels'],\n"
            "    'refine_factor': params['refine_factor'],\n"
            "    'cma_sigma': params['cma_sigma'],\n"
            "    'cma_max_evals': params['cma_max_evals'],\n"
            "    'score_estimator': params['score_estimator'],\n"
            "    'random_seed': params['seed'],\n"
            "    'require_identifiable': params['require_identifiable'],\n"
            "    'debug_mode': True,\n"
            "}\n\n"
            "gci_result = get_continuous_node_impact(\n"
            "    G,\n"
            "    data,\n"
            "    target_node='Y',\n"
            "    intervention_node='X',\n"
            "    score_type='gci',\n"
            "    **common,\n"
            ")\n\n"
            "erca_result = get_continuous_node_impact(\n"
            "    G,\n"
            "    data,\n"
            "    target_node='Y',\n"
            "    intervention_node='X',\n"
            "    score_type='erca',\n"
            "    target_interval=target_interval,\n"
            "    **common,\n"
            ")\n\n"
            "summary_df = pd.DataFrame([\n"
            "    {\n"
            "        'method': 'GCI',\n"
            "        'score': gci_result.score,\n"
            "        'objective_value': gci_result.objective_value,\n"
            "        'best_pair_values': str(gci_result.best_pair_values),\n"
            "        'best_pair_intervals': str(gci_result.best_pair_intervals),\n"
            "        'optimization_method': gci_result.optimization_method,\n"
            "        'metric_name': gci_result.metric_name,\n"
            "        'note': gci_result.note,\n"
            "    },\n"
            "    {\n"
            "        'method': 'ERCA',\n"
            "        'score': erca_result.score,\n"
            "        'objective_value': erca_result.objective_value,\n"
            "        'best_pair_values': str(erca_result.best_pair_values),\n"
            "        'best_pair_intervals': str(erca_result.best_pair_intervals),\n"
            "        'optimization_method': erca_result.optimization_method,\n"
            "        'metric_name': erca_result.metric_name,\n"
            "        'note': erca_result.note,\n"
            "    },\n"
            "])\n"
            "display(summary_df)\n"
        ),
        code_cell(
            "diag_fig = plot_continuous_gci_erca_diagnostics(\n"
            "    data,\n"
            "    intervention_node='X',\n"
            "    target_node='Y',\n"
            "    gci_result=gci_result,\n"
            "    erca_result=erca_result,\n"
            "    output_path=params['output_dir'] / 'pag_ellucidative_gci_erca.png',\n"
            ")\n"
            "diag_fig\n"
        ),
        code_cell(
            "single_gci_fig = plot_continuous_impact_diagnostic(\n"
            "    data,\n"
            "    intervention_node='X',\n"
            "    target_node='Y',\n"
            "    result=gci_result,\n"
            "    title='GCI: max distance between induced target distributions',\n"
            "    output_path=params['output_dir'] / 'pag_ellucidative_gci_only.png',\n"
            ")\n"
            "single_erca_fig = plot_continuous_impact_diagnostic(\n"
            "    data,\n"
            "    intervention_node='X',\n"
            "    target_node='Y',\n"
            "    result=erca_result,\n"
            "    title='ERCA: max contrast in target-interval mass',\n"
            "    output_path=params['output_dir'] / 'pag_ellucidative_erca_only.png',\n"
            ")\n"
            "single_gci_fig\n"
        ),
        code_cell(
            "discrete_target_state = graph_data['Y'].mode(dropna=False).iloc[0]\n"
            "gci_graph_fig = plot_gci(\n"
            "    G,\n"
            "    graph_data,\n"
            "    target_node='Y',\n"
            "    evidence_nodes={},\n"
            "    plot_edge_impact=True,\n"
            "    show_edge_bounds=True,\n"
            "    figsize=(10, 8.5),\n"
            ")\n"
            "erca_graph_fig = plot_erca(\n"
            "    G,\n"
            "    graph_data,\n"
            "    target_node='Y',\n"
            "    target_state=discrete_target_state,\n"
            "    evidences={},\n"
            "    plot_edge_impact=True,\n"
            "    show_edge_bounds=True,\n"
            "    figsize=(10, 8.5),\n"
            ")\n"
            "psci_graph_fig = plot_psci(\n"
            "    G,\n"
            "    graph_data,\n"
            "    target_node='Y',\n"
            "    intervention_node='X',\n"
            "    evidences={},\n"
            "    show_edge_bounds=True,\n"
            "    figsize=(10, 8.5),\n"
            ")\n"
            "gci_graph_fig.savefig(params['output_dir'] / 'pag_ellucidative_graph_gci.png', dpi=180, bbox_inches='tight')\n"
            "erca_graph_fig.savefig(params['output_dir'] / 'pag_ellucidative_graph_erca.png', dpi=180, bbox_inches='tight')\n"
            "psci_graph_fig.savefig(params['output_dir'] / 'pag_ellucidative_graph_psci.png', dpi=180, bbox_inches='tight')\n"
            "gci_graph_fig\n"
        ),
        code_cell(
            "search_rows = []\n"
            "for method in params['compare_methods']:\n"
            "    try:\n"
            "        method_common = dict(common)\n"
            "        method_common['optimization_method'] = method\n"
            "        gci_cmp = get_continuous_node_impact(\n"
            "            G,\n"
            "            data,\n"
            "            target_node='Y',\n"
            "            intervention_node='X',\n"
            "            score_type='gci',\n"
            "            **method_common,\n"
            "        )\n"
            "        erca_cmp = get_continuous_node_impact(\n"
            "            G,\n"
            "            data,\n"
            "            target_node='Y',\n"
            "            intervention_node='X',\n"
            "            score_type='erca',\n"
            "            target_interval=target_interval,\n"
            "            **method_common,\n"
            "        )\n"
            "        search_rows.append({\n"
            "            'optimization_method': method,\n"
            "            'gci_score': gci_cmp.score,\n"
            "            'gci_pair_values': str(gci_cmp.best_pair_values),\n"
            "            'gci_pair_intervals': str(gci_cmp.best_pair_intervals),\n"
            "            'erca_score': erca_cmp.score,\n"
            "            'erca_pair_values': str(erca_cmp.best_pair_values),\n"
            "            'erca_pair_intervals': str(erca_cmp.best_pair_intervals),\n"
            "            'erca_note': erca_cmp.note,\n"
            "        })\n"
            "    except Exception as exc:\n"
            "        search_rows.append({\n"
            "            'optimization_method': method,\n"
            "            'gci_score': np.nan,\n"
            "            'gci_pair_values': '',\n"
            "            'gci_pair_intervals': '',\n"
            "            'erca_score': np.nan,\n"
            "            'erca_pair_values': '',\n"
            "            'erca_pair_intervals': '',\n"
            "            'erca_note': f'{type(exc).__name__}: {exc}',\n"
            "        })\n"
            "search_df = pd.DataFrame(search_rows)\n"
            "display(search_df)\n"
            "search_df.to_csv(params['output_dir'] / 'optimization_comparison.csv', index=False)\n"
        ),
        md_cell(
            "## Reading the plots\n\n"
            "For continuous `GCI`, the selected intervention windows are those that maximize a distance between the two induced target distributions.\n\n"
            "For continuous `ERCA`, the selected intervention windows maximize contrast in the **probability mass inside the chosen target interval**. "
            "So a low-mass curve may still look dense overall if that density lies mostly outside the region of interest."
        ),
        code_cell(
            "display(gci_graph_fig)\n"
            "display(erca_graph_fig)\n"
            "display(psci_graph_fig)\n"
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook()
    path = ROOT / "test_pag_explaianility_ellucidative_example.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
