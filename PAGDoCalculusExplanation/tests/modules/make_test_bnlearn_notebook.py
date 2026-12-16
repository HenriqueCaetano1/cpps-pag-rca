from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(r"C:\Users\rafar\Documents\2026")
TESTS_DIR = ROOT / "PAGDoCalculusExplanation" / "tests"
NOTEBOOK_PATH = ROOT / "test_bnlearn_groundtruth_vs_fci.ipynb"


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
    cells = [
        md_cell(
            "# bnlearn Ground-Truth DAG vs learned FCI PAG\n\n"
            "This notebook is a compact, visual companion for the script `psci_experiments/bnlearn_groundtruth_vs_fci.py`.\n\n"
            "It lets us:\n"
            "- choose `sachs` or `insurance`\n"
            "- build the comparison case\n"
            "- inspect metadata and score tables\n"
            "- render `GCI`, `ERCA`, `PSCI`, `RTCA`, and the PAG matrices"
        ),
        code_cell(
            "import sys\n"
            "from pathlib import Path\n"
            "from IPython.display import Image, display\n"
            "import pandas as pd\n\n"
            "sys.path.insert(0, r'C:\\Users\\rafar\\Documents\\2026')\n\n"
            "from PAGDoCalculusExplanation import plot_gci, plot_erca, plot_psci, plot_rtca, plot_pag_adjacency_matrix\n"
            "from psci_experiments.bnlearn_groundtruth_vs_fci import (\n"
            "    build_benchmark_case,\n"
            "    benchmark_metadata_frame,\n"
            "    score_comparison_frame,\n"
            "    rtca_trace_frame,\n"
            ")\n"
        ),
        code_cell(
            "params = {\n"
            "    'dataset_name': 'sachs',  # or 'insurance'\n"
            "    'sample_size': 1200,\n"
            "    'seed': 7,\n"
            "    'bins': 4,\n"
            "    'fci_alpha': 0.01,\n"
            "    'force_recompute_graph': False,\n"
            "    'output_dir': Path(r'C:\\Users\\rafar\\Documents\\2026\\notebook_outputs\\test_bnlearn_groundtruth_vs_fci'),\n"
            "    'cache_dir': Path(r'C:\\Users\\rafar\\Documents\\2026\\notebook_outputs\\test_bnlearn_groundtruth_vs_fci\\graph_cache'),\n"
            "}\n"
            "params\n"
        ),
        code_cell(
            "params['output_dir'].mkdir(parents=True, exist_ok=True)\n"
            "params['cache_dir'].mkdir(parents=True, exist_ok=True)\n"
            "case = build_benchmark_case(\n"
            "    params['dataset_name'],\n"
            "    sample_size=params['sample_size'],\n"
            "    seed=params['seed'],\n"
            "    bins=params['bins'],\n"
            "    fci_alpha=params['fci_alpha'],\n"
            "    cache_dir=params['cache_dir'],\n"
            "    force_recompute_graph=params['force_recompute_graph'],\n"
            ")\n"
            "metadata_df = benchmark_metadata_frame(case)\n"
            "gci_df = score_comparison_frame(case, 'gci')\n"
            "erca_df = score_comparison_frame(case, 'erca')\n"
            "psci_df = score_comparison_frame(case, 'psci')\n"
            "dag_rtca_df = rtca_trace_frame(case.dag_rtca)\n"
            "fci_rtca_df = rtca_trace_frame(case.fci_rtca)\n"
        ),
        md_cell("## Metadata and selected target/evidence"),
        code_cell(
            "display(metadata_df)\n"
            "display(case.raw_data.head())\n"
            "display(case.discrete_data.head())\n"
            "print('Target:', case.target)\n"
            "print('Evidence:', case.evidence)\n"
            "print('Treatment for PSCI:', case.treatment)\n"
            "print('Target state for ERCA:', case.target_state)\n"
            "print('Source note:', case.source_note)\n"
        ),
        md_cell("## Score comparison tables"),
        code_cell(
            "display(gci_df)\n"
            "display(erca_df)\n"
            "display(psci_df)\n"
            "display(dag_rtca_df)\n"
            "display(fci_rtca_df)\n"
        ),
        md_cell("## Render and save plots"),
        code_cell(
            "figs = {\n"
            "    'dag_gci_plot.png': plot_gci(case.dag_matrix, case.discrete_data, target_node=case.target, evidence_nodes=case.evidence, plot_edge_impact=True, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'fci_gci_plot.png': plot_gci(case.learned_pag, case.discrete_data, target_node=case.target, evidence_nodes=case.evidence, plot_edge_impact=True, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'dag_erca_plot.png': plot_erca(case.dag_matrix, case.discrete_data, target_node=case.target, target_state=case.target_state, evidences=case.evidence, plot_edge_impact=True, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'fci_erca_plot.png': plot_erca(case.learned_pag, case.discrete_data, target_node=case.target, target_state=case.target_state, evidences=case.evidence, plot_edge_impact=True, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'dag_psci_plot.png': plot_psci(case.dag_matrix, case.discrete_data, target_node=case.target, intervention_node=case.treatment, evidences=case.evidence, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'fci_psci_plot.png': plot_psci(case.learned_pag, case.discrete_data, target_node=case.target, intervention_node=case.treatment, evidences=case.evidence, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'dag_rtca_plot.png': plot_rtca(case.dag_matrix, case.discrete_data, target_node=case.target, evidence_nodes=case.evidence, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'fci_rtca_plot.png': plot_rtca(case.learned_pag, case.discrete_data, target_node=case.target, evidence_nodes=case.evidence, show_edge_bounds=True, figsize=(10, 8.5)),\n"
            "    'dag_matrix.png': plot_pag_adjacency_matrix(case.dag_matrix, figsize=(12, 5.6), title='Ground-truth DAG rendered as PAG matrix', target_node=case.target, evidence_nodes=set(case.evidence.keys())),\n"
            "    'fci_matrix.png': plot_pag_adjacency_matrix(case.learned_pag, figsize=(12, 5.6), title='Learned FCI PAG adjacency matrix', target_node=case.target, evidence_nodes=set(case.evidence.keys())),\n"
            "}\n"
            "for filename, fig in figs.items():\n"
            "    fig.savefig(params['output_dir'] / filename, dpi=180, bbox_inches='tight')\n"
            "print('Saved plots to', params['output_dir'])\n"
        ),
        code_cell(
            "for name in ['dag_gci_plot.png','fci_gci_plot.png','dag_erca_plot.png','fci_erca_plot.png','dag_psci_plot.png','fci_psci_plot.png','dag_rtca_plot.png','fci_rtca_plot.png','dag_matrix.png','fci_matrix.png']:\n"
            "    display(Image(filename=str(params['output_dir'] / name)))\n"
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
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
