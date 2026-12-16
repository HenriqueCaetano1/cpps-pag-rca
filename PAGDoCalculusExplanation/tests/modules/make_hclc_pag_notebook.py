from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = ROOT / "test_hclc_pag_latent_consistency.ipynb"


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
            "# HCLC latent-DAG vs observed PAG consistency\n\n"
            "This notebook builds a small categorical latent-confounding example, writes it in the `HCLC-V` input format,\n"
            "runs the latent-structure search, projects the learned latent DAG back to an observed MAG/PAG, and compares\n"
            "`GCI` / `ERCA` scores on the same observed data.\n\n"
            "The main claim we want to stress-test is:\n"
            "> if the latent DAG learned by HCLC is compatible with the same observed PAG/MAG, the explainability on observed nodes should be close, up to finite-sample and optimization noise.\n"
        ),
        code_cell(
            "import importlib\n"
            "from pathlib import Path\n"
            "from IPython.display import Image, display, Markdown\n"
            "import pandas as pd\n"
            "import subprocess\n"
            "from PAGDoCalculusExplanation import plot_gci, plot_erca, plot_psci\n"
            "\n"
            "import psci_experiments.hclc_pag_latent_consistency as hclc_mod\n"
            "importlib.reload(hclc_mod)\n"
            "from psci_experiments.hclc_pag_latent_consistency import (\n"
            "    HCLC_DIRECT_SCRIPT,\n"
            "    HCLC_ROOT,\n"
            "    TMP_OUTPUT_ROOT,\n"
            "    draw_latent_dag,\n"
            "    draw_mag_completion_grid,\n"
            "    find_rscript_executable,\n"
            "    list_available_existing_hclc_cases,\n"
            "    load_existing_hclc_case,\n"
            "    make_hclc_runner_script,\n"
            "    make_sampling_pag_variant,\n"
            "    make_simple_latent_mag_data,\n"
            "    plot_sampled_score_convergence,\n"
            "    run_latent_consistency_experiment,\n"
            "    sample_node_scores_over_mag_completions,\n"
            ")\n"
        ),
        code_cell(
            "RUN_HCLC = True\n"
            "CASE_MODE = 'existing'  # 'existing' or 'synthetic'\n"
            "EXISTING_CASE = 'property_ppv'\n"
            "N = 1500\n"
            "SEED = 7\n"
            "SET_NAME = 'codex_latentmag'\n"
            "LATENT_NAME = 'Y'\n"
            "ALGO = 'FCI'\n"
            "TARGET_NODE = None\n"
            "TARGET_STATE = None\n"
            "INTERVENTION_NODE = None\n"
            "TIMEOUT_S = 600\n"
            "SAMPLE_MAGS = 96\n"
            "PLOT_SAMPLE_MAGS = 6\n"
            "USE_DIRECT_R = True\n"
            "OUTPUT_DIR = TMP_OUTPUT_ROOT / 'hclc_pag_latent_consistency'\n"
        ),
        md_cell("## 0. Quick environment check"),
        code_cell(
            "rscript = find_rscript_executable()\n"
            "checks = [\n"
            "    [str(rscript), '--vanilla', '-e', \"cat('pcalg=', requireNamespace('pcalg', quietly=TRUE), '\\n'); cat('Rgraphviz=', requireNamespace('Rgraphviz', quietly=TRUE), '\\n'); cat('RBGL=', requireNamespace('RBGL', quietly=TRUE), '\\n'); cat('dagitty=', requireNamespace('dagitty', quietly=TRUE), '\\n'); cat('rJava=', requireNamespace('rJava', quietly=TRUE), '\\n'); cat('RWeka=', requireNamespace('RWeka', quietly=TRUE), '\\n')\"],\n"
            "]\n"
            "for cmd in checks:\n"
            "    result = subprocess.run(cmd, capture_output=True, text=True)\n"
            "    print('$', ' '.join(cmd))\n"
            "    print(result.stdout)\n"
            "    if result.stderr.strip():\n"
            "        print('stderr:', result.stderr)\n"
            "print('Resolved Rscript:', rscript)\n"
            "print('HCLC direct mode:', USE_DIRECT_R)\n"
            "print('HCLC direct script:', HCLC_DIRECT_SCRIPT)\n"
            "print('HCLC root:', HCLC_ROOT)\n"
            "display(list_available_existing_hclc_cases())\n"
        ),
        md_cell("## 1. Synthetic latent-confounding example"),
        code_cell(
            "observed_pag, observed_data, full_latent_data, latent_dag = make_simple_latent_mag_data(n=N, seed=SEED)\n"
            "sampling_pag = make_sampling_pag_variant(observed_pag, style='oo')\n"
            "display(observed_data.head())\n"
            "display(full_latent_data.head())\n"
            "latent_png = OUTPUT_DIR / 'groundtruth_latent_dag_preview.png'\n"
            "draw_latent_dag(latent_dag, latent_png)\n"
            "display(Image(filename=str(latent_png)))\n"
        ),
        md_cell("## 1c. Load an existing HCLC case (optional, recommended)"),
        code_cell(
            "existing_artifacts = None\n"
            "if CASE_MODE == 'existing':\n"
            "    existing_artifacts = load_existing_hclc_case(\n"
            "        EXISTING_CASE,\n"
            "        output_dir=OUTPUT_DIR / f'existing_{EXISTING_CASE}',\n"
            "        target_node=TARGET_NODE,\n"
            "        intervention_node=INTERVENTION_NODE,\n"
            "        target_state=TARGET_STATE,\n"
            "    )\n"
            "    display(Markdown(f\"**Loaded existing case:** `{EXISTING_CASE}`\"))\n"
            "    display(existing_artifacts.observed_data.head())\n"
            "    print('Columns:', list(existing_artifacts.observed_data.columns))\n"
            "    print('Output dir:', existing_artifacts.output_dir)\n"
        ),
        md_cell("## 1b. Observed PAG explanation plots (Python side only)"),
        code_cell(
            "OUTPUT_DIR.mkdir(parents=True, exist_ok=True)\n"
            "plot_pag = existing_artifacts.observed_pag if existing_artifacts is not None else observed_pag\n"
            "plot_data = existing_artifacts.observed_data if existing_artifacts is not None else observed_data\n"
            "plot_target = TARGET_NODE or ('Y' if existing_artifacts is None else existing_artifacts.target_node)\n"
            "plot_intervention = INTERVENTION_NODE or ('X' if existing_artifacts is None else existing_artifacts.intervention_node)\n"
            "plot_state = TARGET_STATE or ('1' if existing_artifacts is None else existing_artifacts.target_state)\n"
            "local_gci = plot_gci(plot_pag, plot_data, target_node=plot_target, show_guidance=False)\n"
            "local_gci_path = OUTPUT_DIR / 'local_observed_pag_gci.png'\n"
            "local_gci.savefig(local_gci_path, dpi=160, bbox_inches='tight')\n"
            "local_erca = plot_erca(plot_pag, plot_data, target_node=plot_target, target_state=plot_state, show_guidance=False)\n"
            "local_erca_path = OUTPUT_DIR / 'local_observed_pag_erca.png'\n"
            "local_erca.savefig(local_erca_path, dpi=160, bbox_inches='tight')\n"
            "local_psci = plot_psci(plot_pag, plot_data, target_node=plot_target, intervention_node=plot_intervention, score_type='gci', target_state=plot_state, show_guidance=False, show_edge_bounds=True)\n"
            "local_psci_path = OUTPUT_DIR / 'local_observed_pag_psci.png'\n"
            "local_psci.savefig(local_psci_path, dpi=160, bbox_inches='tight')\n"
            "display(Image(filename=str(local_gci_path)))\n"
            "display(Image(filename=str(local_erca_path)))\n"
            "display(Image(filename=str(local_psci_path)))\n"
        ),
        md_cell("## 2. Run HCLC-V and compare against the observed PAG"),
        code_cell(
            "artifacts = None\n"
            "try:\n"
            "    if CASE_MODE == 'synthetic':\n"
            "        artifacts = run_latent_consistency_experiment(\n"
            "            n=N,\n"
            "            seed=SEED,\n"
            "            set_name=SET_NAME,\n"
            "            latent_name=LATENT_NAME,\n"
            "            algo=ALGO,\n"
            "            target_node=TARGET_NODE or 'Y',\n"
            "            target_state=TARGET_STATE or '1',\n"
            "            intervention_node=INTERVENTION_NODE or 'X',\n"
            "            output_dir=OUTPUT_DIR,\n"
            "            run_hclc=RUN_HCLC,\n"
            "            timeout_s=TIMEOUT_S,\n"
            "            use_direct_r=USE_DIRECT_R,\n"
            "        )\n"
            "    else:\n"
            "        artifacts = existing_artifacts\n"
            "    artifacts.output_dir\n"
            "except Exception as exc:\n"
            "    print('HCLC run failed:')\n"
            "    print(exc)\n"
            "    print('\\nThe notebook still lets us inspect the synthetic PAG and any partial output files that were generated.')\n"
        ),
        md_cell("## 2b. Inspect partial files even if the full run fails"),
        code_cell(
            "if OUTPUT_DIR.exists():\n"
            "    files = sorted(p.name for p in OUTPUT_DIR.iterdir())\n"
            "    display(pd.DataFrame({'files': files}))\n"
            "else:\n"
            "    print('No output directory yet.')\n"
        ),
        md_cell("## 2c. MAG completion sampling on the observed PAG"),
        code_cell(
            "sample_graph = (make_sampling_pag_variant(existing_artifacts.observed_pag, style='oo') if existing_artifacts is not None else sampling_pag)\n"
            "sample_data = existing_artifacts.observed_data if existing_artifacts is not None else observed_data\n"
            "sample_focus = INTERVENTION_NODE or (existing_artifacts.intervention_node if existing_artifacts is not None else 'X')\n"
            "sample_target = TARGET_NODE or (existing_artifacts.target_node if existing_artifacts is not None else 'Y')\n"
            "sample_state = TARGET_STATE or (existing_artifacts.target_state if existing_artifacts is not None else '1')\n"
            "sample_df, sampled_completions, sample_meta = sample_node_scores_over_mag_completions(\n"
            "    sample_graph,\n"
            "    sample_data,\n"
            "    focus_node=sample_focus,\n"
            "    target_node=sample_target,\n"
            "    target_state=sample_state,\n"
            "    score_type='gci',\n"
            "    max_graphs=SAMPLE_MAGS,\n"
            "    random_seed=SEED,\n"
            ")\n"
            "display(sample_df.head(12))\n"
            "print(sample_meta)\n"
            "conv_path = OUTPUT_DIR / 'sampled_mag_gci_convergence.png'\n"
            "grid_path = OUTPUT_DIR / 'sampled_mag_grid.png'\n"
            "plot_sampled_score_convergence(sample_df, conv_path, title='Ambiguous PAG: MAG-sampled GCI convergence')\n"
            "draw_mag_completion_grid(sampled_completions, grid_path, max_plots=PLOT_SAMPLE_MAGS)\n"
            "display(Image(filename=str(conv_path)))\n"
            "display(Image(filename=str(grid_path)))\n"
        ),
        md_cell("## 3. Learned latent DAG from HCLC"),
        code_cell(
            "if artifacts is not None:\n"
            "    display(Image(filename=str(artifacts.output_dir / 'hclc_bestdag.png')))\n"
            "    display(Image(filename=str(artifacts.output_dir / 'hclc_bestdag_gci_scores.png')))\n"
            "    display(Image(filename=str(artifacts.output_dir / 'hclc_bestdag_erca_scores.png')))\n"
            "    print('bestdag csv:', artifacts.bestdag_csv_path)\n"
            "    print('xdsl:', artifacts.xdsl_path)\n"
        ),
        md_cell("## 4. Explanation comparison tables"),
        code_cell(
            "if artifacts is not None:\n"
            "    display(artifacts.pag_summary_df)\n"
            "    display(artifacts.hclc_summary_df)\n"
            "    display(artifacts.comparison_df)\n"
        ),
        md_cell("## 5. GCI plots"),
        code_cell(
            "if artifacts is not None:\n"
            "    display(Image(filename=str(artifacts.output_dir / 'observed_pag_gci.png')))\n"
            "    display(Image(filename=str(artifacts.output_dir / 'projected_mag_gci.png')))\n"
        ),
        md_cell("## 6. ERCA plots"),
        code_cell(
            "if artifacts is not None:\n"
            "    display(Image(filename=str(artifacts.output_dir / 'observed_pag_erca.png')))\n"
            "    display(Image(filename=str(artifacts.output_dir / 'projected_mag_erca.png')))\n"
        ),
        md_cell("## 7. PSCI plots"),
        code_cell(
            "if artifacts is not None:\n"
            "    display(Image(filename=str(artifacts.output_dir / 'observed_pag_psci.png')))\n"
            "    display(Image(filename=str(artifacts.output_dir / 'projected_mag_psci.png')))\n"
        ),
        md_cell(
            "## 8. Reading the result\n\n"
            "- If `GCI` / `ERCA` scores are close, that supports the claim that the HCLC latent DAG and the observed PAG encode the same observed explainability story.\n"
            "- The MAG-sampling plots help check whether the observed PAG score is stable across compatible MAG completions, and whether the sampled structures look reasonable.\n"
            "- If a node is non-identifiable in the PAG but point-identifiable after projecting the learned latent DAG, the comparison is still useful, but it should be interpreted as *one compatible latent completion* rather than a contradiction.\n"
            "- If HCLC introduces a bow in the latent projection, the helper script will note that in `projection_meta.json`; those cases deserve extra care.\n"
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.x",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    NOTEBOOK_PATH.write_text(json.dumps(build_notebook(), indent=2), encoding="utf-8")
    print(f"Wrote {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
