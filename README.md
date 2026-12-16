# Causal Cyber-Physical Power Distribution Systems Failure Location Under Partial Observability

*Official implementation for the manuscript under review for **IEEE Transactions on Smart Grid**.*

This repository contains the reproducible code for causal distribution line fault localization and single-crew field restoration in Cyber-Physical Power Systems (CPPSs) under cross-layer cascading failures, scarce failure data, and twofold partial observability.

---

## Repository Structure

```text
.
├── run_experiments.py              # CLI orchestrator for paired Monte Carlo experiments
├── main_results.ipynb              # Notebook to generate all figures and tables locally
├── requirements.txt                # Python dependencies
├── data/
│   └── net_sp_complete_big.json    # Synthetic São Paulo distribution grid
├── src/
│   ├── cpps.py                     # Coupled power-cyber cascading failure simulator
│   ├── pag_rca.py                  # Offline PAG discovery and online causal outlier scoring
│   ├── baselines.py                # GAN-Anomaly and Conditional-Gaussian baselines
│   ├── repair_routing.py           # BFS zonal partition and single-crew routing
│   └── smooth.py                   # Optional CausalRCA (DoWhy-GCM) comparator
└── PAGDoCalculusExplanation/       # CIDP/IDP identification and PAG bounds routines
```

> **Copyright Note:** Pre-computed results, manuscript figures, and LaTeX tables are excluded from this repository to comply with IEEE copyright policy. All figures and tables can be generated locally using the steps below.

---

## Installation

Python 3.10 or newer is recommended.

```bash
# Optional: create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install required packages
pip install -r requirements.txt

# Optional: required only if running with --include-dowhy
pip install dowhy
```

---

## Generating Experimental Results

All experiments are run via `run_experiments.py`, which pairs random seeds, D-PMU placements, and cascading failure realizations across `PAG-RCA` and all active baselines. Results are saved to `results/<system>/<profile>/<study>/`.

### 1. Quick Verification (Smoke Test)

```bash
python run_experiments.py --system ieee33 --profile smoke --studies main
```

### 2. Reproducing the Paper Studies ($n = 50$ Replications)

```bash
# Core sensitivity sweeps (IEEE 33-bus and São Paulo grid)
python run_experiments.py --system ieee33 --profile paper --replications 50 --studies pmu noise hops normal_samples --include-dowhy
python run_experiments.py --system sp --profile paper --replications 50 --studies pmu noise hops normal_samples --include-dowhy

# Ablation, imputation, variable-set, and hyperparameter studies
python run_experiments.py --system ieee33 --profile paper --replications 50 --studies ablation imputation variable_set k_bins fci_alpha tau_th coupling sampling_instant cyber_attack sanity_check
```

To run all available studies sequentially on a network, pass `--studies all`.

### 3. Main CLI Options

| Flag | Options / Default | Description |
| :--- | :--- | :--- |
| `--system` | `ieee14`, `ieee33`, `sp` (default: `ieee14`) | Benchmark distribution network. |
| `--profile` | `smoke`, `draft`, `paper` (default: `smoke`) | Preset replication and sample counts (`smoke`: 1, `draft`: 5, `paper`: 10). |
| `--replications` | `int` | Overrides the profile replication count (use `50` for paper sweeps). |
| `--studies` | `main`, `pmu`, `noise`, `hops`, `normal_samples`, `fci_alpha`, `k_bins`, `coupling`, `sampling_instant`, `cyber_attack`, `tau_th`, `ablation`, `imputation`, `sanity_check`, `variable_set`, `all` | Studies to execute. |
| `--feature-subset` | `vm_only`, `vm_va`, `with_curr` (default: `vm_only`) | Input features: $V$, $[V, \theta]$, or $[V, \theta, I]$. |
| `--include-dowhy` | Flag (default: off) | Include `CausalRCA-GCM` (DoWhy-GCM) comparator. |
| `--skip-gan` | Flag (default: off) | Skip `GAN-Anomaly` comparator. |
| `--skip-diagnostics` | Flag (default: off) | Skip writing per-variable `target_diagnostics.csv` to save disk space. |
| `--overwrite` | Flag (default: off) | Replace existing CSVs instead of resuming automatically. |

*Note: Interrupted runs resume automatically from the last completed `(setting, replication)` pair unless `--overwrite` is specified.*

### 4. Output Files

Each study directory in `results/<system>/<profile>/<study>/` contains:

- `replication_summary.csv` — Per-replication Accuracy@1/3/5, MRR, repair time (h), ENS (MWh), and runtime metrics (`overall`, `fault_observable`, `fault_NOT_observable`).
- `paired_wilcoxon.csv` — Two-sided paired Wilcoxon signed-rank tests ($p$-values and rank-biserial effect sizes).
- `method_usage.csv` — Share of targets evaluated via `CIDP`, `IDP`, `BOUNDS`, and `OBS`.
- `repair_replication_summary.csv` / `repair_table2_summary.csv` — Zonal hit rates, route distances, repair times, and ENS summaries.
- `sample_metrics.csv` / `target_diagnostics.csv` — Event- and variable-level logs.
- `manifest.json` — Exact CLI arguments, seeds, and package versions.

---

## Generating Final Figures and Tables

After the desired runs complete and populate `results/`:

1. Open the notebook from the repository root:
   ```bash
   jupyter notebook main_results.ipynb
   ```
2. Confirm that `RESULTS_ROOT` points to `Path("results")`.
3. Select **Run $\rightarrow$ Run All Cells** to generate all sensitivity plots (with 95% confidence intervals, random-guess baselines, and paired Wilcoxon markers), observability-stratified MRR tables, restoration tables, and ablation summaries.