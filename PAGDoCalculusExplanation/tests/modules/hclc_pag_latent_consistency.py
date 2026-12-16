from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from PAGDoCalculusExplanation import estimate_pag_fci_cached
from PAGDoCalculusExplanation.do_explanation import (
    get_do_explanation,
    plot_do_explanation,
)
from PAGDoCalculusExplanation.do_explanation_over_target_state import (
    get_do_explanation_over_state,
    plot_do_explanation_over_target_state,
)
from PAGDoCalculusExplanation.PAGUtils import CIRCLE
from PAGDoCalculusExplanation.psci import plot_psci
from PAGDoCalculusExplanation.approximate_bounds import sample_pag_completions
from PAGDoCalculusExplanation.plot_utils import (
    classify_edges,
    draw_edge_with_impact,
    draw_wrapped_networkx_labels,
    get_pag_layout,
    is_temporal_pag,
)


ROOT = Path(__file__).resolve().parents[1]
HCLC_ROOT = ROOT / "ILC_and_HCLC_with_VBEM"
HCLC_DIRECT_SCRIPT = HCLC_ROOT / "HCLC-V-codex.R"
HCLC_INPUT_ROOT = HCLC_ROOT / "Input"
HCLC_OUTPUT_ROOT = HCLC_ROOT / "Output"
TMP_OUTPUT_ROOT = ROOT / "tmp_outputs"

ARROW = 1
TAIL = -1
NONE = 0


@dataclass
class ExperimentArtifacts:
    observed_pag: pd.DataFrame
    observed_data: pd.DataFrame
    full_latent_data: pd.DataFrame
    latent_dag: nx.DiGraph
    target_node: str
    intervention_node: str
    target_state: Any
    hclc_runner_path: Path
    input_csv_path: Path
    input_arff_path: Path
    bestdag_csv_path: Path
    xdsl_path: Path
    projected_mag: pd.DataFrame
    comparison_df: pd.DataFrame
    pag_summary_df: pd.DataFrame
    hclc_summary_df: pd.DataFrame
    output_dir: Path
    bestdag_df: pd.DataFrame


HCLC_EXISTING_CASES: Dict[str, Dict[str, Any]] = {
    "property_ppv": {
        "set_name": "PROPERTY",
        "latent_name": "propertyPurchaseValue",
        "n": 1000,
        "algo": "GFCI",
        "input_csv": HCLC_INPUT_ROOT / "PROPERTY" / "PROPERTY_propertyPurchaseValue_1000.csv",
        "bestdag_csv": HCLC_OUTPUT_ROOT / "HCLC_GFCI_PROPERTY_bestdag_propertyPurchaseValue_1000.csv",
        "xdsl": HCLC_OUTPUT_ROOT / "HCLC_GFCI_PROPERTY_propertyPurchaseValue_1000.xdsl",
        "target_node": "propertyValueT1",
        "intervention_node": "borrowing",
        "target_state": ">1.75m",
        "note": "Existing HCLC PROPERTY case with latent propertyPurchaseValue.",
    },
    "alarm_lvfailure": {
        "set_name": "alarm",
        "latent_name": "LVFAILURE",
        "n": 1000,
        "algo": "GFCI",
        "input_csv": HCLC_INPUT_ROOT / "alarm" / "alarm_LVFAILURE_1000.csv",
        "bestdag_csv": HCLC_OUTPUT_ROOT / "HCLC_GFCI_ALARM_bestdag_LVFAILURE_1000.csv",
        "xdsl": HCLC_OUTPUT_ROOT / "HCLC_GFCI_ALARM_LVFAILURE_1000.xdsl",
        "target_node": "BP",
        "intervention_node": "HYPOVOLEMIA",
        "target_state": None,
        "note": "Existing HCLC ALARM case with latent LVFAILURE.",
    },
    "sleep_rp": {
        "set_name": "sleep",
        "latent_name": "rp",
        "n": 1000,
        "algo": "GFCI",
        "input_csv": HCLC_INPUT_ROOT / "sleep" / "sleep_rp_1000.csv",
        "bestdag_csv": HCLC_OUTPUT_ROOT / "HCLC_GFCI_sleep_bestdag_rp_1000.csv",
        "xdsl": HCLC_OUTPUT_ROOT / "HCLC_GFCI_sleep_rp_1000.xdsl",
        "target_node": "Stage",
        "intervention_node": "Hour",
        "target_state": None,
        "note": "Existing HCLC sleep case with latent rp.",
    },
    "property_borrowing": {
        "set_name": "PROPERTY",
        "latent_name": "borrowing",
        "n": 1000,
        "algo": "GFCI",
        "input_csv": HCLC_INPUT_ROOT / "PROPERTY" / "PROPERTY_borrowing_1000.csv",
        "bestdag_csv": HCLC_OUTPUT_ROOT / "HCLC_GFCI_PROPERTY_bestdag_propertyPurchaseValue_1000.csv",
        "xdsl": HCLC_OUTPUT_ROOT / "HCLC_GFCI_PROPERTY_propertyPurchaseValue_1000.xdsl",
        "target_node": "propertyValueT1",
        "intervention_node": "borrowing",
        "target_state": ">1.75m",
        "note": "Same PROPERTY data with borrowing as intervention focus.",
    },
}


def make_simple_latent_mag_data(
    *,
    n: int = 1500,
    seed: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, nx.DiGraph]:
    """
    Build a small categorical latent-confounding example:

        U -> X
        U -> M
        X -> Y
        M -> Y

    Observed MAG:
        X <-> M
        X -> Y
        M -> Y
    """
    rng = np.random.default_rng(seed)

    u = rng.binomial(1, 0.50, size=n)
    px = np.where(u == 1, 0.82, 0.18)
    pm = np.where(u == 1, 0.78, 0.22)
    x = rng.binomial(1, px)
    m = rng.binomial(1, pm)

    py = np.select(
        [
            (x == 0) & (m == 0),
            (x == 1) & (m == 0),
            (x == 0) & (m == 1),
            (x == 1) & (m == 1),
        ],
        [0.08, 0.42, 0.39, 0.82],
    )
    y = rng.binomial(1, py)

    full_latent = pd.DataFrame(
        {
            "U": pd.Categorical(u.astype(str), categories=["0", "1"]),
            "X": pd.Categorical(x.astype(str), categories=["0", "1"]),
            "M": pd.Categorical(m.astype(str), categories=["0", "1"]),
            "Y": pd.Categorical(y.astype(str), categories=["0", "1"]),
        }
    )
    observed = full_latent[["X", "M", "Y"]].copy()

    pag = pd.DataFrame(
        NONE,
        index=["X", "M", "Y"],
        columns=["X", "M", "Y"],
        dtype=int,
    )
    pag.loc["X", "M"] = ARROW
    pag.loc["M", "X"] = ARROW
    pag.loc["X", "Y"] = TAIL
    pag.loc["Y", "X"] = ARROW
    pag.loc["M", "Y"] = TAIL
    pag.loc["Y", "M"] = ARROW
    pag.attrs["preferred_layout"] = {
        "X": (1.2, 0.8),
        "M": (-1.2, 0.8),
        "Y": (0.0, -0.9),
    }

    latent_dag = nx.DiGraph()
    latent_dag.add_edges_from(
        [
            ("U", "X"),
            ("U", "M"),
            ("X", "Y"),
            ("M", "Y"),
        ]
    )

    return pag, observed, full_latent, latent_dag


def make_sampling_pag_variant(
    observed_pag: pd.DataFrame,
    *,
    style: str = "oo",
) -> pd.DataFrame:
    pag = observed_pag.copy()
    if {"X", "M"}.issubset(pag.columns):
        if style == "oo":
            pag.loc["X", "M"] = CIRCLE
            pag.loc["M", "X"] = CIRCLE
        elif style == "oarrow":
            pag.loc["X", "M"] = ARROW
            pag.loc["M", "X"] = CIRCLE
        else:
            raise ValueError(f"Unsupported PAG sampling style: {style!r}")
    pag.attrs["preferred_layout"] = observed_pag.attrs.get("preferred_layout", {})
    return pag


def list_available_existing_hclc_cases() -> pd.DataFrame:
    rows = []
    for key, meta in HCLC_EXISTING_CASES.items():
        rows.append(
            {
                "case_key": key,
                "set_name": meta["set_name"],
                "latent_name": meta["latent_name"],
                "n": meta["n"],
                "algo": meta["algo"],
                "target_node": meta.get("target_node"),
                "intervention_node": meta.get("intervention_node"),
                "target_state": meta.get("target_state"),
                "input_exists": Path(meta["input_csv"]).exists(),
                "bestdag_exists": Path(meta["bestdag_csv"]).exists(),
            }
        )
    return pd.DataFrame(rows)


def _encode_for_pag_estimation(data: pd.DataFrame) -> pd.DataFrame:
    encoded = data.copy()
    for col in encoded.columns:
        series = encoded[col]
        if pd.api.types.is_numeric_dtype(series):
            encoded[col] = pd.to_numeric(series, errors="coerce")
        else:
            cat = series.astype("category")
            codes = cat.cat.codes.astype(float)
            codes[codes < 0] = float("nan")
            encoded[col] = codes
    return encoded


def _sanitize_hclc_column_names(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.copy()
    renamed.columns = [str(col).replace("%", "").replace("+", "") for col in renamed.columns]
    return renamed


def write_nominal_arff(df: pd.DataFrame, path: Path, relation: str = "dataset") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"@relation {relation}", ""]
    for col in df.columns:
        categories = [str(v) for v in pd.Series(df[col]).dropna().astype(str).unique().tolist()]
        if not categories:
            categories = ["0", "1"]
        categories_sorted = sorted(categories)
        joined = ",".join(categories_sorted)
        lines.append(f"@attribute {col} {{{joined}}}")
    lines.extend(["", "@data"])
    for _, row in df.astype(str).iterrows():
        lines.append(",".join(row.tolist()))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def find_rscript_executable() -> Path:
    candidates = [
        shutil.which("Rscript"),
        str(ROOT / "miniconda3" / "Scripts" / "Rscript.exe"),
        r"C:\Users\rafar\miniconda3\Scripts\Rscript.exe",
        r"C:\Program Files\R\R-4.4.1\bin\Rscript.exe",
        r"C:\Program Files\R\R-4.4.0\bin\Rscript.exe",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(candidate)
        if path.exists():
            return path
    raise FileNotFoundError(
        "Could not locate Rscript. Checked PATH and common local locations."
    )


def make_hclc_runner_script(
    *,
    set_name: str,
    latent_name: str,
    n: int,
    algo: str,
    output_dir: Path,
    source_script: Optional[Path] = None,
) -> Path:
    source_script = source_script or (HCLC_ROOT / "HCLC-V.R")
    text = source_script.read_text(encoding="utf-8", errors="ignore")

    replacements = [
        (r"algo <- c\('.*?'\)", f"algo <- c('{algo}')"),
        (r"set <- c\('.*?'\)", f"set <- c('{set_name}')"),
        (r'latent1 <- c\(".*?"\)', f'latent1 <- c("{latent_name}")'),
        (r"n = \d+\s+# sample size", f"n = {n}  # sample size"),
        (
            r'\.jinit\(classpath=".*?VBEM"\)',
            f'.jinit(classpath="{str((HCLC_ROOT / "VBEM").as_posix())}")',
        ),
        (
            r'\.jaddClassPath\(".*?VBEM"\)',
            f'.jaddClassPath("{str((HCLC_ROOT / "VBEM").as_posix())}")',
        ),
    ]

    patched = text
    for pattern, repl in replacements:
        patched = re.sub(pattern, repl, patched)

    # Keep the HCLC runner leaner and easier to execute in our local env:
    # these libraries are not used by the actual search path we call here, and
    # DOT rendering is only for side plots.
    patched = re.sub(r"^library\(bnlearn\)\s*$", "# library(bnlearn)  # not needed in this runner", patched, flags=re.MULTILINE)
    patched = re.sub(r"^library\(rcausal\)\s*$", "# library(rcausal)  # not needed in this runner", patched, flags=re.MULTILINE)
    patched = re.sub(r"^library\(DOT\)\s*$", "# library(DOT)  # plotting disabled in this runner", patched, flags=re.MULTILINE)
    patched = re.sub(r"^\s*dot\(x\)\s*$", "# dot(x)  # disabled in wrapper", patched, flags=re.MULTILINE)
    patched = re.sub(r"^\s*dot\(graph_dot\)\s*$", "# dot(graph_dot)  # disabled in wrapper", patched, flags=re.MULTILINE)

    # The original script reads CSV columns as numeric/integer in some cases,
    # which breaks the discrete pcalg path. We force all observed columns to
    # factors right after loading so nlevels() and discrete CI tests behave as
    # intended for categorical data.
    patched = patched.replace(
        'dataset<- read.csv(training_set,header = TRUE,na.strings=c(""),check.names = FALSE)\n\ncolnames(dataset) <- gsub("[%]", "", colnames(dataset))',
        'dataset<- read.csv(training_set,header = TRUE,na.strings=c(""),check.names = FALSE)\n'
        'dataset[] <- lapply(dataset, factor)\n\n'
        'colnames(dataset) <- gsub("[%]", "", colnames(dataset))',
    )

    commons_jar = (HCLC_ROOT / "VBEM" / "commons-lang3-3.12.0" / "commons-lang3-3.12.0.jar").as_posix()
    tetrad_jar = (ROOT / "py-tetrad" / "pytetrad" / "resources" / "tetrad-current.jar").as_posix()
    patched = patched.replace(
        'print("Path added")',
        f'.jaddClassPath("{commons_jar}")\n.jaddClassPath("{tetrad_jar}")\nprint("Path added")',
    )

    runner_path = output_dir / f"HCLC-V_{set_name}_{latent_name}_{n}.R"
    runner_path.write_text(patched, encoding="utf-8")
    return runner_path


def run_hclc_runner(
    runner_path: Path,
    *,
    cwd: Optional[Path] = None,
    timeout_s: int = 600,
    env_overrides: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess[str]:
    cwd = cwd or HCLC_ROOT
    rscript = find_rscript_executable()
    env = dict(os.environ)
    if env_overrides:
        env.update({str(k): str(v) for k, v in env_overrides.items()})
    return subprocess.run(
        [str(rscript), str(runner_path)],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        env=env,
    )


def load_hclc_bestdag(bestdag_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(bestdag_csv)
    df.index = df.columns
    return df.astype(int)


def build_latent_dag_from_hclc(bestdag: pd.DataFrame) -> nx.DiGraph:
    dag = nx.DiGraph()
    nodes = list(bestdag.columns)
    dag.add_nodes_from(nodes)
    for u in nodes:
        for v in nodes:
            if u == v:
                continue
            if int(bestdag.loc[u, v]) == 2 and int(bestdag.loc[v, u]) == 3:
                dag.add_edge(u, v)
    return dag


def project_hclc_dag_to_observed_mag(bestdag: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    nodes = list(bestdag.columns)
    latent_nodes = [node for node in nodes if str(node).startswith("LV_")]
    observed_nodes = [node for node in nodes if node not in latent_nodes]

    pag = pd.DataFrame(NONE, index=observed_nodes, columns=observed_nodes, dtype=int)
    notes: List[str] = []

    # Keep observed directed edges.
    for u in observed_nodes:
        for v in observed_nodes:
            if u == v:
                continue
            if int(bestdag.loc[u, v]) == 2 and int(bestdag.loc[v, u]) == 3:
                pag.loc[u, v] = TAIL
                pag.loc[v, u] = ARROW

    # Project latent parents as bidirected arcs among their observed children.
    latent_children: Dict[str, List[str]] = {}
    for lv in latent_nodes:
        children = [
            node
            for node in observed_nodes
            if int(bestdag.loc[lv, node]) == 2 and int(bestdag.loc[node, lv]) == 3
        ]
        latent_children[lv] = children
        for idx, u in enumerate(children):
            for v in children[idx + 1 :]:
                if (pag.loc[u, v], pag.loc[v, u]) in {(TAIL, ARROW), (ARROW, TAIL)}:
                    notes.append(f"Skipped latent bow on observed pair {u}, {v}.")
                    continue
                pag.loc[u, v] = ARROW
                pag.loc[v, u] = ARROW

    pag.attrs["preferred_layout"] = {
        "X": (1.2, 0.8),
        "M": (-1.2, 0.8),
        "Y": (0.0, -0.9),
    }
    return pag, {"latent_nodes": latent_nodes, "latent_children": latent_children, "notes": notes}


def summarize_explainability(
    graph: pd.DataFrame,
    data: pd.DataFrame,
    *,
    target_node: str = "Y",
    target_state: Any = "1",
    evidence_nodes: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    evidence_nodes = evidence_nodes or {}

    gci_scores, gci_details = get_do_explanation(
        graph,
        data,
        target_node,
        evidence_nodes=evidence_nodes,
        return_details=True,
    )
    erca_scores, _, erca_details = get_do_explanation_over_state(
        graph,
        data,
        target_node,
        target_state,
        evidences=evidence_nodes,
        return_details=True,
    )

    rows: List[Dict[str, Any]] = []
    for node in sorted(set(gci_scores) | set(erca_scores)):
        gci_val = gci_scores.get(node, np.nan)
        erca_val = erca_scores.get(node, np.nan)
        gci_bounds = (gci_details.get(node) or {}).get("bounds") or {}
        erca_bounds = (erca_details.get(node) or {}).get("bounds") or {}
        rows.append(
            {
                "node": node,
                "gci_score": _safe_float(gci_val),
                "gci_lower": _safe_float(gci_bounds.get("lower")),
                "gci_upper": _safe_float(gci_bounds.get("upper")),
                "erca_score": _safe_float(erca_val),
                "erca_lower": _safe_float(erca_bounds.get("lower")),
                "erca_upper": _safe_float(erca_bounds.get("upper")),
            }
        )
    return pd.DataFrame(rows)


def compare_summaries(
    pag_summary: pd.DataFrame,
    hclc_summary: pd.DataFrame,
) -> pd.DataFrame:
    merged = pag_summary.merge(
        hclc_summary,
        on="node",
        how="outer",
        suffixes=("_pag", "_hclc"),
    )
    merged["gci_abs_diff"] = (merged["gci_score_pag"] - merged["gci_score_hclc"]).abs()
    merged["erca_abs_diff"] = (merged["erca_score_pag"] - merged["erca_score_hclc"]).abs()
    return merged


def _safe_float(value: Any) -> float:
    if value is None:
        return float("nan")
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return numeric


def _json_ready(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value


def _latent_dag_layout(dag: nx.DiGraph) -> Dict[str, Tuple[float, float]]:
    canonical = {"U", "X", "M", "Y"}
    nodes = set(dag.nodes)
    if nodes.issubset(canonical | {n for n in nodes if str(n).startswith("LV_")}):
        pos: Dict[str, Tuple[float, float]] = {}
        for node in dag.nodes:
            if node == "U" or str(node).startswith("LV_"):
                pos[node] = (0.0, 1.4)
            elif node == "X":
                pos[node] = (1.1, 0.5)
            elif node == "M":
                pos[node] = (-1.1, 0.5)
            elif node == "Y":
                pos[node] = (0.0, -0.8)
            else:
                pos[node] = (0.0, 0.0)
        return pos

    try:
        topo_layers = list(nx.topological_generations(dag))
    except nx.NetworkXUnfeasible:
        spring = nx.spring_layout(dag, seed=7)
        return {str(k): (float(v[0]), float(v[1])) for k, v in spring.items()}

    pos: Dict[str, Tuple[float, float]] = {}
    max_width = max((len(layer) for layer in topo_layers), default=1)
    for layer_idx, layer in enumerate(topo_layers):
        width = len(layer)
        x_positions = np.linspace(-(max_width - 1) / 2.0, (max_width - 1) / 2.0, width) if width > 1 else np.array([0.0])
        y = float(len(topo_layers) - 1 - layer_idx)
        for node, x in zip(layer, x_positions):
            pos[str(node)] = (float(x), y)
    return pos


def draw_latent_dag(dag: nx.DiGraph, output_path: Path) -> Path:
    pos = _latent_dag_layout(dag)
    plt.figure(figsize=(6.4, 4.6))
    obs = [n for n in dag.nodes if not str(n).startswith("LV_") and n != "U"]
    lat = [n for n in dag.nodes if str(n).startswith("LV_") or n == "U"]
    nx.draw_networkx_nodes(dag, pos, nodelist=obs, node_color="#F4F1DE", node_shape="s", node_size=1400)
    nx.draw_networkx_nodes(dag, pos, nodelist=lat, node_color="#D9D9D9", node_shape="s", node_size=1400)
    nx.draw_networkx_edges(dag, pos, arrows=True, arrowsize=16, width=1.8, edge_color="#555555")
    nx.draw_networkx_labels(dag, pos, font_size=12, font_weight="bold")
    plt.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def draw_latent_dag_with_scores(
    dag: nx.DiGraph,
    summary_df: pd.DataFrame,
    output_path: Path,
    *,
    score_column: str = "gci_score",
    title: Optional[str] = None,
) -> Path:
    score_map = {
        str(row["node"]): _safe_float(row.get(score_column))
        for _, row in summary_df.iterrows()
        if "node" in row
    }
    pos = _latent_dag_layout(dag)

    plt.figure(figsize=(7.0, 5.2))
    obs = [n for n in dag.nodes if not str(n).startswith("LV_") and n != "U"]
    lat = [n for n in dag.nodes if str(n).startswith("LV_") or n == "U"]
    obs_scores = [score_map.get(n, np.nan) for n in obs]
    cmap = plt.cm.YlGn
    nx.draw_networkx_nodes(
        dag,
        pos,
        nodelist=obs,
        node_color=obs_scores,
        node_shape="s",
        node_size=1700,
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
    )
    nx.draw_networkx_nodes(
        dag,
        pos,
        nodelist=lat,
        node_color="#D9D9D9",
        node_shape="s",
        node_size=1700,
    )
    nx.draw_networkx_edges(dag, pos, arrows=True, arrowsize=16, width=1.8, edge_color="#555555")
    nx.draw_networkx_labels(dag, pos, font_size=12, font_weight="bold")
    for node in obs:
        score = score_map.get(node, np.nan)
        if not np.isnan(score):
            x, y = pos[node]
            plt.text(
                x,
                y - 0.22,
                f"{score_column.replace('_score', '').upper()}={score:.3f}",
                ha="center",
                va="top",
                fontsize=9,
                color="#1F1F1F",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.8),
            )
    plt.title(title or f"Latent DAG with {score_column} annotations")
    plt.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()
    return output_path


def sample_node_scores_over_mag_completions(
    G: pd.DataFrame,
    data: pd.DataFrame,
    *,
    focus_node: str,
    target_node: str = "Y",
    target_state: Any = "1",
    score_type: str = "gci",
    evidence_nodes: Optional[Dict[str, Any]] = None,
    max_graphs: int = 96,
    exhaustive_limit: int = 512,
    random_seed: int = 0,
) -> Tuple[pd.DataFrame, List[Tuple[pd.DataFrame, Tuple[str, ...]]], Dict[str, Any]]:
    evidence_nodes = evidence_nodes or {}
    completions, meta = sample_pag_completions(
        G,
        treatment=focus_node,
        outcome=target_node,
        evidence=evidence_nodes,
        max_graphs=max_graphs,
        exhaustive_limit=exhaustive_limit,
        random_seed=random_seed,
    )

    rows: List[Dict[str, Any]] = []
    running_min = math.inf
    running_max = -math.inf
    running_mean = 0.0
    valid_count = 0
    for idx, (G_completion, oriented_edges) in enumerate(completions, start=1):
        if score_type == "gci":
            scores, details = get_do_explanation(
                G_completion,
                data,
                target_node,
                evidence_nodes=evidence_nodes,
                return_details=True,
            )
            score = _safe_float(scores.get(focus_node))
            bounds = (details.get(focus_node) or {}).get("bounds") or {}
        else:
            scores, _, details = get_do_explanation_over_state(
                G_completion,
                data,
                target_node,
                target_state,
                evidences=evidence_nodes,
                return_details=True,
            )
            score = _safe_float(scores.get(focus_node))
            bounds = (details.get(focus_node) or {}).get("bounds") or {}

        if not np.isnan(score):
            valid_count += 1
            running_min = min(running_min, score)
            running_max = max(running_max, score)
            running_mean = running_mean + (score - running_mean) / valid_count

        rows.append(
            {
                "sample_idx": idx,
                "score": score,
                "running_min": np.nan if valid_count == 0 else running_min,
                "running_max": np.nan if valid_count == 0 else running_max,
                "running_mean": np.nan if valid_count == 0 else running_mean,
                "oriented_edges": "; ".join(oriented_edges),
                "lower_bound": _safe_float(bounds.get("lower")),
                "upper_bound": _safe_float(bounds.get("upper")),
            }
        )

    return pd.DataFrame(rows), completions, meta


def plot_sampled_score_convergence(
    sample_df: pd.DataFrame,
    output_path: Path,
    *,
    title: str,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))

    axes[0].plot(sample_df["sample_idx"], sample_df["running_min"], label="running min", color="#E07A5F", linewidth=2.0)
    axes[0].plot(sample_df["sample_idx"], sample_df["running_max"], label="running max", color="#81B29A", linewidth=2.0)
    axes[0].plot(sample_df["sample_idx"], sample_df["running_mean"], label="running mean", color="#3D405B", linewidth=2.0)
    axes[0].set_title("Convergence across sampled MAG completions")
    axes[0].set_xlabel("Accepted completion")
    axes[0].set_ylabel("Score")
    axes[0].grid(alpha=0.25, linestyle=":")
    axes[0].legend(frameon=False, fontsize=9)

    valid_scores = sample_df["score"].dropna().to_numpy()
    if len(valid_scores):
        axes[1].hist(valid_scores, bins=min(18, max(5, len(valid_scores) // 3)), color="#81B29A", alpha=0.7, edgecolor="white")
    axes[1].set_title("Distribution of sampled scores")
    axes[1].set_xlabel("Score")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.2, linestyle=":")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def draw_mag_completion_grid(
    completions: Sequence[Tuple[pd.DataFrame, Tuple[str, ...]]],
    output_path: Path,
    *,
    max_plots: int = 6,
    title: str = "Sampled MAG completions",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    subset = list(completions[:max_plots])
    if not subset:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "No sampled MAG completions", ha="center", va="center")
        ax.axis("off")
        fig.savefig(output_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        return output_path

    cols = 3
    rows = int(math.ceil(len(subset) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.8 * cols, 3.8 * rows))
    axes_arr = np.atleast_1d(axes).ravel()

    for ax in axes_arr[len(subset):]:
        ax.axis("off")

    for idx, ((mag, oriented_edges), ax) in enumerate(zip(subset, axes_arr), start=1):
        edge_map = classify_edges(mag)
        all_edges = edge_map["directed"] + edge_map["bidirected"] + edge_map["circle_arrow"] + edge_map["circle_circle"]
        nx_graph = nx.DiGraph()
        nx_graph.add_nodes_from(mag.columns)
        nx_graph.add_edges_from(all_edges)
        pos = get_pag_layout(mag)
        simplify_marks = is_temporal_pag(mag)

        nx.draw_networkx_nodes(
            nx_graph,
            pos,
            ax=ax,
            nodelist=list(mag.columns),
            node_size=900,
            node_color="#F4F1DE",
            node_shape="s",
        )
        draw_wrapped_networkx_labels(ax=ax, pos=pos, labels={node: node for node in mag.columns})
        for edge_type, edges in edge_map.items():
            for u, v in edges:
                draw_edge_with_impact(ax, pos, u, v, edge_type, "#707070", 1.6, 900, simplify_marks=simplify_marks)
        ax.set_title(f"MAG {idx}\n{'; '.join(oriented_edges) if oriented_edges else 'no ambiguous edges'}", fontsize=9)
        ax.axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _save_explanation_bundle(
    *,
    observed_pag: pd.DataFrame,
    projected_mag: pd.DataFrame,
    observed_data: pd.DataFrame,
    target_node: str,
    target_state: Any,
    intervention_node: str,
    output_dir: Path,
) -> None:
    fig = plot_do_explanation(
        observed_pag,
        observed_data,
        target_node=target_node,
        show_guidance=False,
    )
    fig.savefig(output_dir / "observed_pag_gci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_do_explanation_over_target_state(
        observed_pag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
        show_guidance=False,
    )
    fig.savefig(output_dir / "observed_pag_erca.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_do_explanation(
        projected_mag,
        observed_data,
        target_node=target_node,
        show_guidance=False,
    )
    fig.savefig(output_dir / "projected_mag_gci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_do_explanation_over_target_state(
        projected_mag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
        show_guidance=False,
    )
    fig.savefig(output_dir / "projected_mag_erca.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_psci(
        observed_pag,
        observed_data,
        target_node=target_node,
        intervention_node=intervention_node,
        score_type="gci",
        target_state=target_state,
        figsize=(10, 8.5),
        print_table=True,
        show_guidance=False,
        show_edge_bounds=True,
    )
    fig.savefig(output_dir / "observed_pag_psci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_psci(
        projected_mag,
        observed_data,
        target_node=target_node,
        intervention_node=intervention_node,
        score_type="gci",
        target_state=target_state,
        figsize=(10, 8.5),
        print_table=True,
        show_guidance=False,
        show_edge_bounds=True,
    )
    fig.savefig(output_dir / "projected_mag_psci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_latent_consistency_experiment(
    *,
    n: int = 1500,
    seed: int = 7,
    set_name: str = "codex_latentmag",
    latent_name: str = "Y",
    algo: str = "FCI_tetrad",
    target_node: str = "Y",
    target_state: Any = "1",
    intervention_node: str = "X",
    output_dir: Optional[Path] = None,
    run_hclc: bool = True,
    timeout_s: int = 600,
    use_direct_r: bool = True,
) -> ExperimentArtifacts:
    output_dir = output_dir or (TMP_OUTPUT_ROOT / "hclc_pag_latent_consistency")
    output_dir.mkdir(parents=True, exist_ok=True)

    observed_pag, observed_data, full_latent_data, latent_dag = make_simple_latent_mag_data(
        n=n,
        seed=seed,
    )

    input_dir = HCLC_INPUT_ROOT / set_name
    input_dir.mkdir(parents=True, exist_ok=True)
    input_csv_path = input_dir / f"{set_name}_{latent_name}_{n}.csv"
    input_arff_path = input_dir / f"{set_name}_{latent_name}_{n}.arff"
    observed_data.astype(str).to_csv(input_csv_path, index=False)
    write_nominal_arff(observed_data.astype(str), input_arff_path, relation=set_name)

    runner_path = HCLC_DIRECT_SCRIPT if use_direct_r else make_hclc_runner_script(
        set_name=set_name,
        latent_name=latent_name,
        n=n,
        algo=algo,
        output_dir=output_dir,
    )

    run_result: Optional[subprocess.CompletedProcess[str]] = None
    if run_hclc:
        env_overrides = None
        if use_direct_r:
            env_overrides = {
                "HCLC_ALGO": algo,
                "HCLC_SET": set_name,
                "HCLC_LATENT": latent_name,
                "HCLC_N": str(n),
                "HCLC_VBEM_PATH": str(HCLC_ROOT / "VBEM").replace("\\", "/"),
                "HCLC_COMMONS_JAR": str(HCLC_ROOT / "VBEM" / "commons-lang3-3.12.0" / "commons-lang3-3.12.0.jar").replace("\\", "/"),
                "HCLC_TETRAD_JAR": str(ROOT / "py-tetrad" / "pytetrad" / "resources" / "tetrad-current.jar").replace("\\", "/"),
                "HCLC_SKIP_DOT": "true",
                "HCLC_FORCE_FACTOR": "true",
            }
        run_result = run_hclc_runner(runner_path, timeout_s=timeout_s, env_overrides=env_overrides)
        (output_dir / "hclc_stdout.log").write_text(run_result.stdout or "", encoding="utf-8")
        (output_dir / "hclc_stderr.log").write_text(run_result.stderr or "", encoding="utf-8")
        if run_result.returncode != 0:
            raise RuntimeError(
                "HCLC-V.R failed.\n"
                f"stdout:\n{run_result.stdout}\n\nstderr:\n{run_result.stderr}"
            )

    bestdag_csv_path = HCLC_OUTPUT_ROOT / f"HCLC_{algo}_{set_name}_bestdag_{latent_name}_{n}.csv"
    xdsl_path = HCLC_OUTPUT_ROOT / f"HCLC_{algo}_{set_name}_{latent_name}_{n}.xdsl"
    if not bestdag_csv_path.exists():
        raise FileNotFoundError(f"Expected HCLC bestdag not found: {bestdag_csv_path}")

    bestdag = load_hclc_bestdag(bestdag_csv_path)
    projected_mag, projection_meta = project_hclc_dag_to_observed_mag(bestdag)

    pag_summary_df = summarize_explainability(
        observed_pag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
    )
    hclc_summary_df = summarize_explainability(
        projected_mag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
    )
    comparison_df = compare_summaries(pag_summary_df, hclc_summary_df)

    pag_summary_df.to_csv(output_dir / "pag_summary.csv", index=False)
    hclc_summary_df.to_csv(output_dir / "hclc_projected_summary.csv", index=False)
    comparison_df.to_csv(output_dir / "pag_vs_hclc_comparison.csv", index=False)
    pd.DataFrame(bestdag).to_csv(output_dir / "hclc_bestdag_matrix.csv", index=False)
    projected_mag.to_csv(output_dir / "projected_mag_matrix.csv")
    (output_dir / "projection_meta.json").write_text(json.dumps(projection_meta, indent=2), encoding="utf-8")

    draw_latent_dag(latent_dag, output_dir / "groundtruth_latent_dag.png")
    draw_latent_dag(build_latent_dag_from_hclc(bestdag), output_dir / "hclc_bestdag.png")
    draw_latent_dag_with_scores(
        build_latent_dag_from_hclc(bestdag),
        hclc_summary_df,
        output_dir / "hclc_bestdag_gci_scores.png",
        score_column="gci_score",
        title="HCLC latent DAG with projected GCI scores",
    )
    draw_latent_dag_with_scores(
        build_latent_dag_from_hclc(bestdag),
        hclc_summary_df,
        output_dir / "hclc_bestdag_erca_scores.png",
        score_column="erca_score",
        title="HCLC latent DAG with projected ERCA scores",
    )

    fig = plot_do_explanation(observed_pag, observed_data, target_node=target_node, show_guidance=False)
    fig.savefig(output_dir / "observed_pag_gci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_do_explanation_over_target_state(
        observed_pag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
        show_guidance=False,
    )
    fig.savefig(output_dir / "observed_pag_erca.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_do_explanation(projected_mag, observed_data, target_node=target_node, show_guidance=False)
    fig.savefig(output_dir / "projected_mag_gci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_do_explanation_over_target_state(
        projected_mag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
        show_guidance=False,
    )
    fig.savefig(output_dir / "projected_mag_erca.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_psci(
        observed_pag,
        observed_data,
        target_node=target_node,
        intervention_node=intervention_node,
        score_type="gci",
        target_state=target_state,
        figsize=(10, 8.5),
        print_table=True,
        show_guidance=False,
        show_edge_bounds=True,
    )
    fig.savefig(output_dir / "observed_pag_psci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig = plot_psci(
        projected_mag,
        observed_data,
        target_node=target_node,
        intervention_node=intervention_node,
        score_type="gci",
        target_state=target_state,
        figsize=(10, 8.5),
        print_table=True,
        show_guidance=False,
        show_edge_bounds=True,
    )
    fig.savefig(output_dir / "projected_mag_psci.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    return ExperimentArtifacts(
        observed_pag=observed_pag,
        observed_data=observed_data,
        full_latent_data=full_latent_data,
        latent_dag=latent_dag,
        target_node=target_node,
        intervention_node=intervention_node,
        target_state=target_state,
        hclc_runner_path=runner_path,
        input_csv_path=input_csv_path,
        input_arff_path=input_arff_path,
        bestdag_csv_path=bestdag_csv_path,
        xdsl_path=xdsl_path,
        projected_mag=projected_mag,
        comparison_df=comparison_df,
        pag_summary_df=pag_summary_df,
        hclc_summary_df=hclc_summary_df,
        output_dir=output_dir,
        bestdag_df=bestdag,
    )


def load_existing_hclc_case(
    case_key: str,
    *,
    output_dir: Optional[Path] = None,
    target_node: Optional[str] = None,
    intervention_node: Optional[str] = None,
    target_state: Any = None,
    alpha: float = 0.05,
) -> ExperimentArtifacts:
    if case_key not in HCLC_EXISTING_CASES:
        raise KeyError(f"Unknown HCLC existing case: {case_key!r}")
    meta = HCLC_EXISTING_CASES[case_key]
    output_dir = output_dir or (TMP_OUTPUT_ROOT / f"hclc_existing_{case_key}")
    output_dir.mkdir(parents=True, exist_ok=True)

    input_csv = Path(meta["input_csv"])
    bestdag_csv = Path(meta["bestdag_csv"])
    xdsl_path = Path(meta["xdsl"])
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")
    if not bestdag_csv.exists():
        raise FileNotFoundError(f"bestdag CSV not found: {bestdag_csv}")

    observed_data = _sanitize_hclc_column_names(pd.read_csv(input_csv).astype(str))
    encoded = _encode_for_pag_estimation(observed_data)
    learned_pag = estimate_pag_fci_cached(
        encoded,
        alpha=alpha,
        cache_path=output_dir / "fci_cache",
    )

    bestdag = load_hclc_bestdag(bestdag_csv)
    projected_mag, projection_meta = project_hclc_dag_to_observed_mag(bestdag)
    latent_dag = build_latent_dag_from_hclc(bestdag)

    target_node = target_node or meta.get("target_node") or observed_data.columns[-1]
    intervention_node = intervention_node or meta.get("intervention_node") or observed_data.columns[0]
    target_node = str(target_node).replace("%", "").replace("+", "")
    intervention_node = str(intervention_node).replace("%", "").replace("+", "")
    if target_state is None:
        target_state = meta.get("target_state")
        if target_state is None:
            target_state = observed_data[target_node].astype(str).value_counts().idxmax()

    pag_summary_df = summarize_explainability(
        learned_pag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
    )
    hclc_summary_df = summarize_explainability(
        projected_mag,
        observed_data,
        target_node=target_node,
        target_state=target_state,
    )
    comparison_df = compare_summaries(pag_summary_df, hclc_summary_df)

    pag_summary_df.to_csv(output_dir / "pag_summary.csv", index=False)
    hclc_summary_df.to_csv(output_dir / "hclc_projected_summary.csv", index=False)
    comparison_df.to_csv(output_dir / "pag_vs_hclc_comparison.csv", index=False)
    learned_pag.to_csv(output_dir / "learned_pag_matrix.csv")
    pd.DataFrame(bestdag).to_csv(output_dir / "hclc_bestdag_matrix.csv", index=False)
    projected_mag.to_csv(output_dir / "projected_mag_matrix.csv")
    (output_dir / "projection_meta.json").write_text(json.dumps(projection_meta, indent=2), encoding="utf-8")
    (output_dir / "case_meta.json").write_text(
        json.dumps(
            _json_ready({
                "case_key": case_key,
                "target_node": target_node,
                "intervention_node": intervention_node,
                "target_state": target_state,
                "source": meta,
            }),
            indent=2,
        ),
        encoding="utf-8",
    )

    draw_latent_dag(latent_dag, output_dir / "hclc_bestdag.png")
    draw_latent_dag_with_scores(
        latent_dag,
        hclc_summary_df,
        output_dir / "hclc_bestdag_gci_scores.png",
        score_column="gci_score",
        title=f"HCLC latent DAG ({case_key}) with projected GCI scores",
    )
    draw_latent_dag_with_scores(
        latent_dag,
        hclc_summary_df,
        output_dir / "hclc_bestdag_erca_scores.png",
        score_column="erca_score",
        title=f"HCLC latent DAG ({case_key}) with projected ERCA scores",
    )

    _save_explanation_bundle(
        observed_pag=learned_pag,
        projected_mag=projected_mag,
        observed_data=observed_data,
        target_node=target_node,
        target_state=target_state,
        intervention_node=intervention_node,
        output_dir=output_dir,
    )

    return ExperimentArtifacts(
        observed_pag=learned_pag,
        observed_data=observed_data,
        full_latent_data=observed_data.copy(),
        latent_dag=latent_dag,
        target_node=target_node,
        intervention_node=intervention_node,
        target_state=target_state,
        hclc_runner_path=HCLC_DIRECT_SCRIPT,
        input_csv_path=input_csv,
        input_arff_path=input_csv.with_suffix(".arff"),
        bestdag_csv_path=bestdag_csv,
        xdsl_path=xdsl_path,
        projected_mag=projected_mag,
        comparison_df=comparison_df,
        pag_summary_df=pag_summary_df,
        hclc_summary_df=hclc_summary_df,
        output_dir=output_dir,
        bestdag_df=bestdag,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare observed PAG explainability with HCLC latent-DAG projection.")
    parser.add_argument("--n", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--set-name", default="codex_latentmag")
    parser.add_argument("--latent-name", default="Y")
    parser.add_argument("--algo", default="FCI")
    parser.add_argument("--target-node", default="Y")
    parser.add_argument("--target-state", default="1")
    parser.add_argument("--output-dir", default=str(TMP_OUTPUT_ROOT / "hclc_pag_latent_consistency"))
    parser.add_argument("--timeout-s", type=int, default=600)
    parser.add_argument("--skip-hclc", action="store_true")
    parser.add_argument("--use-wrapper", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    artifacts = run_latent_consistency_experiment(
        n=args.n,
        seed=args.seed,
        set_name=args.set_name,
        latent_name=args.latent_name,
        algo=args.algo,
        target_node=args.target_node,
        target_state=args.target_state,
        output_dir=Path(args.output_dir),
        run_hclc=not args.skip_hclc,
        timeout_s=args.timeout_s,
        use_direct_r=not args.use_wrapper,
    )
    print(f"Saved outputs to {artifacts.output_dir}")
    print(artifacts.comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
