"""
PAG estimation helpers for cross-sectional and time-series data.

This module centralizes the graph-estimation entry points that are most useful
for the paper experiments:
  - FCI for static observational data with possible latent confounding;
  - LPCMCI for time-series data with latent confounding, converted to a lagged
    PAGMatrix that can be consumed by the explanation pipeline.
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .PAGUtils import ARROW, CIRCLE, NONE, PAGMatrix, TAIL, estimate_pag, make_pag_matrix


def estimate_pag_fci(
    data: pd.DataFrame,
    alpha: float = 0.05,
) -> PAGMatrix:
    """Estimate a PAG from cross-sectional data using FCI."""
    return estimate_pag(data, alpha=alpha)


def _cache_path_obj(cache_path: str | Path) -> Path:
    path = Path(cache_path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_graph_cache(
    cache_path: str | Path,
    pag_matrix: PAGMatrix,
    *,
    lagged_data: Optional[pd.DataFrame] = None,
    raw_results: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Persist an estimated graph bundle for notebook and benchmark reuse.

    The bundle is stored in a directory containing pickle files for the graph
    objects and a small JSON metadata file. This is intentionally simple and
    robust for repeated local experimentation.
    """
    path = _cache_path_obj(cache_path)
    pag_matrix.to_pickle(path / "pag_matrix.pkl")
    if lagged_data is not None:
        lagged_data.to_pickle(path / "lagged_data.pkl")
    if raw_results is not None:
        with (path / "raw_results.pkl").open("wb") as handle:
            pickle.dump(raw_results, handle, protocol=pickle.HIGHEST_PROTOCOL)

    meta = dict(metadata or {})
    meta.setdefault("has_lagged_data", lagged_data is not None)
    meta.setdefault("has_raw_results", raw_results is not None)
    meta.setdefault("graph_shape", list(pag_matrix.shape))
    with (path / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2, ensure_ascii=True)
    return path


def load_graph_cache(
    cache_path: str | Path,
) -> Tuple[PAGMatrix, Optional[pd.DataFrame], Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Load a cached graph bundle created by `save_graph_cache`.
    """
    path = Path(cache_path)
    pag_matrix = pd.read_pickle(path / "pag_matrix.pkl")
    lagged_file = path / "lagged_data.pkl"
    raw_file = path / "raw_results.pkl"
    meta_file = path / "metadata.json"

    lagged_data = pd.read_pickle(lagged_file) if lagged_file.exists() else None
    raw_results = None
    if raw_file.exists():
        with raw_file.open("rb") as handle:
            raw_results = pickle.load(handle)

    metadata: Dict[str, Any] = {}
    if meta_file.exists():
        with meta_file.open("r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict):
            metadata = loaded
    return pag_matrix, lagged_data, raw_results, metadata


def graph_cache_exists(cache_path: str | Path) -> bool:
    path = Path(cache_path)
    return (path / "pag_matrix.pkl").exists()


def estimate_pag_fci_cached(
    data: pd.DataFrame,
    alpha: float = 0.05,
    *,
    cache_path: Optional[str | Path] = None,
    force_recompute: bool = False,
) -> PAGMatrix:
    """
    Cached variant of `estimate_pag_fci`.
    """
    if cache_path is not None and graph_cache_exists(cache_path) and not force_recompute:
        pag_matrix, _, _, _ = load_graph_cache(cache_path)
        return pag_matrix

    pag_matrix = estimate_pag_fci(data, alpha=alpha)
    if cache_path is not None:
        save_graph_cache(
            cache_path,
            pag_matrix,
            metadata={"method": "fci", "alpha": alpha},
        )
    return pag_matrix


def make_lagged_dataframe(
    data: pd.DataFrame,
    tau_max: int,
    current_suffix: str = "@t",
) -> pd.DataFrame:
    current = data.copy()
    current.columns = [f"{col}{current_suffix}" for col in current.columns]

    frames = [current]
    for tau in range(1, tau_max + 1):
        shifted = data.shift(tau).copy()
        shifted.columns = [f"{col}@t-{tau}" for col in data.columns]
        frames.append(shifted)

    return pd.concat(frames, axis=1).dropna().reset_index(drop=True)


def wide_panel_to_multiple_time_series(
    data: pd.DataFrame,
    variable_subset: Optional[Sequence[str]] = None,
    time_pattern: str = r"(.+)_t(\d+)$",
) -> Tuple[np.ndarray, List[str], List[int]]:
    """
    Convert a wide panel with columns like `var_t0`, ..., `var_tK` into a
    Tigramite-ready tensor of shape (runs, timesteps, variables).
    """
    grouped: Dict[str, Dict[int, str]] = {}
    regex = re.compile(time_pattern)

    for col in data.columns:
        match = regex.match(str(col))
        if not match:
            continue
        base_name = match.group(1)
        time_index = int(match.group(2))
        grouped.setdefault(base_name, {})[time_index] = col

    if not grouped:
        raise ValueError("No columns matched the temporal pattern 'var_tk'.")

    if variable_subset is None:
        var_names = sorted(grouped.keys())
    else:
        var_names = [name for name in variable_subset if name in grouped]
        missing = [name for name in variable_subset if name not in grouped]
        if missing:
            raise ValueError(f"Variables not found in temporal wide data: {missing}")

    common_times = sorted(set.intersection(*(set(grouped[name].keys()) for name in var_names)))
    if len(common_times) < 2:
        raise ValueError("Need at least two common time steps across selected variables.")

    tensor = np.zeros((len(data), len(common_times), len(var_names)), dtype=float)
    for j, var_name in enumerate(var_names):
        cols = [grouped[var_name][t] for t in common_times]
        tensor[:, :, j] = data[cols].to_numpy(dtype=float)

    return tensor, var_names, common_times


def make_lagged_dataframe_from_multiple(
    tensor: np.ndarray,
    var_names: Sequence[str],
    tau_max: int,
) -> pd.DataFrame:
    """
    Build an unrolled lagged dataframe from multiple independent time series.

    This avoids mixing lagged windows across run boundaries.
    """
    rows: List[Dict[str, float]] = []
    n_runs, n_times, n_vars = tensor.shape
    for run in range(n_runs):
        for t in range(tau_max, n_times):
            row: Dict[str, float] = {}
            for j, var_name in enumerate(var_names):
                row[f"{var_name}@t"] = float(tensor[run, t, j])
                for tau in range(1, tau_max + 1):
                    row[f"{var_name}@t-{tau}"] = float(tensor[run, t - tau, j])
            rows.append(row)
    return pd.DataFrame(rows)


def _tigramite_edge_to_marks(edge_mark: str) -> Optional[Tuple[int, int]]:
    """
    Map a Tigramite edge mark to PAG marks.

    Returns
    -------
    (mark_at_target, mark_at_source)
        In PAGMatrix convention, amat.loc[source, target] is the mark at the
        target end, and amat.loc[target, source] is the mark at the source end.
    """
    mapping = {
        "-->": (ARROW, TAIL),
        "<--": (TAIL, ARROW),
        "o->": (ARROW, CIRCLE),
        "<-o": (CIRCLE, ARROW),
        "o-o": (CIRCLE, CIRCLE),
        "<->": (ARROW, ARROW),
    }
    return mapping.get(edge_mark)


def lpcmci_graph_to_pagmatrix(
    graph: np.ndarray,
    var_names: Sequence[str],
    tau_max: int,
) -> PAGMatrix:
    """
    Convert Tigramite's graph array into a lagged PAGMatrix.

    The resulting nodes are of the form `X@t`, `X@t-1`, ..., `X@t-k`, which
    allows the static explanation methods to be applied to a time-unrolled
    representation.
    """
    lagged_names: List[str] = []
    for tau in range(0, tau_max + 1):
        suffix = "@t" if tau == 0 else f"@t-{tau}"
        lagged_names.extend([f"{name}{suffix}" for name in var_names])

    amat = pd.DataFrame(NONE, index=lagged_names, columns=lagged_names)

    n_vars = len(var_names)
    for source in range(n_vars):
        for target in range(n_vars):
            for tau in range(0, tau_max + 1):
                edge_mark = graph[source, target, tau]
                if not edge_mark:
                    continue

                if tau == 0:
                    source_name = f"{var_names[source]}@t"
                    target_name = f"{var_names[target]}@t"
                else:
                    source_name = f"{var_names[source]}@t-{tau}"
                    target_name = f"{var_names[target]}@t"

                marks = _tigramite_edge_to_marks(edge_mark)
                if marks is None:
                    continue
                mark_at_target, mark_at_source = marks
                amat.loc[source_name, target_name] = mark_at_target
                amat.loc[target_name, source_name] = mark_at_source

    amat.attrs["dag_mode"] = False
    amat.attrs["source"] = "lpcmci"
    amat.attrs["tau_max"] = tau_max
    return amat


def estimate_pag_lpcmci(
    data: pd.DataFrame,
    tau_max: int = 1,
    pc_alpha: float = 0.05,
    verbosity: int = 0,
) -> Tuple[PAGMatrix, pd.DataFrame, Dict[str, Any]]:
    """
    Estimate a lagged PAGMatrix from time-series data via LPCMCI.

    Returns
    -------
    pag_matrix, lagged_data, raw_results
    """
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.lpcmci import LPCMCI

    dataframe = pp.DataFrame(data.values, var_names=list(data.columns))
    cond_ind_test = ParCorr(significance="fixed_thres")
    lpcmci = LPCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=verbosity)
    results = lpcmci.run_lpcmci(tau_max=tau_max, pc_alpha=pc_alpha)

    pag_matrix = lpcmci_graph_to_pagmatrix(
        graph=results["graph"],
        var_names=list(data.columns),
        tau_max=tau_max,
    )
    lagged_data = make_lagged_dataframe(data, tau_max=tau_max)
    return pag_matrix, lagged_data, results


def estimate_pag_lpcmci_cached(
    data: pd.DataFrame,
    tau_max: int = 1,
    pc_alpha: float = 0.05,
    verbosity: int = 0,
    *,
    cache_path: Optional[str | Path] = None,
    force_recompute: bool = False,
) -> Tuple[PAGMatrix, pd.DataFrame, Dict[str, Any]]:
    """
    Cached variant of `estimate_pag_lpcmci`.

    Use this in notebooks and benchmarks when re-running the same temporal
    discovery repeatedly. If the cache exists, the slow discovery step is
    skipped and the previously stored graph bundle is reloaded.
    """
    if cache_path is not None and graph_cache_exists(cache_path) and not force_recompute:
        pag_matrix, lagged_data, raw_results, _ = load_graph_cache(cache_path)
        if lagged_data is None or raw_results is None:
            raise ValueError(f"Cache at '{cache_path}' is missing lagged_data or raw_results.")
        return pag_matrix, lagged_data, raw_results

    pag_matrix, lagged_data, results = estimate_pag_lpcmci(
        data,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
        verbosity=verbosity,
    )
    if cache_path is not None:
        save_graph_cache(
            cache_path,
            pag_matrix,
            lagged_data=lagged_data,
            raw_results=results,
            metadata={
                "method": "lpcmci",
                "tau_max": tau_max,
                "pc_alpha": pc_alpha,
                "columns": list(data.columns),
                "n_rows": int(len(data)),
            },
        )
    return pag_matrix, lagged_data, results


def estimate_pag_lpcmci_from_wide(
    data: pd.DataFrame,
    variable_subset: Optional[Sequence[str]] = None,
    tau_max: int = 1,
    pc_alpha: float = 0.05,
    verbosity: int = 0,
    time_pattern: str = r"(.+)_t(\d+)$",
) -> Tuple[PAGMatrix, pd.DataFrame, Dict[str, Any]]:
    """
    Run LPCMCI on a wide panel of short trajectories stored as `var_tk` columns.

    Each row is treated as one independent time series realization.
    """
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.lpcmci import LPCMCI

    tensor, var_names, time_steps = wide_panel_to_multiple_time_series(
        data=data,
        variable_subset=variable_subset,
        time_pattern=time_pattern,
    )

    dataframe = pp.DataFrame(
        data=tensor,
        var_names=var_names,
        analysis_mode="multiple",
    )
    cond_ind_test = ParCorr(significance="fixed_thres")
    lpcmci = LPCMCI(dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=verbosity)
    results = lpcmci.run_lpcmci(tau_max=tau_max, pc_alpha=pc_alpha)

    pag_matrix = lpcmci_graph_to_pagmatrix(
        graph=results["graph"],
        var_names=var_names,
        tau_max=tau_max,
    )
    lagged_data = make_lagged_dataframe_from_multiple(
        tensor=tensor,
        var_names=var_names,
        tau_max=tau_max,
    )
    results["time_steps"] = time_steps
    results["var_names"] = var_names
    return pag_matrix, lagged_data, results


def estimate_pag_lpcmci_from_wide_cached(
    data: pd.DataFrame,
    variable_subset: Optional[Sequence[str]] = None,
    tau_max: int = 1,
    pc_alpha: float = 0.05,
    verbosity: int = 0,
    time_pattern: str = r"(.+)_t(\d+)$",
    *,
    cache_path: Optional[str | Path] = None,
    force_recompute: bool = False,
) -> Tuple[PAGMatrix, pd.DataFrame, Dict[str, Any]]:
    """
    Cached variant of `estimate_pag_lpcmci_from_wide`.
    """
    if cache_path is not None and graph_cache_exists(cache_path) and not force_recompute:
        pag_matrix, lagged_data, raw_results, _ = load_graph_cache(cache_path)
        if lagged_data is None or raw_results is None:
            raise ValueError(f"Cache at '{cache_path}' is missing lagged_data or raw_results.")
        return pag_matrix, lagged_data, raw_results

    pag_matrix, lagged_data, results = estimate_pag_lpcmci_from_wide(
        data=data,
        variable_subset=variable_subset,
        tau_max=tau_max,
        pc_alpha=pc_alpha,
        verbosity=verbosity,
        time_pattern=time_pattern,
    )
    if cache_path is not None:
        save_graph_cache(
            cache_path,
            pag_matrix,
            lagged_data=lagged_data,
            raw_results=results,
            metadata={
                "method": "lpcmci_wide",
                "tau_max": tau_max,
                "pc_alpha": pc_alpha,
                "variable_subset": list(variable_subset) if variable_subset is not None else None,
                "time_pattern": time_pattern,
                "n_rows": int(len(data)),
            },
        )
    return pag_matrix, lagged_data, results


def estimate_lagged_pag_fci_from_wide(
    data: pd.DataFrame,
    variable_subset: Optional[Sequence[str]] = None,
    tau_max: int = 1,
    alpha: float = 0.05,
    time_pattern: str = r"(.+)_t(\d+)$",
) -> Tuple[PAGMatrix, pd.DataFrame, Dict[str, Any]]:
    """
    Faster alternative to LPCMCI: unroll the short trajectories and estimate a
    PAG with FCI directly on the lagged dataframe.
    """
    tensor, var_names, time_steps = wide_panel_to_multiple_time_series(
        data=data,
        variable_subset=variable_subset,
        time_pattern=time_pattern,
    )
    lagged_data = make_lagged_dataframe_from_multiple(
        tensor=tensor,
        var_names=var_names,
        tau_max=tau_max,
    )
    pag_matrix = estimate_pag_fci(lagged_data, alpha=alpha)
    meta = {"var_names": var_names, "time_steps": time_steps, "method": "lagged_fci"}
    return pag_matrix, lagged_data, meta


__all__ = [
    "estimate_pag_fci",
    "estimate_pag_fci_cached",
    "estimate_pag_lpcmci",
    "estimate_pag_lpcmci_cached",
    "estimate_pag_lpcmci_from_wide",
    "estimate_pag_lpcmci_from_wide_cached",
    "estimate_lagged_pag_fci_from_wide",
    "graph_cache_exists",
    "lpcmci_graph_to_pagmatrix",
    "make_lagged_dataframe",
    "make_lagged_dataframe_from_multiple",
    "load_graph_cache",
    "save_graph_cache",
    "wide_panel_to_multiple_time_series",
]
