"""
Experimental continuous-data explanation helpers.

These routines provide a practical scoring layer for continuous outcomes and/or
continuous interventions:

- GCI-style score: a configurable distance/statistic between intervention-group
  target distributions.
- ERCA-style score: select intervention groups by the probability mass assigned
  to a target interval, then score the corresponding distributions with
  a configurable distribution/statistic estimator.

This layer is intended as a pragmatic estimator for explanation. It keeps the
graph-level identifiability check from CIDP, but the numerical scoring itself
is based on interval grouping and distribution comparison rather than the
discrete `evaluate_matrix` pipeline. In particular, it does not currently fit a
structural continuous SEM of the form Y := f(X, U); instead, it compares the
post-intervention target samples induced by candidate intervention regions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Literal, Optional

import numpy as np
import pandas as pd
from scipy.stats import energy_distance, gaussian_kde, wasserstein_distance

try:
    import cma
except Exception:  # pragma: no cover
    cma = None

from .CIDP import cidp
from .PAGUtils import PAGMatrix
from .utils import hellinger


OptimizationMethod = Literal["grid", "coarse_to_fine", "cmaes"]
ERCASelectionMetric = Literal["interval_mass_gap", "distribution_distance", "wasserstein_distance"]
ContinuousScoreMetric = Literal[
    "wasserstein_distance",
    "hellinger_distance",
    "energy_distance",
    "mean_difference",
    "median_difference",
]
ContinuousScoreEstimator = ContinuousScoreMetric | Callable[[np.ndarray, np.ndarray], float]


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series)


def _coerce_interval(value: Any, series: pd.Series) -> pd.Interval:
    if isinstance(value, pd.Interval):
        return value
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return pd.Interval(float(value[0]), float(value[1]), closed="both")
    raise TypeError(
        f"Expected target interval as pd.Interval or (low, high), got {type(value).__name__}."
    )


def _default_target_interval(series: pd.Series, bins: int, strategy: str) -> pd.Interval:
    binned, intervals = _bin_series(series, bins=bins, strategy=strategy)
    mode_label = binned.mode(dropna=True)
    if mode_label.empty:
        lo, hi = float(series.quantile(0.4)), float(series.quantile(0.6))
        return pd.Interval(lo, hi, closed="both")
    label = mode_label.iloc[0]
    for interval in intervals:
        if str(interval) == str(label):
            return interval
    lo, hi = float(series.quantile(0.4)), float(series.quantile(0.6))
    return pd.Interval(lo, hi, closed="both")


def _bin_series(series: pd.Series, bins: int = 5, strategy: str = "quantile") -> tuple[pd.Series, list[pd.Interval]]:
    clean = series.dropna()
    if clean.empty:
        return pd.Series(index=series.index, dtype="object"), []

    bins = max(2, min(int(bins), clean.nunique())) if clean.nunique() > 1 else 1
    if bins <= 1:
        label = f"[{clean.min():.3f}, {clean.max():.3f}]"
        return pd.Series([label] * len(series), index=series.index), []

    if strategy == "quantile":
        binned = pd.qcut(series, q=bins, duplicates="drop")
    elif strategy == "uniform":
        binned = pd.cut(series, bins=bins, duplicates="drop")
    else:
        raise ValueError(f"Unknown binning strategy: {strategy}")

    intervals = list(binned.cat.categories)
    labels = binned.astype(str)
    labels = labels.where(~binned.isna(), other=np.nan)
    return labels, intervals


def _filter_by_evidence(data: pd.DataFrame, evidences: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    evidences = evidences or {}
    filtered = data.copy()
    for node, value in evidences.items():
        if node not in filtered.columns:
            return filtered.iloc[0:0]
        col = filtered[node]
        if isinstance(value, pd.Interval):
            filtered = filtered[(col >= value.left) & (col <= value.right)]
        elif isinstance(value, (tuple, list)) and len(value) == 2 and _is_numeric(col):
            filtered = filtered[(col >= value[0]) & (col <= value[1])]
        else:
            filtered = filtered[col == value]
    return filtered


def _fit_kde(values: np.ndarray) -> Optional[gaussian_kde]:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return None
    if np.allclose(values, values[0]):
        return None
    try:
        return gaussian_kde(values)
    except Exception:
        return None


def _interval_mass(samples: np.ndarray, interval: pd.Interval, use_kde: bool = True) -> float:
    samples = np.asarray(samples, dtype=float)
    if len(samples) == 0:
        return np.nan

    kde = _fit_kde(samples) if use_kde else None
    if kde is not None:
        grid = np.linspace(interval.left, interval.right, 256)
        density = kde(grid)
        mass = np.trapz(density, grid)
        return float(max(0.0, min(1.0, mass)))

    return float(np.mean((samples >= interval.left) & (samples <= interval.right)))


def _normalize_probabilities(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    total = float(values.sum())
    if total <= 0.0:
        return np.zeros_like(values, dtype=float)
    return values / total


def _histogram_probabilities(samples: np.ndarray, bins: int = 32) -> np.ndarray:
    samples = np.asarray(samples, dtype=float)
    if len(samples) == 0:
        return np.array([], dtype=float)
    combined = np.asarray(samples, dtype=float)
    if len(np.unique(combined)) <= 1:
        return np.array([1.0], dtype=float)
    hist, _ = np.histogram(combined, bins=max(4, int(bins)))
    return _normalize_probabilities(hist)


def _hellinger_distance_from_samples(samples_a: np.ndarray, samples_b: np.ndarray, bins: int = 32) -> float:
    a = np.asarray(samples_a, dtype=float)
    b = np.asarray(samples_b, dtype=float)
    if len(a) == 0 or len(b) == 0:
        return np.nan
    if len(np.unique(np.concatenate([a, b]))) <= 1:
        return 0.0
    edges = np.histogram_bin_edges(np.concatenate([a, b]), bins=max(4, int(bins)))
    hist_a, _ = np.histogram(a, bins=edges)
    hist_b, _ = np.histogram(b, bins=edges)
    return float(hellinger(_normalize_probabilities(hist_a), _normalize_probabilities(hist_b)))


def _resolve_score_estimator_name(score_estimator: ContinuousScoreEstimator) -> str:
    if callable(score_estimator):
        return getattr(score_estimator, "__name__", "custom_estimator")
    return str(score_estimator)


def _score_sample_sets(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    score_estimator: ContinuousScoreEstimator,
    histogram_bins: int,
) -> tuple[float, str]:
    metric_name = _resolve_score_estimator_name(score_estimator)
    a = np.asarray(samples_a, dtype=float)
    b = np.asarray(samples_b, dtype=float)

    if callable(score_estimator):
        return float(score_estimator(a, b)), metric_name

    if score_estimator == "wasserstein_distance":
        return float(wasserstein_distance(a, b)), metric_name
    if score_estimator == "hellinger_distance":
        return _hellinger_distance_from_samples(a, b, bins=histogram_bins), metric_name
    if score_estimator == "energy_distance":
        return float(energy_distance(a, b)), metric_name
    if score_estimator == "mean_difference":
        return float(abs(np.mean(a) - np.mean(b))), metric_name
    if score_estimator == "median_difference":
        return float(abs(np.median(a) - np.median(b))), metric_name
    raise ValueError(f"Unknown continuous score estimator: {score_estimator}")


def _merge_intervals(intervals: list[pd.Interval]) -> pd.Interval:
    if not intervals:
        raise ValueError("Expected at least one interval to merge.")
    return pd.Interval(
        float(intervals[0].left),
        float(intervals[-1].right),
        closed="both",
    )


def _intervals_overlap(a: pd.Interval, b: pd.Interval) -> bool:
    return not (a.right < b.left or b.right < a.left)


def _make_window_groups(
    x: pd.Series,
    y: pd.Series,
    *,
    bins: int,
    strategy: str,
    min_bin_size: int,
    max_window_bins: int,
) -> tuple[Dict[str, np.ndarray], Dict[str, pd.Interval]]:
    binned = pd.qcut(x, q=bins, duplicates="drop") if strategy == "quantile" else pd.cut(x, bins=bins, duplicates="drop")
    intervals = list(binned.cat.categories)
    if not intervals:
        return {}, {}

    groups: Dict[str, np.ndarray] = {}
    interval_map: Dict[str, pd.Interval] = {}
    max_window_bins = max(1, min(max_window_bins, len(intervals)))

    for start in range(len(intervals)):
        for width in range(1, max_window_bins + 1):
            end = start + width
            if end > len(intervals):
                break
            window = intervals[start:end]
            merged = _merge_intervals(window)
            mask = (x >= merged.left) & (x <= merged.right)
            samples = y.loc[mask].dropna().to_numpy(dtype=float)
            if len(samples) < min_bin_size:
                continue
            label = str(merged)
            groups[label] = samples
            interval_map[label] = merged
    return groups, interval_map


def _group_target_samples(
    data: pd.DataFrame,
    intervention_node: str,
    target_node: str,
    bins: int,
    strategy: str,
    min_bin_size: int,
    intervention_search: str = "bin_pairs",
    max_window_bins: int = 2,
) -> tuple[Dict[str, np.ndarray], Dict[str, pd.Interval]]:
    if intervention_node not in data.columns or target_node not in data.columns:
        return {}, {}

    x = data[intervention_node]
    y = data[target_node]

    if _is_numeric(x):
        if intervention_search == "window_search":
            return _make_window_groups(
                x,
                y,
                bins=bins,
                strategy=strategy,
                min_bin_size=min_bin_size,
                max_window_bins=max_window_bins,
            )
        x_labels, intervals = _bin_series(x, bins=bins, strategy=strategy)
        interval_map = {str(interval): interval for interval in intervals}
    else:
        x_labels = x.astype(str)
        interval_map = {}

    groups: Dict[str, np.ndarray] = {}
    for label in sorted(v for v in pd.unique(x_labels.dropna()) if v is not None):
        mask = x_labels == label
        samples = y.loc[mask].dropna().to_numpy(dtype=float if _is_numeric(y) else object)
        if len(samples) >= min_bin_size:
            groups[str(label)] = samples

    return groups, interval_map


@dataclass
class IntervalCandidate:
    label: str
    interval: pd.Interval
    q_left: float
    q_right: float


@dataclass
class IntervalSearchResult:
    score: float
    objective_value: float
    candidate_a: IntervalCandidate
    candidate_b: IntervalCandidate
    samples_a: np.ndarray
    samples_b: np.ndarray
    representative_values: tuple[float, float]
    mass_a: float | None
    mass_b: float | None
    note: str


def _interval_from_quantiles(series: pd.Series, q_left: float, q_right: float) -> Optional[pd.Interval]:
    q_left = float(np.clip(q_left, 0.0, 1.0))
    q_right = float(np.clip(q_right, 0.0, 1.0))
    if q_right <= q_left:
        return None
    left = float(series.quantile(q_left))
    right = float(series.quantile(q_right))
    if not np.isfinite(left) or not np.isfinite(right) or right <= left:
        return None
    return pd.Interval(left, right, closed="both")


def _candidate_from_quantiles(series: pd.Series, q_left: float, q_right: float) -> Optional[IntervalCandidate]:
    interval = _interval_from_quantiles(series, q_left, q_right)
    if interval is None:
        return None
    label = str(interval)
    return IntervalCandidate(
        label=label,
        interval=interval,
        q_left=float(q_left),
        q_right=float(q_right),
    )


def _generate_quantile_candidates(
    series: pd.Series,
    *,
    grid_size: int,
    max_window_bins: int,
    q_min: float = 0.0,
    q_max: float = 1.0,
) -> list[IntervalCandidate]:
    q_min = float(np.clip(q_min, 0.0, 1.0))
    q_max = float(np.clip(q_max, 0.0, 1.0))
    if q_max <= q_min:
        return []

    edges = np.linspace(q_min, q_max, max(3, int(grid_size)) + 1)
    max_window_bins = max(1, min(int(max_window_bins), len(edges) - 1))
    candidates: list[IntervalCandidate] = []
    seen: set[tuple[float, float]] = set()

    for start in range(len(edges) - 1):
        for width in range(1, max_window_bins + 1):
            end = start + width
            if end >= len(edges):
                break
            q_left = float(edges[start])
            q_right = float(edges[end])
            candidate = _candidate_from_quantiles(series, q_left, q_right)
            if candidate is None:
                continue
            key = (round(candidate.interval.left, 10), round(candidate.interval.right, 10))
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
    return candidates


def _evaluate_interval_pair(
    x: pd.Series,
    y: pd.Series,
    candidate_a: IntervalCandidate,
    candidate_b: IntervalCandidate,
    *,
    score_type: str,
    target_interval: Optional[pd.Interval],
    min_bin_size: int,
    use_kde: bool,
    erca_selection_metric: ERCASelectionMetric,
    score_estimator: ContinuousScoreEstimator,
    histogram_bins: int,
) -> Optional[IntervalSearchResult]:
    if _intervals_overlap(candidate_a.interval, candidate_b.interval):
        return None

    mask_a = (x >= candidate_a.interval.left) & (x <= candidate_a.interval.right)
    mask_b = (x >= candidate_b.interval.left) & (x <= candidate_b.interval.right)
    samples_a = y.loc[mask_a].dropna().to_numpy(dtype=float)
    samples_b = y.loc[mask_b].dropna().to_numpy(dtype=float)
    if len(samples_a) < min_bin_size or len(samples_b) < min_bin_size:
        return None

    x_a = x.loc[mask_a].dropna().to_numpy(dtype=float)
    x_b = x.loc[mask_b].dropna().to_numpy(dtype=float)
    if len(x_a) == 0 or len(x_b) == 0:
        return None

    score, metric_name = _score_sample_sets(
        samples_a,
        samples_b,
        score_estimator=score_estimator,
        histogram_bins=histogram_bins,
    )
    rep_values = (float(np.median(x_a)), float(np.median(x_b)))

    if score_type == "gci":
        return IntervalSearchResult(
            score=score,
            objective_value=score,
            candidate_a=candidate_a,
            candidate_b=candidate_b,
            samples_a=samples_a,
            samples_b=samples_b,
            representative_values=rep_values,
            mass_a=None,
            mass_b=None,
            note=f"optimized pair by {metric_name}",
        )

    if target_interval is None:
        raise ValueError("ERCA-style search requires a target interval.")

    mass_a = _interval_mass(samples_a, target_interval, use_kde=use_kde)
    mass_b = _interval_mass(samples_b, target_interval, use_kde=use_kde)
    if np.isnan(mass_a) or np.isnan(mass_b):
        return None

    objective_value = (
        abs(float(mass_a) - float(mass_b))
        if erca_selection_metric == "interval_mass_gap"
        else score
    )

    if mass_b > mass_a:
        candidate_a, candidate_b = candidate_b, candidate_a
        samples_a, samples_b = samples_b, samples_a
        rep_values = (rep_values[1], rep_values[0])
        mass_a, mass_b = mass_b, mass_a

    return IntervalSearchResult(
        score=score,
        objective_value=float(objective_value),
        candidate_a=candidate_a,
        candidate_b=candidate_b,
        samples_a=samples_a,
        samples_b=samples_b,
        representative_values=rep_values,
        mass_a=float(mass_a),
        mass_b=float(mass_b),
        note=f"optimized pair by target-interval contrast, scored with {metric_name}"
        if erca_selection_metric == "interval_mass_gap"
        else f"optimized pair directly by {metric_name} under the ERCA target interval",
    )


def _best_over_candidates(
    x: pd.Series,
    y: pd.Series,
    candidates_a: list[IntervalCandidate],
    candidates_b: Optional[list[IntervalCandidate]] = None,
    *,
    score_type: str,
    target_interval: Optional[pd.Interval],
    min_bin_size: int,
    use_kde: bool,
    erca_selection_metric: ERCASelectionMetric,
    score_estimator: ContinuousScoreEstimator,
    histogram_bins: int,
) -> Optional[IntervalSearchResult]:
    candidates_b = candidates_b or candidates_a
    best: Optional[IntervalSearchResult] = None

    for idx_a, candidate_a in enumerate(candidates_a):
        iter_b = candidates_b if candidates_b is not candidates_a else candidates_b[idx_a + 1 :]
        for candidate_b in iter_b:
            result = _evaluate_interval_pair(
                x,
                y,
                candidate_a,
                candidate_b,
                score_type=score_type,
                target_interval=target_interval,
                min_bin_size=min_bin_size,
                use_kde=use_kde,
                erca_selection_metric=erca_selection_metric,
                score_estimator=score_estimator,
                histogram_bins=histogram_bins,
            )
            if result is None:
                continue
            if best is None or result.objective_value > best.objective_value:
                best = result
    return best


def _search_grid_pairs(
    x: pd.Series,
    y: pd.Series,
    *,
    bins: int,
    max_window_bins: int,
    score_type: str,
    target_interval: Optional[pd.Interval],
    min_bin_size: int,
    use_kde: bool,
    erca_selection_metric: ERCASelectionMetric,
    score_estimator: ContinuousScoreEstimator,
    histogram_bins: int,
) -> Optional[IntervalSearchResult]:
    candidates = _generate_quantile_candidates(
        x,
        grid_size=bins,
        max_window_bins=max_window_bins,
    )
    return _best_over_candidates(
        x,
        y,
        candidates,
        score_type=score_type,
        target_interval=target_interval,
        min_bin_size=min_bin_size,
        use_kde=use_kde,
        erca_selection_metric=erca_selection_metric,
        score_estimator=score_estimator,
        histogram_bins=histogram_bins,
    )


def _search_coarse_to_fine_pairs(
    x: pd.Series,
    y: pd.Series,
    *,
    bins: int,
    max_window_bins: int,
    score_type: str,
    target_interval: Optional[pd.Interval],
    min_bin_size: int,
    use_kde: bool,
    erca_selection_metric: ERCASelectionMetric,
    refine_levels: int,
    refine_factor: int,
    score_estimator: ContinuousScoreEstimator,
    histogram_bins: int,
) -> Optional[IntervalSearchResult]:
    best = _search_grid_pairs(
        x,
        y,
        bins=bins,
        max_window_bins=max_window_bins,
        score_type=score_type,
        target_interval=target_interval,
        min_bin_size=min_bin_size,
        use_kde=use_kde,
        erca_selection_metric=erca_selection_metric,
        score_estimator=score_estimator,
        histogram_bins=histogram_bins,
    )
    if best is None:
        return None

    current = best
    for level in range(max(0, refine_levels)):
        base_step = 1.0 / max(4, bins * (refine_factor ** level))
        pad_a = max(base_step, current.candidate_a.q_right - current.candidate_a.q_left)
        pad_b = max(base_step, current.candidate_b.q_right - current.candidate_b.q_left)

        cand_a = _generate_quantile_candidates(
            x,
            grid_size=max(4, bins * refine_factor),
            max_window_bins=max_window_bins,
            q_min=max(0.0, current.candidate_a.q_left - pad_a),
            q_max=min(1.0, current.candidate_a.q_right + pad_a),
        )
        cand_b = _generate_quantile_candidates(
            x,
            grid_size=max(4, bins * refine_factor),
            max_window_bins=max_window_bins,
            q_min=max(0.0, current.candidate_b.q_left - pad_b),
            q_max=min(1.0, current.candidate_b.q_right + pad_b),
        )
        local_best = _best_over_candidates(
            x,
            y,
            cand_a,
            cand_b,
            score_type=score_type,
            target_interval=target_interval,
            min_bin_size=min_bin_size,
            use_kde=use_kde,
            erca_selection_metric=erca_selection_metric,
            score_estimator=score_estimator,
            histogram_bins=histogram_bins,
        )
        if local_best is not None and local_best.objective_value >= current.objective_value:
            current = local_best

    current.note = f"{current.note}; search=coarse_to_fine"
    return current


def _search_cmaes_pairs(
    x: pd.Series,
    y: pd.Series,
    *,
    bins: int,
    max_window_bins: int,
    score_type: str,
    target_interval: Optional[pd.Interval],
    min_bin_size: int,
    use_kde: bool,
    erca_selection_metric: ERCASelectionMetric,
    refine_levels: int,
    refine_factor: int,
    cma_sigma: float,
    cma_max_evals: int,
    random_seed: Optional[int],
    score_estimator: ContinuousScoreEstimator,
    histogram_bins: int,
) -> Optional[IntervalSearchResult]:
    if cma is None:
        fallback = _search_coarse_to_fine_pairs(
            x,
            y,
            bins=bins,
            max_window_bins=max_window_bins,
            score_type=score_type,
            target_interval=target_interval,
            min_bin_size=min_bin_size,
            use_kde=use_kde,
            erca_selection_metric=erca_selection_metric,
            refine_levels=refine_levels,
            refine_factor=refine_factor,
            score_estimator=score_estimator,
            histogram_bins=histogram_bins,
        )
        if fallback is not None:
            fallback.note = f"{fallback.note}; cma unavailable, fell back to coarse_to_fine"
        return fallback

    initial = _search_coarse_to_fine_pairs(
        x,
        y,
        bins=bins,
        max_window_bins=max_window_bins,
        score_type=score_type,
        target_interval=target_interval,
        min_bin_size=min_bin_size,
        use_kde=use_kde,
        erca_selection_metric=erca_selection_metric,
        refine_levels=max(1, refine_levels),
        refine_factor=refine_factor,
        score_estimator=score_estimator,
        histogram_bins=histogram_bins,
    )
    mean = (
        np.array(
            [
                initial.candidate_a.q_left,
                initial.candidate_a.q_right,
                initial.candidate_b.q_left,
                initial.candidate_b.q_right,
            ],
            dtype=float,
        )
        if initial is not None
        else np.array([0.10, 0.30, 0.70, 0.90], dtype=float)
    )

    best = initial

    def objective(params: np.ndarray) -> float:
        nonlocal best
        q = np.sort(np.clip(np.asarray(params, dtype=float), 0.0, 1.0))
        candidate_a = _candidate_from_quantiles(x, q[0], q[1])
        candidate_b = _candidate_from_quantiles(x, q[2], q[3])
        if candidate_a is None or candidate_b is None:
            return 1e6
        result = _evaluate_interval_pair(
            x,
            y,
            candidate_a,
            candidate_b,
            score_type=score_type,
            target_interval=target_interval,
            min_bin_size=min_bin_size,
            use_kde=use_kde,
            erca_selection_metric=erca_selection_metric,
            score_estimator=score_estimator,
            histogram_bins=histogram_bins,
        )
        if result is None:
            return 1e6
        if best is None or result.objective_value > best.objective_value:
            best = result
        return -float(result.objective_value)

    options = {
        "bounds": [0.0, 1.0],
        "seed": random_seed,
        "verbose": -9,
        "maxfevals": int(cma_max_evals),
    }
    es = cma.CMAEvolutionStrategy(mean, float(cma_sigma), options)
    while not es.stop():
        solutions = es.ask()
        values = [objective(sol) for sol in solutions]
        es.tell(solutions, values)

    if best is not None:
        best.note = f"{best.note}; search=cmaes"
    return best


@dataclass
class ContinuousImpactResult:
    score: float
    best_explanation: list[Any]
    total_groups: Dict[str, np.ndarray]
    interval_mass: Dict[str, float] | None
    interval: pd.Interval | None
    intervention_intervals: Dict[str, pd.Interval] | None
    best_pair_values: tuple[float, float] | None
    best_pair_intervals: tuple[pd.Interval, pd.Interval] | None
    objective_value: float | None
    optimization_method: str
    metric_name: str
    note: str
    debug_info: Optional[Dict[str, Any]] = None


def get_continuous_node_impact(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    intervention_node: str,
    evidences: Optional[Dict[str, Any]] = None,
    target_interval: Any = None,
    bins: int = 5,
    strategy: str = "quantile",
    min_bin_size: int = 20,
    use_kde: bool = True,
    score_type: str = "gci",
    optimization_method: OptimizationMethod = "coarse_to_fine",
    intervention_search: str = "bin_pairs",
    max_window_bins: int = 2,
    refine_levels: int = 2,
    refine_factor: int = 3,
    cma_sigma: float = 0.18,
    cma_max_evals: int = 120,
    random_seed: Optional[int] = None,
    erca_selection_metric: ERCASelectionMetric = "interval_mass_gap",
    score_estimator: ContinuousScoreEstimator = "wasserstein_distance",
    histogram_bins: int = 32,
    require_identifiable: bool = True,
    debug_mode: bool = False,
) -> ContinuousImpactResult:
    evidences = evidences or {}

    if intervention_search == "bin_pairs" and optimization_method == "coarse_to_fine":
        resolved_method: OptimizationMethod = "grid"
        resolved_max_window_bins = 1
    elif intervention_search == "window_search" and optimization_method == "coarse_to_fine":
        resolved_method = "grid"
        resolved_max_window_bins = max_window_bins
    else:
        resolved_method = optimization_method
        resolved_max_window_bins = max_window_bins

    metric_name = _resolve_score_estimator_name(score_estimator)

    if require_identifiable:
        id_result = cidp(
            G,
            x=intervention_node,
            y=target_node,
            z=list(evidences.keys()) if evidences else None,
            verbose=False,
        )
        if not id_result["id"]:
            return ContinuousImpactResult(
                score=np.nan,
                best_explanation=[],
                total_groups={},
                interval_mass=None,
                interval=None,
                intervention_intervals=None,
                best_pair_values=None,
                best_pair_intervals=None,
                objective_value=None,
                optimization_method=resolved_method,
                metric_name=metric_name,
                note="effect not identifiable according to CIDP",
            )

    filtered = _filter_by_evidence(data, evidences)
    if filtered.empty:
        return ContinuousImpactResult(
            score=np.nan,
            best_explanation=[],
            total_groups={},
            interval_mass=None,
            interval=None,
            intervention_intervals=None,
            best_pair_values=None,
            best_pair_intervals=None,
            objective_value=None,
            optimization_method=resolved_method,
            metric_name=metric_name,
            note="no samples remain after evidence filtering",
        )

    if not _is_numeric(filtered[target_node]):
        raise TypeError("Continuous scoring requires a numeric target variable.")

    interval = (
        _coerce_interval(target_interval, filtered[target_node])
        if target_interval is not None
        else _default_target_interval(
            filtered[target_node],
            bins=min(4, bins),
            strategy=strategy,
        )
        if score_type == "erca"
        else None
    )

    if _is_numeric(filtered[intervention_node]) and resolved_method in {"coarse_to_fine", "cmaes", "grid"}:
        search_result: Optional[IntervalSearchResult]
        if resolved_method == "grid":
            search_result = _search_grid_pairs(
                filtered[intervention_node],
                filtered[target_node],
                bins=bins,
                max_window_bins=resolved_max_window_bins,
                score_type=score_type,
                target_interval=interval,
                min_bin_size=min_bin_size,
                use_kde=use_kde,
                erca_selection_metric=erca_selection_metric,
                score_estimator=score_estimator,
                histogram_bins=histogram_bins,
            )
        elif resolved_method == "cmaes":
            search_result = _search_cmaes_pairs(
                filtered[intervention_node],
                filtered[target_node],
                bins=bins,
                max_window_bins=resolved_max_window_bins,
                score_type=score_type,
                target_interval=interval,
                min_bin_size=min_bin_size,
                use_kde=use_kde,
                erca_selection_metric=erca_selection_metric,
                refine_levels=refine_levels,
                refine_factor=refine_factor,
                cma_sigma=cma_sigma,
                cma_max_evals=cma_max_evals,
                random_seed=random_seed,
                score_estimator=score_estimator,
                histogram_bins=histogram_bins,
            )
        else:
            search_result = _search_coarse_to_fine_pairs(
                filtered[intervention_node],
                filtered[target_node],
                bins=bins,
                max_window_bins=resolved_max_window_bins,
                score_type=score_type,
                target_interval=interval,
                min_bin_size=min_bin_size,
                use_kde=use_kde,
                erca_selection_metric=erca_selection_metric,
                refine_levels=refine_levels,
                refine_factor=refine_factor,
                score_estimator=score_estimator,
                histogram_bins=histogram_bins,
            )

        if search_result is not None:
            interval_mass = None
            if score_type == "erca":
                interval_mass = {
                    search_result.candidate_a.label: search_result.mass_a,
                    search_result.candidate_b.label: search_result.mass_b,
                }
            return ContinuousImpactResult(
                score=float(search_result.score),
                best_explanation=[search_result.candidate_a.label, search_result.candidate_b.label],
                total_groups={
                    search_result.candidate_a.label: search_result.samples_a,
                    search_result.candidate_b.label: search_result.samples_b,
                },
                interval_mass=interval_mass,
                interval=interval,
                intervention_intervals={
                    search_result.candidate_a.label: search_result.candidate_a.interval,
                    search_result.candidate_b.label: search_result.candidate_b.interval,
                },
                best_pair_values=search_result.representative_values,
                best_pair_intervals=(search_result.candidate_a.interval, search_result.candidate_b.interval),
                objective_value=float(search_result.objective_value),
                optimization_method=resolved_method,
                metric_name=metric_name,
                note=search_result.note,
                debug_info={
                    "resolved_method": resolved_method,
                    "score_estimator": metric_name,
                    "score_type": score_type,
                    "target_interval": interval,
                    "search_result": search_result,
                    "filtered_rows": len(filtered),
                }
                if debug_mode
                else None,
            )

    groups, intervention_intervals = _group_target_samples(
        filtered,
        intervention_node=intervention_node,
        target_node=target_node,
        bins=bins,
        strategy=strategy,
        min_bin_size=min_bin_size,
        intervention_search=intervention_search,
        max_window_bins=resolved_max_window_bins,
    )

    if len(groups) < 2:
        return ContinuousImpactResult(
            score=np.nan,
            best_explanation=[],
            total_groups=groups,
            interval_mass=None,
            interval=interval,
            intervention_intervals=intervention_intervals,
            best_pair_values=None,
            best_pair_intervals=None,
            objective_value=None,
            optimization_method=resolved_method,
            metric_name=metric_name,
            note="fewer than two intervention groups available",
        )

    if score_type == "gci":
        best_pair: tuple[str, str] | None = None
        best_score = -np.inf
        for a_name, a_samples in groups.items():
            for b_name, b_samples in groups.items():
                if a_name >= b_name:
                    continue
                if intervention_search == "window_search":
                    interval_a = intervention_intervals.get(a_name)
                    interval_b = intervention_intervals.get(b_name)
                    if interval_a is not None and interval_b is not None and _intervals_overlap(interval_a, interval_b):
                        continue
                dist, _ = _score_sample_sets(
                    a_samples,
                    b_samples,
                    score_estimator=score_estimator,
                    histogram_bins=histogram_bins,
                )
                if dist > best_score:
                    best_score = dist
                    best_pair = (a_name, b_name)
        return ContinuousImpactResult(
            score=float(best_score),
            best_explanation=list(best_pair) if best_pair else [],
            total_groups=groups,
            interval_mass=None,
            interval=interval,
            intervention_intervals=intervention_intervals,
            best_pair_values=None,
            best_pair_intervals=None,
            objective_value=float(best_score) if np.isfinite(best_score) else None,
            optimization_method=resolved_method,
            metric_name=metric_name,
            note=f"continuous GCI via {metric_name} over searched intervention intervals",
            debug_info={
                "resolved_method": resolved_method,
                "score_estimator": metric_name,
                "score_type": score_type,
                "groups": groups,
                "filtered_rows": len(filtered),
            }
            if debug_mode
            else None,
        )

    masses = {
        group: _interval_mass(samples, interval, use_kde=use_kde)
        for group, samples in groups.items()
    }
    valid = {group: mass for group, mass in masses.items() if not np.isnan(mass)}
    if len(valid) < 2:
        return ContinuousImpactResult(
            score=np.nan,
            best_explanation=[],
            total_groups=groups,
            interval_mass=masses,
            interval=interval,
            intervention_intervals=intervention_intervals,
            best_pair_values=None,
            best_pair_intervals=None,
            objective_value=None,
            optimization_method=resolved_method,
            metric_name=metric_name,
            note="interval probabilities could not be estimated for at least two groups",
        )

    best_group = max(valid, key=valid.get)
    worst_group = min(valid, key=valid.get)
    score, _ = _score_sample_sets(
        groups[best_group],
        groups[worst_group],
        score_estimator=score_estimator,
        histogram_bins=histogram_bins,
    )
    near_best = [group for group, mass in valid.items() if mass >= 0.95 * valid[best_group]]
    return ContinuousImpactResult(
        score=score,
        best_explanation=[best_group, worst_group],
        total_groups=groups,
        interval_mass=masses,
        interval=interval,
        intervention_intervals=intervention_intervals,
        best_pair_values=None,
        best_pair_intervals=(
            intervention_intervals[best_group],
            intervention_intervals[worst_group],
        ) if intervention_intervals and best_group in intervention_intervals and worst_group in intervention_intervals else None,
        objective_value=float(abs(valid[best_group] - valid[worst_group])),
        optimization_method=resolved_method,
        metric_name=metric_name,
        note=f"continuous ERCA via target intervals plus {metric_name} across intervention intervals",
        debug_info={
            "resolved_method": resolved_method,
            "score_estimator": metric_name,
            "score_type": score_type,
            "target_interval": interval,
            "masses": masses,
            "filtered_rows": len(filtered),
        }
        if debug_mode
        else None,
    )


__all__ = ["ContinuousImpactResult", "get_continuous_node_impact"]
