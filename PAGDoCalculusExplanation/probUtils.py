"""
evaluator.py  –  Compute the numerical value of a causal effect from Qop and data.

The Qop dict returned by idp/cidp is a computation graph where each entry is one
of four operation types:

    type = "none"    →  Q[C] = P_{interv}(var)
                        = observational marginal / conditional after marginalizing
                          over all variables not in `var` and not in `interv`
                        In practice, since interv variables are intervened on,
                        this is simply the marginal P(var) from data
                        (interventions on other variables don't affect this term
                        because they were already marginalized away by the algo).

    type = "prop6"   →  Q[T\B] = Q[T](T) / Q[T](B | T \ PossDe(B))
                        Both numerator and denominator come from the SAME
                        interventional distribution Q[T], identified by
                        the key `frozenset(interv)` in Qop.
                        num  = marginal P_{interv}(num_var)
                        den  = conditional P_{interv}(den_var | den_cond)

    type = "prop7"   →  Q[C] = Q[R_B] * Q[R_{C\R_B}] / Q[R_inter]
                        Each factor is looked up by its frozenset key.

    type = "sumset"  →  P_X(Y) = Σ_{D\Y}  Q[D]
                        Sum the Prop6/7/none result over the sumset variables.

    type = "frac_cond" (CIDP only)
                     →  P_X(Y|Z) = P_X(Y,Z) / Σ_Y P_X(Y,Z)

All distributions are computed from `data` (a pd.DataFrame) using the
`pgmpy` BayesianNetwork fitted to data, or directly from empirical frequencies.

Usage
-----
    result = cidp(amat, 'X', 'Y', 'Z')
    if result['id']:
        value = evaluate(result, data, var_names)
        # value is a pd.Series indexed by the values of Y (query target)
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


def _collect_qop_variables(
    idp_result: Dict[str, Any],
    data_columns: List[str],
    y: "List[str] | None" = None,
    z: "List[str] | None" = None,
) -> List[str]:
    """
    Collect the data columns that participate in the identified query.

    We include query variables (X, Y, Z) and every concrete data column that
    appears anywhere inside the Qop structure. This keeps the type detection
    aligned with the variables actually touched by the evaluator.
    """
    cols = set()
    data_cols = set(data_columns)

    if y:
        cols.update(c for c in y if c in data_cols)
    if z:
        cols.update(c for c in z if c in data_cols)

    query_key = idp_result.get("query_key", frozenset())
    cols.update(c for c in query_key if c in data_cols and "__" not in c)

    def visit(value):
        if isinstance(value, str):
            if value in data_cols and "__" not in value:
                cols.add(value)
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                visit(item)
            return
        if isinstance(value, dict):
            for item in value.values():
                visit(item)

    for entry in idp_result.get("Qop", {}).values():
        visit(entry)

    return sorted(cols)


def _infer_variable_types(
    data: pd.DataFrame,
    columns: List[str],
    variable_types: "Dict[str, str] | None" = None,
    discrete_unique_threshold: int = 12,
    discrete_ratio_threshold: float = 0.05,
) -> Dict[str, str]:
    """
    Infer variable types for the columns used by the evaluator.

    Returns a dict mapping each column to one of: 'discrete', 'continuous'.
    Explicit `variable_types` entries override inference.
    """
    inferred: Dict[str, str] = {}
    variable_types = variable_types or {}

    for col in columns:
        if col not in data.columns:
            continue

        explicit = variable_types.get(col)
        if explicit is not None:
            explicit_norm = str(explicit).strip().lower()
            if explicit_norm not in {"discrete", "continuous"}:
                raise ValueError(
                    f"Unsupported variable type {explicit!r} for column {col!r}. "
                    "Use 'discrete' or 'continuous'."
                )
            inferred[col] = explicit_norm
            continue

        series = data[col]
        non_null = series.dropna()
        nunique = non_null.nunique(dropna=True)
        n = len(non_null)

        if (
            pd.api.types.is_bool_dtype(series)
            or pd.api.types.is_object_dtype(series)
            or pd.api.types.is_categorical_dtype(series)
        ):
            inferred[col] = "discrete"
            continue

        if pd.api.types.is_integer_dtype(series):
            if nunique <= discrete_unique_threshold:
                inferred[col] = "discrete"
            elif n > 0 and (nunique / n) <= discrete_ratio_threshold:
                inferred[col] = "discrete"
            else:
                inferred[col] = "continuous"
            continue

        if (
            pd.api.types.is_float_dtype(series)
            or pd.api.types.is_datetime64_any_dtype(series)
            or pd.api.types.is_timedelta64_dtype(series)
        ):
            inferred[col] = "continuous"
            continue

        inferred[col] = "discrete" if nunique <= discrete_unique_threshold else "continuous"

    return inferred


def _coerce_continuous_series_to_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.Series(series.view("int64"), index=series.index, name=series.name)
    if pd.api.types.is_timedelta64_dtype(series):
        return pd.Series(series.view("int64"), index=series.index, name=series.name)
    return pd.to_numeric(series, errors="coerce")


def _discretize_continuous_data(
    data: pd.DataFrame,
    variable_types: Dict[str, str],
    bins: int = 8,
    strategy: str = "quantile",
) -> tuple[pd.DataFrame, Dict[str, dict]]:
    """
    Discretise continuous variables into categorical bins.

    The evaluator remains discrete internally; this helper prepares a binned
    table whenever the query touches continuous variables.
    """
    if bins < 2:
        raise ValueError("`continuous_bins` must be at least 2.")

    if strategy not in {"quantile", "uniform"}:
        raise ValueError("`continuous_strategy` must be 'quantile' or 'uniform'.")

    data_disc = data.copy()
    metadata: Dict[str, dict] = {}

    for col, kind in variable_types.items():
        if kind != "continuous" or col not in data_disc.columns:
            continue

        numeric = _coerce_continuous_series_to_numeric(data_disc[col])
        non_null = numeric.dropna()
        unique_count = non_null.nunique(dropna=True)

        if unique_count <= 1:
            const_value = non_null.iloc[0] if not non_null.empty else np.nan
            replacement = pd.Series(["constant"], index=data_disc.index, dtype="object")
            replacement[numeric.isna()] = np.nan
            data_disc[col] = replacement
            metadata[col] = {
                "kind": "continuous_binned",
                "strategy": "constant",
                "bins_requested": bins,
                "bins_created": 1,
                "labels": ["constant"],
                "constant_value": const_value,
            }
            continue

        try:
            if strategy == "quantile":
                binned = pd.qcut(numeric, q=bins, duplicates="drop")
            else:
                binned = pd.cut(numeric, bins=bins, duplicates="drop")
        except Exception:
            binned = pd.cut(numeric, bins=min(bins, unique_count), duplicates="drop")

        labels = list(binned.cat.categories)
        data_disc[col] = binned.astype("object")
        metadata[col] = {
            "kind": "continuous_binned",
            "strategy": strategy,
            "bins_requested": bins,
            "bins_created": len(labels),
            "labels": labels,
        }

    return data_disc, metadata


def _map_value_to_discretized_label(value: Any, bin_info: dict):
    if value is None or pd.isna(value):
        return value

    strategy = bin_info.get("strategy")
    if strategy == "constant":
        return "constant"

    labels = bin_info.get("labels", [])
    for label in labels:
        try:
            if value in label:
                return label
        except TypeError:
            continue

    if labels:
        try:
            numeric_value = float(value)
            left_distance = abs(numeric_value - labels[0].left)
            right_distance = abs(numeric_value - labels[-1].right)
            if numeric_value < labels[0].left:
                return labels[0]
            if numeric_value > labels[-1].right:
                return labels[-1]
            nearest = min(
                labels,
                key=lambda interval: min(
                    abs(numeric_value - interval.left),
                    abs(numeric_value - interval.right),
                ),
            )
            return nearest
        except Exception:
            pass

    return value


def _prepare_type_aware_data(
    idp_result: Dict[str, Any],
    data: pd.DataFrame,
    y: "List[str] | None" = None,
    z: "List[str] | None" = None,
    variable_types: "Dict[str, str] | None" = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
    discrete_unique_threshold: int = 12,
    discrete_ratio_threshold: float = 0.05,
) -> tuple[pd.DataFrame, Dict[str, str], str, Dict[str, dict]]:
    used_columns = _collect_qop_variables(
        idp_result=idp_result,
        data_columns=list(data.columns),
        y=y,
        z=z,
    )
    inferred_types = _infer_variable_types(
        data=data,
        columns=used_columns,
        variable_types=variable_types,
        discrete_unique_threshold=discrete_unique_threshold,
        discrete_ratio_threshold=discrete_ratio_threshold,
    )

    if not inferred_types:
        return data, {}, "discrete", {}

    unique_types = set(inferred_types.values())
    if unique_types == {"discrete"}:
        return data, inferred_types, "discrete", {}

    mode = "continuous" if unique_types == {"continuous"} else "mixed"
    data_prepared, binning_info = _discretize_continuous_data(
        data=data,
        variable_types=inferred_types,
        bins=continuous_bins,
        strategy=continuous_strategy,
    )
    return data_prepared, inferred_types, mode, binning_info


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def evaluate(
    idp_result: Dict[str, Any],
    data: pd.DataFrame,
    y: "str | List[str] | None" = None,
    z: "str | List[str] | None" = None,
    amat: "pd.DataFrame | None" = None,
    variable_types: "Dict[str, str] | None" = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
    discrete_unique_threshold: int = 12,
    discrete_ratio_threshold: float = 0.05,
) -> pd.DataFrame:
    """
    Compute P_X(Y) or P_X(Y|Z) numerically from data.

    Parameters
    ----------
    idp_result : dict
        Output of idp() or cidp() with id=True.
    data : pd.DataFrame
        Observational data.  Columns = variable names.
    y : str | list[str] | None
        Target variable(s) Y.  If None, inferred from query string.
    z : str | list[str] | None
        Conditioning variable(s) Z for P_X(Y|Z).  None = marginal query.
    variable_types : dict[str, str] | None
        Optional explicit type map for the variables used by the query.
        Supported values: 'discrete', 'continuous'.
    continuous_bins : int
        Number of bins used when continuous variables are present.
    continuous_strategy : str
        Binning strategy for continuous variables: 'quantile' or 'uniform'.

    Returns
    -------
    pd.DataFrame
        For marginal P_X(Y):  columns = Y vars + 'prob'
        For conditional P_X(Y|Z):  columns = Y vars + Z vars + 'prob'
            Each row is one (Y=y, Z=z) combination.
            prob = P_X(Y=y | Z=z)
    """
    if not idp_result.get("id"):
        raise ValueError("Effect is not identifiable — cannot evaluate.")

    # Normalise y / z inputs
    if isinstance(y, str):
        y = [y]
    if isinstance(z, str):
        z = [z]

    Qop       = idp_result["Qop"]
    query_key = idp_result["query_key"]
    query_str = idp_result["query"]

    data_eval, inferred_types, evaluation_mode, binning_info = _prepare_type_aware_data(
        idp_result=idp_result,
        data=data,
        y=y,
        z=z,
        variable_types=variable_types,
        continuous_bins=continuous_bins,
        continuous_strategy=continuous_strategy,
        discrete_unique_threshold=discrete_unique_threshold,
        discrete_ratio_threshold=discrete_ratio_threshold,
    )

    evaluator = _Evaluator(Qop, data_eval, amat=amat)
    # Seed original_x and target_vars
    # original_x: the actual intervention vars (not the full V\C in Qop)
    # Infer from query_key — query_key = frozenset(X) for idp/cidp
    _inferred_x = frozenset(
        v for v in query_key if v in data_eval.columns and "__" not in v
    )
    if _inferred_x:
        evaluator._original_x = _inferred_x
    if y:
        evaluator._current_target_vars = frozenset(y)
    result_df = evaluator.compute(query_key, target_vars=frozenset(y) if y else None)

    entry = Qop.get(query_key, {})
    entry_type = entry.get("type") if isinstance(entry, dict) else None

    # ---------------------------------------------------------------
    # Step 1: if the query is conditional P_X(Y|Z) but cidp shortcircuited
    # to a 'none' or 'sumset' entry (skipped frac_cond), apply
    # P(Y|Z) = P(Y,Z) / Σ_Y P(Y,Z) manually.
    # ---------------------------------------------------------------
    if z and entry_type not in ("frac_cond",):
        y_cols = list(y) if y else []
        z_cols = list(z) if z else []
        z_present = [c for c in z_cols if c in result_df.columns]
        y_present  = [c for c in y_cols  if c in result_df.columns]

        if z_present and y_present:
            denom = (
                result_df
                .groupby(z_present, as_index=False)["prob"]
                .sum()
                .rename(columns={"prob": "_denom"})
            )
            result_df = result_df.merge(denom, on=z_present)
            result_df["prob"] = result_df["prob"] / result_df["_denom"]
            result_df = result_df.drop(columns=["_denom"])

    # ---------------------------------------------------------------
    # Step 2: keep only the requested Y + Z columns; marginalise out
    # any auxiliary variables that the algorithm needed internally
    # (e.g., D \ Y when D was larger than Y).
    # ---------------------------------------------------------------
    val_cols = [c for c in result_df.columns if c != "prob"]

    # Build the list of columns the caller actually wants
    wanted: list[str] = []
    if y:
        wanted += [c for c in y if c in result_df.columns]
    if z:
        wanted += [c for c in z if c in result_df.columns]

    # If caller didn't specify y/z, keep everything (backward-compat)
    if not wanted:
        wanted = val_cols

    # Only marginalise if there are extra columns to drop
    extra = [c for c in val_cols if c not in wanted]
    if extra:
        result_df = _marginalise(result_df, wanted)

    # ---------------------------------------------------------------
    # Step 3: sort rows by Z columns first, then Y columns, for a
    # clean matrix-style output when both Y and Z are present.
    # ---------------------------------------------------------------
    sort_cols = []
    if z:
        sort_cols += [c for c in z if c in result_df.columns]
    if y:
        sort_cols += [c for c in y if c in result_df.columns]
    if sort_cols:
        result_df = result_df.sort_values(sort_cols).reset_index(drop=True)

    result_df.attrs["query"] = query_str
    result_df.attrs["evaluation_mode"] = evaluation_mode
    result_df.attrs["variable_types"] = inferred_types
    result_df.attrs["binning_info"] = binning_info
    return result_df

# ---------------------------------------------------------------------------
# Matrix evaluator:  P(Y=y | do(X=x))  for all values of x and y
# ---------------------------------------------------------------------------

def evaluate_matrix(
    idp_result: Dict[str, Any],
    data: pd.DataFrame,
    y: "str | List[str]",
    x: "str | List[str]",
    z: "str | List[str] | None" = None,
    z_val: "Any | Dict[str, Any] | None" = None,
    normalize: bool = True,
    amat: "pd.DataFrame | None" = None,
    variable_types: "Dict[str, str] | None" = None,
    continuous_bins: int = 8,
    continuous_strategy: str = "quantile",
    discrete_unique_threshold: int = 12,
    discrete_ratio_threshold: float = 0.05,
) -> pd.DataFrame:
    """
    Compute P(Y | do(X=x), Z=z_val) as a matrix.

    Rows = values of Y.
    Columns = values of do(X), one per unique value of X observed in data.

    Mirrors the cidp/idp call: pass the same x, y, z you used there.

    Parameters
    ----------
    idp_result : dict
        Output of idp() or cidp() with id=True.
    data : pd.DataFrame
        Observational data.
    y : str | list[str]
        Outcome variable(s) — row index of the matrix.
        Same y as in your cidp(amat, x, y, z) call.
    x : str | list[str]
        Treatment variable(s) — column headers of the matrix (do(X=x)).
        Same x as in your cidp(amat, x, y, z) call.
    z : str | list[str] | None
        Covariate(s) used in P(Y | do(X), Z).
        Same z as in your cidp(amat, x, y, z) call.
        If None, computes the marginal P(Y | do(X)).
    z_val : scalar | dict | None
        Specific value(s) of Z to condition on.
        - None (default): return the matrix for ALL values of Z
          (result has a MultiIndex on rows: Y × Z).
        - scalar: only when z is a single variable.
          Returns the matrix for Z = z_val only (rows = Y values).
        - dict {var: value}: fix multiple Z variables simultaneously,
          e.g. z_val={'Z1': 0, 'Z2': 'high'}.
        Ignored when z is None.
    normalize : bool
        If True (default), normalise each do(X=x) column to sum to 1.
    variable_types : dict[str, str] | None
        Optional explicit type map for the variables used by the query.
    continuous_bins : int
        Number of bins used when continuous variables are present.
    continuous_strategy : str
        Binning strategy for continuous variables: 'quantile' or 'uniform'.

    Returns
    -------
    pd.DataFrame
        When z is None or z_val is None:
            index   = Y values  (or MultiIndex Y×Z when z is given)
            columns = do(X) values
            values  = P(Y=y | do(X=x))  or  P(Y=y | do(X=x), Z=z)

        When z_val is given:
            index   = Y values only
            columns = do(X) values
            values  = P(Y=y | do(X=x), Z=z_val)

    Examples
    --------
        # Marginal effect
        result = cidp(amat, x='X', y='Y')
        evaluate_matrix(result, data, y='Y', x='X')
        #         do(X)=0  do(X)=1
        # Y=0       0.38     0.61
        # Y=1       0.62     0.39

        # Conditional effect, all Z values
        result = cidp(amat, x='X', y='Y', z='Z')
        evaluate_matrix(result, data, y='Y', x='X', z='Z')
        #              do(X)=0  do(X)=1
        # Y    Z
        # Y=0  Z=low    0.31     0.55
        #      Z=high   0.40     0.62
        # Y=1  Z=low    0.69     0.45
        #      Z=high   0.60     0.38

        # Conditional effect, fixed Z=low
        evaluate_matrix(result, data, y='Y', x='X', z='Z', z_val='low')
        #         do(X)=0  do(X)=1
        # Y=0       0.31     0.55
        # Y=1       0.69     0.45
    """
    if not idp_result.get("id"):
        raise ValueError("Effect is not identifiable — cannot evaluate.")

    # Normalise inputs
    x_list = [x] if isinstance(x, str) else list(x)
    y_list = [y] if isinstance(y, str) else list(y)
    z_list = ([z] if isinstance(z, str) else list(z)) if z else []

    # Normalise z_val into a dict {col: value} for uniform handling
    z_filter: Dict[str, Any] = {}
    if z_val is not None and z_list:
        if isinstance(z_val, dict):
            z_filter = z_val
        else:
            # scalar: applies to the first (or only) Z variable
            z_filter = {z_list[0]: z_val}

    data_eval, inferred_types, evaluation_mode, binning_info = _prepare_type_aware_data(
        idp_result=idp_result,
        data=data,
        y=y_list,
        z=z_list,
        variable_types=variable_types,
        continuous_bins=continuous_bins,
        continuous_strategy=continuous_strategy,
        discrete_unique_threshold=discrete_unique_threshold,
        discrete_ratio_threshold=discrete_ratio_threshold,
    )

    if z_filter and binning_info:
        z_filter = {
            col: _map_value_to_discretized_label(val, binning_info[col]) if col in binning_info else val
            for col, val in z_filter.items()
        }

    Qop       = idp_result["Qop"]
    query_key = idp_result["query_key"]

    # ------------------------------------------------------------------
    # Step 1: evaluate the full Qop expression over ALL variable combos.
    # ------------------------------------------------------------------
    evaluator = _Evaluator(Qop, data_eval, amat=amat)
    # Seed original_x — the actual treatment variables (query_key = frozenset(X))
    _inferred_x2 = frozenset(
        v for v in query_key if v in data_eval.columns and "__" not in v
    )
    if _inferred_x2:
        evaluator._original_x = _inferred_x2
    # Seed target_vars — the chain only needs to produce Y (and Z) columns
    _seed_targets = frozenset(y_list + z_list) if (y_list or z_list) else None
    if _seed_targets:
        evaluator._current_target_vars = _seed_targets
    full = evaluator.compute(query_key, target_vars=_seed_targets)

    entry      = Qop.get(query_key, {})
    entry_type = entry.get("type") if isinstance(entry, dict) else None

    # Apply conditional normalisation if needed (cidp shortcircuit)
    if z_list and entry_type not in ("frac_cond",):
        z_present_tmp = [c for c in z_list if c in full.columns]
        y_present_tmp = [c for c in y_list  if c in full.columns]
        if z_present_tmp and y_present_tmp:
            denom = (
                full.groupby(z_present_tmp, as_index=False)["prob"]
                .sum()
                .rename(columns={"prob": "_denom"})
            )
            full = full.merge(denom, on=z_present_tmp)
            full["prob"] = full["prob"] / full["_denom"]
            full = full.drop(columns=["_denom"])

    # ------------------------------------------------------------------
    # Step 1b: if z_val was given, filter to the requested Z slice now.
    # This reduces the table before pivoting so rows are Y only (not Y×Z).
    # ------------------------------------------------------------------
    if z_filter:
        for col, val in z_filter.items():
            if col in full.columns:
                full = full[full[col] == val].copy()
        if full.empty:
            raise ValueError(
                f"No rows remaining after filtering Z={z_filter}. "
                f"Check that z_val matches actual values in the data."
            )
        # Drop the Z columns we fixed — they add no information now
        full = full.drop(columns=[c for c in z_filter if c in full.columns])
        # Remove fixed Z vars from z_list so they don't appear in the output index
        z_list = [c for c in z_list if c not in z_filter]

    # ------------------------------------------------------------------
    # Step 2: determine which variables are present in the result table.
    # ------------------------------------------------------------------
    val_cols = [c for c in full.columns if c != "prob"]

    x_present = [c for c in x_list if c in val_cols]
    y_present = [c for c in y_list  if c in val_cols]
    z_present = [c for c in z_list  if c in val_cols]

    # ------------------------------------------------------------------
    # Step 3: if X appears in the result (as a conditioning variable),
    # slice by X=x for each x value and build the matrix directly.
    # ------------------------------------------------------------------
    if x_present:
        # Keep Y + X + (optionally Z) columns, marginalise the rest
        keep = list(dict.fromkeys(y_present + x_present + z_present))
        extra = [c for c in val_cols if c not in keep]
        if extra:
            full = _marginalise(full, keep)

        # Pivot: rows=Y, columns=X (or X,Z), values=prob
        if not z_present:
            # Simple case: rows=Y, columns=X
            if len(y_present) == 1 and len(x_present) == 1:
                pivot = full.pivot_table(
                    index=y_present[0],
                    columns=x_present[0],
                    values="prob",
                    aggfunc="sum",
                )
                pivot.columns.name = f"do({x_present[0]})"
                pivot.index.name   = y_present[0]
            else:
                # Multi-dimensional: use tuple index/columns
                full["_y"] = list(zip(*[full[c] for c in y_present])) if len(y_present) > 1 else full[y_present[0]]
                full["_x"] = list(zip(*[full[c] for c in x_present])) if len(x_present) > 1 else full[x_present[0]]
                pivot = full.pivot_table(
                    index="_y", columns="_x", values="prob", aggfunc="sum"
                )
                pivot.columns.name = f"do({','.join(x_present)})"
                pivot.index.name   = ",".join(y_present)
                full = full.drop(columns=["_y", "_x"])
        else:
            # Conditional: rows=(Y,Z), columns=X
            index_cols = y_present + z_present
            if len(x_present) == 1:
                pivot = full.pivot_table(
                    index=index_cols if len(index_cols) > 1 else index_cols[0],
                    columns=x_present[0],
                    values="prob",
                    aggfunc="sum",
                )
                pivot.columns.name = f"do({x_present[0]})"
            else:
                full["_x"] = list(zip(*[full[c] for c in x_present]))
                pivot = full.pivot_table(
                    index=index_cols if len(index_cols) > 1 else index_cols[0],
                    columns="_x",
                    values="prob",
                    aggfunc="sum",
                )
                pivot.columns.name = f"do({','.join(x_present)})"

        if normalize:
            pivot = pivot.div(pivot.sum(axis=0), axis=1)

        pivot.attrs["evaluation_mode"] = evaluation_mode
        pivot.attrs["variable_types"] = inferred_types
        pivot.attrs["binning_info"] = binning_info
        return pivot

    # ------------------------------------------------------------------
    # Step 4: X is NOT in the result table.
    #
    # Happens when the identification formula fully marginalised X.
    #
    # OPTIMISED: instead of re-evaluating the full Qop for each X value
    # (O(n_x_values) evaluator calls), evaluate ONCE with X as a grouping
    # column so every empirical marginal inside the evaluator is computed as
    # P(var | X=x) for all x simultaneously — O(1) evaluator calls.
    # ------------------------------------------------------------------
    if not y_present:
        raise ValueError(
            f"Outcome variable(s) {y_list} not found in the computed result table "
            f"and X variable(s) {x_list} are also absent. "
            f"Available columns: {val_cols}. "
            f"Make sure y and x match the arguments you used in cidp/idp."
        )

    n_x_values = (
        data_eval[x_list].drop_duplicates().shape[0] if len(x_list) > 1
        else data_eval[x_list[0]].nunique()
    )

    if n_x_values > 1000:
        import warnings
        warnings.warn(
            f"X has {n_x_values} unique values — evaluate_matrix will build a "
            f"table with {n_x_values} columns. Consider discretising X first "
            f"(e.g. pd.cut / pd.qcut) to reduce unique values to ≤50.",
            stacklevel=3,
        )

    # Apply z_filter to data before grouped evaluation
    data_filtered = data_eval
    if z_filter:
        for zcol, zv in z_filter.items():
            if zcol in data_filtered.columns:
                data_filtered = data_filtered[data_filtered[zcol] == zv]
        if data_filtered.empty:
            raise ValueError(f"No rows remaining after filtering Z={z_filter}.")

    # Evaluate Qop ONCE with X as group_cols — each empirical marginal
    # inside the evaluator will be P(var | X=x) for all x at once
    ev_grouped = _Evaluator(Qop, data_filtered, group_cols=x_list, amat=amat)
    _inferred_x3 = frozenset(
        v for v in query_key if v in data_eval.columns and "__" not in v
    )
    if _inferred_x3:
        ev_grouped._original_x = _inferred_x3
    _seed_grouped = frozenset(y_list + z_list) if (y_list or z_list) else None
    if _seed_grouped:
        ev_grouped._current_target_vars = _seed_grouped
    result_grouped = ev_grouped.compute(query_key, target_vars=_seed_grouped)

    # result_grouped now has columns: x_list + y_list + (z_list) + "prob"
    # Apply conditional normalisation if needed
    active_z = [c for c in z_list if c in result_grouped.columns]
    if active_z and entry_type not in ("frac_cond",):
        y_pg = [c for c in y_list if c in result_grouped.columns]
        if active_z and y_pg:
            norm_cols = x_list + active_z
            denom = (
                result_grouped
                .groupby([c for c in norm_cols if c in result_grouped.columns],
                         as_index=False)["prob"]
                .sum()
                .rename(columns={"prob": "_denom"})
            )
            result_grouped = result_grouped.merge(denom, on=[c for c in norm_cols if c in result_grouped.columns])
            result_grouped["prob"] = result_grouped["prob"] / result_grouped["_denom"]
            result_grouped = result_grouped.drop(columns=["_denom"])

    # Drop fixed Z columns
    if z_filter:
        result_grouped = result_grouped.drop(
            columns=[c for c in z_filter if c in result_grouped.columns],
            errors="ignore",
        )
        z_list_active = [c for c in z_list if c not in z_filter]
    else:
        z_list_active = list(z_list)

    # Marginalise to Y + Z (drop any extra auxiliary columns)
    keep = list(dict.fromkeys(
        x_list
        + [c for c in y_list if c in result_grouped.columns]
        + [c for c in z_list_active if c in result_grouped.columns]
    ))
    extra_cols = [c for c in result_grouped.columns if c not in keep + ["prob"]]
    if extra_cols:
        result_grouped = _marginalise(result_grouped, keep)

    # Normalise per X value
    if normalize:
        norm_by = [c for c in x_list if c in result_grouped.columns]
        if norm_by:
            totals = result_grouped.groupby(norm_by)["prob"].transform("sum")
            result_grouped["prob"] = result_grouped["prob"] / totals.replace(0, 1)

    # Pivot to matrix: index = Y (+ Z), columns = X values
    index_cols = (
        [c for c in y_list if c in result_grouped.columns]
        + [c for c in z_list_active if c in result_grouped.columns]
    )
    if len(x_list) == 1:
        pivot = result_grouped.pivot_table(
            index=index_cols if len(index_cols) > 1 else index_cols[0],
            columns=x_list[0],
            values="prob",
            aggfunc="sum",
        )
    else:
        result_grouped["_x"] = list(
            zip(*[result_grouped[c] for c in x_list])
        )
        pivot = result_grouped.pivot_table(
            index=index_cols if len(index_cols) > 1 else index_cols[0],
            columns="_x",
            values="prob",
            aggfunc="sum",
        )

    pivot.columns.name = f"do({','.join(x_list)})"
    pivot.attrs["evaluation_mode"] = evaluation_mode
    pivot.attrs["variable_types"] = inferred_types
    pivot.attrs["binning_info"] = binning_info
    return pivot


# ---------------------------------------------------------------------------
# Qop validation
# ---------------------------------------------------------------------------

def check_qop_cycles(Qop: dict) -> List[tuple]:
    """
    Check for cycles in the Qop computation graph.

    Call this before evaluate_matrix if you get silent kernel crashes:
        cycles = check_qop_cycles(result['Qop'])
        if cycles:
            print("CYCLES FOUND:", cycles)

    Returns list of cycles as tuples of frozenset keys.
    Empty list = no cycles found (graph is a DAG).
    """
    def get_deps(key) -> List:
        entry = Qop.get(key)
        if entry is None or entry == 1:
            return []
        t = entry.get("type")
        p = entry.get("param", {})
        if t == "prop6":
            dep = p.get("interv")
            return [frozenset(dep)] if dep is not None else []
        if t == "prop7":
            return [k for k in [p.get("num1"), p.get("num2"), p.get("den")]
                    if k is not None]
        if t == "sumset":
            dep = p.get("interv")
            return [dep] if dep is not None else []
        if t == "frac_cond":
            dep = p.get("prob")
            return [dep] if dep is not None else []
        return []

    # DFS cycle detection
    WHITE, GRAY, BLACK = 0, 1, 2
    color = {k: WHITE for k in Qop}
    cycles = []
    path = []

    def dfs(node):
        color[node] = GRAY
        path.append(node)
        for dep in get_deps(node):
            if dep not in color:
                continue
            if color[dep] == GRAY:
                cycle_start = path.index(dep)
                cycles.append(tuple(path[cycle_start:] + [dep]))
            elif color[dep] == WHITE:
                dfs(dep)
        path.pop()
        color[node] = BLACK

    for k in list(Qop.keys()):
        if color.get(k) == WHITE:
            dfs(k)

    return cycles


def print_qop(Qop: dict, query_key=None) -> None:
    """
    Pretty-print the Qop computation graph for debugging.
    Highlights the query_key entry and shows dependencies.
    """
    print(f"Qop has {len(Qop)} entries:")
    for key, entry in Qop.items():
        marker = " <-- QUERY" if key == query_key else ""
        key_str = str(sorted(set(key))) if key else "obs"
        if entry == 1:
            print(f"  {key_str}: 1{marker}")
            continue
        t = entry.get("type", "?")
        p = entry.get("param", {})
        if t == "prop6":
            dep = sorted(set(p.get("interv", []))) or "obs"
            print(f"  {key_str}: prop6 → depends on {dep}{marker}")
        elif t == "prop7":
            d1 = sorted(set(p.get("num1", []))) or "obs"
            d2 = sorted(set(p.get("num2", []))) or "obs"
            dd = sorted(set(p.get("den", []))) or "obs"
            print(f"  {key_str}: prop7 → num1={d1}, num2={d2}, den={dd}{marker}")
        elif t == "sumset":
            dep = p.get("interv")
            dep_str = sorted(set(dep)) if dep else "?"
            print(f"  {key_str}: sumset({sorted(p.get('sumset',[]))}) → {dep_str}{marker}")
        elif t == "frac_cond":
            dep = p.get("prob")
            dep_str = sorted(set(dep)) if dep else "?"
            print(f"  {key_str}: frac_cond / {sorted(p.get('den_sumset',[]))} → {dep_str}{marker}")
        elif t == "none":
            print(f"  {key_str}: P({sorted(p.get('var',[]))}){marker}")
        else:
            print(f"  {key_str}: {t}{marker}")


# ---------------------------------------------------------------------------
# Internal evaluator
# ---------------------------------------------------------------------------

class _Evaluator:
    """Walks the Qop computation graph and evaluates each node."""

    def __init__(
        self,
        Qop: Dict[FrozenSet, Any],
        data: pd.DataFrame,
        group_cols: List[str] | None = None,
        amat: "pd.DataFrame | None" = None,
    ):
        self.Qop        = Qop
        self.data       = data
        self.group_cols = group_cols or []
        self.amat       = amat   # PAGMatrix/DAG for mutilated distribution in _eval_none
        self._observed_aliases: Dict[str, str] = (
            dict(getattr(amat, "attrs", {}).get("observed_aliases", {}))
            if amat is not None
            else {}
        )
        self._cache:             Dict[tuple, pd.DataFrame]    = {}
        self._freq_cache:        Dict[tuple, pd.DataFrame]    = {}
        self._in_progress:       Set[FrozenSet]               = set()
        self._call_stack:        List[FrozenSet]              = []
        self._current_target_vars: "frozenset | None"         = None
        # The ACTUAL intervention variables from the query (e.g. {'activity'}).
        # Used to filter interv in _eval_none — interv in the Qop 'none' entry
        # is V\C (all vars removed by Prop6 chain), NOT just the query X.
        self._original_x: "frozenset | None"                  = None

    def _canonical_var(self, var: str) -> str:
        seen = set()
        current = var
        while current in self._observed_aliases and current not in seen:
            seen.add(current)
            current = self._observed_aliases[current]
        return current

    def _observed_col(self, var: str) -> "str | None":
        canonical = self._canonical_var(var)
        if canonical in self.data.columns:
            return canonical
        if var in self.data.columns:
            return var
        return None

    def _observed_series(self, var: str) -> pd.Series:
        observed = self._observed_col(var)
        if observed is None:
            raise KeyError(f"No observed column available for variable {var!r}.")
        return self.data[observed]

    def _values_equal(self, left: Any, right: Any) -> bool:
        if pd.isna(left) and pd.isna(right):
            return True
        return left == right

    def _collapse_assignments(self, values: Dict[str, Any]) -> "Dict[str, Any] | None":
        collapsed: Dict[str, Any] = {}
        for var, value in values.items():
            canonical = self._canonical_var(var)
            if canonical in collapsed and not self._values_equal(collapsed[canonical], value):
                return None
            collapsed[canonical] = value
        return collapsed

    # ------------------------------------------------------------------
    # Main dispatcher
    # ------------------------------------------------------------------

    def compute(
        self,
        key: FrozenSet[str],
        target_vars: "frozenset | None" = None,
    ) -> pd.DataFrame:
        """
        Evaluate Q[C] for the given interv_key = frozenset(V \ C).
        Returns a DataFrame with all combinations of C-variables and their probabilities.

        target_vars : frozenset | None
            If provided, the caller only needs these variables in the result.
            Used to avoid materialising huge joint tables when only a small
            marginal is needed (e.g. the sumset target Y).
            Passed through to _eval_none / _eval_none_mutilated.
            Does NOT affect correctness — only reduces memory.
        """
        # Cache key includes target_vars so different callers get correct results
        cache_key = (key, target_vars)
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Cycle / infinite-recursion guard
        if key in self._in_progress:
            cycle_path = list(self._call_stack) + [key]
            raise RecursionError(
                f"Cycle detected in Qop computation graph!\n"
                f"Key {set(key)} is already being computed.\n"
                f"Call stack: {[str(set(k)) for k in cycle_path]}\n"
                f"This is a bug in the IDP algorithm — please report the Qop dict."
            )

        self._in_progress.add(key)
        self._call_stack.append(key)

        try:
            entry = self.Qop.get(key)
            if entry is None:
                raise KeyError(
                    f"Key {set(key)} not found in Qop.\n"
                    f"Available keys: {[str(set(k)) for k in self.Qop]}\n"
                    f"Call stack: {[str(set(k)) for k in self._call_stack]}"
                )

            if entry == 1:
                result = pd.DataFrame({"prob": [1.0]})
            else:
                op = entry["type"]
                if op == "none":
                    result = self._eval_none(entry["param"])
                elif op == "prop6":
                    result = self._eval_prop6(entry["param"])
                elif op == "prop7":
                    result = self._eval_prop7(entry["param"])
                elif op == "sumset":
                    result = self._eval_sumset(entry["param"])
                elif op == "frac_cond":
                    result = self._eval_frac_cond(entry["param"])
                else:
                    raise ValueError(f"Unknown operation type: {op!r}")

        finally:
            self._in_progress.discard(key)
            if self._call_stack and self._call_stack[-1] == key:
                self._call_stack.pop()

        self._cache[cache_key] = result
        return result

    # ------------------------------------------------------------------
    # type = "none"
    # Q[C] = P_{interv}(var)  ≈  empirical P(var) from data
    # ------------------------------------------------------------------

    def _eval_none(self, param: Dict) -> pd.DataFrame:
        """
        Q[C] = P_{interv}(var)  where interv = V \ C, var = T ⊆ C.

        Semantics:
          - interv empty: P_obs(var) — plain observational marginal.
          - interv non-empty (e.g. {X}): P_do(X)(var) — interventional.

        P_do(X)(var) is the distribution in the MUTILATED graph where
        edges INTO X are removed and X is fixed.  This factorises as:

            P_do(X)(var) = Π_{v ∈ var} P(v | pa_mutilated(v))

        where:
          - pa_mutilated(v) = pa(v) in the original DAG, but interv
            variables keep their edges OUT (only edges IN are cut).
          - For variables whose only parents are in interv:
            they keep their P(v | X=x) conditional.
          - For variables with no parents (or all parents non-interv):
            they keep their observational P(v | pa(v)).

        Crucially, P_do(X)(var) ≠ P(var | X=x) observationally because
        X is correlated with confounders (e.g. Z→X and Z→Y).

        If amat (PAGMatrix/DAG) is provided, use it to determine parent
        structure and compute the product correctly.
        If amat is not provided, fall back to P(var | interv) (approximate).
        """
        var: Set[str]    = set(param["var"])
        interv: Set[str] = set(param.get("interv", set()))

        # Strip sentinels and non-intervention variables.
        # IMPORTANT: `interv` in the Qop 'none' entry = V\C, which accumulates
        # ALL variables removed by the Prop6 chain — not just the query X.
        # For the mutilated DAG factorisation, only the ORIGINAL X variables
        # (stored in self._original_x) are real interventions.
        # Filtering to _original_x reduces x_list from O(N) to O(|X|),
        # avoiding 5^N enumeration in _eval_none_mutilated.
        if self._original_x:
            real_interv = {v for v in interv
                           if v in self._original_x and v not in var}
        else:
            real_interv = {v for v in interv
                           if self._observed_col(v) is not None and v not in var}

        if not real_interv:
            # If target_vars given, only compute needed marginal
            needed = sorted(var & set(self._current_target_vars))                 if self._current_target_vars else sorted(var)
            if not needed:
                needed = sorted(var)
            return self._empirical_marginal(needed)

        # If DAG structure is available, use mutilated factorisation
        if self.amat is not None:
            return self._eval_none_mutilated(
                var, real_interv,
                target_vars=self._current_target_vars,
            )

        # Fallback (no amat): P(var | interv) — approximate, incorrect when
        # interv variables have confounders with var variables
        import warnings
        warnings.warn(
            "_eval_none called with real_interv but no amat provided. "
            "Result will be P(var | interv) which is INCORRECT when interv "
            "variables have confounders. Pass amat= to evaluate_matrix().",
            stacklevel=4,
        )
        all_cols = sorted(real_interv) + sorted(var)
        joint = self._empirical_marginal(all_cols)
        interv_cols = sorted(real_interv)
        totals = joint.groupby(interv_cols)["prob"].transform("sum")
        joint = joint.copy()
        joint["prob"] = joint["prob"] / totals.replace(0, 1)
        return joint

    def _eval_none_mutilated(
        self,
        var: Set[str],
        real_interv: Set[str],
        target_vars: "frozenset | None" = None,
    ) -> pd.DataFrame:
        """
        Compute P_do(interv)(var) using the mutilated DAG factorisation.

        P_do(X)(var) = Π_{v ∈ var} P(v | pa_mutilated(v))

        where pa_mutilated(v) = parents of v in the DAG
        (edges INTO X are removed, but X still appears as parent of its children).

        Computed directly via nested loops over all combinations of
        (X values) × (var values), multiplying the empirical conditionals.
        """
        from itertools import product as iproduct

        amat = self.amat
        data = self.data

        # --- parent lookup from DAG ---
        def get_parents(v: str) -> List[str]:
            if v in real_interv:
                return []   # edges into interv nodes are cut
            return [u for u in amat.columns
                    if u != v
                    and amat.loc[u, v] == 1    # ARROW at v
                    and amat.loc[v, u] == -1]  # TAIL  at u

        # If target_vars given, we only need to compute the marginal
        # over target_vars (the others will be summed away by the caller).
        # We still need all var for the factorisation structure (parent lookups),
        # but we only enumerate combinations for target_vars.
        if target_vars:
            # Ensure we include any var that is a parent of a target_var
            # (needed for conditional lookup). Start with target_vars and
            # expand to include parents transitively within var.
            needed = set(target_vars) & var
            # Add vars in real_interv that are parents of needed
            # (real_interv vars are always in x_list, not var_list)
            var_list   = sorted(var)   # still need all for parent lookups
            enum_vars  = sorted(needed) if needed else sorted(var)
        else:
            var_list   = sorted(var)
            enum_vars  = var_list

        x_list     = sorted(real_interv)

        # Pre-compute all unique values
        x_values   = {x: sorted(self._observed_series(x).unique()) for x in x_list}
        var_values  = {v: sorted(self._observed_series(v).unique()) for v in var_list
                       if self._observed_col(v) is not None}
        # Only enumerate target vars to avoid combinatorial explosion
        enum_values = {v: var_values[v] for v in enum_vars if v in var_values}

        # Pre-compute conditional frequency tables once
        # cond_cache[(v, pa_tuple)] = {val: prob}
        cond_cache: Dict[tuple, dict] = {}

        def lookup_cond(v: str, pa_vals: dict) -> dict:
            """P(v | pa_vals) from data as {val: prob}."""
            pa = get_parents(v)
            pa_in_data = [p for p in pa if self._observed_col(p) is not None]
            collapsed_pa = self._collapse_assignments({p: pa_vals[p] for p in pa_in_data if p in pa_vals})
            if collapsed_pa is None:
                return {}
            canonical_pa = []
            for p in pa_in_data:
                canonical = self._canonical_var(p)
                if canonical not in canonical_pa:
                    canonical_pa.append(canonical)
            observed_v = self._observed_col(v)
            canonical_v = self._canonical_var(v)
            key = (canonical_v, tuple(sorted((p, str(collapsed_pa.get(p))) for p in canonical_pa if p in collapsed_pa)))
            if key in cond_cache:
                return cond_cache[key]
            mask = pd.Series(True, index=data.index)
            for p in canonical_pa:
                if p in collapsed_pa:
                    mask &= (data[p] == collapsed_pa[p])
            sub = data[mask]
            if len(sub) == 0:
                # Uniform fallback
                vals = var_values.get(v, sorted(self._observed_series(v).unique()))
                result = {val: 1.0 / len(vals) for val in vals}
            else:
                result = sub[observed_v].value_counts(normalize=True).to_dict()
            cond_cache[key] = result
            return result

        # --- build joint table ---
        # Only enumerate over enum_vars (target_vars subset) not all var_list.
        # For non-enumerated vars, we marginalise analytically by summing
        # over their conditionals.
        rows = []
        x_combos  = list(iproduct(*[x_values[x] for x in x_list]))
        ev_combos = list(iproduct(*[enum_values[v] for v in enum_vars
                                    if v in enum_values]))

        # Non-enumerated vars: will be analytically marginalised
        non_enum = [v for v in var_list if v in var_values and v not in enum_vars]

        for x_combo in x_combos:
            x_dict = dict(zip(x_list, x_combo))

            for ev_combo in ev_combos:
                ev_dict = dict(zip([v for v in enum_vars if v in enum_values], ev_combo))

                # Compute marginalised product:
                # Σ_{non_enum} Π_v P(v | pa(v))
                # For non_enum vars: analytically sum over their values
                # For enum vars: use the fixed ev_combo values
                prob = _marginalise_product(
                    var_list, var_values, enum_vars, ev_dict,
                    non_enum, x_dict, get_parents, lookup_cond,
                    collapse_assignments=self._collapse_assignments,
                )

                row = {**x_dict, **ev_dict, "prob": prob}
                rows.append(row)

        result_df = pd.DataFrame(rows)

        # Normalise per X so each X slice sums to 1
        if x_list:
            totals = result_df.groupby(x_list)["prob"].transform("sum")
            result_df["prob"] = result_df["prob"] / totals.replace(0, 1)

        return result_df


    def _eval_prop6(self, param: Dict) -> pd.DataFrame:
        """
        Q[T\\B] = P_{interv}(num_var) / P_{interv}(den_var | den_cond)

        Optimization: instead of asking compute(qt_key) for the full joint
        over all num_var (which can be enormous), we only request the columns
        that are actually needed for the division:
            den_var ∪ den_cond ∪ (target_vars from caller)

        This propagates the "what do I actually need" information down the
        Prop6 chain, preventing exponential blowup at each step.
        """
        interv: Set[str]    = set(param["interv"])
        num_var: Set[str]   = set(param["num_var"])
        den_var: Set[str]   = set(param["den_var"])
        den_cond: Set[str]  = set(param["den_cond"])

        qt_key = frozenset(interv)   # key for Q[T]

        # What this Prop6 level needs from Q[T]:
        #   - den_var + den_cond for the division
        #   - whatever the CALLER needs from T\B (propagated target_vars)
        t_minus_b = num_var - den_var
        if self._current_target_vars:
            # Keep only the target vars that exist in T\B, plus den info
            caller_needs = self._current_target_vars & t_minus_b
        else:
            caller_needs = t_minus_b

        # The restricted target for Q[T]: den_var + den_cond + caller_needs
        restricted = frozenset(den_var | den_cond | caller_needs)

        # Propagate restricted target downward
        old_target = self._current_target_vars
        self._current_target_vars = restricted
        qt = self.compute(qt_key, target_vars=restricted)
        self._current_target_vars = old_target

        # What columns we need for num and den
        num_cols = sorted(caller_needs | den_cond)   # T\B restricted + den_cond
        den_cols = sorted(den_var | den_cond)

        # num = P_{interv}(num_cols) — marginalise qt to num_cols
        num = _marginalise(qt, [c for c in num_cols if c in qt.columns])
        den = _conditional(qt, sorted(den_var), sorted(den_cond))

        # Result = num / den
        result = _divide_distributions(
            num, den,
            sorted(caller_needs),
            sorted(den_cond),
        )
        return result

    # ------------------------------------------------------------------
    # type = "prop7"
    # Q[C] = Q[R_B] * Q[R_{C\R_B}] / Q[R_inter]
    # ------------------------------------------------------------------

    def _eval_prop7(self, param: Dict) -> pd.DataFrame:
        """
        Q[C] = Q[R_B] * Q[R_{C\\R_B}] / Q[R_inter]

        Propagates target_vars to each sub-compute call.
        """
        num1_key:   FrozenSet[str] = param["num1"]
        num2_key:   FrozenSet[str] = param["num2"]
        den_key:    FrozenSet[str] = param["den"]

        # Each factor only needs target_vars ∩ its own variable set
        q_num1 = self.compute(num1_key, target_vars=self._current_target_vars)
        q_num2 = self.compute(num2_key, target_vars=self._current_target_vars)
        q_den  = self.compute(den_key,  target_vars=self._current_target_vars)

        result = _prop7_combine(q_num1, q_num2, q_den)
        return result

    # ------------------------------------------------------------------
    # type = "sumset"
    # P_X(Y) = Σ_{sumset}  Q[D]
    # ------------------------------------------------------------------

    def _eval_sumset(self, param: Dict) -> pd.DataFrame:
        """
        Sum Q[D] over `sumset` variables to get P_X(Y).

        Propagates target_vars = var - sumset downward so every node in the
        chain only materialises what it actually needs.
        """
        sumset: Set[str]       = set(param["sumset"])
        qd_key: FrozenSet[str] = param["interv"]   # key for Q[D]

        # What we actually need from Q[D]: everything NOT being summed away
        entry = self.Qop.get(qd_key, {})
        if isinstance(entry, dict) and entry.get("type") == "none":
            var = set(entry.get("param", {}).get("var", set()))
        else:
            # For prop6/prop7 chains: the result columns are the vars in
            # the key's complement — use current target_vars as the guide
            var = set()

        keep_vars = (var - sumset) if var else set()

        # Merge with caller's target_vars if already set
        if self._current_target_vars:
            keep_vars = keep_vars | (self._current_target_vars - sumset)

        old_target = self._current_target_vars
        if keep_vars:
            self._current_target_vars = frozenset(keep_vars)
            qd = self.compute(qd_key, target_vars=frozenset(keep_vars))
        else:
            qd = self.compute(qd_key)
        self._current_target_vars = old_target

        # Marginalise out sumset variables
        y_vars = [c for c in qd.columns if c != "prob" and c not in sumset]
        if not y_vars:
            return pd.DataFrame({"prob": [qd["prob"].sum()]})

        result = qd.groupby(y_vars, as_index=False)["prob"].sum()
        return result

    # ------------------------------------------------------------------
    # type = "frac_cond"  (CIDP)
    # P_X(Y|Z) = P_X(Y,Z) / Σ_Y P_X(Y,Z)
    # ------------------------------------------------------------------

    def _eval_frac_cond(self, param: Dict) -> pd.DataFrame:
        """
        P_X(Y|Z) = P_X(Y,Z) / Σ_Y P_X(Y,Z)
        """
        sumset: Set[str]       = set(param["den_sumset"])   # Y variables
        base_key: FrozenSet[str] = param["prob"]             # key for P_X(Y,Z)

        joint = self.compute(base_key)

        # Z columns = all value columns except Y and 'prob'
        y_cols = sorted(sumset)
        z_cols = [c for c in joint.columns if c != "prob" and c not in sumset]

        if not z_cols:
            # No conditioning variables — just normalise
            total = joint["prob"].sum()
            result = joint.copy()
            result["prob"] = result["prob"] / total
            return result

        # Compute denominator Σ_Y P_X(Y,Z) for each Z value
        denom = joint.groupby(z_cols, as_index=False)["prob"].sum()
        denom = denom.rename(columns={"prob": "_denom"})

        result = joint.merge(denom, on=z_cols)
        result["prob"] = result["prob"] / result["_denom"]
        result = result.drop(columns=["_denom"])
        return result

    # ------------------------------------------------------------------
    # Empirical marginal from data
    # ------------------------------------------------------------------

    def _empirical_marginal(self, var_cols: List[str]) -> pd.DataFrame:
        """
        Compute empirical P(var_cols | group_cols) from data.

        When group_cols is set (Step 4 grouped mode), the result includes
        group_cols as extra columns with the conditional distribution
        P(var_cols | group_cols=g) for each group value g.

        Results are cached by (tuple(var_cols), tuple(group_cols)) to avoid
        redundant value_counts() calls when the same marginal is needed
        multiple times across the Qop graph.
        """
        requested_cols = list(dict.fromkeys(self.group_cols + var_cols))
        canonical_map: Dict[str, str] = {}
        canonical_cols: List[str] = []
        for col in requested_cols:
            observed = self._observed_col(col)
            canonical = observed if observed is not None else col
            canonical_map[col] = canonical
            if canonical not in canonical_cols:
                canonical_cols.append(canonical)
        cache_key = (tuple(canonical_cols),)

        if cache_key in self._freq_cache:
            counts = self._freq_cache[cache_key].copy()
        else:
            if self.group_cols:
                # P(var | group) = count(group, var) / count(group)
                joint  = self.data[canonical_cols].value_counts().reset_index(name="_n")
                totals = self.data[[canonical_map[g] for g in self.group_cols]].value_counts().reset_index(name="_total")
                merged = joint.merge(totals, on=[canonical_map[g] for g in self.group_cols])
                merged["prob"] = merged["_n"] / merged["_total"]
                counts = merged.drop(columns=["_n", "_total"])
            else:
                canonical_var_cols = list(dict.fromkeys(canonical_map[c] for c in var_cols))
                counts = (
                    self.data[canonical_var_cols]
                    .value_counts(normalize=True)
                    .reset_index()
                )
                counts.columns = list(counts.columns[:-1]) + ["prob"]

            self._freq_cache[cache_key] = counts.copy()

        for requested, canonical in canonical_map.items():
            if requested != canonical and canonical in counts.columns:
                counts[requested] = counts[canonical]

        ordered = [col for col in requested_cols if col in counts.columns]
        canonical_only = [col for col in counts.columns if col != "prob" and col not in ordered]
        counts = counts[ordered + canonical_only + ["prob"]]
        return counts


# ---------------------------------------------------------------------------
# Analytical marginalisation helper for mutilated DAG product
# ---------------------------------------------------------------------------

def _marginalise_product(
    var_list: list,
    var_values: dict,
    enum_vars: list,
    ev_dict: dict,
    non_enum: list,
    x_dict: dict,
    get_parents,
    lookup_cond,
    collapse_assignments=None,
) -> float:
    """
    Compute Σ_{non_enum} Π_{v ∈ var_list} P(v | pa(v))
    where enum_vars are fixed to ev_dict and non_enum vars are summed out.

    This avoids enumerating all combinations of non_enum variables
    by exploiting conditional independence in the DAG structure:
    if a non_enum variable has no non_enum descendants needed by enum_vars,
    its contribution factors out and can be summed to 1 (it marginalises to 1).

    Algorithm:
    - For each non_enum variable v in topological order:
      - If none of v's enum descendants depend on v: factor is 1 (drops out)
      - Otherwise: sum over v's values, propagating through the product
    """
    from itertools import product as iproduct

    if not non_enum:
        # All vars are enum — just compute the product directly
        prob = 1.0
        full_dict = {**x_dict, **ev_dict}
        if collapse_assignments is not None and collapse_assignments(full_dict) is None:
            return 0.0
        for v in var_list:
            if v not in var_values:
                continue
            pa = get_parents(v)
            pa_vals = {p: full_dict[p] for p in pa if p in full_dict}
            cond = lookup_cond(v, pa_vals)
            prob *= cond.get(ev_dict.get(v, x_dict.get(v)), 0.0)
        return prob

    # Enumerate non_enum combinations and sum
    # (still exponential in non_enum count, but non_enum is small
    # when target_vars is well-chosen)
    non_enum_values = [var_values[v] for v in non_enum if v in var_values]
    non_enum_names  = [v for v in non_enum if v in var_values]

    if not non_enum_names:
        return _marginalise_product(
            var_list, var_values, var_list, ev_dict, [], x_dict,
            get_parents, lookup_cond, collapse_assignments
        )

    total = 0.0
    for ne_combo in iproduct(*non_enum_values):
        ne_dict  = dict(zip(non_enum_names, ne_combo))
        full_dict = {**x_dict, **ev_dict, **ne_dict}
        if collapse_assignments is not None and collapse_assignments(full_dict) is None:
            continue

        prob = 1.0
        for v in var_list:
            if v not in var_values:
                continue
            pa = get_parents(v)
            pa_vals = {p: full_dict[p] for p in pa if p in full_dict}
            cond = lookup_cond(v, pa_vals)
            val  = full_dict.get(v)
            prob *= cond.get(val, 0.0)

        total += prob

    return total


# ---------------------------------------------------------------------------
# Distribution arithmetic helpers
# ---------------------------------------------------------------------------

def _marginalise(dist: pd.DataFrame, keep_cols: List[str]) -> pd.DataFrame:
    """
    Marginalise `dist` to only `keep_cols` by summing over the rest.
    `dist` must have a 'prob' column.
    """
    available = [c for c in keep_cols if c in dist.columns]
    if not available:
        return pd.DataFrame({"prob": [dist["prob"].sum()]})

    result = dist.groupby(available, as_index=False)["prob"].sum()
    return result


def _conditional(
    dist: pd.DataFrame,
    var_cols: List[str],
    cond_cols: List[str],
) -> pd.DataFrame:
    """
    Compute P(var_cols | cond_cols) from a joint distribution.
    Returns a DataFrame with cond_cols + var_cols + 'prob'.
    """
    all_cols = list(dict.fromkeys(var_cols + cond_cols))  # preserves order, dedupes
    available = [c for c in all_cols if c in dist.columns]

    joint = _marginalise(dist, available)

    cond_available = [c for c in cond_cols if c in dist.columns]
    if not cond_available:
        total = joint["prob"].sum()
        result = joint.copy()
        result["prob"] = result["prob"] / total
        return result

    marginal = joint.groupby(cond_available, as_index=False)["prob"].sum()
    marginal = marginal.rename(columns={"prob": "_marginal"})

    result = joint.merge(marginal, on=cond_available)
    result["prob"] = result["prob"] / result["_marginal"]
    result = result.drop(columns=["_marginal"])
    return result


def _divide_distributions(
    num: pd.DataFrame,
    den: pd.DataFrame,
    result_cols: List[str],
    shared_cols: List[str],
) -> pd.DataFrame:
    """
    Compute Q[T\B](result_cols) by dividing num by den,
    aligning on shared_cols (= den_cond variables that appear in both).

    Q[T\B](result_cols, shared_cols) =
        Q[T](result_cols ∪ den_var ∪ shared_cols)
        ─────────────────────────────────────────
        Q[T](den_var | shared_cols)

    After division, sum over den_var → result_cols ∪ shared_cols.
    """
    if not shared_cols:
        # No conditioning: simple normalised ratio
        total_num = num["prob"].sum()
        total_den = den["prob"].sum()
        if total_den == 0:
            raise ZeroDivisionError("Denominator is zero in Prop6 division.")
        ratio = total_num / total_den
        if result_cols:
            result = _marginalise(num, result_cols).copy()
            result["prob"] = result["prob"] / total_den
        else:
            result = pd.DataFrame({"prob": [ratio]})
        return result

    # Align on shared columns and divide
    den_renamed = den.rename(columns={"prob": "_den"})
    available_shared = [c for c in shared_cols if c in num.columns and c in den.columns]

    if not available_shared:
        total_den = den["prob"].sum()
        result = num.copy()
        result["prob"] = result["prob"] / total_den
    else:
        result = num.merge(den_renamed, on=available_shared, how="left")
        result["_den"] = result["_den"].fillna(1.0)
        result["prob"] = result["prob"] / result["_den"]
        result = result.drop(columns=["_den"])

    # Marginalise to result_cols + shared_cols
    final_cols = list(dict.fromkeys(result_cols + shared_cols))
    available_final = [c for c in final_cols if c in result.columns]
    if available_final:
        result = _marginalise(result, available_final)
    return result


def _prop7_combine(
    q_num1: pd.DataFrame,
    q_num2: pd.DataFrame,
    q_den:  pd.DataFrame,
) -> pd.DataFrame:
    """
    Q[C] = Q[R_B] * Q[R_{C\R_B}] / Q[R_inter]

    All three are distributions over disjoint variable sets (in the ideal case).
    We compute the outer product of the two numerators, then divide by denominator.
    """
    # Identify variable columns (all except 'prob')
    def vcols(df):
        return [c for c in df.columns if c != "prob"]

    cols1   = vcols(q_num1)
    cols2   = vcols(q_num2)
    cols_d  = vcols(q_den)

    shared_12 = [c for c in cols1 if c in cols2]
    shared_1d = [c for c in cols1 if c in cols_d]
    shared_2d = [c for c in cols2 if c in cols_d]

    # Numerator: outer product Q[R_B] ⊗ Q[R_{C\R_B}]
    if shared_12:
        num = q_num1.merge(q_num2, on=shared_12, suffixes=("_n1", "_n2"))
        num["prob"] = num["prob_n1"] * num["prob_n2"]
        num = num.drop(columns=["prob_n1", "prob_n2"])
    else:
        # Outer product — guard against memory explosion
        n1, n2 = len(q_num1), len(q_num2)
        if n1 * n2 > 500_000:
            import warnings
            warnings.warn(
                f"_prop7_combine: outer product would have {n1 * n2:,} rows "
                f"({n1} × {n2}). This may cause memory issues. "
                f"Consider using fewer discrete bins for your variables.",
                stacklevel=4,
            )
        q_num1_tmp = q_num1.copy()
        q_num2_tmp = q_num2.copy()
        q_num1_tmp["_key"] = 1
        q_num2_tmp["_key"] = 1
        num = q_num1_tmp.merge(q_num2_tmp, on="_key").drop(columns=["_key"])
        num["prob"] = num["prob_x"] * num["prob_y"]
        num = num.drop(columns=["prob_x", "prob_y"])

    # Denominator: divide by Q[R_inter]
    if not cols_d:
        # Q[∅] = 1
        return num

    shared_nd = [c for c in vcols(num) if c in cols_d]
    if shared_nd:
        den_ren = q_den.rename(columns={"prob": "_den"})
        result = num.merge(den_ren, on=shared_nd, how="left")
        result["_den"] = result["_den"].fillna(1.0)
        result["prob"] = result["prob"] / result["_den"]
        result = result.drop(columns=["_den"])
    else:
        total_den = q_den["prob"].sum()
        result = num.copy()
        result["prob"] = result["prob"] / total_den

    return result
