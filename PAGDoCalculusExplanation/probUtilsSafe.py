"""
safe_evaluate.py  –  Memory-safe wrapper around evaluate_matrix.

Provides:
  - memory_profile_qop()   — estimate memory before running
  - safe_evaluate_matrix() — run with memory guards and checkpoints
  - diagnose_crash()       — identify which Qop node will explode
"""

import gc
import warnings
from typing import Any, Dict, FrozenSet, List, Optional

import numpy as np
import pandas as pd

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


# ---------------------------------------------------------------------------
# Memory helpers
# ---------------------------------------------------------------------------

def _available_mb() -> float:
    if HAS_PSUTIL:
        return psutil.virtual_memory().available / 1024 / 1024
    return float("inf")


def _used_mb() -> float:
    if HAS_PSUTIL:
        return psutil.Process().memory_info().rss / 1024 / 1024
    return 0.0


def _df_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024 / 1024


# ---------------------------------------------------------------------------
# Pre-flight diagnosis
# ---------------------------------------------------------------------------

def diagnose_crash(
    idp_result: Dict[str, Any],
    data: pd.DataFrame,
    y: "str | List[str]",
    x: "str | List[str]",
    z: "str | List[str] | None" = None,
) -> pd.DataFrame:
    """
    Estimate the memory footprint of each Qop node BEFORE running evaluate_matrix.
    Shows which node will likely cause the OOM crash.

    Returns a DataFrame sorted by estimated_mb descending.
    Run this first when you get silent kernel crashes.

    Example
    -------
        diag = diagnose_crash(result, data, y='Y', x='X')
        print(diag.head(10))
    """
    x_list = [x] if isinstance(x, str) else list(x)
    y_list = [y] if isinstance(y, str) else list(y)
    z_list = ([z] if isinstance(z, str) else list(z)) if z else []

    Qop = idp_result["Qop"]
    n_x = data[x_list[0]].nunique() if len(x_list) == 1 else data[x_list].drop_duplicates().shape[0]

    rows = []
    for key, entry in Qop.items():
        if entry == 1:
            rows.append({"key": str(set(key)), "type": "scalar_1",
                         "n_rows_est": 1, "estimated_mb": 0.0, "risk": "ok"})
            continue

        op = entry.get("type", "?")
        param = entry.get("param", {})

        if op == "none":
            var = set(param.get("var", []))
            n_rows = int(np.prod([data[v].nunique() for v in var if v in data.columns]))
        elif op == "prop6":
            num_var = set(param.get("num_var", []))
            n_rows = int(np.prod([data[v].nunique() for v in num_var if v in data.columns]))
        elif op == "prop7":
            # worst case: outer product of two regions
            num1_key = param.get("num1", frozenset())
            num2_key = param.get("num2", frozenset())
            c1 = set(key) - set(num1_key)   # variables in region 1
            c2 = set(key) - set(num2_key)   # variables in region 2
            n1 = int(np.prod([data[v].nunique() for v in c1 if v in data.columns])) or 1
            n2 = int(np.prod([data[v].nunique() for v in c2 if v in data.columns])) or 1
            n_rows = n1 * n2   # outer product
        elif op == "sumset":
            qd_key = param.get("interv", frozenset())
            d_vars = set(key) - set(qd_key) if isinstance(qd_key, frozenset) else set()
            n_rows = int(np.prod([data[v].nunique() for v in d_vars if v in data.columns])) or 1
        elif op == "frac_cond":
            n_rows = int(np.prod([data[v].nunique() for v in set(key) if v in data.columns])) or 1
        else:
            n_rows = 1

        # In grouped mode (step 4), multiply by n_x
        n_rows_grouped = n_rows * n_x
        # 8 bytes per float64, ~3 columns avg overhead
        mb = n_rows_grouped * 8 * 5 / 1024 / 1024

        risk = "ok" if mb < 50 else ("slow" if mb < 500 else "DANGEROUS")

        rows.append({
            "key":          str(set(key)),
            "type":         op,
            "n_vars":       len(set(key)),
            "n_rows_est":   n_rows,
            "n_rows_grouped": n_rows_grouped,
            "estimated_mb": round(mb, 1),
            "risk":         risk,
        })

    df = pd.DataFrame(rows).sort_values("estimated_mb", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Safe evaluate_matrix
# ---------------------------------------------------------------------------

def safe_evaluate_matrix(
    idp_result: Dict[str, Any],
    data: pd.DataFrame,
    y: "str | List[str]",
    x: "str | List[str]",
    z: "str | List[str] | None" = None,
    z_val: "Any | None" = None,
    normalize: bool = True,
    max_memory_mb: float = 1000.0,
    auto_discretize: bool = True,
    n_bins: int = 10,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Memory-safe wrapper around evaluate_matrix.

    Adds:
      1. Pre-flight memory check via diagnose_crash()
      2. Auto-discretization of high-cardinality variables
      3. Explicit gc.collect() between major steps
      4. Clear error message instead of silent kernel crash

    Parameters
    ----------
    max_memory_mb : float
        Abort before running if any Qop node is estimated to exceed this.
        Default 1000 MB (1 GB).  Set higher if you have more RAM.
    auto_discretize : bool
        If True, automatically bin variables with >n_bins unique values
        using pd.qcut before evaluation.
    n_bins : int
        Target number of bins when auto_discretize=True.
    verbose : bool
        Print memory estimates and progress.

    Returns
    -------
    pd.DataFrame — same as evaluate_matrix()
    """
    from .probUtils import evaluate_matrix

    x_list = [x] if isinstance(x, str) else list(x)
    y_list = [y] if isinstance(y, str) else list(y)
    z_list = ([z] if isinstance(z, str) else list(z)) if z else []

    if verbose and HAS_PSUTIL:
        print(f"Memory before evaluation: {_used_mb():.0f} MB used, "
              f"{_available_mb():.0f} MB available")

    # ------------------------------------------------------------------
    # Step 1: pre-flight diagnosis
    # ------------------------------------------------------------------
    if verbose:
        print("Running pre-flight memory diagnosis...")

    diag = diagnose_crash(idp_result, data, y_list, x_list, z_list)
    dangerous = diag[diag["risk"] == "DANGEROUS"]

    if verbose and not dangerous.empty:
        print("\n⚠️  DANGEROUS nodes detected:")
        print(dangerous[["key", "type", "n_rows_grouped", "estimated_mb"]].to_string(index=False))

    max_est = diag["estimated_mb"].max()
    if max_est > max_memory_mb:
        raise MemoryError(
            f"Estimated peak memory {max_est:.0f} MB exceeds limit {max_memory_mb:.0f} MB.\n"
            f"Options:\n"
            f"  1. Increase max_memory_mb if you have more RAM.\n"
            f"  2. Set auto_discretize=True with fewer n_bins.\n"
            f"  3. Use safe_evaluate_matrix(..., auto_discretize=True, n_bins=5).\n"
            f"  4. Select a target Y with fewer ancestors.\n\n"
            f"Top offenders:\n"
            f"{dangerous[['key','type','estimated_mb']].head(5).to_string(index=False)}"
        )

    # ------------------------------------------------------------------
    # Step 2: auto-discretize high-cardinality variables
    # ------------------------------------------------------------------
    data_eval = data.copy()

    if auto_discretize:
        all_vars = set(x_list + y_list + z_list + list(data.columns))
        for col in data_eval.columns:
            n_unique = data_eval[col].nunique()
            if n_unique > n_bins * 2:
                if verbose:
                    print(f"  Discretizing {col}: {n_unique} → {n_bins} bins")
                try:
                    data_eval[col] = pd.qcut(
                        data_eval[col], q=n_bins,
                        labels=False, duplicates="drop"
                    ).astype("Int64")
                except Exception:
                    try:
                        data_eval[col] = pd.cut(
                            data_eval[col], bins=n_bins,
                            labels=False
                        ).astype("Int64")
                    except Exception:
                        if verbose:
                            print(f"    Could not discretize {col}, keeping as-is")

    gc.collect()

    # ------------------------------------------------------------------
    # Step 3: run with memory checkpointing
    # ------------------------------------------------------------------
    if verbose:
        print(f"\nRunning evaluate_matrix "
              f"(estimated peak: {max_est:.0f} MB)...")

    # Monkey-patch _Evaluator.compute to add memory checkpoint
    _patch_evaluator_with_memory_check(max_memory_mb, verbose)

    try:
        result = evaluate_matrix(
            idp_result, data_eval,
            y=y_list, x=x_list, z=z_list,
            z_val=z_val, normalize=normalize,
        )
    finally:
        _unpatch_evaluator()
        gc.collect()

    if verbose and HAS_PSUTIL:
        print(f"Done. Memory after: {_used_mb():.0f} MB used")

    return result


# ---------------------------------------------------------------------------
# Evaluator memory patch
# ---------------------------------------------------------------------------
_original_compute = None


def _patch_evaluator_with_memory_check(max_mb: float, verbose: bool) -> None:
    """Monkey-patch _Evaluator.compute to check memory after each node."""
    from . import probUtils as ev_module
    global _original_compute

    if _original_compute is not None:
        return  # already patched

    orig = ev_module._Evaluator.compute

    def patched_compute(self, key):
        result = orig(self, key)
        if HAS_PSUTIL:
            used = _used_mb()
            avail = _available_mb()
            if verbose and _df_mb(result) > 10:
                print(f"  Qop node {str(set(key))[:40]}: "
                      f"{_df_mb(result):.1f} MB, "
                      f"total used {used:.0f} MB")
            if avail < 200:
                raise MemoryError(
                    f"Available memory dropped below 200 MB "
                    f"(currently {avail:.0f} MB available). "
                    f"Aborting to prevent kernel crash.\n"
                    f"Last node: {str(set(key))}"
                )
        return result

    ev_module._Evaluator.compute = patched_compute
    _original_compute = orig


def _unpatch_evaluator() -> None:
    from . import probUtils as ev_module
    global _original_compute
    if _original_compute is not None:
        ev_module._Evaluator.compute = _original_compute
        _original_compute = None