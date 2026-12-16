"""Self-contained, reproducible, paired experiments for the revised PAG-RCA manuscript.

Depends ONLY on:
    src/cpps.py            (CyberPhysicalPowerSystem, prepare_pmu_data_only)
    src/pag_rca.py         (fit_rca_context, run_rca_experiment, score_single_sample, ...)
    src/baselines.py       (Conditional-Gaussian; GAN-Anomaly adapted from Yuan et al., IEEE TSG 2020)
    src/repair_routing.py  (build_bfs_zones, evaluate_repair_single_event, summarize_repair_table2)
    src/smooth.py          (optional: fit_dowhy_scm, evaluate_dowhy_single_sample via --include-dowhy)

Examples
--------
python run_experiments.py --system ieee14 --profile smoke --studies main --include-dowhy
python run_experiments.py --system ieee33 --profile draft --studies variable_set
python run_experiments.py --system ieee33 --profile draft --studies pmu hops noise --feature-subset vm_only
python run_experiments.py --system sp --profile paper --studies all --include-dowhy

Studies
-------
main              headline comparison (PAG-RCA vs Conditional-Gaussian, GAN-Anomaly [+ CausalRCA-GCM])
pmu               number of monitored buses (sensor-based partial observability)
noise             sensor-noise standard deviation
hops              maximum cyber routing delay (hops, tau_max)
normal_samples    size of the normal-operation training set D_norm
fci_alpha         FCI conditional-independence significance level alpha_FCI
k_bins            discretisation bin cardinality k
coupling          power-supply coupling threshold alpha in Eq. (1)
sampling_instant  cascade round k at which O_fail is observed (1, 2, 3, terminal)
cyber_attack      DoS packet loss and False Data Injection (FDI) spoofing
tau_th            zone-selection threshold percentile p in {70, 80, 85, 90, 95}
ablation          PAG vs PC-DAG, bounds, CIDP, normalization, variable sets (V vs [V,theta] vs [V,theta,I]), and zone vs greedy routing
imputation        missing-target imputation strategies (point, descendant, interval, marginal, skip, ood_bin)
sanity_check      full-observability, zero-noise, abundant-sample baseline sanity check
variable_set      standalone paired ablation: V only vs [V, theta] vs [V, theta, I]
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
import traceback
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import pandapower as pp
from scipy.stats import wilcoxon

from src.baselines import (
    fit_conditional_gaussian_baseline,
    fit_gan_anomaly_baseline,
    score_conditional_gaussian,
    score_gan_anomaly,
)
from src.cpps import CyberPhysicalPowerSystem, prepare_pmu_data_only
from src.pag_rca import (
    compute_bus_scores,
    compute_line_scores,
    evaluate_rca_hit,
    fault_observability,
    fit_rca_context,
    make_pag_matrix,
    rank_unique_buses,
    run_rca_experiment,
)
from src.repair_routing import (
    build_bfs_zones,
    evaluate_repair_single_event,
    summarize_repair_table2,
)

try:
    from src.smooth import evaluate_dowhy_single_sample, fit_dowhy_scm
    HAS_DOWHY = True
except Exception:
    HAS_DOWHY = False


K_LIST = (1, 3, 5)
DEFAULT_SEED = 20261107
ALL_STUDIES = (
    'main',
    'pmu',
    'noise',
    'hops',
    'normal_samples',
    'fci_alpha',
    'k_bins',
    'coupling',
    'sampling_instant',
    'cyber_attack',
    'tau_th',
    'ablation',
    'imputation',
    'sanity_check',
    'variable_set',
)
PROTOCOL_TAG = (
    'self_contained_v4: cpps.py + pag_rca.py + baselines.py (Conditional-Gaussian + GAN-Anomaly [Yuan 2020]) '
    '+ repair_routing.py (vm_only default + variable_set ablation + Stage 3-4 repair/ENS)'
)


# ----------------------------------------------------------------------------
# Non-invasive CPPS wrapper for coupling, sampling_instant, and branch currents
# ----------------------------------------------------------------------------
class _ExtendedCPPS(CyberPhysicalPowerSystem):
    """Subclasses CyberPhysicalPowerSystem so cpps.py does not need to be modified."""

    def __init__(
        self,
        *args: Any,
        power_coupling_alpha: float = 0.85,
        include_currents: bool = False,
        **kwargs: Any,
    ) -> None:
        self.power_coupling_alpha = float(power_coupling_alpha)
        self.include_currents = bool(include_currents)
        super().__init__(*args, **kwargs)
        self.nominal_vm = (
            self.net.res_bus['vm_pu'].to_dict()
            if hasattr(self.net, 'res_bus') and not self.net.res_bus.empty
            else {}
        )

    def check_cyber_nodes_power(self) -> None:
        for bus_id in self.net.bus.index:
            volt = self.net.res_bus.loc[bus_id, 'vm_pu']
            if abs(self.power_coupling_alpha - 0.85) < 1e-9:
                thresh = 0.85
            else:
                v0 = float(self.nominal_vm.get(bus_id, 1.0))
                thresh = self.power_coupling_alpha * (v0 if v0 > 0.5 else 1.0)
            if bus_id != self.dispatch_center and (pd.isna(volt) or float(volt) < thresh):
                self.cyber_net.nodes[bus_id]['has_power'] = False
                self.cyber_net.nodes[bus_id]['status'] = 'OFFLINE'
            else:
                self.cyber_net.nodes[bus_id]['has_power'] = True
                self.cyber_net.nodes[bus_id]['status'] = 'ONLINE'

    def extract_pmu_dataset_state(self, root_cause_line: int) -> dict[str, Any]:
        state = super().extract_pmu_dataset_state(root_cause_line)
        if self.include_currents:
            obs_nodes, _ = self.assess_cyber_layer()
            obs_set = set(obs_nodes)
            for idx, row in self.net.line.iterrows():
                fb, tb = int(row.from_bus), int(row.to_bus)
                col_name = f'Bus_{fb}_Line_{int(idx)}_I_ka'
                if (fb in obs_set or tb in obs_set) and idx in self.net.res_line.index:
                    state[col_name] = float(self.net.res_line.loc[idx, 'i_ka'])
                else:
                    state[col_name] = np.nan
        return state

    def run_cascading_simulation(self, initial_attack_line: int) -> None:
        self.net.line.loc[initial_attack_line, 'in_service'] = False
        cascading = True
        max_rounds = 15
        self.history = []
        self.round = 0

        while cascading and self.round < max_rounds:
            self.round += 1
            try:
                pp.runpp(self.net)
            except pp.auxiliary.LoadflowNotConverged:
                break

            self.check_cyber_nodes_power()
            obs_nodes, ctrl_nodes = self.assess_cyber_layer()
            snap = self.extract_pmu_dataset_state(root_cause_line=initial_attack_line)
            snap['Cascade_Round'] = int(self.round)
            self.history.append(snap)

            overloaded_lines = self.net.res_line[
                (self.net.res_line.loading_percent > 100.0) & (self.net.line.in_service == True)
            ].index.tolist()

            if not overloaded_lines:
                cascading = False
            else:
                observable_overloads = []
                for line in overloaded_lines:
                    fb = self.net.line.loc[line, 'from_bus']
                    tb = self.net.line.loc[line, 'to_bus']
                    if fb in obs_nodes or tb in obs_nodes:
                        observable_overloads.append(line)
                    else:
                        self.net.line.loc[line, 'in_service'] = False

                if observable_overloads:
                    for idx, row in self.net.gen.iterrows():
                        if row.bus in ctrl_nodes:
                            self.net.gen.loc[idx, 'min_p_mw'] = 0.0
                            self.net.gen.loc[idx, 'max_p_mw'] = 150.0
                        else:
                            self.net.gen.loc[idx, 'in_service'] = False

                    active_gens = self.net.gen[self.net.gen.in_service == True].index
                    self.net.poly_cost = self.net.poly_cost[self.net.poly_cost.element.isin(active_gens)]
                    self.net.pwl_cost = self.net.pwl_cost[self.net.pwl_cost.element.isin(active_gens)]

                    try:
                        pp.runopp(self.net)
                        for idx in self.net.gen.index:
                            self.net.gen.loc[idx, 'p_mw'] = self.net.res_gen.loc[idx, 'p_mw']
                            self.net.gen.loc[idx, 'vm_pu'] = self.net.res_gen.loc[idx, 'vm_pu']

                        still_overloaded = self.net.res_line[
                            (self.net.res_line.loading_percent > 100.0) & (self.net.line.in_service == True)
                        ].index.tolist()
                        for line in still_overloaded:
                            self.net.line.loc[line, 'in_service'] = False
                    except pp.OPFNotConverged:
                        for line in observable_overloads:
                            self.net.line.loc[line, 'in_service'] = False

    def get_snapshot(self, root_cause_line: int, sampling_instant: str | int = 'terminal') -> dict[str, Any]:
        if not self.history:
            out = self.extract_pmu_dataset_state(root_cause_line=root_cause_line)
            out['Cascade_Round'] = int(self.round)
            out['Sampling_Instant_Realized'] = int(self.round)
            return out
        if str(sampling_instant) == 'terminal':
            out = dict(self.history[-1])
        else:
            target_round = max(1, int(sampling_instant))
            idx = min(target_round - 1, len(self.history) - 1)
            out = dict(self.history[idx])
        out['Sampling_Instant_Realized'] = int(out.get('Cascade_Round', len(self.history)))
        return out


# ----------------------------------------------------------------------------
# Profiles and generation settings
# ----------------------------------------------------------------------------
@dataclass(frozen=True)
class ExperimentProfile:
    replications: int
    normal_samples: int
    failure_samples: int


PROFILES = {
    'smoke': ExperimentProfile(replications=1, normal_samples=1000, failure_samples=5),
    'draft': ExperimentProfile(replications=5, normal_samples=2000, failure_samples=20),
    'paper': ExperimentProfile(replications=10, normal_samples=2000, failure_samples=50),
}


@dataclass(frozen=True)
class GenerationConfig:
    """Everything that defines the simulated data (defaults = sensitivity_delay_v3.py)."""
    load_low: float = 0.85               # multiplicative load perturbation, U(low, high)
    load_high: float = 1.15
    normal_line_margin: float = 0.30     # thermal limit = (1 + margin) * nominal current
    failure_line_margin: float = 0.10
    fault_sampling: str = 'pmu_adjacent' # 'pmu_adjacent' (v3) or 'all'


# ----------------------------------------------------------------------------
# Data generation
# ----------------------------------------------------------------------------
def injectable_lines(net: Any, pmus: Sequence[int], fault_sampling: str) -> list[int]:
    """Lines on which an initial fault may be injected."""
    every = [int(i) for i in net.line.index]
    if fault_sampling == 'all' or not pmus:
        return every
    adjacent = net.line[net.line.from_bus.isin(pmus) | net.line.to_bus.isin(pmus)].index
    return [int(i) for i in adjacent] or every


def _add_sensor_noise(df: pd.DataFrame, std: float, rng: np.random.Generator) -> pd.DataFrame:
    """Gaussian PMU noise on observed entries only (NaN = unobserved stays NaN)."""
    if std <= 0:
        return df
    out = df.copy()
    angle_std = float(np.degrees(std))
    for col in out.columns:
        if col.endswith('Vm_pu') or col.endswith('I_ka'):
            sigma = std
        elif col.endswith('Va_deg'):
            sigma = angle_std
        else:
            continue
        vals = out[col].to_numpy(dtype=float, copy=True)
        mask = np.isfinite(vals)
        vals[mask] += rng.normal(0.0, sigma, size=int(mask.sum()))
        out[col] = vals
    return out


def _apply_cyber_attack(event_df: pd.DataFrame, attack_mode: str, rng: np.random.Generator) -> pd.DataFrame:
    """Reviewer 3 Comment 3: DoS packet loss and False Data Injection (FDI) spoofing."""
    if not attack_mode or attack_mode == 'none':
        return event_df
    out = event_df.copy()
    if attack_mode.startswith('dos_'):
        drop_prob = float(attack_mode.replace('dos_', '').replace('pct', '')) / 100.0
        mask = rng.random(out.shape) < drop_prob
        out = out.mask(mask)
    elif attack_mode.startswith('fdi_'):
        corrupt_prob = float(attack_mode.replace('fdi_', '').replace('pct', '')) / 100.0
        for col in out.columns:
            vals = out[col].to_numpy(dtype=float, copy=True)
            finite = np.isfinite(vals)
            hit = finite & (rng.random(len(vals)) < corrupt_prob)
            sigma = 0.08 if col.endswith('Vm_pu') else (8.0 if col.endswith('Va_deg') else 0.15)
            vals[hit] += rng.choice([-1.0, 1.0], size=int(hit.sum())) * sigma
            out[col] = vals
    return out


def generate_cpps_dataset(
    net: Any,
    n_samples: int,
    failures: bool,
    pmu_locations: Sequence[int],
    rng: np.random.Generator,
    max_hops: float,
    line_margin: float,
    gen: GenerationConfig,
    noise_std: float = 0.0,
    power_coupling_alpha: float = 0.85,
    sampling_instant: str | int = 'terminal',
    include_currents: bool = False,
) -> pd.DataFrame:
    """Simulate `n_samples` CPPS states using a dedicated noise RNG stream to preserve pairing."""
    pmus = [int(b) for b in pmu_locations]
    candidates = injectable_lines(net, pmus, gen.fault_sampling)
    noise_rng = np.random.default_rng(rng.integers(0, 2**31 - 1))
    rows: list[dict[str, Any]] = []

    for _ in range(int(n_samples)):
        cpps = _ExtendedCPPS(
            tolerance_alpha=line_margin,
            verbose=False,
            net=net,
            pmu_locations=pmus,
            power_coupling_alpha=power_coupling_alpha,
            include_currents=include_currents,
        )
        cpps.max_delay = float(max_hops)
        scale = rng.uniform(gen.load_low, gen.load_high, size=len(cpps.net.load))
        cpps.net.load['p_mw'] *= scale
        cpps.net.load['q_mvar'] *= scale

        if failures:
            line = int(rng.choice(candidates))
            cpps.run_cascading_simulation(initial_attack_line=line)
            row = cpps.get_snapshot(root_cause_line=line, sampling_instant=sampling_instant)
            row['Cascade_Rounds'] = int(cpps.round)
            row['Last_PF_Converged'] = bool(cpps.net.get('converged', True))
        else:
            try:
                pp.runpp(cpps.net)
            except pp.LoadflowNotConverged:
                continue
            cpps.check_cyber_nodes_power()
            row = cpps.extract_pmu_dataset_state(root_cause_line=-1)
            row['Cascade_Rounds'] = 0
            row['Sampling_Instant_Realized'] = 0
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError('data generation produced no samples')
    if failures:
        status_cols = [c for c in df.columns if c.startswith('Line_') and c.endswith('_Status')]
        df['N_Lines_Tripped'] = (df[status_cols] == 0).sum(axis=1)
    return _add_sensor_noise(df, noise_std, noise_rng)


# ----------------------------------------------------------------------------
# Paired statistics
# ----------------------------------------------------------------------------
def paired_wilcoxon_report(
    proposed: pd.DataFrame,
    comparator: pd.DataFrame,
    metrics: Sequence[str],
    pair_on: Sequence[str],
    alternative: str = 'two-sided',
) -> pd.DataFrame:
    """Paired Wilcoxon signed-rank table over Monte-Carlo replications."""
    if alternative not in ('two-sided', 'greater', 'less'):
        raise ValueError("alternative must be 'two-sided', 'greater', or 'less'")
    if not pair_on:
        raise ValueError('pair_on must identify the shared Monte-Carlo realization')

    keys = list(pair_on)
    avail_metrics = [m for m in metrics if m in proposed.columns and m in comparator.columns]
    left = proposed[keys + avail_metrics].copy()
    right = comparator[keys + avail_metrics].copy()
    merged = left.merge(
        right, on=keys, how='inner',
        suffixes=('_proposed', '_comparator'), validate='one_to_one',
    )
    rows = []
    for metric in avail_metrics:
        a = pd.to_numeric(merged[f'{metric}_proposed'], errors='coerce')
        b = pd.to_numeric(merged[f'{metric}_comparator'], errors='coerce')
        d = (a - b).dropna()
        nonzero = d[d != 0]
        row = dict(
            metric=metric,
            n_pairs=len(d),
            n_nonzero_pairs=len(nonzero),
            mean_difference=float(d.mean()) if len(d) else np.nan,
            median_difference=float(d.median()) if len(d) else np.nan,
            p_value=np.nan,
            rank_biserial=np.nan,
        )
        if len(nonzero):
            try:
                result = wilcoxon(
                    a.loc[nonzero.index], b.loc[nonzero.index],
                    alternative=alternative, zero_method='wilcox', method='auto',
                )
                row['p_value'] = float(result.pvalue)
            except ValueError:
                pass
            ranks = nonzero.abs().rank(method='average')
            denom = float(len(nonzero) * (len(nonzero) + 1) / 2)
            row['rank_biserial'] = float(
                (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / denom
            )
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Experiment grid and ablation variants
# ----------------------------------------------------------------------------
def _network(system: str) -> Any:
    if system == 'ieee14':
        return pp.networks.case14()
    if system == 'ieee33':
        return pp.networks.case33bw()
    if system == 'sp':
        return pp.from_json('data/net_sp_complete_big.json')
    raise ValueError(f'Unknown system {system!r}')


# Variants of the proposed method for the paired 'ablation' / 'imputation' / 'variable_set' studies.
# First key of each study is the reference every other variant is compared against.
VARIANTS: dict[str, dict[str, dict[str, Any]]] = {
    'ablation': {
        'full': dict(method='PAG-RCA'),
        'pc_dag': dict(method='PAG-RCA-PC-DAG', graph_method='pc'),
        'no_bounds': dict(method='PAG-RCA-no-bounds', scoring_mode='no_bounds'),
        'no_cidp': dict(method='PAG-RCA-no-cidp', scoring_mode='no_cidp'),
        'obs_only': dict(method='PAG-RCA-obs-only', scoring_mode='obs_only'),
        'marginal': dict(method='PAG-RCA-marginal', scoring_mode='marginal'),
        'raw_normalization': dict(method='PAG-RCA-raw', normalization='raw'),
        'zscore': dict(method='PAG-RCA-zscore', normalization='zscore'),
        'var_vm_va': dict(method='PAG-RCA-Vm-Va', feature_subset='vm_va'),
        'greedy_no_zones': dict(method='PAG-RCA-greedy-routing', routing_mode='greedy_no_zones'),
    },
    'imputation': {
        'point': dict(method='PAG-RCA', imputation_mode='point'),
        'descendant': dict(method='PAG-RCA-imp-descendant', imputation_mode='descendant'),
        'interval': dict(method='PAG-RCA-imp-interval', imputation_mode='interval'),
        'marginal': dict(method='PAG-RCA-imp-marginal', imputation_mode='marginal'),
        'skip': dict(method='PAG-RCA-imp-skip', imputation_mode='skip'),
        'ood_bin': dict(method='PAG-RCA-imp-ood-bin', imputation_mode='ood_bin'),
    },
    'variable_set': {
        'vm_only': dict(method='PAG-RCA', feature_subset='vm_only'),
        'vm_va': dict(method='PAG-RCA-Vm-Va', feature_subset='vm_va'),
        'with_curr': dict(method='PAG-RCA-Vm-Va-I', feature_subset='with_curr'),
    },
}


def _setting_grid(
    study: str, system: str, profile: ExperimentProfile, num_pmus: int | None,
) -> list[dict[str, Any]]:
    default_pmus = 20 if system in ('ieee14', 'sp') else 20
    base = dict(
        num_pmus=num_pmus if num_pmus is not None else default_pmus,
        normal_samples=profile.normal_samples,
        failure_samples=profile.failure_samples,
        measurement_noise_std=0.0,
        max_hops=10.0,
        fci_alpha=0.05,
        k_bins=3,
        power_coupling_alpha=0.7,
        sampling_instant='terminal',
        cyber_attack='none',
        tau_percentile=90.0,
    )
    pmu_grid = {
        'ieee14': (4, 8, 12, 14),
        'ieee33': (8, 12, 16, 20, 24, 28),
        'sp': (15, 25, 35, 45),
    }[system]
    values: dict[str, Iterable[Any]] = {
        'main': (None,),
        'pmu': pmu_grid,
        'noise': (0.0, 0.001, 0.005, 0.01),
        'hops': (2.0, 4.0, 6.0, 8.0, 10),
        'normal_samples': (10, 100, 500, profile.normal_samples),
        'fci_alpha': (0.001, 0.01, 0.05, 0.10),
        'k_bins': (2, 3, 4, 5, 8),
        'coupling': (0.0, 0.50, 0.70, 0.85, 0.95),
        'sampling_instant': (1, 2, 3, 'terminal'),
        'cyber_attack': ('none', 'dos_20pct', 'dos_40pct', 'fdi_5pct', 'fdi_10pct'),
        'tau_th': (70.0, 80.0, 85.0, 90.0, 95.0),
        'ablation': tuple(VARIANTS['ablation']),
        'imputation': tuple(VARIANTS['imputation']),
        'sanity_check': ('full_observability',),
        'variable_set': tuple(VARIANTS['variable_set']),
    }
    if study not in values:
        raise ValueError(f'Unknown study {study!r}')
    out = []
    for value in dict.fromkeys(values[study]):
        setting = dict(base, study=study, setting_value=str(value))
        if study == 'pmu':
            setting['num_pmus'] = int(value)
        elif study == 'noise':
            setting['measurement_noise_std'] = float(value)
        elif study == 'hops':
            setting['max_hops'] = float(value)
        elif study == 'normal_samples':
            setting['normal_samples'] = int(value)
        elif study == 'fci_alpha':
            setting['fci_alpha'] = float(value)
        elif study == 'k_bins':
            setting['k_bins'] = int(value)
        elif study == 'coupling':
            setting['power_coupling_alpha'] = float(value)
        elif study == 'sampling_instant':
            setting['sampling_instant'] = value
        elif study == 'cyber_attack':
            setting['cyber_attack'] = str(value)
        elif study == 'tau_th':
            setting['tau_percentile'] = float(value)
        elif study == 'sanity_check':
            setting['num_pmus'] = len(_network(system).bus)
            setting['max_hops'] = 50.0
            setting['measurement_noise_std'] = 0.0
            setting['normal_samples'] = max(profile.normal_samples, 300)
        out.append(setting)
    return out


def _variant(
    study: str,
    value: str,
    imputation_mode: str,
    bounds_agg: str,
    default_feature_subset: str = 'vm_only',
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    run_kwargs = dict(
        scoring_mode='full',
        normalization='pvalue',
        imputation_mode=imputation_mode,
        bounds_agg=bounds_agg,
    )
    meta_kwargs = dict(
        graph_method='fci',
        feature_subset=default_feature_subset,
        routing_mode='zone_bfs',
    )
    spec = dict(VARIANTS.get(study, {}).get(value, dict(method='PAG-RCA')))
    name = spec.pop('method')
    for k in ('graph_method', 'feature_subset', 'routing_mode'):
        if k in spec:
            meta_kwargs[k] = spec.pop(k)
    run_kwargs.update(spec)
    return name, run_kwargs, meta_kwargs


# ----------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------
def _extract_feature_columns(raw: pd.DataFrame, feature_subset: str = 'vm_only') -> list[str]:
    if feature_subset == 'vm_only':
        return [c for c in raw.columns if c.endswith('Vm_pu')]
    if feature_subset == 'with_curr':
        return [c for c in raw.columns if c.endswith('Vm_pu') or c.endswith('Va_deg') or c.endswith('I_ka')]
    return [c for c in raw.columns if c.endswith('Vm_pu') or c.endswith('Va_deg')]


def _prepare_normal(raw: pd.DataFrame, feature_subset: str = 'vm_only') -> pd.DataFrame:
    cols = _extract_feature_columns(raw, feature_subset=feature_subset)
    normal = raw[cols].dropna(axis=1, how='any')
    if normal.shape[1] < 2:
        raise RuntimeError('fewer than two fully observed PMU variables in normal data')
    return normal.reset_index(drop=True)


def _prepare_event(raw: pd.DataFrame, normal_columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    if 'Root_Cause_Line' not in raw.columns:
        raise RuntimeError('failure rows do not contain Root_Cause_Line')
    lines = raw['Root_Cause_Line'].to_numpy(dtype=int)
    event = raw.reindex(columns=normal_columns).reset_index(drop=True)
    return event, lines


def _safe_fit_rca_context(
    normal: pd.DataFrame,
    k_bins: int,
    alpha_fci: float,
    graph_method: str = 'fci',
    strict: bool = False,
) -> dict[str, Any]:
    """Fit the PAG (or PC-DAG) context. Fallbacks are recorded in ctx['discovery_status']."""
    try:
        ctx = fit_rca_context(normal, k_bins=k_bins, alpha_fci=alpha_fci, graph_method=graph_method)
        ctx['discovery_status'] = f'learned_{graph_method}'
        return ctx
    except Exception as exc:
        if strict:
            raise
        warnings.warn(f'{graph_method.upper()} failed ({exc!r}); falling back to PC graph discovery.')
        try:
            ctx = fit_rca_context(normal, k_bins=k_bins, alpha_fci=alpha_fci, graph_method='pc')
            ctx['discovery_status'] = 'pc_fallback'
            return ctx
        except Exception:
            from sklearn.preprocessing import KBinsDiscretizer
            disc = KBinsDiscretizer(n_bins=k_bins, encode='ordinal', strategy='quantile')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                normal_discrete = pd.DataFrame(
                    disc.fit_transform(normal), columns=normal.columns
                ).astype(int)
            cols = list(normal.columns)
            norm_mean = normal.mean()
            norm_std = normal.std().replace(0, 1e-6)
            normal_stats = dict(
                mean=norm_mean.to_dict(),
                std=norm_std.to_dict(),
                ood_lo=np.minimum(normal.min(), norm_mean - 2.5 * norm_std).to_dict(),
                ood_hi=np.maximum(normal.max(), norm_mean + 2.5 * norm_std).to_dict(),
                k_bins=k_bins,
            )
            empty_pag = make_pag_matrix(
                np.zeros((len(cols), len(cols)), dtype=int), cols, from_causal_learn=False
            )
            return dict(
                discretizer=disc,
                normal_discrete=normal_discrete,
                normal_stats=normal_stats,
                pag=empty_pag,
                posspa_map={c: [] for c in cols},
                columns=cols,
                cg=None,
                graph_method='observational_fallback',
                discovery_status='insufficient_sample_observational',
            )


# ----------------------------------------------------------------------------
# Comparators (Conditional-Gaussian, GAN-Anomaly [Yuan 2020], & DoWhy-GCM)
# ----------------------------------------------------------------------------
def run_conditional_gaussian(
    normal: pd.DataFrame,
    event: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    k_list: Sequence[int] = K_LIST,
    observable_rule: str = 'any',
) -> dict[str, Any]:
    """Evaluate the correlation-only baseline with the SAME ranking/metric code path as PAG-RCA."""
    fit_started = time.perf_counter()
    ctx = fit_conditional_gaussian_baseline(normal)
    fit_seconds = time.perf_counter() - fit_started

    online_started = time.perf_counter()
    sample_rows, diagnostics = [], []
    for i in range(len(event)):
        x = event.iloc[[i]]
        tl = int(true_lines[i])
        scores, diag = score_conditional_gaussian(ctx, x)

        ranked_buses = rank_unique_buses(scores)
        flags = [evaluate_rca_hit(n, tl, net) for n in ranked_buses]

        line_scores = compute_line_scores(scores, net)
        ranked_lines = line_scores[np.isfinite(line_scores)].index.tolist()
        line_rank = (ranked_lines.index(tl) + 1) if tl in ranked_lines else np.nan

        is_obs, status = fault_observability(x.iloc[0], net, tl, observable_rule)
        row = dict(
            sample_id=i,
            true_line=tl,
            fault_observable=is_obs,
            fault_obs_status=status,
            n_candidate_buses=len(ranked_buses),
            n_candidate_lines=len(ranked_lines),
            n_vars=len(diag),
            n_vars_missing=int(diag['imputed'].sum()),
            first_hit_rank=(flags.index(True) + 1) if any(flags) else np.nan,
            line_rank=line_rank,
            line_mrr=0.0 if pd.isna(line_rank) else 1.0 / line_rank,
        )
        for k in k_list:
            row[f'hit@{k}'] = bool(any(flags[:k]))
            row[f'line_hit@{k}'] = bool(pd.notna(line_rank) and line_rank <= k)
        sample_rows.append(row)
        diag = diag.copy()
        diag['sample_id'] = i
        diagnostics.append(diag)
    online_seconds = time.perf_counter() - online_started

    return dict(
        sample_df=pd.DataFrame(sample_rows),
        diag_df=pd.concat(diagnostics, ignore_index=True),
        fit_seconds=fit_seconds,
        online_seconds=online_seconds,
    )


def run_gan_anomaly(
    normal: pd.DataFrame,
    event: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    k_list: Sequence[int] = K_LIST,
    observable_rule: str = 'any',
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the Yuan et al. (IEEE TSG, 2020) GAN baseline with the SAME metric/ranking code path."""
    fit_started = time.perf_counter()
    ctx = fit_gan_anomaly_baseline(normal, seed=seed)
    fit_seconds = time.perf_counter() - fit_started

    online_started = time.perf_counter()
    sample_rows, diagnostics = [], []
    for i in range(len(event)):
        x = event.iloc[[i]]
        tl = int(true_lines[i])
        scores, diag = score_gan_anomaly(ctx, x)

        ranked_buses = rank_unique_buses(scores)
        flags = [evaluate_rca_hit(n, tl, net) for n in ranked_buses]

        line_scores = compute_line_scores(scores, net)
        ranked_lines = line_scores[np.isfinite(line_scores)].index.tolist()
        line_rank = (ranked_lines.index(tl) + 1) if tl in ranked_lines else np.nan

        is_obs, status = fault_observability(x.iloc[0], net, tl, observable_rule)
        row = dict(
            sample_id=i,
            true_line=tl,
            fault_observable=is_obs,
            fault_obs_status=status,
            n_candidate_buses=len(ranked_buses),
            n_candidate_lines=len(ranked_lines),
            n_vars=len(diag),
            n_vars_missing=int(diag['imputed'].sum()),
            first_hit_rank=(flags.index(True) + 1) if any(flags) else np.nan,
            line_rank=line_rank,
            line_mrr=0.0 if pd.isna(line_rank) else 1.0 / line_rank,
        )
        for k in k_list:
            row[f'hit@{k}'] = bool(any(flags[:k]))
            row[f'line_hit@{k}'] = bool(pd.notna(line_rank) and line_rank <= k)
        sample_rows.append(row)
        diag = diag.copy()
        diag['sample_id'] = i
        diagnostics.append(diag)
    online_seconds = time.perf_counter() - online_started

    return dict(
        sample_df=pd.DataFrame(sample_rows),
        diag_df=pd.concat(diagnostics, ignore_index=True),
        fit_seconds=fit_seconds,
        online_seconds=online_seconds,
    )


def run_dowhy_gcm_comparator(
    normal: pd.DataFrame,
    event: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    k_list: Sequence[int] = K_LIST,
    observable_rule: str = 'any',
) -> dict[str, Any]:
    """Evaluates CausalRCA / SMOOTH (DoWhy-GCM) on the exact same normal/event split."""
    fit_started = time.perf_counter()
    scm = fit_dowhy_scm(normal)
    fit_seconds = time.perf_counter() - fit_started

    online_started = time.perf_counter()
    sample_rows, diagnostics = [], []
    for i in range(len(event)):
        x = event.iloc[[i]]
        tl = int(true_lines[i])
        scores = evaluate_dowhy_single_sample(scm, x, normal).sort_values(ascending=False)
        nan_mask = x.isna().iloc[0]

        ranked_buses = rank_unique_buses(scores)
        flags = [evaluate_rca_hit(n, tl, net) for n in ranked_buses]
        line_scores = compute_line_scores(scores, net)
        ranked_lines = line_scores[np.isfinite(line_scores)].index.tolist()
        line_rank = (ranked_lines.index(tl) + 1) if tl in ranked_lines else np.nan
        is_obs, status = fault_observability(x.iloc[0], net, tl, observable_rule)

        row = dict(
            sample_id=i,
            true_line=tl,
            fault_observable=is_obs,
            fault_obs_status=status,
            n_candidate_buses=len(ranked_buses),
            n_candidate_lines=len(ranked_lines),
            n_vars=len(scores),
            n_vars_missing=int(nan_mask.sum()),
            first_hit_rank=(flags.index(True) + 1) if any(flags) else np.nan,
            line_rank=line_rank,
            line_mrr=0.0 if pd.isna(line_rank) else 1.0 / line_rank,
        )
        for k in k_list:
            row[f'hit@{k}'] = bool(any(flags[:k]))
            row[f'line_hit@{k}'] = bool(pd.notna(line_rank) and line_rank <= k)
        sample_rows.append(row)

        diag = pd.DataFrame({
            'node': scores.index,
            'imputed': [bool(nan_mask.get(n, False)) for n in scores.index],
            'score': scores.to_numpy(dtype=float),
            'sample_id': i,
        })
        diagnostics.append(diag)
    online_seconds = time.perf_counter() - online_started

    return dict(
        sample_df=pd.DataFrame(sample_rows),
        diag_df=pd.concat(diagnostics, ignore_index=True),
        fit_seconds=fit_seconds,
        online_seconds=online_seconds,
    )


# ----------------------------------------------------------------------------
# Stage 3 & 4 Repair Routing Integration
# ----------------------------------------------------------------------------
def _attach_repair_metrics(
    sample_df: pd.DataFrame,
    diag_df: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    zone_ctx: dict[str, Any],
    tau_percentile: float = 90.0,
    routing_mode: str = 'zone_bfs',
    method_name: str = 'PAG-RCA',
) -> pd.DataFrame:
    """Attaches per-event Stage 3 & 4 repair routing metrics to `sample_df`."""
    out = sample_df.copy()
    zone_hits, cand_counts, route_kms, repair_hrs, ens_mwhs = [], [], [], [], []
    for sample_id in out['sample_id']:
        grp = diag_df[diag_df['sample_id'] == sample_id]
        scores = pd.Series(grp['score'].to_numpy(dtype=float), index=grp['node'])
        tl = int(true_lines[int(sample_id)])
        rep = evaluate_repair_single_event(
            scores,
            tl,
            net,
            zone_ctx,
            tau_percentile=tau_percentile,
            routing_mode=routing_mode,
            method_name=method_name,
        )
        zone_hits.append(bool(rep['true_found']))
        cand_counts.append(int(rep['num_candidates']))
        route_kms.append(float(rep['routing_dist_km']))
        repair_hrs.append(float(rep['total_repair_time_hr']))
        ens_mwhs.append(float(rep['ens_mwh']))

    out['zone_hit'] = zone_hits
    out['n_zone_candidate_lines'] = cand_counts
    out['routing_dist_km'] = route_kms
    out['repair_time_hr'] = repair_hrs
    out['ens_mwh'] = ens_mwhs
    return out


def _evaluate_repair_sweep(
    diag_df: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    zone_ctx: dict[str, Any],
    common: dict[str, Any],
    method: str,
    tau_list: Sequence[float],
    routing_modes: Sequence[str],
) -> pd.DataFrame:
    """Evaluates Repair Time and ENS across tau_th percentiles and routing modes."""
    rows = []
    for tau_p in tau_list:
        for r_mode in routing_modes:
            ev_rows = []
            for sample_id, grp in diag_df.groupby('sample_id'):
                scores = pd.Series(grp['score'].to_numpy(dtype=float), index=grp['node'])
                tl = int(true_lines[int(sample_id)])
                res = evaluate_repair_single_event(
                    scores,
                    tl,
                    net,
                    zone_ctx,
                    tau_percentile=float(tau_p),
                    routing_mode=r_mode,
                    method_name=method,
                )
                ev_rows.append(res)
            ev_df = pd.DataFrame(ev_rows)
            rows.append(dict(
                common,
                Method=method,
                Tau_Percentile=float(tau_p),
                Routing_Mode=r_mode,
                Zone_Hit_Rate_Pct=float(ev_df['true_found'].mean() * 100.0),
                Mean_Candidate_Zone_Lines=float(ev_df['num_candidates'].mean()),
                Mean_Route_km=float(ev_df['routing_dist_km'].mean()),
                Mean_Repair_Time_hr=float(ev_df['total_repair_time_hr'].mean()),
                SD_Repair_Time_hr=float(ev_df['total_repair_time_hr'].std()) if len(ev_df) > 1 else 0.0,
                IQR_Repair_Time_hr=float(
                    np.percentile(ev_df['total_repair_time_hr'], 75)
                    - np.percentile(ev_df['total_repair_time_hr'], 25)
                ),
                Mean_ENS_MWh=float(ev_df['ens_mwh'].mean()),
                SD_ENS_MWh=float(ev_df['ens_mwh'].std()) if len(ev_df) > 1 else 0.0,
                IQR_ENS_MWh=float(
                    np.percentile(ev_df['ens_mwh'], 75) - np.percentile(ev_df['ens_mwh'], 25)
                ),
            ))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Summaries
# ----------------------------------------------------------------------------
def _random_reference(n_lines: int, prefix: str) -> dict[str, float]:
    """Accuracy of guessing uniformly among `n_lines` candidate lines."""
    n = float(max(n_lines, 1))
    ref = {
        f'{prefix}_Line_MRR': float(np.sum(1.0 / np.arange(1, int(n) + 1)) / n),
        f'{prefix}_Mean_Line_Rank': (n + 1.0) / 2.0,
    }
    for k in K_LIST:
        ref[f'{prefix}_Line_Accuracy_at_{k}'] = float(min(k / n, 1.0) * 100.0)
    return ref


def _summary_rows(
    sample_df: pd.DataFrame,
    tags: dict[str, Any],
    method: str,
    discovery_status: str,
    n_lines_all: int,
    n_lines_injectable: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    strata = {
        'overall': sample_df,
        'fault_observable': sample_df[sample_df['fault_observable']],
        'fault_NOT_observable': sample_df[~sample_df['fault_observable']],
    }
    for stratum, frame in strata.items():
        n = len(frame)
        row = dict(
            tags,
            Method=method,
            Discovery_Status=discovery_status,
            Stratum=stratum,
            N_Events=n,
            Mean_Line_Rank=float(frame['line_rank'].mean()) if n else np.nan,
            Line_MRR=float(frame['line_mrr'].mean()) if n else np.nan,
            Pct_No_Line_Candidate=float(frame['line_rank'].isna().mean() * 100.0) if n else np.nan,
            Mean_Bus_Hit_Rank=float(frame['first_hit_rank'].mean()) if n else np.nan,
            Candidate_Buses_Mean=float(frame['n_candidate_buses'].mean()) if n else np.nan,
            Candidate_Lines_Mean=float(frame['n_candidate_lines'].mean()) if n else np.nan,
            Pct_Vars_Missing=float((frame['n_vars_missing'] / frame['n_vars']).mean() * 100.0) if n else np.nan,
            Zone_Hit_Rate_Pct=float(frame['zone_hit'].mean() * 100.0) if (n and 'zone_hit' in frame) else np.nan,
            Mean_Repair_Time_hr=float(frame['repair_time_hr'].mean()) if (n and 'repair_time_hr' in frame) else np.nan,
            SD_Repair_Time_hr=float(frame['repair_time_hr'].std()) if (n > 1 and 'repair_time_hr' in frame) else np.nan,
            Mean_ENS_MWh=float(frame['ens_mwh'].mean()) if (n and 'ens_mwh' in frame) else np.nan,
            SD_ENS_MWh=float(frame['ens_mwh'].std()) if (n > 1 and 'ens_mwh' in frame) else np.nan,
        )
        for k in K_LIST:
            row[f'Bus_Accuracy_at_{k}'] = float(frame[f'hit@{k}'].mean() * 100.0) if n else np.nan
            row[f'Line_Accuracy_at_{k}'] = float(frame[f'line_hit@{k}'].mean() * 100.0) if n else np.nan
        row.update(_random_reference(n_lines_all, 'Random_AllLines'))
        row.update(_random_reference(n_lines_injectable, 'Random_Injectable'))
        # Backward-compatible aliases for notebook plotting scripts
        row['Random_Line_MRR'] = row['Random_Injectable_Line_MRR']
        for k in K_LIST:
            row[f'Random_Line_Accuracy_at_{k}'] = row[f'Random_Injectable_Line_Accuracy_at_{k}']
        rows.append(row)
    return rows


def _prefix(frame: pd.DataFrame, method: str, status: str, common: dict[str, Any]) -> pd.DataFrame:
    frame = frame.copy()
    frame.insert(0, 'Method', method)
    frame.insert(1, 'Discovery_Status', status)
    for key, value in reversed(list(common.items())):
        frame.insert(0, key, value)
    return frame


# ----------------------------------------------------------------------------
# One paired replication
# ----------------------------------------------------------------------------
def _evaluate_replication(
    net: Any,
    system: str,
    setting: dict[str, Any],
    replication: int,
    seed: int,
    gen: GenerationConfig,
    feature_subset: str = 'vm_only',
    imputation_mode: str = 'point',
    bounds_agg: str = 'mean',
    strict_discovery: bool = False,
    keep_diagnostics: bool = True,
    include_gan: bool = True,
    include_dowhy: bool = False,
) -> tuple[
    list[pd.DataFrame],
    list[pd.DataFrame],
    list[pd.DataFrame],
    list[pd.DataFrame],
    list[pd.DataFrame],
    list[pd.DataFrame],
]:
    buses = list(net.bus.index)
    n_pmus = min(int(setting['num_pmus']), len(buses))
    pmus = sorted(random.Random(seed).sample(buses, n_pmus))
    n_inject = len(injectable_lines(net, pmus, gen.fault_sampling))

    method, run_kwargs, meta_kwargs = _variant(
        setting['study'],
        setting['setting_value'],
        imputation_mode,
        bounds_agg,
        default_feature_subset=feature_subset,
    )
    active_feature_subset = meta_kwargs['feature_subset']
    graph_method = meta_kwargs['graph_method']
    routing_mode = meta_kwargs['routing_mode']
    tau_percentile = float(setting.get('tau_percentile', 90.0))
    need_currents = bool(active_feature_subset == 'with_curr')

    common = dict(
        System=system,
        Study=setting['study'],
        Setting_Value=setting['setting_value'],
        Replication=replication,
        Seed=seed,
        Num_PMUs=n_pmus,
        PMU_Coverage_Pct=100.0 * n_pmus / len(buses),
        PMU_Locations=json.dumps(pmus),
        N_Physical_Lines=len(net.line),
        N_Injectable_Lines=n_inject,
        Normal_Samples=int(setting['normal_samples']),
        Failure_Samples=int(setting['failure_samples']),
        Measurement_Noise_Std=float(setting['measurement_noise_std']),
        Max_Hops=float(setting['max_hops']),
        FCI_Alpha=float(setting['fci_alpha']),
        K_Bins=int(setting['k_bins']),
        Power_Coupling_Alpha=float(setting['power_coupling_alpha']),
        Requested_Sampling_Instant=str(setting['sampling_instant']),
        Cyber_Attack=str(setting['cyber_attack']),
        Tau_Percentile=tau_percentile,
        Routing_Mode=routing_mode,
        Feature_Subset=active_feature_subset,
        Load_Low=gen.load_low,
        Load_High=gen.load_high,
        Normal_Line_Margin=gen.normal_line_margin,
        Failure_Line_Margin=gen.failure_line_margin,
        Fault_Sampling=gen.fault_sampling,
    )

    # Same seed for every setting of a study => paired across settings.
    normal_raw = generate_cpps_dataset(
        net,
        int(setting['normal_samples']),
        failures=False,
        pmu_locations=pmus,
        rng=np.random.default_rng(seed),
        max_hops=float(setting['max_hops']),
        line_margin=gen.normal_line_margin,
        gen=gen,
        noise_std=float(setting['measurement_noise_std']),
        power_coupling_alpha=float(setting['power_coupling_alpha']),
        sampling_instant='terminal',
        include_currents=need_currents,
    )
    normal = _prepare_normal(normal_raw, feature_subset=active_feature_subset)

    event_raw = generate_cpps_dataset(
        net,
        int(setting['failure_samples']),
        failures=True,
        pmu_locations=pmus,
        rng=np.random.default_rng(seed + 100_000),
        max_hops=float(setting['max_hops']),
        line_margin=gen.failure_line_margin,
        gen=gen,
        noise_std=float(setting['measurement_noise_std']),
        power_coupling_alpha=float(setting['power_coupling_alpha']),
        sampling_instant=setting['sampling_instant'],
        include_currents=need_currents,
    )
    event, true_lines = _prepare_event(event_raw, list(normal.columns))
    if setting['cyber_attack'] != 'none':
        event = _apply_cyber_attack(event, setting['cyber_attack'], np.random.default_rng(seed + 500_000))

    common['N_PMU_Variables'] = len(normal.columns)
    common['Normal_Samples_Realized'] = len(normal)
    common['Mean_Cascade_Rounds'] = float(event_raw['Cascade_Rounds'].mean())
    common['Mean_Realized_Round'] = float(
        event_raw.get('Sampling_Instant_Realized', event_raw['Cascade_Rounds']).mean()
    )
    common['Mean_Lines_Tripped'] = float(event_raw['N_Lines_Tripped'].mean())
    common['Pct_Failure_PF_Nonconverged'] = float((~event_raw['Last_PF_Converged']).mean() * 100.0)
    common['Pct_Event_Vars_Missing'] = float(event.isna().to_numpy().mean() * 100.0)

    # Build BFS Zone hierarchy once for this replication's PMU placement
    zone_ctx = build_bfs_zones(net, pmus)
    tau_sweep = (70.0, 80.0, 85.0, 90.0, 95.0) if setting['study'] == 'main' else (tau_percentile,)
    mode_sweep = ('zone_bfs', 'greedy_no_zones') if setting['study'] == 'main' else (routing_mode,)

    fit_started = time.perf_counter()
    ctx = _safe_fit_rca_context(
        normal,
        k_bins=int(setting['k_bins']),
        alpha_fci=float(setting['fci_alpha']),
        graph_method=graph_method,
        strict=strict_discovery,
    )
    pag_fit_seconds = time.perf_counter() - fit_started
    status = ctx.get('discovery_status', ctx.get('graph_method', graph_method))

    summaries, samples, diagnostics, usages, biases, repairs = [], [], [], [], [], []
    n_all, n_inj = len(net.line), n_inject

    # 1. Proposed PAG-RCA (or ablation/imputation/variable_set variant)
    online_started = time.perf_counter()
    result = run_rca_experiment(
        normal, event, true_lines, net,
        k_list=K_LIST, ctx=ctx, graph_method=graph_method, **run_kwargs,
    )
    pag_online_seconds = time.perf_counter() - online_started
    sample_with_rep = _attach_repair_metrics(
        result['sample_df'],
        result['diag_df'],
        true_lines,
        net,
        zone_ctx,
        tau_percentile=tau_percentile,
        routing_mode=routing_mode,
        method_name=method,
    )
    timing = dict(
        common,
        Offline_Fit_Seconds=pag_fit_seconds,
        Online_Total_Seconds=pag_online_seconds,
        Online_Seconds_Per_Event=pag_online_seconds / max(len(event), 1),
    )
    summaries.append(pd.DataFrame(_summary_rows(sample_with_rep, timing, method, status, n_all, n_inj)))
    samples.append(_prefix(sample_with_rep, method, status, common))
    if keep_diagnostics:
        diagnostics.append(_prefix(result['diag_df'], method, status, common))
    usages.append(_prefix(result['method_usage'], method, status, common))
    biases.append(_prefix(result['score_bias'], method, status, common))
    repairs.append(
        _evaluate_repair_sweep(
            result['diag_df'], true_lines, net, zone_ctx, common, method, tau_sweep, mode_sweep
        )
    )

    topo = dict(result['topology_confounders'])
    summaries[-1] = summaries[-1].assign(**{f'Topo_{k}': v for k, v in topo.items()})

    # 2a. Correlational Comparator 1: Conditional-Gaussian
    cg = run_conditional_gaussian(normal, event, true_lines, net, k_list=K_LIST)
    cg_sample_with_rep = _attach_repair_metrics(
        cg['sample_df'],
        cg['diag_df'],
        true_lines,
        net,
        zone_ctx,
        tau_percentile=tau_percentile,
        routing_mode=routing_mode,
        method_name='Conditional-Gaussian',
    )
    cg_timing = dict(
        common,
        Offline_Fit_Seconds=cg['fit_seconds'],
        Online_Total_Seconds=cg['online_seconds'],
        Online_Seconds_Per_Event=cg['online_seconds'] / max(len(event), 1),
    )
    summaries.append(
        pd.DataFrame(
            _summary_rows(cg_sample_with_rep, cg_timing, 'Conditional-Gaussian', 'not_applicable', n_all, n_inj)
        )
    )
    samples.append(_prefix(cg_sample_with_rep, 'Conditional-Gaussian', 'not_applicable', common))
    if keep_diagnostics:
        diagnostics.append(_prefix(cg['diag_df'], 'Conditional-Gaussian', 'not_applicable', common))
    repairs.append(
        _evaluate_repair_sweep(
            cg['diag_df'],
            true_lines,
            net,
            zone_ctx,
            common,
            'Conditional-Gaussian',
            tau_sweep,
            mode_sweep,
        )
    )

    # 2b. Correlational Comparator 2: GAN-Anomaly (adapted from Yuan et al., IEEE TSG 2020)
    if include_gan:
        gan = run_gan_anomaly(normal, event, true_lines, net, k_list=K_LIST, seed=seed)
        gan_sample_with_rep = _attach_repair_metrics(
            gan['sample_df'],
            gan['diag_df'],
            true_lines,
            net,
            zone_ctx,
            tau_percentile=tau_percentile,
            routing_mode=routing_mode,
            method_name='GAN-Anomaly',
        )
        gan_timing = dict(
            common,
            Offline_Fit_Seconds=gan['fit_seconds'],
            Online_Total_Seconds=gan['online_seconds'],
            Online_Seconds_Per_Event=gan['online_seconds'] / max(len(event), 1),
        )
        summaries.append(
            pd.DataFrame(
                _summary_rows(gan_sample_with_rep, gan_timing, 'GAN-Anomaly', 'not_applicable', n_all, n_inj)
            )
        )
        samples.append(_prefix(gan_sample_with_rep, 'GAN-Anomaly', 'not_applicable', common))
        if keep_diagnostics:
            diagnostics.append(_prefix(gan['diag_df'], 'GAN-Anomaly', 'not_applicable', common))
        repairs.append(
            _evaluate_repair_sweep(
                gan['diag_df'],
                true_lines,
                net,
                zone_ctx,
                common,
                'GAN-Anomaly',
                tau_sweep,
                mode_sweep,
            )
        )

    # 3. Optional Causal DAG Comparator: CausalRCA-GCM / SMOOTH (DoWhy-GCM)
    if HAS_DOWHY and (include_dowhy or setting['study'] == 'sanity_check'):
        try:
            dw = run_dowhy_gcm_comparator(normal, event, true_lines, net, k_list=K_LIST)
            dw_sample_with_rep = _attach_repair_metrics(
                dw['sample_df'],
                dw['diag_df'],
                true_lines,
                net,
                zone_ctx,
                tau_percentile=tau_percentile,
                routing_mode=routing_mode,
                method_name='CausalRCA-GCM',
            )
            dw_timing = dict(
                common,
                Offline_Fit_Seconds=dw['fit_seconds'],
                Online_Total_Seconds=dw['online_seconds'],
                Online_Seconds_Per_Event=dw['online_seconds'] / max(len(event), 1),
            )
            summaries.append(
                pd.DataFrame(
                    _summary_rows(dw_sample_with_rep, dw_timing, 'CausalRCA-GCM', 'learned_pc_gcm', n_all, n_inj)
                )
            )
            samples.append(_prefix(dw_sample_with_rep, 'CausalRCA-GCM', 'learned_pc_gcm', common))
            if keep_diagnostics:
                diagnostics.append(_prefix(dw['diag_df'], 'CausalRCA-GCM', 'learned_pc_gcm', common))
            repairs.append(
                _evaluate_repair_sweep(
                    dw['diag_df'],
                    true_lines,
                    net,
                    zone_ctx,
                    common,
                    'CausalRCA-GCM',
                    tau_sweep,
                    mode_sweep,
                )
            )
        except Exception as exc:
            warnings.warn(f'CausalRCA-GCM comparator skipped ({exc!r})')

    return summaries, samples, diagnostics, usages, biases, repairs


# ----------------------------------------------------------------------------
# Paired reports
# ----------------------------------------------------------------------------
def _report_metrics(summary: pd.DataFrame) -> list[str]:
    metrics = (
        ['Mean_Line_Rank', 'Line_MRR']
        + [f'Line_Accuracy_at_{k}' for k in K_LIST]
        + [f'Bus_Accuracy_at_{k}' for k in K_LIST]
        + ['Zone_Hit_Rate_Pct', 'Mean_Repair_Time_hr', 'Mean_ENS_MWh']
    )
    return [m for m in metrics if m in summary.columns]


def _paired_reports(summary: pd.DataFrame) -> pd.DataFrame:
    """PAG-RCA minus comparator(s), per study/setting/stratum."""
    metrics = _report_metrics(summary)
    group_columns = ['System', 'Study', 'Setting_Value', 'Stratum']
    reports = []
    for keys, frame in summary.groupby(group_columns, dropna=False):
        proposal = frame[frame['Method'] == 'PAG-RCA']
        if proposal.empty:
            continue
        for comp_name in ('Conditional-Gaussian', 'GAN-Anomaly', 'CausalRCA-GCM'):
            comparator = frame[frame['Method'] == comp_name]
            if comparator.empty:
                continue
            report = paired_wilcoxon_report(proposal, comparator, metrics, pair_on=['Replication', 'Seed'])
            for name, value in reversed(list(zip(group_columns, keys))):
                report.insert(0, name, value)
            report.insert(len(group_columns), 'Comparison', f'PAG-RCA minus {comp_name}')
            reports.append(report)
    return pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()


def _variant_reports(summary: pd.DataFrame) -> pd.DataFrame:
    """Each ablation/imputation/variable_set variant minus its reference variant (overall stratum)."""
    metrics = _report_metrics(summary)
    reports = []
    for study, table in VARIANTS.items():
        data = summary[(summary['Study'] == study) & (summary['Stratum'] == 'overall')]
        if data.empty:
            continue
        settings = list(table)
        ref_setting, ref_method = settings[0], table[settings[0]]['method']
        reference = data[(data['Method'] == ref_method) & (data['Setting_Value'] == ref_setting)]
        for setting in settings[1:]:
            method = table[setting]['method']
            candidate = data[(data['Method'] == method) & (data['Setting_Value'] == setting)]
            if candidate.empty or reference.empty:
                continue
            report = paired_wilcoxon_report(candidate, reference, metrics, pair_on=['Replication', 'Seed'])
            report.insert(0, 'Study', study)
            report.insert(1, 'Comparison', f'{setting} minus {ref_setting}')
            reports.append(report)
    return pd.concat(reports, ignore_index=True) if reports else pd.DataFrame()


# ----------------------------------------------------------------------------
# I/O helpers, CLI
# ----------------------------------------------------------------------------
def _write_frame(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False)


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype={'Setting_Value': str})


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ('pandapower', 'numpy', 'pandas', 'scipy', 'scikit-learn', 'causal-learn', 'networkx'):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = 'unknown'
    return out


def _print_headline(summary: pd.DataFrame) -> None:
    data = summary[summary['Stratum'] == 'overall']
    if data.empty:
        return
    cols = [
        'Study', 'Setting_Value', 'Method',
        'Line_Accuracy_at_1', 'Line_Accuracy_at_5',
        'Bus_Accuracy_at_1', 'Bus_Accuracy_at_5', 'Line_MRR',
        'Mean_Repair_Time_hr', 'Mean_ENS_MWh',
    ]
    cols = [c for c in cols if c in data.columns]
    table = data.groupby(['Study', 'Setting_Value', 'Method'], sort=False)[cols[3:]].mean().round(2)
    print('\n--- headline means over replications (overall stratum) ---')
    print(table.to_string())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--system', choices=('ieee14', 'ieee33', 'sp'), default='ieee14')
    parser.add_argument('--profile', choices=tuple(PROFILES), default='smoke')
    parser.add_argument('--studies', nargs='+', choices=ALL_STUDIES + ('all',), default=['main'])
    parser.add_argument('--output-root', type=Path, default=Path('results/'))
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--replications', type=int, default=None)
    parser.add_argument('--normal-samples', type=int, default=None)
    parser.add_argument('--failure-samples', type=int, default=None)
    parser.add_argument('--num-pmus', type=int, default=None,
                        help='default PMU count (ieee14/sp: 10, ieee33: 20); the pmu study overrides it')
    parser.add_argument('--feature-subset', choices=('vm_only', 'vm_va', 'with_curr'), default='vm_only',
                        help='PMU measurements used by default across all studies: '
                             'vm_only (V), vm_va ([V, theta]), or with_curr ([V, theta, I])')
    parser.add_argument('--imputation-mode', choices=('point', 'descendant', 'interval', 'marginal', 'skip', 'ood_bin'),
                        default='point')
    parser.add_argument('--bounds-agg', choices=('mean', 'lower', 'upper'), default='mean')
    parser.add_argument('--skip-gan', action='store_true',
                        help='skip the GAN-Anomaly (Yuan et al., 2020) comparator')
    parser.add_argument('--include-dowhy', action='store_true',
                        help='also evaluate CausalRCA-GCM (DoWhy-GCM from src/smooth.py) alongside Conditional-Gaussian and GAN-Anomaly')
    # data-generation protocol (defaults reproduce sensitivity_delay_v3.py)
    parser.add_argument('--load-range', nargs=2, type=float, metavar=('LOW', 'HIGH'), default=(0.85, 1.15))
    parser.add_argument('--normal-line-margin', type=float, default=0.30)
    parser.add_argument('--failure-line-margin', type=float, default=0.10)
    parser.add_argument('--fault-sampling', choices=('pmu_adjacent', 'all'), default='pmu_adjacent',
                        help="'pmu_adjacent': only lines touching a PMU bus can be the initial fault (v3). "
                             "'all': every line.")
    # run control
    parser.add_argument('--overwrite', action='store_true', help='ignore and replace existing results (default: resume)')
    parser.add_argument('--fail-fast', action='store_true', help='stop at the first failed replication')
    parser.add_argument('--strict-discovery', action='store_true',
                        help='raise if FCI fails instead of falling back to PC / empty graph')
    parser.add_argument('--skip-diagnostics', action='store_true', help='do not write target_diagnostics.csv (large)')
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    base_profile = PROFILES[args.profile]
    profile = ExperimentProfile(
        replications=args.replications or base_profile.replications,
        normal_samples=args.normal_samples or base_profile.normal_samples,
        failure_samples=args.failure_samples or base_profile.failure_samples,
    )
    gen = GenerationConfig(
        load_low=args.load_range[0],
        load_high=args.load_range[1],
        normal_line_margin=args.normal_line_margin,
        failure_line_margin=args.failure_line_margin,
        fault_sampling=args.fault_sampling,
    )
    studies = list(ALL_STUDIES) if 'all' in args.studies else args.studies
    net = _network(args.system)
    base_root = args.output_root / args.system / args.profile

    for study in studies:
        study_index = ALL_STUDIES.index(study)
        run_root = base_root / study
        run_root.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            created_utc=datetime.now(timezone.utc).isoformat(),
            system=args.system,
            profile=asdict(profile),
            study=study,
            seed=args.seed,
            feature_subset=args.feature_subset,
            imputation_mode=args.imputation_mode,
            bounds_agg=args.bounds_agg,
            include_gan=not args.skip_gan,
            include_dowhy=args.include_dowhy,
            generation=asdict(gen),
            num_pmus_default=args.num_pmus,
            strict_discovery=args.strict_discovery,
            python=sys.version,
            platform=platform.platform(),
            packages=_versions(),
            protocol=PROTOCOL_TAG,
        )
        (run_root / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

        files = dict(
            summary=run_root / 'replication_summary.csv',
            samples=run_root / 'sample_metrics.csv',
            diagnostics=run_root / 'target_diagnostics.csv',
            usages=run_root / 'method_usage.csv',
            biases=run_root / 'score_bias.csv',
            repairs=run_root / 'repair_replication_summary.csv',
            table2=run_root / 'repair_table2_summary.csv',
            paired=run_root / 'paired_wilcoxon.csv',
            failed=run_root / 'failed_replications.csv',
        )
        existing = {
            k: (pd.DataFrame() if args.overwrite else _read_existing(files[k]))
            for k in ('summary', 'samples', 'diagnostics', 'usages', 'biases', 'repairs', 'failed')
        }
        all_summary = [existing['summary']] if not existing['summary'].empty else []
        all_samples = [existing['samples']] if not existing['samples'].empty else []
        all_diag = [existing['diagnostics']] if not existing['diagnostics'].empty else []
        all_usage = [existing['usages']] if not existing['usages'].empty else []
        all_bias = [existing['biases']] if not existing['biases'].empty else []
        all_repair = [existing['repairs']] if not existing['repairs'].empty else []
        failed_rows = existing['failed'].to_dict('records') if not existing['failed'].empty else []
        done = (
            set(zip(existing['summary']['Setting_Value'].astype(str), existing['summary']['Replication'].astype(int)))
            if not existing['summary'].empty
            else set()
        )
        if done:
            print(f'Resuming: {len(done)} (setting, replication) pairs already complete in {run_root}')

        grid = _setting_grid(study, args.system, profile, args.num_pmus)
        print(
            f'=== {args.system} | {study} | {profile.replications} paired replications '
            f'| {len(grid)} settings | default features={args.feature_subset} ===',
            flush=True,
        )
        for setting in grid:
            for replication in range(1, profile.replications + 1):
                if (setting['setting_value'], replication) in done:
                    continue
                seed = args.seed + study_index * 1_000_000 + replication
                print(
                    f'[{study}={setting["setting_value"]}] replication {replication}/{profile.replications}',
                    flush=True,
                )
                try:
                    summary, samples, diagnostics, usages, biases, repairs = _evaluate_replication(
                        net,
                        args.system,
                        setting,
                        replication,
                        seed,
                        gen,
                        feature_subset=args.feature_subset,
                        imputation_mode=args.imputation_mode,
                        bounds_agg=args.bounds_agg,
                        strict_discovery=args.strict_discovery,
                        keep_diagnostics=not args.skip_diagnostics,
                        include_gan=not args.skip_gan,
                        include_dowhy=args.include_dowhy,
                    )
                except Exception as exc:
                    if args.fail_fast:
                        raise
                    print(f'  !! FAILED ({type(exc).__name__}: {exc}) -- recorded, continuing', flush=True)
                    failed_rows.append(dict(
                        Study=study,
                        Setting_Value=setting['setting_value'],
                        Replication=replication,
                        Seed=seed,
                        Error=f'{type(exc).__name__}: {exc}',
                        Traceback=traceback.format_exc(limit=6),
                    ))
                    _write_frame(pd.DataFrame(failed_rows), files['failed'])
                    continue

                all_summary.extend(summary)
                all_samples.extend(samples)
                all_diag.extend(diagnostics)
                all_usage.extend(usages)
                all_bias.extend(biases)
                all_repair.extend(repairs)

                summary_df = pd.concat(all_summary, ignore_index=True)
                _write_frame(pd.concat(all_samples, ignore_index=True), files['samples'])
                if all_diag:
                    _write_frame(pd.concat(all_diag, ignore_index=True), files['diagnostics'])
                _write_frame(
                    pd.concat(all_usage, ignore_index=True) if all_usage else pd.DataFrame(),
                    files['usages'],
                )
                _write_frame(
                    pd.concat(all_bias, ignore_index=True) if all_bias else pd.DataFrame(),
                    files['biases'],
                )
                if all_repair:
                    repair_df = pd.concat(all_repair, ignore_index=True)
                    _write_frame(repair_df, files['repairs'])
                    _write_frame(summarize_repair_table2(repair_df), files['table2'])

                paired = pd.concat(
                    [_paired_reports(summary_df), _variant_reports(summary_df)],
                    ignore_index=True,
                )
                _write_frame(paired, files['paired'])
                _write_frame(summary_df, files['summary'])  # written last: defines "done" for resume

        if all_summary:
            _print_headline(pd.concat(all_summary, ignore_index=True))
        if failed_rows:
            print(f'WARNING: {len(failed_rows)} replication(s) failed; see {files["failed"]}', flush=True)
        print(f'Wrote auditable results to {run_root.resolve()}', flush=True)


if __name__ == '__main__':
    main()