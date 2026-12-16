"""Shared, auditable CPPS data-generation protocol for reviewer experiments."""

from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pandapower as pp

from src.cpps import CyberPhysicalPowerSystem


def generate_cpps_dataset(
    base_net: Any,
    *,
    n_samples: int,
    failures: bool,
    pmu_locations: Sequence[int],
    seed: int,
    line_limit_margin: float = 0.30,
    power_coupling_alpha: float = 0.85,
    max_hops: float = 10.0,
    load_range: tuple[float, float] = (0.85, 1.15),
    sampling_instant: str | int = 'terminal',
    initial_fault_lines: Sequence[int] | None = None,
    measurement_noise_std: float = 0.0,
) -> pd.DataFrame:
    """Generate normal or cascade samples with a fixed, documented protocol.

    Fault locations are uniformly sampled from *all* physical lines unless an
    explicit paired sequence is supplied.  This deliberately avoids the
    observability-conditioned fault sampling that biases partial-observability
    experiments.  ``sampling_instant`` is recorded in every failure row.
    """
    if n_samples < 1:
        raise ValueError('n_samples must be positive')
    if measurement_noise_std < 0:
        raise ValueError('measurement_noise_std must be non-negative')
    if initial_fault_lines is not None and len(initial_fault_lines) != n_samples:
        raise ValueError('initial_fault_lines must have n_samples entries')
    np.random.seed(seed)
    random.seed(seed)
    all_lines = base_net.line.index.to_numpy(dtype=int)
    rows = []
    for sample_id in range(n_samples):
        cpps = CyberPhysicalPowerSystem(
            verbose=False,
            net=base_net,
            pmu_locations=list(pmu_locations),
            line_limit_margin=line_limit_margin,
            power_coupling_alpha=power_coupling_alpha,
            routing_metric='hop',
            max_hops=max_hops,
        )
        scales = np.random.uniform(load_range[0], load_range[1], size=len(cpps.net.load))
        cpps.net.load['p_mw'] *= scales
        cpps.net.load['q_mvar'] *= scales
        if failures:
            fault = int(initial_fault_lines[sample_id]) if initial_fault_lines is not None else int(np.random.choice(all_lines))
            cpps.run_cascading_simulation(fault)
            row = cpps.get_failure_observation(fault, sampling_instant=sampling_instant)
        else:
            try:
                pp.runpp(cpps.net)
            except pp.LoadflowNotConverged:
                continue
            cpps.check_cyber_nodes_power()
            row = cpps.extract_pmu_dataset_state(-1)
            row['Cascade_Round'] = 0
            row['Sampling_Instant_Realized'] = 0
        # Noise affects PMU values only; event labels, line status, and
        # observability indicators remain pristine experimental metadata.
        if measurement_noise_std:
            for name, value in list(row.items()):
                if ('_Vm_pu' in name or '_Va_deg' in name) and pd.notna(value):
                    row[name] = float(value) + float(np.random.normal(0.0, measurement_noise_std))
        row['Measurement_Noise_Std'] = float(measurement_noise_std)
        row['Sample_ID'] = sample_id
        rows.append(row)
    return pd.DataFrame(rows)
