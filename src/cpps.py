import pandapower as pp
import pandapower.networks as nw
import networkx as nx
import pandas as pd
import numpy as np
import warnings
import os
import logging
import copy

# Suppress all pandapower UserWarnings and OPF logs
warnings.simplefilter("ignore")
logging.getLogger("pandapower.optimal_powerflow").setLevel(logging.ERROR)
# Suppress all pandapower UserWarnings and OPF logs
warnings.simplefilter("ignore")
logging.getLogger("pandapower.optimal_powerflow").setLevel(logging.ERROR)

class CyberPhysicalPowerSystem:
    def __init__(self, tolerance_alpha=0.2, verbose=True, net=None, 
                 pmu_locations=None, dispatch_center=None):
        self.verbose = verbose
        self.net = copy.deepcopy(net) if net is not None else nw.case30()
        
        # Align Bus limits with IEEE 14-bus Generator setpoints
        self.net.bus['max_vm_pu'] = 1.15
        self.net.bus['min_vm_pu'] = 0.80
        
        self.net.poly_cost.drop(self.net.poly_cost.index, inplace=True)
        self.net.pwl_cost.drop(self.net.pwl_cost.index, inplace=True)
        
        self.net.ext_grid['min_p_mw'] = 0.0
        self.net.ext_grid['max_p_mw'] = 300.0
        pp.create_poly_cost(self.net, 0, 'ext_grid', cp1_eur_per_mw=20)
        
        self.net.gen['min_p_mw'] = 0.0
        self.net.gen['max_p_mw'] = 150.0
        for idx in self.net.gen.index:
            pp.create_poly_cost(self.net, idx, 'gen', cp1_eur_per_mw=30)
            
        self.apply_line_limits(tolerance_alpha)
            
        # 3. Define Cyber Network Topology
        self.cyber_net = nx.Graph()
        for idx in self.net.bus.index:
            self.cyber_net.add_node(idx, status='ONLINE', has_power=True)
            
        # Add Lines to Cyber Graph
        for idx, row in self.net.line.iterrows():
            dist = row.length_km if pd.notna(row.length_km) and row.length_km > 0 else 1.0
            self.cyber_net.add_edge(row.from_bus, row.to_bus, status='ONLINE', weight=dist)
            
        # [NEW FIX] Add Transformers to Cyber Graph!
        for idx, row in self.net.trafo.iterrows():
            self.cyber_net.add_edge(row.hv_bus, row.lv_bus, status='ONLINE', weight=1.0)
            
        # For IEEE 14-bus system
        if(dispatch_center==None):
            self.dispatch_center = 0
        else:
            self.dispatch_center = dispatch_center

        if(pmu_locations==None):
            self.pmu_locations = self.net.bus.index.tolist()  # For full PMU coverage
        else:
            self.pmu_locations = pmu_locations


        self.max_delay = 10.0 # Bumped to 5.0 hops to allow for transformer traversal and backup routing
        
        self.history = []
        self.round = 0

    def apply_line_limits(self, alpha):
        if self.verbose:
            print(f"--- Initializing System with Tolerance Alpha = {alpha} ---")
        pp.runpp(self.net) 
        
        for idx in self.net.line.index:
            base_current = self.net.res_line.loc[idx, 'i_ka']
            if base_current < 1e-4:
                base_current = 0.05 
            self.net.line.loc[idx, 'max_i_ka'] = base_current * (1.0 + alpha)
            
    def check_cyber_nodes_power(self):
        for bus_id in self.net.bus.index:
            volt = self.net.res_bus.loc[bus_id, 'vm_pu']
            if pd.isna(volt) or volt < 0.85:
                self.cyber_net.nodes[bus_id]['has_power'] = False
                self.cyber_net.nodes[bus_id]['status'] = 'OFFLINE'
            else:
                self.cyber_net.nodes[bus_id]['has_power'] = True
                self.cyber_net.nodes[bus_id]['status'] = 'ONLINE'

    def assess_cyber_layer(self):
        """
        Determines observability based on dynamic SDN routing and latency constraints.
        """
        observable_nodes = set()
        controllable_nodes = set()
        
        active_cyber_nodes = [n for n, attr in self.cyber_net.nodes(data=True) if attr['status'] == 'ONLINE']
        active_subgraph = self.cyber_net.subgraph(active_cyber_nodes)
        
        for pmu in self.pmu_locations:
            if pmu in active_subgraph and self.dispatch_center in active_subgraph and nx.has_path(active_subgraph, source=pmu, target=self.dispatch_center):
                delay = nx.shortest_path_length(active_subgraph, source=pmu, target=self.dispatch_center, weight='weight')
                if delay <= self.max_delay:
                    observable_nodes.add(pmu)
                    # PMU observes itself and adjacent connected buses
                    for neighbor in self.net.line[self.net.line.from_bus == pmu].to_bus: observable_nodes.add(neighbor)
                    for neighbor in self.net.line[self.net.line.to_bus == pmu].from_bus: observable_nodes.add(neighbor)
                    
        for bus_id in self.net.bus.index:
            if bus_id in active_subgraph and self.dispatch_center in active_subgraph and nx.has_path(active_subgraph, source=bus_id, target=self.dispatch_center):
                delay = nx.shortest_path_length(active_subgraph, source=bus_id, target=self.dispatch_center, weight='weight')
                if delay <= self.max_delay:
                    controllable_nodes.add(bus_id)
                
        return list(observable_nodes), list(controllable_nodes)

    def run_cascading_simulation(self, initial_attack_line):
        self.net.line.loc[initial_attack_line, 'in_service'] = False
        cascading = True
        max_rounds = 15 
        
        while cascading and self.round < max_rounds:
            self.round += 1
            
            try:
                pp.runpp(self.net)
            except pp.auxiliary.LoadflowNotConverged:
                break
                
            self.check_cyber_nodes_power()
            obs_nodes, ctrl_nodes = self.assess_cyber_layer()
            
            overloaded_lines = self.net.res_line[(self.net.res_line.loading_percent > 100.0) & (self.net.line.in_service == True)].index.tolist()
            
            #print('iteration ', self.round, 'overloaded lines', overloaded_lines)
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
                    #print('iteration ', self.round, 'observable overloads', observable_overloads)
                    for idx, row in self.net.gen.iterrows():
                        if row.bus in ctrl_nodes:
                            # Controllable: OPF can adjust freely
                            self.net.gen.loc[idx, 'min_p_mw'] = 0.0
                            self.net.gen.loc[idx, 'max_p_mw'] = 150.0
                        else:
                            # Uncontrollable: Generator Shutdown (per paper Step 7)
                            self.net.gen.loc[idx, 'in_service'] = False
                        
                    active_gens = self.net.gen[self.net.gen.in_service == True].index

                    # Filter poly_cost and pwl_cost to only include active generators
                    self.net.poly_cost = self.net.poly_cost[self.net.poly_cost.element.isin(active_gens)]
                    self.net.pwl_cost = self.net.pwl_cost[self.net.pwl_cost.element.isin(active_gens)]
                    
                    try:
                        pp.runopp(self.net)
                        for idx in self.net.gen.index:
                            self.net.gen.loc[idx, 'p_mw'] = self.net.res_gen.loc[idx, 'p_mw']
                            self.net.gen.loc[idx, 'vm_pu'] = self.net.res_gen.loc[idx, 'vm_pu']
                        
                        still_overloaded = self.net.res_line[(self.net.res_line.loading_percent > 100.0) & (self.net.line.in_service == True)].index.tolist()
                        if still_overloaded:
                            for line in still_overloaded:
                                self.net.line.loc[line, 'in_service'] = False
                    except pp.OPFNotConverged:
                        for line in observable_overloads:
                            self.net.line.loc[line, 'in_service'] = False

    def extract_pmu_dataset_state(self, root_cause_line):
        """
        [NEW] Data-Driven Extraction:
        Extracts continuous PMU measurements where observable, NaN otherwise.
        """
        state = {'Root_Cause_Line': root_cause_line}
        
        # 1. Structural Component Status
        for idx in self.net.line.index:
            state[f'Line_{idx}_Status'] = int(self.net.line.loc[idx, 'in_service'])
            
        # 2. Continuous PMU Measurements with Observability Mask
        obs_nodes, ctrl_nodes = self.assess_cyber_layer()
        for idx in self.net.bus.index:
            # Observability Masking
            if idx in obs_nodes:
                state[f'Bus_{idx}_Vm_pu'] = self.net.res_bus.loc[idx, 'vm_pu']
                state[f'Bus_{idx}_Va_deg'] = self.net.res_bus.loc[idx, 'va_degree']
            else:
                state[f'Bus_{idx}_Vm_pu'] = np.nan
                state[f'Bus_{idx}_Va_deg'] = np.nan
                
            # Optional: keep flags if you want to include cyber-variables explicitly in the causal graph
            state[f'Bus_{idx}_Cyber_Observable'] = 1 if idx in obs_nodes else 0
            
        return state

def prepare_pmu_data_only(df, normal_df_for_imputation=None,replace_pmu=False):
    """
    Strips out all ground truth and status data, leaving ONLY PMU measurements.
    Imputes NaNs (Loss of Observability) using the normal baseline mean.
    """
    clean_df = df.copy()
    
    # Extract ground truth before dropping
    true_root_causes = clean_df['Root_Cause_Line'].values if 'Root_Cause_Line' in clean_df else None
    
    # Keep ONLY Bus Voltage Magnitudes (Vm) and Angles (Va)
    pmu_cols = [col for col in clean_df.columns if 'Vm_pu' in col or 'Va_deg' in col]
    pmu_df = clean_df[pmu_cols]
    
    # # Handle NaNs (Unobservable states)
    if(replace_pmu==True):
        if normal_df_for_imputation is not None:
            normal_pmu = normal_df_for_imputation[pmu_cols]
            means = normal_pmu.mean()
            pmu_df = pmu_df.fillna(means)
        else:
            pmu_df = pmu_df.fillna(pmu_df.mean())

        
    return pmu_df, true_root_causes

def generate_rca_dataset(num_samples=500, tolerance_alpha=0.3, failures=True, net=None):
    print(f"Generating PMU-Driven RCA Dataset with {num_samples} samples... (Failures={failures})")
    dataset = []
    base_net = net if net is not None else nw.case30()
    num_lines = len(base_net.line)
    
    for i in range(num_samples):
        # Set verbose=False to avoid massive console spam during large generations
        cpps = CyberPhysicalPowerSystem(tolerance_alpha=tolerance_alpha, verbose=False, net=base_net)
        
        # Add normal operational variance (load fluctuations)
        load_variance = np.random.uniform(0.50, 1.50, size=len(cpps.net.load))
        cpps.net.load['p_mw'] *= load_variance
        cpps.net.load['q_mvar'] *= load_variance
        
        if failures:
            # Failure Mode: Attack a line and trigger cascade
            attacked_line = np.random.randint(0, num_lines)
            print('attacked',attacked_line)
            cpps.run_cascading_simulation(initial_attack_line=attacked_line)
            dataset.append(cpps.extract_pmu_dataset_state(root_cause_line=attacked_line))
        else:
            # Normal Mode: Just solve the power flow under normal variance
            try:
                pp.runpp(cpps.net)
            except pp.auxiliary.LoadflowNotConverged:
                # If variance causes a rare non-convergence, skip this sample
                continue
                
            # Ensure the cyber nodes update their power status based on the normal flow
            cpps.check_cyber_nodes_power()
            
            # Extract state with -1 indicating no root cause failure
            dataset.append(cpps.extract_pmu_dataset_state(root_cause_line=-1))
        
        if (i + 1) % 100 == 0 or (i + 1) == num_samples:
            print(f"Processed {i + 1}/{num_samples} simulations.")
            
    return pd.DataFrame(dataset)


def prepare_pmu_data_only(df, normal_df_for_imputation=None,replace_pmu=False):
    """
    Strips out all ground truth and status data, leaving ONLY PMU measurements.
    Imputes NaNs (Loss of Observability) using the normal baseline mean.
    """
    clean_df = df.copy()
    
    # Extract ground truth before dropping
    true_root_causes = clean_df['Root_Cause_Line'].values if 'Root_Cause_Line' in clean_df else None
    
    # Keep ONLY Bus Voltage Magnitudes (Vm) and Angles (Va)
    pmu_cols = [col for col in clean_df.columns if 'Vm_pu' in col or 'Va_deg' in col]
    pmu_df = clean_df[pmu_cols]
    
    # # Handle NaNs (Unobservable states)
    if(replace_pmu==True):
        if normal_df_for_imputation is not None:
            normal_pmu = normal_df_for_imputation[pmu_cols]
            means = normal_pmu.mean()
            pmu_df = pmu_df.fillna(means)
        else:
            pmu_df = pmu_df.fillna(pmu_df.mean())

        
    return pmu_df, true_root_causes

import pandapower as pp
import pandapower.topology as top
import networkx as nx
import numpy as np

def populate_synthetic_sp_grid(net):
    """
    Takes an incomplete pandapower network (buses and lines only),
    identifies the root bus of the tree, adds a slack generator, 
    and populates the rest of the nodes with synthetic loads.
    """
    print("--- Starting Synthetic Data Generation ---")
    
    # 1. Convert to NetworkX graph to analyze topology
    # We use pandapower's native topology module to ensure indices match perfectly
    mg = top.create_nxgraph(net)
    
    # 2. Identify the Root Bus
    # In a radial distribution tree, the substation (root) is typically 
    # the node with the highest degree of connections. 
    root_bus = max(dict(mg.degree()).items(), key=lambda x: x[1])[0]
    print(f"[*] Identified Root Bus (Substation): {root_bus} (Degree: {mg.degree(root_bus)})")
    
    # 3. Add the Single Generator (Slack Bus)
    # Radial grids require an external grid to act as the slack reference (vm_pu = 1.0 p.u.)
    pp.create_ext_grid(net, bus=root_bus, vm_pu=1.0, name="SP_Main_Substation")
    print(f"[*] Added External Grid at Bus {root_bus}.")
    
    # 4. Synthesize Loads
    np.random.seed(42)  # Lock seed for reproducibility across your outer/inner loops
    buses_to_load = [b for b in net.bus.index if b != root_bus]
    
    for bus in buses_to_load:
        # Generate realistic randomized power draw
        # Active Power (P): Uniformly distributed between 0.05 MW and 0.25 MW
        p_mw = np.random.uniform(0.05, 0.25)
        
        # Reactive Power (Q): Assuming a realistic power factor, Q is a fraction of P
        q_mvar = p_mw * np.random.uniform(0.1, 0.3) 
        
        pp.create_load(net, bus=bus, p_mw=p_mw, q_mvar=q_mvar, name=f"Load_Bus_{bus}")
        
    print(f"[*] Added synthetic loads to {len(buses_to_load)} buses.")
    
    # 5. Verify Convergence
    try:
        pp.runpp(net)
        print("[+] Success: Newton-Raphson Loadflow converged on the synthetic grid!")
    except pp.LoadflowNotConverged:
        print("[-] Warning: Loadflow did not converge. You may need to tweak load variance.")
        
    return net

# ==========================================
# Example Usage inside your existing pipeline
# ==========================================
# Assuming 'net_sp' is your currently loaded pandapower network with only buses/lines
# net_sp = populate_synthetic_sp_grid(net_sp)