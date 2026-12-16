
# standard libraries
import os

import pandas as pd
import numpy as np
import pandapower as pp
from sklearn.preprocessing import KBinsDiscretizer
from typing import List


# Import causal-learn modules
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from causallearn.graph.GraphNode import GraphNode

# PAGDoCalculus from Arone
from PAGDoCalculusExplanation import cidp, evaluate, idp

# CPPS simulation modules
from src.cpps import CyberPhysicalPowerSystem, prepare_pmu_data_only


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def make_pag_matrix(array: np.ndarray, var_names: List[str], dag_mode: bool = False):
    """
    Converte um np.ndarray (saída do causal-learn) em PAGMatrix.
    """
    df = pd.DataFrame(array, index=var_names, columns=var_names)
    df.attrs["dag_mode"] = dag_mode
    return df

def get_possible_parents(target_idx, amat):
    # 0 = nothing
    # -1 = start of arrow
    # 1 = end of arrow
    # 2 = circle (unknown mark)
    parents = []
    for i in amat.columns:
        if i == target_idx: continue
        if amat.loc[i, target_idx] == -1 and amat.loc[target_idx, i] in [1, 2]:
            parents.append(i)
    return parents

def evaluate_rca_hit(predicted_node, true_line_idx, cpps_net):
    """
    Evaluates if the predicted anomalous PMU node is physically connected 
    to the true line that triggered the cascade.
    
    Args:
        predicted_node (str): e.g., 'Bus_4_Vm_pu' or 'Bus_4_Va_deg'
        true_line_idx (int): The index of the initially attacked line
        cpps_net: The pandapower network object (to check topology)
        
    Returns:
        bool: True if the predicted bus is adjacent to the failed line
    """
    # 1. Extract the Bus ID from the predicted node string
    # Expected format: "Bus_{ID}_Vm_pu"
    try:
        pred_bus_idx = int(predicted_node.split('_')[1])
    except (IndexError, ValueError):
        print(f"Error parsing predicted node: {predicted_node}")
        return False
        
    # 2. Get the terminals (From/To buses) of the true failed line
    failed_line = cpps_net.line.loc[true_line_idx]
    connected_buses = [int(failed_line.from_bus), int(failed_line.to_bus)]
    
    # 3. Check if the predicted bus is one of the terminals
    is_hit = pred_bus_idx in connected_buses
    
    return is_hit

def calculate_observational_prob(target, target_val, valid_posspa, anomaly_discrete, normal_discrete):
    """
    Computes observational P(Target | valid_PossPa).
    FIXED: Handles unseen parent combinations (N_pa == 0) by falling back to marginal.
    """
    k_bins = len(normal_discrete[target].unique()) 
    
    if not valid_posspa:
        return (normal_discrete[target] == target_val).mean()

    # Mask for parents
    pa_mask = pd.Series(True, index=normal_discrete.index)
    for p in valid_posspa:
        pa_mask &= (normal_discrete[p] == anomaly_discrete[p])
        
    N_pa = pa_mask.sum()
    
    # If the parent combination was NEVER seen in normal data
    if N_pa == 0:
        # We cannot evaluate the conditional mechanism. 
        # Fall back to the marginal probability of the target state.
        marginal_prob = (normal_discrete[target] == target_val).mean()
        # Add a strict penalty factor (e.g., multiply by 0.1) because the context is highly anomalous
        return max(marginal_prob * 0.1, 1e-5)
    
    target_mask = pa_mask & (normal_discrete[target] == target_val)
    N_target_and_pa = target_mask.sum()
    
    # Standard Laplace smoothing
    prob = (N_target_and_pa + 1e-3) / (N_pa + k_bins * 1e-3)
    return prob


# def old_compute_metrics(rca_results, true_line, net, k=3):
#     """
#     rca_results: A Series where index=node_name and value=score
#     true_line: Index of the line that was tripped in the simulation
#     """
#     # 1. Rank nodes by mechanism deviation (score)
#     # Higher score = More likely Root Cause
#     ranked_causes = rca_results.sort_values(ascending=False)
    
#     # 2. Get the node names sorted by score
#     ranked_nodes = ranked_causes.index.tolist()
    
#     # 3. Filter for nodes that are buses (optional: filter out NaNs)
#     ranked_buses = [n for n in ranked_nodes if 'Bus' in n and not pd.isna(ranked_causes[n])]
    
#     # 4. Check Top-K
#     top_k_suspects = ranked_buses[:k]
#     is_hit = any(evaluate_rca_hit(node, true_line, net) for node in top_k_suspects)
    
#     return is_hit, top_k_suspects

def compute_metrics(rca_results, true_line, net, k=3):
    """
    rca_results: A Series where index=node_name and value=score
    true_line: Index of the line that was tripped in the simulation
    """
    # 1. Rank nodes by mechanism deviation (score)
    # Higher score = More likely Root Cause
    ranked_causes = rca_results.sort_values(ascending=False)
    
    # 2. Get the node names sorted by score
    ranked_nodes = ranked_causes.index.tolist()
    
    # 3. Filter for nodes that are buses, ensuring only UNIQUE buses are kept
    unique_ranked_buses = []
    seen_buses = set()
    
    for n in ranked_nodes:
        # Check if it's a valid bus measurement and not NaN
        if 'Bus' in n and not pd.isna(ranked_causes[n]):
            # Extract the core bus identifier (e.g., 'Bus_1' from 'Bus_1_Vm_pu')
            parts = n.split('_')
            if len(parts) >= 2:
                bus_id = f"{parts[0]}_{parts[1]}"  # Reconstructs "Bus_X"
                
                # Only add if this specific bus hasn't been added to the ranking yet
                if bus_id not in seen_buses:
                    seen_buses.add(bus_id)
                    unique_ranked_buses.append(n)
    
    # 4. Check Top-K (now guaranteed to be K unique buses)
    top_k_suspects = unique_ranked_buses[:k]
    is_hit = any(evaluate_rca_hit(node, true_line, net) for node in top_k_suspects)
    
    return is_hit, top_k_suspects



# ==========================================
# 2. INTERVENTIONAL RCA PIPELINE (CONTEXT & CIDP)
# ==========================================
def interventional_single_sample_rca(pmu_normal_df, X_test_single, k_bins=4, alpha_fci=0.2, cg=None, verbose=False, strategy='quantile'):
    
    # Helper function to handle verbose printing cleanly
    def vprint(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    vprint("\n" + "="*50)
    vprint(" 🛠️ STARTING RCA DEBUG PIPELINE (WITH CIDP)")
    vprint("="*50)

    # 1. Discretize Data (Keeping your preferred strategy)
    discretizer = KBinsDiscretizer(n_bins=k_bins, encode='ordinal', strategy=strategy)
    normal_discrete = pd.DataFrame(
        discretizer.fit_transform(pmu_normal_df), 
        columns=pmu_normal_df.columns
    ).astype(int)
    
    nan_mask = X_test_single.isna().iloc[0]
    vprint(f"[DEBUG] Missing values in anomaly sample: {nan_mask.sum()} out of {len(nan_mask)} variables")
    
    X_test_filled = X_test_single.fillna(0)
    
    anomaly_discrete = pd.DataFrame(
        discretizer.transform(X_test_filled), 
        columns=pmu_normal_df.columns
    ).astype(float).iloc[0] 
    
    anomaly_discrete[nan_mask] = np.nan
    
    # 2. Learn the PAG
    if cg is None:
        vprint(f"[DEBUG] Learning PAG with FCI (alpha={alpha_fci})...")
        cg = fci(normal_discrete.to_numpy(), independence_test_method='gsq', alpha=alpha_fci, 
                 verbose=False, show_progress=False)
                 
    learned_pag = make_pag_matrix(cg[0].graph, var_names=normal_discrete.columns.tolist(), dag_mode=False)
    
    if isinstance(learned_pag, pd.DataFrame):
        num_edges = (learned_pag != 0).sum().sum() 
    else:
        num_edges = np.sum(learned_pag != 0)

    if num_edges == 0:
        vprint("[WARNING] The Causal Graph is completely empty!")
    
    scores = {}
    
    for target in normal_discrete.columns:
        vprint(f"\n--- Analyzing Target: {target} ---")
        
        # --- A. Find Valid Parents (X) ---
        posspa = get_possible_parents(target, learned_pag)
        valid_posspa = [p for p in posspa if not pd.isna(anomaly_discrete[p])]
        
        # --- B. Find Valid Context/Neighbors (Z) ---
        # Look for any adjacent node in the PAG to use as conditional context
        if isinstance(learned_pag, pd.DataFrame):
            adj_mask = (learned_pag.loc[target] != 0) | (learned_pag[target] != 0)
            neighbors = set(learned_pag.columns[adj_mask])
        else:
            neighbors = set() # Fallback if not a dataframe
            
        # Z should not include the target itself, nor nodes already in X
        z_candidates = neighbors - set(valid_posspa) - {target}
        valid_z = [z for z in z_candidates if not pd.isna(anomaly_discrete[z])]
        
        vprint(f"  > Valid Parents (X): {valid_posspa}")
        vprint(f"  > Valid Context (Z): {valid_z}")
        
        # --- Handle Missing Target Logic ---
        is_target_missing = pd.isna(anomaly_discrete[target])
        if is_target_missing:
            # Impute based on matching valid X and Z
            pa_mask = pd.Series(True, index=normal_discrete.index)
            for p in valid_posspa + valid_z:
                pa_mask &= (normal_discrete[p] == anomaly_discrete[p])
                
            matching_rows = normal_discrete[pa_mask]
            if not matching_rows.empty:
                target_val = int(round(matching_rows[target].mean()))
            else:
                target_val = int(round(normal_discrete[target].mean()))
            vprint(f"  > Target is MISSING. Contextual Imputed Val: {target_val}")
        else:
            target_val = int(anomaly_discrete[target])
            vprint(f"  > Target is OBSERVED. Value: {target_val}")
        
        # --- C. Identification (CIDP -> IDP) ---
        idp_result = None
        is_identifiable = False
        used_cidp = False
        
        # 1. Try CIDP if we have context variables
        if valid_z:
            try:
                idp_result = cidp(amat=learned_pag, x=set(valid_posspa), y={target}, z=set(valid_z), verbose=False)
                if isinstance(idp_result, dict) and (idp_result.get('identifiable', False) or 'query' in idp_result):
                    is_identifiable = True
                    used_cidp = True
            except Exception as e:
                vprint(f"  [Error] CIDP failed: {e}")
                
        # 2. Fallback to standard IDP if CIDP fails or no Z available
        if not is_identifiable:
            try:
                idp_result = idp(amat=learned_pag, x=set(valid_posspa), y={target})
                if isinstance(idp_result, dict) and (idp_result.get('identifiable', False) or 'query' in idp_result):
                    is_identifiable = True
            except Exception as e:
                vprint(f"  [Error] IDP failed: {e}")

        # --- D. Evaluate Probability ---
        prob = None
        if is_identifiable:
            method_name = "CIDP (Interventional + Context)" if used_cidp else "IDP (Interventional)"
            vprint(f"  [Method] {method_name}")
            try:
                prob_table = evaluate(idp_result, normal_discrete)
                query_mask = (prob_table[target] == target_val)
                
                for p in valid_posspa:
                    query_mask &= (prob_table[p] == anomaly_discrete[p])
                if used_cidp:
                    for z in valid_z:
                        query_mask &= (prob_table[z] == anomaly_discrete[z])
                        
                matching_rows = prob_table[query_mask]
                if matching_rows.empty or matching_rows['prob'].values[0] == 0:
                    prob = 1e-5
                    vprint("    > State strictly unobserved in do-calculus table. Assigned 1e-5.")
                else:
                    prob = matching_rows['prob'].values[0]
                    vprint(f"    > {method_name} prob: {prob:.4f}")
            except Exception as e:
                vprint(f"  [Error] Evaluation failed: {e}")
                is_identifiable = False 
                
        # --- E. OBSERVATIONAL FALLBACK (Using Full Graph to Break Ties) ---
        if not is_identifiable:
            cond_vars = valid_posspa + valid_z
            vprint(f"  [Method] OBSERVATIONAL FALLBACK (Conditioning on {len(cond_vars)} graph nodes)")
            
            if not cond_vars:
                # Absolute last resort: pure marginal
                prob = (normal_discrete[target] == target_val).mean()
                prob = max(prob, 1e-5)
                vprint(f"    > Pure Marginal prob: {prob:.4f}")
            else:
                # Fully probabilistic subsetting
                subset = normal_discrete.copy()
                for col in cond_vars:
                    subset = subset[subset[col] == anomaly_discrete[col]]
                
                if len(subset) == 0:
                    prob = 1e-5
                    vprint("    > Context completely OOD (Never observed together). Assigned 1e-5.")
                else:
                    prob = (subset[target] == target_val).mean()
                    prob = max(prob, 1e-5)
                    vprint(f"    > Conditional Observational prob P(Target | X, Z): {prob:.4f}")
            
        # --- F. Apply Information Theoretic Score ---
        if is_target_missing:
            # You can keep this at 1.0 to remove NaN bias, or 0.5 to gently penalize missing nodes
            prob *= 1.0 
            
        prob = max(prob, 1e-10)
        scores[target] = -np.log(prob)
        vprint(f"  > Final Score: {scores[target]:.4f}")
        
    vprint("\n" + "="*50)
    final_scores = pd.Series(scores).sort_values(ascending=False)
    vprint(final_scores)
    return final_scores


# ==========================================
# 3. INTERVENTIONAL RCA PIPELINE (DEBUGGING VERSION)
# ==========================================
def interventional_single_sample_rca_v2(pmu_normal_df, X_test_single, k_bins=4, alpha_fci=0.2, cg=None, verbose=False, strategy='uniform'):
    

    # Helper function to handle verbose printing cleanly
    def vprint(*args, **kwargs):
        if verbose:
            print(*args, **kwargs)

    vprint("\n" + "="*50)
    vprint(" 🛠️ STARTING RCA DEBUG PIPELINE")
    vprint("="*50)

    # 1. Discretize Data 
    discretizer = KBinsDiscretizer(n_bins=k_bins, encode='ordinal', strategy=strategy)
    normal_discrete = pd.DataFrame(
        discretizer.fit_transform(pmu_normal_df), 
        columns=pmu_normal_df.columns
    ).astype(int)
    
    nan_mask = X_test_single.isna().iloc[0]
    vprint(f"[DEBUG] Missing values in anomaly sample: {nan_mask.sum()} out of {len(nan_mask)} variables")
    
    X_test_filled = X_test_single.fillna(0)
    
    anomaly_discrete = pd.DataFrame(
        discretizer.transform(X_test_filled), 
        columns=pmu_normal_df.columns
    ).astype(float).iloc[0] 
    
    anomaly_discrete[nan_mask] = np.nan
    
    # 2. Learn the PAG
    if cg is None:
        vprint(f"[DEBUG] Learning PAG with FCI (alpha={alpha_fci})...")
        cg = fci(normal_discrete.to_numpy(), independence_test_method='gsq', alpha=alpha_fci, 
                 verbose=False, show_progress=False)
                 
    learned_pag = make_pag_matrix(cg[0].graph, var_names=normal_discrete.columns.tolist(), dag_mode=False)
    
    # Check how many edges we actually found
    if isinstance(learned_pag, pd.DataFrame):
        num_edges = (learned_pag != 0).sum().sum() 
    else:
        num_edges = np.sum(learned_pag != 0)

    if num_edges == 0:
        vprint("[WARNING] The Causal Graph is completely empty!")
    
    scores = {}
    
    for target in normal_discrete.columns:
        vprint(f"\n--- Analyzing Target: {target} ---")
        
        posspa = get_possible_parents(target, learned_pag)
        valid_posspa = [p for p in posspa if not pd.isna(anomaly_discrete[p])]
        vprint(f"  > Possible Parents: {posspa}")
        vprint(f"  > Valid Parents (Not NaN): {valid_posspa}")
        
        # --- Handle Missing Target Logic ---
        is_target_missing = pd.isna(anomaly_discrete[target])
        if is_target_missing:
            pa_mask = pd.Series(True, index=normal_discrete.index)
            for p in valid_posspa:
                pa_mask &= (normal_discrete[p] == anomaly_discrete[p])
                
            matching_rows = normal_discrete[pa_mask]
            if not matching_rows.empty:
                # --- Handle Missing Target Logic ---
                is_target_missing = pd.isna(anomaly_discrete[target])
                if is_target_missing:
                    # DO NOT IMPUTE TO MEAN. Assign to a bin that doesn't exist (e.g., -1).
                    # This forces the algorithm to recognize it as a severe, unobserved anomaly.
                    target_val = -1 
                    vprint(f"  > Target is MISSING. Assigned Out-of-Bounds Val: {target_val}")
                else:
                    target_val = int(anomaly_discrete[target])
                    vprint(f"  > Target is OBSERVED. Value: {target_val}")
                # -----------------------------------
            else:
                target_val = int(round(normal_discrete[target].mean()))
            vprint(f"  > Target is MISSING (NaN). Imputed target_val: {target_val}")
        else:
            target_val = int(anomaly_discrete[target])
            vprint(f"  > Target is OBSERVED. Value: {target_val}")
        # -----------------------------------
        
        # SCENARIO A: NO PARENTS
        if not valid_posspa:
            prob = (normal_discrete[target] == target_val).mean()
            prob = max(prob, 1e-5)
            vprint(f"  [Method] MARGINAL (No parents). Base prob: {prob:.4f}")
            
            if is_target_missing: 
                prob *= 0.5 
                vprint(f"  [Penalty] Missing target penalty applied. New prob: {prob:.4f}")
                
            scores[target] = -np.log(prob)
            vprint(f"  > Final Score: {scores[target]:.4f}")
            continue
            
        # 3. Attempt Do-Calculus Identification
        idp_result = None
        is_identifiable = False
        try:
            idp_result = idp(amat=learned_pag, x=set(valid_posspa), y={target})
            if isinstance(idp_result, dict):
                if idp_result.get('identifiable', False) or 'query' in idp_result or 'QOpList' in idp_result:
                    is_identifiable = True
        except Exception as e:
            vprint(f"  [Error] Do-Calculus IDP failed: {e}")
            pass 
            
        # 4. Evaluate Probability
        prob = None
        if is_identifiable:
            vprint("  [Method] DO-CALCULUS (Interventional)")
            try:
                prob_table = evaluate(idp_result, normal_discrete)
                query_mask = (prob_table[target] == target_val)
                for p in valid_posspa:
                    query_mask &= (prob_table[p] == anomaly_discrete[p])
                    
                matching_rows = prob_table[query_mask]
                if matching_rows.empty or matching_rows['prob'].values[0] == 0:
                    prob = 1e-5 # Extreme OOD mechanism shift
                    vprint("    > Query not found in prob table. Assigned 1e-5.")
                else:
                    prob = matching_rows['prob'].values[0]
                    vprint(f"    > Do-Calculus prob: {prob:.4f}")
            except Exception as e:
                vprint(f"  [Error] Evaluation failed: {e}")
                is_identifiable = False 
                
        # 5. OBSERVATIONAL FALLBACK
        if not is_identifiable:
            vprint("  [Method] OBSERVATIONAL FALLBACK (Not identifiable via do-calculus)")
            prob = calculate_observational_prob(target, target_val, valid_posspa, anomaly_discrete, normal_discrete)
            vprint(f"    > Observational prob: {prob:.4f}")
            
        # 6. Apply Information Theoretic Score
        if is_target_missing:
            prob *= 1 
            vprint(f"  [Penalty] Missing target penalty applied. New prob: {prob:.4f}")
            
        prob = max(prob, 1e-10)
        scores[target] = -np.log(prob)
        vprint(f"  > Final Score: {scores[target]:.4f}")
        
    vprint("\n" + "="*50)
    final_scores = pd.Series(scores).sort_values(ascending=False)
    vprint(final_scores)
    return final_scores