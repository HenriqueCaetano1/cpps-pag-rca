import numpy as np
import pandas as pd
import networkx as nx
from causallearn.search.ConstraintBased.FCI import fci
import dowhy.gcm as gcm
from causallearn.search.ConstraintBased.PC import pc

# Add this line to silence the "Estimating conditional anomaly scores" progress bar
gcm.config.disable_progress_bars()

# ==============================================================================
# 2. DATA-DRIVEN CAUSAL DISCOVERY (FCI -> PAG)
# ==============================================================================
def discover_causal_pag(normal_pmu_df):
    """
    Uses the FCI algorithm to discover the Partial Ancestral Graph (PAG) 
    from normal operational PMU data.
    """
    print("Running FCI Causal Discovery on Normal PMU Data...")
    
    # Convert DataFrame to numpy array for causal-learn
    data_array = normal_pmu_df.to_numpy()
    
    # Run FCI (default Fisher-Z test for continuous data)
    # returns the graph and the edges
    g, edges = fci(data_array)
    
    print("FCI Discovery Complete.")
    
    # Map the causal-learn graph back to a NetworkX structure 
    # (or directly pass 'g' to your PAG-RCA framework)
    pag_nx = nx.DiGraph()
    col_names = normal_pmu_df.columns
    
    for i, name in enumerate(col_names):
        pag_nx.add_node(name)
        
    # causal-learn graph endpoints: 
    # -1: tail, 1: arrow, 2: circle (o)
    # Example: A o-> B means A might cause B or there is a latent confounder
    graph_matrix = g.graph
    for i in range(len(col_names)):
        for j in range(len(col_names)):
            if graph_matrix[i, j] == 1 or graph_matrix[i, j] == 2: # arrow or circle
                pag_nx.add_edge(col_names[i], col_names[j])
                
    return g, pag_nx


def discover_causal_dag(normal_pmu_df):
    """
    Uses the PC algorithm to discover a DAG from PMU data.
    Strictly enforces acyclicity for DoWhy-GCM compatibility.
    """
    print("Running PC Causal Discovery...")
    
    # 1. Clean data and add microscopic noise to prevent Singular Matrix
    clean_df = normal_pmu_df.fillna(normal_pmu_df.mean())
    noise = np.random.normal(loc=0.0, scale=1e-5, size=clean_df.shape)
    clean_df_noisy = clean_df + noise
    
    data_array = clean_df_noisy.to_numpy()
    
    # 2. Run PC Algorithm
    cg = pc(data_array, indep_test='fisherz')
    
    # 3. Convert Causal-Learn Graph to a STRICT NetworkX DAG
    dag_nx = nx.DiGraph()
    col_names = clean_df.columns
    
    # Pre-populate all nodes
    for name in col_names:
        dag_nx.add_node(name)
        
    graph_matrix = cg.G.graph
    
    # Iterate and carefully add edges
    for i in range(len(col_names)):
        for j in range(len(col_names)):
            # Causal learn format: -1 at [i, j] and 1 at [j, i] means i -> j
            if graph_matrix[i, j] == -1 and graph_matrix[j, i] == 1:
                source = col_names[i]
                target = col_names[j]
                
                # --- NEW FIX: Cycle Prevention ---
                # Check if a path already exists from target to source. 
                # If it does, adding source -> target would create a closed loop (cycle).
                if not nx.has_path(dag_nx, target, source):
                    dag_nx.add_edge(source, target)
                else:
                    # Optional: Print statement if you want to see when cycles are blocked
                    # print(f"    [PC Correction] Skipped edge {source} -> {target} to prevent cycle.")
                    pass
                
    return dag_nx
# ==============================================================================
# 3. ACCURACY EVALUATION (Mapping PMU Anomaly to Failed Line)
# ==============================================================================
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

def calculate_top_k_accuracy(predictions_list, true_lines_list, cpps_net, k=3):
    """
    Calculates the Top-K accuracy over the whole dataset.
    predictions_list: list of lists, where each inner list contains the top K predicted nodes.
    """
    hits = 0
    total = len(true_lines_list)
    
    for i in range(total):
        true_line = true_lines_list[i]
        top_k_nodes = predictions_list[i][:k]
        
        # If ANY of the top K predicted nodes are connected to the line, it's a hit
        if any(evaluate_rca_hit(node, true_line, cpps_net) for node in top_k_nodes):
            hits += 1
            
    accuracy = (hits / total) * 100
    print(f"Top-{k} Accuracy: {accuracy:.2f}%")
    return accuracy



def fit_dowhy_scm(pmu_normal_df):
    """
    Learns a DAG using the PC algorithm and fits a DoWhy GCM Structural Causal Model.
    This should be run ONCE per normal dataset (Outer Loop).
    """
    print("  Fitting DoWhy-GCM Structural Causal Model (Baseline)...")
    
    # 1. Discover DAG (DoWhy GCM requires a strict DAG, not a PAG)
    dag_nx = discover_causal_dag(pmu_normal_df)
    
    # 2. Setup and Fit SCM
    scm = gcm.InvertibleStructuralCausalModel(dag_nx)
    gcm.auto.assign_causal_mechanisms(scm, pmu_normal_df)
    gcm.fit(scm, pmu_normal_df)
    
    return scm

def evaluate_dowhy_single_sample(scm, single_anomaly, pmu_normal_df):
    """
    Evaluates the conditional anomaly scores for a single anomaly sample.
    Returns a pandas Series to perfectly integrate with compute_metrics().
    """
    # DoWhy-GCM cannot handle NaNs natively. We impute missing observability 
    # with the baseline mean to allow the mechanisms to process the data.
    single_anomaly_clean = single_anomaly.fillna(pmu_normal_df.mean())
    
    node_conditional_scores = {}
    
    for node in scm.graph.nodes:
        parents = list(scm.graph.predecessors(node))
        
        if len(parents) == 0:
            # Root nodes: Use standard marginal anomaly score
            score_dict = gcm.anomaly.anomaly_scores(scm, single_anomaly_clean)
            score = score_dict[node]
            node_conditional_scores[node] = float(score[0]) if isinstance(score, (list, np.ndarray)) else float(score)
        else:
            # Internal nodes: Use Conditional Anomaly Score
            parent_samples = single_anomaly_clean[parents].to_numpy()
            target_samples = single_anomaly_clean[[node]].to_numpy()
            
            mechanism = scm.causal_mechanism(node)
            
            scores = gcm.anomaly.conditional_anomaly_scores(
                parent_samples=parent_samples,
                target_samples=target_samples,
                causal_mechanism=mechanism,
            )
            node_conditional_scores[node] = float(scores[0]) if isinstance(scores, (list, np.ndarray)) else float(scores)
            
    # Return as a Series so it mimics the output of interventional_single_sample_rca
    return pd.Series(node_conditional_scores)