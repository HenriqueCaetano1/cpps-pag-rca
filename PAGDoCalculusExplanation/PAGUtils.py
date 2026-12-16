"""
utils_df.py  –  PAG utility functions usando PAGMatrix (pd.DataFrame)

CONVENÇÃO DE INDEXAÇÃO (causal-learn / este arquivo):
    amat.loc[i, j]  =  mark na PONTA j  da aresta entre i e j

    Encoding:
        NONE   =  0   (sem aresta)
        TAIL   = -1   (cauda  –)
        ARROW  =  1   (seta   >)
        CIRCLE =  2   (círculo o)

    Exemplos:
        V -> A :  amat.loc["V","A"] = ARROW   amat.loc["A","V"] = TAIL
        V o->A :  amat.loc["V","A"] = ARROW   amat.loc["A","V"] = CIRCLE
        V <->A :  amat.loc["V","A"] = ARROW   amat.loc["A","V"] = ARROW
        V o-oA :  amat.loc["V","A"] = CIRCLE  amat.loc["A","V"] = CIRCLE

VANTAGENS sobre a versão com np.ndarray + colnames separado:
    - Acesso por nome igual ao R:  amat.loc["V", "A"]
    - Criar amat_v é trivial:      amat.loc[vars_v, vars_v]
    - Sem risco de passar colnames errado para a matriz errada
    - var_names sempre acessível via amat.columns / amat.index

DIFERENÇA DO PCALG (R):
    pcalg:  amat[i, j] = mark na PONTA i  (convenção oposta!)
    Encoding pcalg: 0=nada, 1=circle, 2=arrowhead, 3=tail
"""


from collections import deque
from typing import List, Set

import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.FCI import fci

from collections import deque
from typing import List, Set
 
import numpy as np
import pandas as pd
from causallearn.search.ConstraintBased.FCI import fci
 
# ---------------------------------------------------------------------------
# Constantes de encoding
# ---------------------------------------------------------------------------
 
TAIL: int   = -1
ARROW: int  =  1
CIRCLE: int =  2
NONE: int   =  0
 
# Tipo-alias legível — é apenas um DataFrame com index == columns == var names
PAGMatrix = pd.DataFrame
 
 
# ---------------------------------------------------------------------------
# Construção de PAGMatrix
# ---------------------------------------------------------------------------
 
# ---------------------------------------------------------------------------
# Constantes de encoding
# ---------------------------------------------------------------------------
 
TAIL: int   = -1
ARROW: int  =  1
CIRCLE: int =  2
NONE: int   =  0
 
# Tipo-alias legível — é apenas um DataFrame com index == columns == var names
PAGMatrix = pd.DataFrame
 
 
# ---------------------------------------------------------------------------
# Construção de PAGMatrix
# ---------------------------------------------------------------------------
 
def make_pag_matrix(
    array: np.ndarray,
    var_names: List[str],
    dag_mode: bool = False,
) -> PAGMatrix:
    """
    Converte um np.ndarray (saída do causal-learn) em PAGMatrix.
 
    Parameters
    ----------
    array : np.ndarray
        Adjacency matrix (causal-learn encoding).
    var_names : list[str]
        Variable names — index and columns of the resulting DataFrame.
    dag_mode : bool
        If True, marks the matrix as a DAG so is_visible_edge() returns
        True for all directed edges without running Zhang's criterion.
        Set automatically by bayesnet_to_pag_matrix().
        Can also be set manually: amat.attrs["dag_mode"] = True
 
    Exemplo:
        graph, edges = fci(data.values)
        amat = make_pag_matrix(graph.graph, data.columns.tolist())
        amat.loc["X", "Y"]  # mark em Y na aresta X-Y
    """
    df = pd.DataFrame(array, index=var_names, columns=var_names)
    df.attrs["dag_mode"] = dag_mode
    return df
 
 
# Cache for induced_pag: keyed by (id(amat), frozenset(cnames))
# id(amat) changes if the DataFrame is replaced, so this is safe.
_induced_cache: dict = {}
 
def induced_pag(amat: PAGMatrix, cnames: List[str]) -> PAGMatrix:
    """
    PAG induzido sobre o subconjunto cnames.
    Equivalente R: inducedPag(amat, cnames)
 
    Preserva dag_mode do PAGMatrix pai.
    Resultados são cacheados por (id(amat), frozenset(cnames)) para evitar
    re-criação repetida do mesmo subgrafo durante o IDP.
 
    Uso:
        amat_v = induced_pag(amat, [v for v in amat.columns if v not in X])
    """
    key = (id(amat), frozenset(cnames))
    if key in _induced_cache:
        return _induced_cache[key]
    sub = amat.loc[cnames, cnames].copy()
    sub.attrs["dag_mode"] = amat.attrs.get("dag_mode", False)
    _induced_cache[key] = sub
    return sub
 
 
def clear_induced_cache() -> None:
    """Clear the induced_pag cache. Call if amat contents change."""
    _induced_cache.clear()
 
 
# ---------------------------------------------------------------------------
# Primitivas de aresta
# ---------------------------------------------------------------------------
 
def adjacent(amat: PAGMatrix, i: str, j: str) -> bool:
    """True se i e j estão conectados por alguma aresta."""
    return (amat.loc[i, j] != NONE) or (amat.loc[j, i] != NONE)
 
 
def arrow_into(amat: PAGMatrix, u: str, v: str) -> bool:
    """
    True se a aresta (u, v) tem arrowhead em v.
    causal-learn: amat.loc[u, v] = mark em v.
    """
    return amat.loc[u, v] == ARROW
 
 
def parents_of(amat: PAGMatrix, node: str) -> Set[str]:
    """
    Pais definitivos de node: { i : i -> node }
    i -> node  <=>  amat.loc[i, node]=ARROW  AND  amat.loc[node, i]=TAIL
    """
    col = amat.loc[:, node]   # mark em node em cada aresta i-node
    row = amat.loc[node, :]   # mark em i   em cada aresta node-i
    return set(col[(col == ARROW) & (row == TAIL)].index) - {node}
 
 
def get_adj_nodes(amat: PAGMatrix, node: str) -> List[str]:
    """Nós adjacentes a node (qualquer tipo de aresta)."""
    mask = (amat.loc[:, node] != NONE) | (amat.loc[node, :] != NONE)
    return [v for v in amat.columns[mask] if v != node]
 
 
def get_possible_children(amat: PAGMatrix, node: str) -> List[str]:
    """
    Possíveis filhos de node — todos os v onde node pode ser causa de v.
 
    Inclui:
      node -> v   (aresta dirigida visível ou não)
      node o-> v  (circle-arrow: node pode ser causa de v)
 
    Exclui:
      v -> node   (node é filho, não pai)
      node <-> v  (bidirected: confundidor, não causal direto)
      node o-o v  (ambos os lados incertos)
 
    Em termos de encoding (causal-learn):
      amat.loc[node, v] == ARROW (1)   — seta saindo de node para v
      amat.loc[v, node] in {TAIL(-1), CIRCLE(2)}  — v recebe de node
 
    Returns
    -------
    list[str] — possíveis filhos de node, em ordem alfabética.
    """
    result = []
    for v in amat.columns:
        if v == node:
            continue
        mark_node_v = amat.loc[node, v]   # mark at v on edge node-v
        mark_v_node = amat.loc[v, node]   # mark at node on edge v-node
 
        # node -> v  (definite child)
        if mark_node_v == ARROW and mark_v_node == TAIL:
            result.append(v)
        # node o-> v  (possible child — circle at node end)
        elif mark_node_v == ARROW and mark_v_node == CIRCLE:
            result.append(v)
         # node o-o v  (possible child — circle at node end)
        elif mark_node_v == CIRCLE and mark_v_node == CIRCLE:
            result.append(v)
 
    return sorted(result)
# ---------------------------------------------------------------------------
# DAG detection
# ---------------------------------------------------------------------------
 
def is_dag(amat: PAGMatrix) -> bool:
    """
    True se o PAGMatrix deve ser tratado como DAG para fins de identificação.
 
    Consulta amat.attrs["dag_mode"] primeiro (O(1)).
    Se não estiver definido, faz a detecção estrutural (O(n²)):
      - Toda aresta é dirigida (ARROW/TAIL), sem o-o, o->, <->
 
    Em dag_mode=True, is_visible_edge() retorna True para toda aresta
    dirigida sem executar o critério de Zhang — correto para DAGs sem
    variáveis latentes, onde toda aresta é semanticamente visível.
 
    Para ativar manualmente:
        amat.attrs["dag_mode"] = True
    """
    # Fast path: check explicit flag
    if amat.attrs.get("dag_mode") is True:
        return True
    if amat.attrs.get("dag_mode") is False:
        return False
 
    # Structural detection
    for i in amat.index:
        for j in amat.columns:
            if i == j:
                continue
            uv = amat.loc[i, j]
            vu = amat.loc[j, i]
            if uv == NONE and vu == NONE:
                continue
            if not ((uv == ARROW and vu == TAIL) or (uv == TAIL and vu == ARROW)):
                return False
    return True
 
 
def set_dag_mode(amat: PAGMatrix, value: bool = True) -> PAGMatrix:
    """
    Convenience: set dag_mode flag on an existing PAGMatrix in-place.
    Returns the same DataFrame for chaining.
 
    Example:
        amat = make_pag_matrix(arr, names)
        set_dag_mode(amat)          # treat as DAG
        set_dag_mode(amat, False)   # force PAG mode even if looks like DAG
    """
    amat.attrs["dag_mode"] = value
    return amat
 
 
# ---------------------------------------------------------------------------
# Visibilidade
# ---------------------------------------------------------------------------
 
def _exists_collider_path(
    amat: PAGMatrix,
    start: str,
    target: str,
    allowed_nodes: Set[str],
) -> bool:
    """
    DFS: existe caminho collider de start a target onde todo nó
    intermediário está em allowed_nodes e é collider definitivo?
    """
    stack: List[List[str]] = [[start]]
 
    while stack:
        path = stack.pop()
        node = path[-1]
 
        if node == target:
            return True
 
        for neigh in get_adj_nodes(amat, node):
            if neigh in path:
                continue
            if neigh != target and neigh not in allowed_nodes:
                continue
            if len(path) >= 2:
                prev = path[-2]
                if not (arrow_into(amat, prev, node) and arrow_into(amat, neigh, node)):
                    continue
            stack.append(path + [neigh])
 
    return False
 
 
def is_visible_edge(amat: PAGMatrix, a: str, b: str) -> bool:
    """
    True se a aresta dirigida A -> B é visível no PAG.
    Requer: amat.loc[a,b]=ARROW  AND  amat.loc[b,a]=TAIL
 
    Para DAGs sem variáveis latentes, toda aresta -> é semanticamente
    visível. O critério de Zhang pode falhar para nós raiz (ex: Z->X
    quando Z não tem pais nem outros filhos não adj. a X), retornando
    False incorretamente. O short-circuit via is_dag() corrige isso.

    Também respeita amat.attrs["forced_roots"]: um conjunto de nós
    tratados como raízes de intervenção (ex: X* em path-specific effects)
    cujas arestas saindo são sempre visíveis por construção.
 
    Equivalente R: visibleEdge / visibleEdgeByNames
    """
    if not (amat.loc[a, b] == ARROW and amat.loc[b, a] == TAIL):
        return False
    
    # Forced roots (e.g. X* intervention nodes): always visible
    forced_roots = amat.attrs.get("forced_roots", set())
    if a in forced_roots:
        return True
 
    # Short-circuit: em um DAG todas as arestas são visíveis por definição.
    # Consulta amat.attrs["dag_mode"] (O(1)) ou detecta estruturalmente.
    # O critério de Zhang só é necessário para PAGs com incerteza estrutural.
    if is_dag(amat):
        return True
 
    # Caso (i): existe C não adj. a B com arrowhead em A
    for c in amat.columns:
        if c in (a, b):
            continue
        if not adjacent(amat, c, b) and arrow_into(amat, c, a):
            return True
 
    # Caso (ii): C ∈ Pa(B), C não adj. B, com caminho collider C->...->A
    pa_b = parents_of(amat, b)
    for c in pa_b:
        if c == a:
            continue
        if not adjacent(amat, c, b):
            if _exists_collider_path(amat, c, a, pa_b):
                return True
 
    return False


def get_directed_edge_visibility(amat: PAGMatrix, a: str, b: str):
    """
    Return visibility metadata for the ordered edge a -> b.

    Returns
    -------
    bool | None
        True/False when the ordered edge is a definite directed edge a -> b.
        None for any other mark pattern (<->, o->, o-o, absent).
    """
    if amat.loc[a, b] == ARROW and amat.loc[b, a] == TAIL:
        return is_visible_edge(amat, a, b)
    return None
 
 
# ---------------------------------------------------------------------------
# Pais/filhos invisíveis
# ---------------------------------------------------------------------------
 
def get_inv_possible_parents_A(
    amat_v: PAGMatrix,
    amat: PAGMatrix,
    node_a: str,
) -> List[str]:
    """
    Pais possíveis "invisíveis" de A:
        { V : V o-> A }  ∪  { V : V -> A com aresta invisível }
 
    Equivalente R: getInvPossParentsA
 
    Tradução para causal-learn:
        V o-> A :  amat.loc["V","A"]=ARROW  AND  amat.loc["A","V"]=CIRCLE
        V ->  A :  amat.loc["V","A"]=ARROW  AND  amat.loc["A","V"]=TAIL  + !visible
    """
    result = []
    amat_v_cols = set(amat_v.columns)
 
    for v in amat.columns:
        if v == node_a:
            continue
        mark_at_a = amat.loc[v, node_a]   # mark em A na aresta V-A
        mark_at_v = amat.loc[node_a, v]   # mark em V na aresta A-V
 
        if mark_at_a == ARROW:
            if mark_at_v == CIRCLE:                               # V o-> A
                result.append(v)
            elif mark_at_v == TAIL:                               # V -> A
                # is_visible_edge(amat_v, v, node_a) só é válido se AMBOS
                # os nós existem em amat_v.  Se qualquer um estiver fora do
                # subgrafo induzido, a aresta não é visível lá => inclui.
                both_in_v = v in amat_v_cols and node_a in amat_v_cols
                if not both_in_v or not is_visible_edge(amat_v, v, node_a):
                    result.append(v)
    return result
 
 
def get_inv_possible_children_A(
    amat_v: PAGMatrix,
    amat: PAGMatrix,
    node_a: str,
) -> List[str]:
    """
    Filhos possíveis "invisíveis" de A:
        { V : A o-> V }  ∪  { V : A -> V com aresta invisível }
 
    Equivalente R: getInvPossChildrenA
 
    Tradução para causal-learn:
        A o-> V :  amat.loc["A","V"]=ARROW  AND  amat.loc["V","A"]=CIRCLE
        A ->  V :  amat.loc["A","V"]=ARROW  AND  amat.loc["V","A"]=TAIL  + !visible
    """
    result = []
    amat_v_cols = set(amat_v.columns)
 
    for v in amat.columns:
        if v == node_a:
            continue
        mark_at_v = amat.loc[node_a, v]   # mark em V na aresta A-V
        mark_at_a = amat.loc[v, node_a]   # mark em A na aresta V-A
 
        if mark_at_v == ARROW:
            if mark_at_a == CIRCLE:                               # A o-> V
                result.append(v)
            elif mark_at_a == TAIL:                               # A -> V
                # is_visible_edge(amat_v, node_a, v) só é válido se AMBOS
                # os nós existem em amat_v.  Se qualquer um estiver fora do
                # subgrafo induzido, a aresta não é visível lá => inclui.
                both_in_v = node_a in amat_v_cols and v in amat_v_cols
                if not both_in_v or not is_visible_edge(amat_v, node_a, v):
                    result.append(v)
    return result
 
 
def get_visible_nodes_from_x(amat: PAGMatrix, node_x: str) -> List[str]:
    """
    { V : X -> V é aresta visível }
    Equivalente R: getVisibleNodesFromX
    """
    return [
        v for v in amat.columns
        if v != node_x
        and amat.loc[node_x, v] == ARROW
        and amat.loc[v, node_x] == TAIL
        and is_visible_edge(amat, node_x, v)
    ]
 
 
# ---------------------------------------------------------------------------
# C-componente possível
# ---------------------------------------------------------------------------
 
def get_pc_component_A(
    amat_v: PAGMatrix,
    amat: PAGMatrix,
    nodes_a: List[str],
) -> List[str]:
    """
    Possível C-componente de A no PAG.
    Equivalente R: getPCComponentA
 
    DAG short-circuit: em dag_mode todas as arestas são visíveis,
    portanto o pc-componente de qualquer nó B em P_T é sempre {B}.
    (Sem arestas invisíveis não há expansão via filhos/pais invisíveis,
    e sem bidirected não há expansão <->.)
    """
    # DAG fast path: each node is its own pc-component
    if amat_v.attrs.get("dag_mode") and amat.attrs.get("dag_mode"):
        return list(nodes_a)
 
    pcc_all: Set[str] = set()
 
    for node_a in nodes_a:
        inv_ch = get_inv_possible_children_A(amat_v, amat, node_a)
        pcc_a: Set[str] = {node_a} | set(inv_ch)
        new_nodes: Set[str] = set(pcc_a)
 
        # Expandir via <-> (bidirected)
        while new_nodes:
            hh: Set[str] = set()
            for node in new_nodes:
                for v in amat.columns:
                    # V <-> node: mark em node=ARROW dos dois lados
                    if (amat.loc[node, v] == ARROW
                            and amat.loc[v, node] == ARROW
                            and v not in pcc_a):
                        hh.add(v)
            new_nodes = hh
            pcc_a.update(new_nodes)
 
        # Pais invisíveis de cada membro de pcc_a
        poss_par: Set[str] = set()
        for pcc_node in pcc_a:
            poss_par.update(get_inv_possible_parents_A(amat_v, amat, pcc_node))
 
        # Nós o-o com node_a
        cc_nodes: Set[str] = {
            v for v in amat.columns
            if amat.loc[node_a, v] == CIRCLE and amat.loc[v, node_a] == CIRCLE
        }
 
        pcc_a.update((cc_nodes | poss_par) - pcc_a)
        pcc_all.update(pcc_a)
 
    return list(pcc_all)
 
 
# ---------------------------------------------------------------------------
# Buckets (componentes o-o)
# ---------------------------------------------------------------------------
 
def get_bucket(amat: PAGMatrix, node: str) -> List[str]:
    """
    Componente conexa de o-o (circle-circle) contendo node.
    Equivalente R: getBucket
 
    DAG short-circuit: sem arestas o-o num DAG, cada nó é seu próprio bucket.
    """
    if amat.attrs.get("dag_mode"):
        return [node]
 
    bucket: Set[str] = {node}
    frontier = [node]
 
    while frontier:
        new_frontier = []
        for current in frontier:
            for v in amat.columns:
                if v not in bucket:
                    if amat.loc[current, v] == CIRCLE and amat.loc[v, current] == CIRCLE:
                        new_frontier.append(v)
        bucket.update(new_frontier)
        frontier = new_frontier
 
    return list(bucket)
 
 
def get_bucket_list(amat: PAGMatrix) -> List[List[str]]:
    """Lista de todos os buckets do PAG. Equivalente R: getBucketList"""
    remaining = set(amat.columns)
    buckets = []
    while remaining:
        node = next(iter(remaining))
        bucket = get_bucket(amat, node)
        buckets.append(bucket)
        remaining -= set(bucket)
    return buckets
 
 
# ---------------------------------------------------------------------------
# Região
# ---------------------------------------------------------------------------
 
def get_region(
    amat_v: PAGMatrix,
    amat: PAGMatrix,
    nodes_a: List[str],
) -> List[str]:
    """
    region(A) = união dos buckets dos possíveis c-componentes de A.
    Equivalente R: getRegion
    """
    region: Set[str] = set()
    for comp in get_pc_component_A(amat_v, amat, nodes_a):
        region.update(get_bucket(amat, comp))
    return list(region)
 
 
# ---------------------------------------------------------------------------
# Triplets: collider, non-collider, m-connecting
# ---------------------------------------------------------------------------
 
def is_collider(amat: PAGMatrix, vi: str, vm: str, vj: str) -> bool:
    """
    True se vm é collider definitivo em vi - vm - vj.
    Requer arrowhead dos dois lados em vm.
 
    causal-learn: amat.loc[vi, vm] = mark em vm
    Collider definitivo: amat.loc[vi,vm]==ARROW  AND  amat.loc[vj,vm]==ARROW
    """
    return amat.loc[vi, vm] == ARROW and amat.loc[vj, vm] == ARROW
 
 
def is_definite_non_collider(amat: PAGMatrix, vi: str, vm: str, vj: str) -> bool:
    """
    True se vm é definitivamente não-collider em vi - vm - vj.
 
    Condições:
      (a) vm tem cauda (TAIL) em pelo menos um lado
          amat.loc[vi, vm]=TAIL  OR  amat.loc[vj, vm]=TAIL
      (b) vi -o vm o- vj  E  vi não adj. a vj
          amat.loc[vi,vm]=CIRCLE AND amat.loc[vj,vm]=CIRCLE AND vi ⊥ vj
    """
    mark_vi_vm = amat.loc[vi, vm]
    mark_vj_vm = amat.loc[vj, vm]
 
    if mark_vi_vm == TAIL or mark_vj_vm == TAIL:
        return True
 
    if (mark_vi_vm == CIRCLE
            and mark_vj_vm == CIRCLE
            and amat.loc[vi, vj] == NONE
            and amat.loc[vj, vi] == NONE):
        return True
 
    return False
 
 
# ---------------------------------------------------------------------------
# Ancestrais e descendentes
# ---------------------------------------------------------------------------
 
def get_possible_descendants(
    amat: PAGMatrix,
    nodes: str | List[str],
) -> List[str]:
    """
    Possíveis descendentes de nodes (incluindo eles mesmos).
    Segue arestas que podem ser dirigidas de current para v:
        amat.loc[current, v] in {TAIL, CIRCLE}  AND  amat.loc[v, current] in {ARROW, CIRCLE}
 
    Equivalente R: getPossDescendants
    """
    if isinstance(nodes, str):
        nodes = [nodes]
 
    visited: Set[str] = set(nodes)
    stack = list(nodes)
 
    while stack:
        current = stack.pop()
        for v in amat.columns:
            if v not in visited:
                # Aresta current -> v  (current é a origem, v é o destino):
                #   amat.loc[current, v] = mark em v  => deve ser ARROW ou CIRCLE
                #   amat.loc[v, current] = mark em current => deve ser TAIL ou CIRCLE
                #
                # FIX: condição estava INVERTIDA — seguia v->current (como get_possible_ancestors)
                # em vez de current->v, fazendo Z->X retornar Z como descendente de X.
                if (amat.loc[current, v] in (ARROW, CIRCLE)
                        and amat.loc[v, current] in (TAIL, CIRCLE)):
                    visited.add(v)
                    stack.append(v)
 
    return list(visited)
 
 
def get_possible_ancestors(
    amat: PAGMatrix,
    targets: str | List[str],
) -> List[str]:
    """
    Possíveis ancestrais de targets (incluindo eles mesmos).
    Equivalente R: getPossAncestors
    """
    if isinstance(targets, str):
        targets = [targets]
 
    visited: Set[str] = set(targets)
    stack = list(targets)
 
    while stack:
        curr = stack.pop()
        for v in amat.columns:
            if v not in visited and adjacent(amat, v, curr):
                # v pode ser ancestral de curr se a aresta puder ir de v para curr
                # amat.loc[v, curr] in {ARROW, CIRCLE}: curr recebe seta/círculo de v
                # amat.loc[curr, v] in {TAIL, CIRCLE}:  v tem cauda/círculo no lado dele
                if (amat.loc[v, curr] in (ARROW, CIRCLE)
                        and amat.loc[curr, v] in (TAIL, CIRCLE)):
                    visited.add(v)
                    stack.append(v)
 
    return list(visited)


def get_possible_parents(
    amat: PAGMatrix,
    targets: str | List[str],
) -> List[str]:
    """
    Possíveis ancestrais de targets (incluindo eles mesmos).
    Equivalente R: getPossAncestors
    """
    if isinstance(targets, str):
        targets = [targets]
 
    visited: Set[str] = set(targets)
    stack = list(targets)
 
    while stack:
        curr = stack.pop()
        for v in amat.columns:
            if v not in visited and adjacent(amat, v, curr):
                # v pode ser ancestral de curr se a aresta puder ir de v para curr
                # amat.loc[v, curr] in {ARROW, CIRCLE}: curr recebe seta/círculo de v
                # amat.loc[curr, v] in {TAIL, CIRCLE}:  v tem cauda/círculo no lado dele
                if (amat.loc[v, curr] in (ARROW, CIRCLE)
                        and amat.loc[curr, v] in (TAIL, CIRCLE)):
                    visited.add(v)
 
    return list(visited)
 
 
# ---------------------------------------------------------------------------
# M-separação
# ---------------------------------------------------------------------------
 
def is_def_m_con_triplet(
    amat: PAGMatrix,
    vi: str,
    vm: str,
    vj: str,
    z: List[str],
) -> bool:
    """True se o triplet vi-vm-vj é m-conectante dado Z."""
    if is_collider(amat, vi, vm, vj):
        if not any(d in z for d in get_possible_descendants(amat, vm)):
            return False
    elif is_definite_non_collider(amat, vi, vm, vj):
        if vm in z:
            return False
    else:
        return False  # status não definitivo
    return True
 
 
def is_definite_m_connecting(
    amat: PAGMatrix,
    path: List[str],
    z: List[str],
) -> bool:
    if len(path) < 3:
        return True
    return all(
        is_def_m_con_triplet(amat, path[k], path[k + 1], path[k + 2], z)
        for k in range(len(path) - 2)
    )
 
 
def is_m_separated(
    amat: PAGMatrix,
    x: List[str],
    y: List[str],
    z: List[str],
) -> bool:
    """
    True se X é m-separado de Y dado Z no PAG.
    Equivalente R: isMSeparated
 
    Optimizações para grafos grandes:
    - Estado visitado = (nó_atual, nó_anterior) em vez de caminho inteiro.
      Um nó pode ser re-visitado vindo de direções diferentes (collider vs
      non-collider), mas o par (nó, predecessor) define unicamente o
      comportamento do triplet — não precisa repetir.
    - Early exit: retorna False assim que encontra o primeiro caminho ativo.
    - Limite de profundidade opcional via MAX_PATH_LEN para grafos muito densos.
    """
    y_set = set(y)
    z_set = set(z)
    x_set = set(x)
 
    for start in x:
        # Estado: (nó_atual, nó_anterior_ou_None)
        # Guardamos visited como set de (current, prev) para não revisitar
        # o mesmo arco pelo mesmo sentido.
        visited: Set[tuple] = set()
        # queue entries: (current_node, previous_node_or_None, path_so_far)
        # path_so_far é necessário apenas para is_definite_m_connecting
        # mas só ao chegar em Y — mantemos um deque de (cur, prev, path)
        queue: deque = deque()
        queue.append((start, None, [start]))
 
        while queue:
            cur, prev, path = queue.popleft()
 
            state = (cur, prev)
            if state in visited:
                continue
            visited.add(state)
 
            # Chegou em Y — verificar se o caminho é m-conectante
            if cur in y_set and len(path) > 1:
                if is_definite_m_connecting(amat, path, list(z_set)):
                    return False   # found active path → NOT m-separated
 
            for nbr in get_adj_nodes(amat, cur):
                if nbr == prev:
                    continue
                # Evitar ciclos dentro do mesmo caminho
                if nbr in path:
                    continue
                new_state = (nbr, cur)
                if new_state not in visited:
                    queue.append((nbr, cur, path + [nbr]))
 
    return True
 
 
# ---------------------------------------------------------------------------
# Estimação
# ---------------------------------------------------------------------------
 
def estimate_pag(
    data: pd.DataFrame,
    alpha: float = 0.05,
    is_binary: bool = False,
) -> PAGMatrix:
    """
    Estima PAG usando FCI (causal-learn) e retorna um PAGMatrix.
 
    Equivalente R: estimatePAG
 
    Uso:
        amat = estimate_pag(df, alpha=0.05)
        amat_v = induced_pag(amat, [v for v in amat.columns if v not in X])
    """
    graph, _edges = fci(data.values, alpha=alpha)
    return make_pag_matrix(graph.graph, data.columns.tolist())


def get_active_nodes(
    amat: PAGMatrix,
    target: str,
    evidence: "List[str] | None" = None,
    exclude: "List[str] | None" = None,
) -> List[str]:
    """
    Return all nodes with an active path to `target` given `evidence`.
 
    Uses a single reverse Bayes-Ball traversal from `target` — O(N + E) —
    instead of calling is_m_separated once per candidate node — O(N × paths).
 
    Correctly handles:
      - Direct ancestors (standard causal paths)
      - Nodes connected via conditioned colliders (collider in evidence opens path)
      - PAG edge types: ->, <->, o->, o-o
 
    Parameters
    ----------
    amat : PAGMatrix
    target : str
        The outcome node Y.
    evidence : list[str] | None
        Observed/conditioned nodes Z.  Conditioning on a collider opens paths.
    exclude : list[str] | None
        Additional nodes to exclude from the result.
 
    Returns
    -------
    list[str]  — nodes with active path to target, sorted.
 
    Examples
    --------
        # No evidence: equivalent to possible ancestors
        active = get_active_nodes(amat, 'Y')
 
        # With evidence on a collider: includes nodes connected through it
        active = get_active_nodes(amat, 'Y', evidence=['M1'])
    """
    evidence_set = set(evidence) if evidence else set()
    exclude_set  = set(exclude)  if exclude  else set()
    always_skip  = evidence_set | exclude_set | {target}
 
    # Pre-compute ancestors of evidence nodes (for collider activation check)
    # A collider V is active if V ∈ Z or V is a possible ancestor of some Z ∈ Z
    z_ancestors: Set[str] = set(evidence_set)
    if evidence_set:
        z_ancestors |= set(get_possible_ancestors(amat, list(evidence_set)))
 
    def _is_collider_active(v: str) -> bool:
        return v in z_ancestors
 
    # Bayes-Ball state: (node, via_child: bool)
    #   via_child=True  → ball arrived from a child of v
    #                     (v is in the "collider" role for the triplet)
    #   via_child=False → ball arrived from a parent or sibling of v
    #
    # We start from target in both modes (we want all paths INTO target).
 
    visited: Set[tuple] = set()
    queue:   deque      = deque()
    reachable: Set[str] = set()
 
    # Seed: explore from target in both directions
    queue.append((target, True))   # target reached via child
    queue.append((target, False))  # target reached via parent
 
    while queue:
        v, via_child = queue.popleft()
 
        state = (v, via_child)
        if state in visited:
            continue
        visited.add(state)
 
        if v != target and v not in always_skip:
            reachable.add(v)
 
        # ----------------------------------------------------------------
        # Determine which neighbours can be reached from v given this state
        # ----------------------------------------------------------------
        for u in get_adj_nodes(amat, v):
            # mark on v's side of edge u-v: amat.loc[u, v]
            mark_at_v = amat.loc[u, v]   # mark at v on edge u-v
            mark_at_u = amat.loc[v, u]   # mark at u on edge u-v
 
            # Is u a child of v? (v -> u: mark_at_u = ARROW, mark_at_v = TAIL)
            u_is_child = (mark_at_u == ARROW and mark_at_v == TAIL)
            # Is u a parent of v? (u -> v: mark_at_v = ARROW, mark_at_u = TAIL)
            u_is_parent = (mark_at_v == ARROW and mark_at_u == TAIL)
 
            if via_child:
                # v was reached via one of its children → v is a potential collider
                # v is active as collider only if v ∈ z_ancestors
                if not _is_collider_active(v):
                    continue   # collider blocked — no propagation
                # Active collider: can propagate to parents and children
                if v not in evidence_set:
                    # Propagate to parents of v (ball goes up)
                    if u_is_parent:
                        new_state = (u, False)
                        if new_state not in visited:
                            queue.append(new_state)
                # Propagate to children of v as well (through active collider)
                if u_is_child:
                    new_state = (u, True)
                    if new_state not in visited:
                        queue.append(new_state)
                # Bidirected / circle edges: treat as potentially both directions
                if not u_is_parent and not u_is_child:
                    for via in (True, False):
                        ns = (u, via)
                        if ns not in visited:
                            queue.append(ns)
 
            else:
                # v was reached via a parent → v is a non-collider on this path
                # Non-collider v is active only if v ∉ evidence
                if v in evidence_set and v != target:
                    continue   # non-collider blocked by conditioning
                # Propagate to parents (ball goes up)
                if u_is_parent:
                    new_state = (u, False)
                    if new_state not in visited:
                        queue.append(new_state)
                # Propagate to children (ball goes down)
                if u_is_child:
                    new_state = (u, True)
                    if new_state not in visited:
                        queue.append(new_state)
                # Bidirected / circle edges
                if not u_is_parent and not u_is_child:
                    for via in (True, False):
                        ns = (u, via)
                        if ns not in visited:
                            queue.append(ns)
 
    return sorted(reachable - always_skip)

def make_path_specific_graph(
    amat: PAGMatrix,
    x: str,
    mediator: str,
    data: "pd.DataFrame | None" = None,
    x_star_name: "str | None" = None,
) -> "tuple[PAGMatrix, pd.DataFrame | None]":
    """
    Build the path-specific graph G_new for the path X → M → ... → Y.
 
    Adds X* to the graph and modifies X's edge to M, following:
 
    G_upper(X) — defines edges of X* (copy of X's outgoing/uncertain edges):
        X  -> v  (visible or invisible)  =>  X* ->  v
        X o-> v                           =>  X* o-> v
        X o-o v                           =>  X* o-o v
        X  <- v  or  X <-> v              =>  NOT added to X*
 
    G_lower(X) — modifies X's edge to mediator M only:
        X -> M  visible                   =>  edge removed entirely
        X -> M  invisible                 =>  X <-> M (bidirected)
        X o-> M                           =>  X <-> M (bidirected)
        All other edges of X preserved.
 
    Parameters
    ----------
    amat : PAGMatrix
    x : str
        The intervention variable X.
    mediator : str
        A possible child of x — must be in get_possible_children(amat, x).
    data : pd.DataFrame | None
        If provided, a column x_star_name is added with same values as x.
    x_star_name : str | None
        Name for the X* copy. Defaults to '{x}*'.
 
    Returns
    -------
    (G_new, data_copy)
        G_new     : PAGMatrix with all original nodes + X*, X modified.
        data_copy : copy of data with x_star column added (or None).
 
    Example
    -------
        G_new, data_new = make_path_specific_graph(amat, x='X', mediator='M1', data=data)
        # G_new nodes = original nodes + 'X*'
        # 'X*' has X's outgoing/uncertain edges (G_upper)
        # X's edge to M1 is removed or made bidirected (G_lower)
        # data_new['X*'] == data_new['X']
    """
    possible_ch = get_possible_children(amat, x)
    if mediator not in possible_ch:
        raise ValueError(
            f"'{mediator}' is not a possible child of '{x}'. "
            f"Possible children of '{x}': {possible_ch}"
        )
 
    x_star = x_star_name if x_star_name else f"{x}*"
    if x_star in amat.columns:
        raise ValueError(
            f"Name '{x_star}' already exists in the graph. "
            f"Provide a different x_star_name."
        )
 
    old_nodes = list(amat.columns)
    new_nodes = old_nodes + [x_star]
 
    # ---------------------------------------------------------------
    # Build G_new: copy all original edges, add empty X* row/column
    # ---------------------------------------------------------------
    G_new = pd.DataFrame(NONE, index=new_nodes, columns=new_nodes, dtype=int)
    G_new.attrs["dag_mode"] = amat.attrs.get("dag_mode", False)
    G_new.attrs["forced_roots"] = amat.attrs.get("forced_roots", set()) | {x_star}
    observed_aliases = dict(amat.attrs.get("observed_aliases", {}))
    observed_aliases[x_star] = x
    G_new.attrs["observed_aliases"] = observed_aliases
 
    for u in old_nodes:
        for v in old_nodes:
            G_new.loc[u, v] = amat.loc[u, v]
 

    mark_x_m = amat.loc[x, mediator]   # mark at v on edge X-v
    mark_m_x = amat.loc[mediator, x]

    # ---------------------------------------------------------------
    # G_lower(X): modify X's edge to mediator M
    # --------- ------------------------------------------------------

    G_new.loc[x_star, mediator] = mark_x_m
    G_new.loc[mediator, x_star] = mark_m_x

    # ---------------------------------------------------------------
    # G_upper(X): X* gets X's outgoing and uncertain edges only
    # ---------------------------------------------------------------

    # X -> v  (directed: ARROW at v, TAIL at X)
    if mark_x_m == ARROW and mark_m_x == TAIL:
        if is_visible_edge(amat, x, mediator):
            G_new.loc[x, mediator] = NONE
            G_new.loc[mediator, x] = NONE
        else:
            G_new.loc[x, mediator] = ARROW
            G_new.loc[mediator, x] = ARROW
 
    # X o-> v  (ARROW at v, CIRCLE at X)
    elif mark_x_m == ARROW and mark_m_x == CIRCLE:
        G_new.loc[x, mediator] = ARROW
        G_new.loc[mediator, x] = ARROW
 
    # All other edges of X (to non-mediator nodes) already copied above
 
    # ---------------------------------------------------------------
    # Data: add X* column with same values as X
    # ---------------------------------------------------------------
    data_copy = None
    if data is not None:
        data_copy = data.copy()
        if x in data_copy.columns:
            data_copy[x_star] = data_copy[x]
 
    clear_induced_cache()
    return G_new, data_copy, x_star



    
