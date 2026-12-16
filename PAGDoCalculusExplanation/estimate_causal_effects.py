import networkx as nx
from .probUtils import *

def igraph_from_graphNel(graphN, latNodes):
    """
    graphN: networkx.DiGraph
    latNodes: list of latent node names
    """

    G = graphN.copy()

    # para cada nó latente, conectar seus dois filhos bidirecionalmente
    for n in latNodes:
        if n not in G:
            continue

        adj_list = list(G.successors(n))

        if len(adj_list) == 2:
            a, b = adj_list
            G.add_edge(a, b, description="U")
            G.add_edge(b, a, description="U")

    # remover nós latentes
    G.remove_nodes_from(latNodes)

    return G

def getVarCondProb(dat, out, vals, cdag=False):

    # Caso base: P(var | cond)
    if len(out.get("sumset", [])) == 0 and len(out.get("var", [])) > 0:

        allVars = out["var"]
        allConds = out.get("cond", [])

        if cdag:
            allVars = [c for c in dat.columns if c[0] in out["var"]]
            allConds = [c for c in dat.columns if c[0] in out["cond"]]

        return get_cond_prob(dat, allVars, allConds, vals)

    # Recursão
    else:

        if len(out.get("sumset", [])) > 0:
            return computeSum(dat, out.copy(), vals, cdag)

        elif out.get("product", False):
            return computeProduct(dat, out, vals, cdag)

        elif out.get("fraction", False):
            return computeFraction(dat, out, vals, cdag)

        else:
            raise ValueError("Unexpected ERROR!")

def computeFraction(dat, out, vals, cdag=False):

    if out.get("fraction", False):

        num = getVarCondProb(dat, out["num"], vals, cdag)
        den = getVarCondProb(dat, out["den"], vals, cdag)

        if den == 0:
            raise ValueError("Denominator has zero probability!")

        return num / den

    else:
        raise ValueError("Out has no fraction!")

def computeProduct(dat, out, vals, cdag=False):

    if out.get("product", False):

        partialProd = 1.0

        for child in out["children"]:
            partialProd *= getVarCondProb(dat, child, vals, cdag)

        return partialProd

    else:
        raise ValueError("Out has no product!")

import itertools

def computeSum(dat, out, vals, cdag=False):

    if len(out.get("sumset", [])) == 0:
        raise ValueError("Out has no sumset!")

    if not cdag:
        sumsetVars = out["sumset"]
    else:
        sumsetVars = [c for c in dat.columns if c[0] in out["sumset"]]

    # níveis reais das variáveis
    levels = [sorted(dat[v].unique()) for v in sumsetVars]

    # remover variáveis fixadas
    vals_row = vals.copy()
    for v in sumsetVars:
        if v in vals_row:
            del vals_row[v]

    partialSum = 0.0

    for combo in itertools.product(*levels):

        new_vals = vals_row.copy()

        for v, val in zip(sumsetVars, combo):
            new_vals[v] = val

        new_out = out.copy()
        new_out["sumset"] = []

        partialSum += getVarCondProb(dat, new_out, new_vals, cdag)

    return partialSum

def estimateInterDistCE(dat, out, vals, cdag=False):
    return getVarCondProb(dat, out["P"], vals, cdag)
