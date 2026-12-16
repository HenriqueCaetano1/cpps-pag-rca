"""
pag_calculus.py  –  PAG manipulations and do-calculus rules.

Equivalent R: PAGCalculus.R

Mudanças em relação à versão anterior:
  - Usa PAGMatrix (pd.DataFrame) — colnames some de todas as assinaturas
    e de todas as chamadas a utils_df.
  - get_x_lower_manipulated_pag: get_visible_nodes_from_x chamada no PAG
    original (amat), não em amat_xlow já modificado (bug anterior).
  - rule1/rule2/rule3: w + z (concatenação com duplicatas) substituído por
    sorted(set(w) | set(z)), fiel ao c(w, z) do R.
  - rule3: induced_pag e get_possible_ancestors sem colnames avulso.
"""

from __future__ import annotations

from typing import List

from .PAGUtils import (
    PAGMatrix,
    ARROW,
    NONE,
    get_possible_ancestors,
    get_visible_nodes_from_x,
    induced_pag,
    is_m_separated,
)


# ---------------------------------------------------------------------------
# Manipulações do PAG
# ---------------------------------------------------------------------------

def get_x_upper_manipulated_pag(
    amat: PAGMatrix,
    xnames: List[str],
) -> PAGMatrix:
    """
    Manipulação XUpper: remove todas as arestas ENTRANDO em X.

    Uma aresta entra em xi se há arrowhead em xi:
        amat.loc[j, xi] == ARROW  (mark em xi na aresta j-xi)

    Equivalente R: getXUpperManipulatedPAG(amat, xnames)
    """
    amat_xupp: PAGMatrix = amat.copy()

    for xi in xnames:
        # nós j com arrowhead em xi  (aresta j *-> xi)
        in_nodes = amat_xupp.index[amat_xupp.loc[:, xi] == ARROW].tolist()

        if in_nodes:
            # remove mark em xi e mark em j
            amat_xupp.loc[in_nodes, xi] = NONE
            amat_xupp.loc[xi, in_nodes] = NONE

    return amat_xupp


def get_x_lower_manipulated_pag(
    amat: PAGMatrix,
    xnames: List[str],
) -> PAGMatrix:
    """
    Manipulação XLower: remove as arestas visíveis SAINDO de X.

    Equivalente R: getXLowerManipulatedPAG(amat, xnames)

    FIX: get_visible_nodes_from_x é calculado no PAG ORIGINAL (amat),
         não no amat_xlow já modificado.  O R faz:
             visNodes <- getVisibleNodesFromX(amat, xi_name)   # original
         e só depois remove do amat_xlow.
    """
    amat_xlow: PAGMatrix = amat.copy()

    for xi in xnames:
        # visibilidade avaliada no PAG original, não no amat_xlow
        vis_nodes = get_visible_nodes_from_x(amat, xi)

        if vis_nodes:
            amat_xlow.loc[vis_nodes, xi] = NONE
            amat_xlow.loc[xi, vis_nodes] = NONE

    return amat_xlow


# ---------------------------------------------------------------------------
# Regras do cálculo-do
# ---------------------------------------------------------------------------

def rule1(
    amat: PAGMatrix,
    x: List[str],
    y: List[str],
    z: List[str],
    w: List[str],
) -> bool:
    """
    Regra 1 do cálculo-do.

    X e Y são m-separados por W ∪ Z em P_{ov{W}}?

    Equivalente R: Rule1(amat, x, y, z, w)
    """
    amat_upp = get_x_upper_manipulated_pag(amat, w)

    # FIX: sorted(set(w) | set(z)) em vez de w + z (sem duplicatas, igual ao c(w,z) do R)
    return is_m_separated(amat_upp, x, y, sorted(set(w) | set(z)))


def rule2(
    amat: PAGMatrix,
    x: List[str],
    y: List[str],
    z: List[str],
    w: List[str],
) -> bool:
    """
    Regra 2 do cálculo-do.

    X e Y são m-separados por W ∪ Z em P_{ov{W}, un{X}}?

    Equivalente R: Rule2(amat, x, y, z, w)
    """
    amat_upp   = get_x_upper_manipulated_pag(amat, w)
    amat_lower = get_x_lower_manipulated_pag(amat_upp, x)

    return is_m_separated(amat_lower, x, y, sorted(set(w) | set(z)))


def rule3(
    amat: PAGMatrix,
    x: List[str],
    y: List[str],
    z: List[str],
    w: List[str],
) -> bool:
    """
    Regra 3 do cálculo-do.

    X e Y são m-separados por W ∪ Z em P_{ov{W}, ov{X(Z)}}
    onde X(Z) := X \\ PossAn(Z) em P_{V\\W}?

    Equivalente R: Rule3(amat, x, y, z, w)
    """
    # Grafo induzido em V \ W
    amat_vminusw: PAGMatrix = induced_pag(
        amat,
        sorted(set(amat.columns) - set(w)),
    )

    # Possíveis ancestrais de Z em P_{V\W}
    poss_an_z = get_possible_ancestors(amat_vminusw, z)

    # X(Z) = X \ PossAn(Z)
    x_of_z = sorted(set(x) - set(poss_an_z))

    # Manipulação upper em W ∪ X(Z)
    amat_upp = get_x_upper_manipulated_pag(
        amat,
        sorted(set(w) | set(x_of_z)),
    )

    return is_m_separated(amat_upp, x, y, sorted(set(w) | set(z)))