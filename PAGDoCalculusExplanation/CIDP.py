"""
cidp.py  –  Algorithm for identifying conditional causal effects from PAGs.

Decides whether P(y | do(x), z) is identifiable given a PAG and P(V).

Equivalent R: CIDP(amat, x, y, z, verbose=TRUE)

Mudanças em relação à versão anterior:
  - Usa PAGMatrix (pd.DataFrame) — colnames some da assinatura e de todas as
    chamadas internas a utils_df.
  - query_str construída ANTES dos loops com os valores originais de x e z,
    igual ao R (antes usava X/Z já modificados).
  - rule2 / get_bucket_list / get_possible_ancestors / induced_pag chamados
    sem colnames avulso.
  - Normalização condicional usa type="frac_cond" com query_key=frozenset(X_orig),
    igual à estrutura do R; sem root_key artificial com "__cidp_query__".
  - Retorno inclui Qexpr, consistente com idp().
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Optional, Set

from .IDP import idp
from .PAGUtils import (
    PAGMatrix,
    get_bucket_list,
    get_possible_ancestors,
    induced_pag,
)
from .PAGCalculus import rule2   # Rule2 do R


def cidp(
    amat: PAGMatrix,
    x: "str | List[str]",
    y: "str | List[str]",
    z: "str | List[str] | None" = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Identifica P(y | do(x), z) a partir de um PAG.

    Parameters
    ----------
    amat : PAGMatrix
        Adjacency matrix do PAG.
    x : str | list[str]
        Conjunto de tratamento X.  String é aceita e convertida para [str].
    y : str | list[str]
        Conjunto de desfecho Y.  String é aceita e convertida para [str].
    z : str | list[str] | None
        Conjunto de covariáveis Z.  None ou [] reduz ao caso não-condicional.
        String é aceita e convertida para [str].
    verbose : bool
        Se True, imprime mensagens de progresso.

    Returns
    -------
    dict com:
        'id'        – bool
        'query'     – str  P_X(Y|Z)
        'query_key' – frozenset  chave de entrada em Qop/Qexpr
        'Qop'       – dict[frozenset, Any]
        'Qexpr'     – dict[frozenset, str]

    Examples
    --------
    >>> cidp(amat, 'X', 'Y')            # sem condicionamento
    >>> cidp(amat, 'X', 'Y', 'Z')       # com condicionamento em Z
    >>> cidp(amat, ['X'], ['Y'], ['Z'])  # listas também funcionam
    """
    # Normalização: aceita string ou lista em x, y, z
    if isinstance(x, str):
        x = [x]
    if isinstance(y, str):
        y = [y]
    if isinstance(z, str):
        z = [z]

    # ------------------------------------------------------------------
    # Caso trivial: sem condicionamento  =>  delega para IDP
    # Equivalente R: if (is.null(z)) return(IDP(amat, x, y))
    # ------------------------------------------------------------------

    if not z:
        return idp(amat, x, y, verbose)

    # ------------------------------------------------------------------
    # Conjuntos de trabalho (mutáveis ao longo dos loops)
    # ------------------------------------------------------------------

    V: Set[str] = set(amat.columns)
    X: Set[str] = set(x)
    Y: Set[str] = set(y)
    Z: Set[str] = set(z)

    # ------------------------------------------------------------------
    # Query string — construída ANTES dos loops com os valores originais.
    # Equivalente R: query <- paste0(Pinterv, "(y | z)")  (antes dos whiles)
    # FIX: versão anterior construía depois dos loops, com X/Z já modificados.
    # ------------------------------------------------------------------

    Pinterv_orig = (
        f"P_{{{','.join(sorted(X))}}}" if X else "P"
    )
    query_str: str = (
        f"{Pinterv_orig}({','.join(sorted(Y))} | {','.join(sorted(Z))})"
    )

    # ------------------------------------------------------------------
    # Helpers internos
    # ------------------------------------------------------------------

    def _recompute_D() -> Set[str]:
        """
        PossAn(Y ∪ Z) no grafo induzido em V \ X.
        Equivalente R: d <- getPossAncestors(amat_vminusx, c(y, z))
        """
        amat_vminusx: PAGMatrix = induced_pag(amat, sorted(V - X))
        return set(get_possible_ancestors(amat_vminusx, sorted(Y | Z)))

    def check_cond_line2(buckets: List[List[str]], D: Set[str]) -> Optional[Set[str]]:
        """
        Retorna o primeiro bucket bi tal que bi ∩ D ≠ ∅  e  bi ⊄ D.
        Equivalente R: checkCondLine2
        """
        for bi in buckets:
            bi_set = set(bi)
            if bi_set & D and not bi_set <= D:
                return bi_set
        return None

    def check_cond_line9(
        Zpartition: List[Set[str]],
    ) -> Optional[int]:
        """
        Retorna o índice do primeiro Zi em Zpartition tal que
        Rule2(amat, X=Zi, Y=Y, Z=Z\\Zi, W=X).
        Equivalente R: checkCondLine9
        """
        for i, Zi in enumerate(Zpartition):
            if rule2(amat, sorted(Zi), sorted(Y), sorted(Z - Zi), sorted(X)):
                return i
        return None

    # ------------------------------------------------------------------
    # Buckets em P  (grafo completo, calculados uma vez)
    # Equivalente R: buckets <- getBucketList(amat)
    # ------------------------------------------------------------------

    buckets: List[List[str]] = get_bucket_list(amat)

    # ------------------------------------------------------------------
    # Lines 1–2: recomputar D e iterar enquanto existir bucket "crossing"
    # Equivalente R: while(!is.null(bi <- checkCondLine2(buckets, d)))
    # ------------------------------------------------------------------

    D: Set[str] = _recompute_D()

    while True:
        bi = check_cond_line2(buckets, D)
        if bi is None:
            break

        if verbose:
            print(f"bi={sorted(bi)} satisfies Cond Line 2")

        Xprime: Set[str] = bi & X
        W:      Set[str] = X - Xprime

        # Equivalente R: Rule2(amat, xprime, y, z, w)
        if rule2(amat, sorted(Xprime), sorted(Y), sorted(Z), sorted(W)):
            X = W
            Z = Z | Xprime
            D = _recompute_D()
        else:
            if verbose:
                print(
                    f"FAIL in Line 8 for B={sorted(bi)}"
                    f" and D={sorted(D)}"
                )
            return {"id": False, "query": query_str}

    # ------------------------------------------------------------------
    # Partição de Z pelos buckets
    # Equivalente R: for (bi in buckets) { inter <- intersect(bi, z); ... }
    # ------------------------------------------------------------------

    Zpartition: List[Set[str]] = [
        inter
        for bi in buckets
        if (inter := set(bi) & Z)
    ]

    # ------------------------------------------------------------------
    # Line 9: enquanto existir Zi tal que Rule2 permita absorvê-lo em X
    # Equivalente R: while(!is.null(zpid <- checkCondLine9(x, y, z, zpartition)))
    # ------------------------------------------------------------------

    while True:
        zpid = check_cond_line9(Zpartition)
        if zpid is None:
            break

        Zi = Zpartition[zpid]
        if verbose:
            print(f"zi={sorted(Zi)} satisfies Cond Line 9")

        X = X | Zi
        Z = Z - Zi
        Zpartition.pop(zpid)

    # ------------------------------------------------------------------
    # IDP incondicional:  P_X(Y, Z)
    # Equivalente R: ret <- IDP(amat, x, c(y, z))
    # ------------------------------------------------------------------

    ret = idp(amat, sorted(X), sorted(Y | Z), verbose)

    if not ret["id"]:
        return {"id": False, "query": query_str}

    # ------------------------------------------------------------------
    # Normalização condicional:  P_X(Y|Z) = P_X(Y,Z) / Σ_Y P_X(Y,Z)
    #
    # Equivalente R:
    #   den <- paste0("\\sum_{y}", ret$query)
    #   ret$Qexpr[[query]] <- paste0("\\frac{", ret$query,"}{", den, "}")
    #   ret$Qop[[query]]   <- list(type="frac_cond",
    #                              param=list(den.sumset=y, prob=ret$query))
    #
    # A chave query_key = frozenset(X_original) identifica P_X(Y|Z) no Qop,
    # análogo à string `query` que o R usa como chave em Qexpr/Qop.
    # FIX: versão anterior usava root_key artificial "__cidp_query__".
    # ------------------------------------------------------------------

    Qop:   Dict[FrozenSet, Any] = ret["Qop"]
    Qexpr: Dict[FrozenSet, str] = ret["Qexpr"]

    # Chave da query incondicional retornada pelo IDP
    uncond_key: FrozenSet[str] = ret["query_key"]   # frozenset(X_final)
    uncond_expr: str           = Qexpr.get(uncond_key, ret["query"])

    # Chave para a query condicional final
    query_key: FrozenSet[str] = frozenset(x)        # X originais

    # COLLISION BUG (same as in idp.py):
    # When D = V\X, uncond_key = frozenset(X) = query_key.
    # Writing Qop[query_key] = frac_cond(prob=uncond_key) creates a
    # self-referential cycle: query_key -> frac_cond -> query_key.
    # Fix: if they collide, move the uncond entry to a sentinel key.
    if uncond_key == query_key:
        sentinel_key: FrozenSet = frozenset(uncond_key | {"__cidp_uncond__"})
        if uncond_key in Qop:
            Qop[sentinel_key]   = Qop.pop(uncond_key)
            Qexpr[sentinel_key] = Qexpr.pop(uncond_key, uncond_expr)
        uncond_key  = sentinel_key
        uncond_expr = Qexpr.get(sentinel_key, uncond_expr)

    den_expr = f"\\sum_{{{','.join(sorted(Y))}}}{uncond_expr}"

    Qexpr[query_key] = f"\\frac{{{uncond_expr}}}{{{den_expr}}}"
    Qop[query_key]   = {
        "type":  "frac_cond",
        "param": {
            "den_sumset": Y,           # variáveis a somar no denominador
            "prob":       uncond_key,  # aponta para P_X(Y,Z) — nunca == query_key
        },
    }

    return {
        "id":        True,
        "query":     query_str,
        "query_key": query_key,
        "Qop":       Qop,
        "Qexpr":     Qexpr,
    }