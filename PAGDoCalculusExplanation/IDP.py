"""
idp.py  –  Algorithm for identifying marginal causal effects from PAGs.

Decides whether P(y | do(x)) is identifiable given a PAG and P(V).

Equivalent R: IDP(amat, x, y, verbose=FALSE)

Mudanças em relação à versão anterior:
  - Usa PAGMatrix (pd.DataFrame com index/columns = var names) em vez de
    np.ndarray + colnames separado.  Todas as chamadas a utils_df passam
    só o(s) DataFrame(s) — sem colnames avulso.
  - induced_pag(amat, subset) retorna diretamente um PAGMatrix; sem ["amat"].
  - Chaves de QOpList/QExprList são frozenset consistentes em todo lugar;
    sem root_key artificial com "__query__".
  - return explícito após Prop 7 (bug: caía no raise sem ele).
  - visited_states checat interv_key (frozenset) e não (C,T), evitando
    retorno prematuro quando o mesmo Q[interv] já foi populado por outro ramo.
  - Assinatura: idp(amat, x, y)  — igual ao R IDP(amat, x, y).
"""

from __future__ import annotations

from typing import Any, Dict, FrozenSet, List, Set

from .PAGUtils import (
    PAGMatrix,
    get_bucket_list,
    get_pc_component_A,
    get_possible_ancestors,
    get_possible_descendants,
    get_region,
    induced_pag,
    get_bucket
)


def idp(
    amat: PAGMatrix,
    x: "str | List[str]",
    y: "str | List[str]",
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Identifica P(y | do(x)) a partir de um PAG.

    Parameters
    ----------
    amat : PAGMatrix
        Adjacency matrix do PAG (pd.DataFrame com index == columns == var names).
    x : str | list[str]
        Conjunto de tratamento X.  String é aceita e convertida para [str].
    y : str | list[str]
        Conjunto de desfecho Y.  String é aceita e convertida para [str].
    verbose : bool
        Se True, imprime mensagens de progresso.

    Returns
    -------
    dict com:
        'id'       – bool: P(y|do(x)) é identificável?
        'query'    – str:  string da query, e.g. "P_{X}(Y)"
        'query_key'– frozenset: chave de entrada em Qop/Qexpr para a query
        'Qop'      – dict[frozenset, Any]: operações de identificação
        'Qexpr'    – dict[frozenset, str]: expressões em string (LaTeX-like)
    """
    # Normalização: aceita string ou lista
    if isinstance(x, str):
        x = [x]
    if isinstance(y, str):
        y = [y]

    # ------------------------------------------------------------------
    # Conjuntos globais
    # ------------------------------------------------------------------

    V: Set[str] = set(amat.columns)
    X: Set[str] = set(x)
    Y: Set[str] = set(y)

    QExprList: Dict[FrozenSet[str], Any] = {}
    QOpList:   Dict[FrozenSet[str], Any] = {}

    # ------------------------------------------------------------------
    # Grafo induzido V \ X  e ancestrais possíveis de Y nele
    # ------------------------------------------------------------------

    amat_vminusx: PAGMatrix = induced_pag(amat, sorted(V - X))

    D: Set[str] = set(get_possible_ancestors(amat_vminusx, sorted(Y)))
    D_minus_Y: Set[str] = D - Y

    # ------------------------------------------------------------------
    # IDENTIFY recursivo
    # ------------------------------------------------------------------

    def identify(C: Set[str], T: Set[str]) -> None:
        """
        Computa Q[C] a partir de Q[T].

        Equivalente R: identify(c, t)   (closure dentro de IDP)

        Chave de Q[C] em QOpList/QExprList:
            interv_key = frozenset(V \ C)
            (conjunto de variáveis que estão sendo intervencionadas para obter Q[C])
        """

        if verbose:
            print(f"#### Computing Q[{sorted(C)}] from Q[{sorted(T)}]")

        interv_set: Set[str]          = V - C
        interv_key: FrozenSet[str]    = frozenset(interv_set)

        # Sem guard de `interv_key in QOpList` aqui.
        #
        # O guard foi removido porque a Prop6 escreve new_key no QOpList
        # ANTES de chamar identify(C, T_minus_B). Quando a chamada recursiva
        # tem o mesmo interv_key que new_key (ex: identify({X},{X}) com
        # interv_key={Y,Z,M1,M2} após Prop6 já ter escrito esse key),
        # o guard causava retorno prematuro sem escrever o caso trivial correto,
        # deixando o QOpList com uma entrada Prop6 auto-referencial => FAIL incorreto.
        #
        # A recursão termina naturalmente porque |T| decresce estritamente a cada
        # chamada (Prop6 reduz T para T\B com B≠∅; Prop7 reduz C).
        # O R não tem esse guard e funciona corretamente.

        # ------------------------------------------------------------------
        # Caso base: C = ∅  =>  Q[∅] = 1
        # ------------------------------------------------------------------

        if not C:
            if verbose:
                print("Returning 1")
            QExprList[interv_key] = 1
            QOpList[interv_key]   = 1
            return

        # ------------------------------------------------------------------
        # Caso trivial: T ⊆ C  =>  Q[C] = Q[T] = P_{V\T}
        # Equivalente R: length(setdiff(t, c)) == 0
        # ------------------------------------------------------------------

        if T.issubset(C):
            if verbose:
                print("Returning Q[C] = Q[T]")
            # O caso trivial SEMPRE sobrescreve, mesmo que interv_key já exista.
            #
            # A Prop6 escreve new_key = frozenset(V - T_minus_B) ANTES de chamar
            # identify(C, T_minus_B). Quando T_minus_B == C (i.e., T == C ∪ B),
            # o interv_key do caso trivial coincide com new_key da Prop6.
            # O `if interv_key not in QOpList` anterior impedia a escrita do valor
            # trivial correto, deixando o QOpList com a entrada Prop6 (errada).
            #
            # O caso trivial T⊆C é a condição de parada mais específica do algoritmo
            # e sempre produz o valor semanticamente correto Q[C]=Q[T]=P_{V\T}.
            # Equivalente R: o R não tem esse guard e sempre escreve.
            Pinterv = (
                f"P_{{{','.join(sorted(interv_set))}}}"
                if interv_set else "P"
            )
            QExprList[interv_key] = f"{Pinterv}({','.join(sorted(T))})"
            QOpList[interv_key]   = {
                "type":  "none",
                "param": {"interv": interv_set, "var": T},
            }
            return

        # ------------------------------------------------------------------
        # Grafos induzidos
        # ------------------------------------------------------------------

        amat_T: PAGMatrix = induced_pag(amat, sorted(T))
        amat_C: PAGMatrix = induced_pag(amat, sorted(C))

        T_minus_C: Set[str]    = T - C
        buckets_T: List[List[str]] = get_bucket_list(amat_T)

        # ------------------------------------------------------------------
        # Proposição 6
        # Equivalente R: primeiro loop for (b_t in buckets_t)
        # ------------------------------------------------------------------

        for b_T in buckets_T:
            B: Set[str] = set(b_T)

            if not B.issubset(T_minus_C):
                continue

            # pc-componente de B em P_T  (amat_v=amat_T, amat=amat)
            pcb: Set[str] = set(
                get_pc_component_A(amat_v=amat_T, amat=amat, nodes_a=sorted(B))
            )

            # possíveis descendentes de B no grafo induzido em T
            possDeB: Set[str] = set(
                get_possible_descendants(amat_T, sorted(B))
            )

            if not (pcb & possDeB).issubset(B):
                continue

            if verbose:
                print(f"Prop6 satisfied for bucket {sorted(B)}")

            T_minus_B: Set[str]         = T - B
            new_interv: Set[str]        = V - T_minus_B
            new_key: FrozenSet[str]     = frozenset(new_interv)
            V_minus_T: Set[str]         = V - T

            # Q[T\B] = P_{V\T}(T) / P_{V\T}(B | T \ possDeB)
            P_vminust = (
                f"P_{{{','.join(sorted(V_minus_T))}}}"
                if V_minus_T else "P"
            )
            den_cond: Set[str] = T - possDeB

            QOpList[new_key] = {
                "type": "prop6",
                "param": {
                    "interv":   V_minus_T,
                    "num_var":  T,
                    "den_var":  B,
                    "den_cond": den_cond,
                },
            }
            QExprList[new_key] = (
                f"\\frac{{{P_vminust}({','.join(sorted(T))})}}"
                f"{{{P_vminust}({','.join(sorted(B))} | {','.join(sorted(den_cond))})}}"
            )

            identify(C, T_minus_B)
            return

        # ------------------------------------------------------------------
        # Proposição 7
        # Equivalente R: segundo loop for (b_t in buckets_t)
        # ------------------------------------------------------------------

        for b_T in buckets_T:
            B: Set[str] = set(b_T)

            if not B.issubset(C):
                continue

            # Definição 6 (paper): region R^C_B = união dos BUCKETS (em P, grafo completo)
            # que contêm nós do pc-componente de B em P_C (subgrafo induzido em C).
            #
            # BUG anterior: get_region(amat_v=amat_C, amat=amat_FULL) passava o grafo
            # completo como `amat`, fazendo get_pc_component_A iterar sobre todos os nós
            # de V (via amat.columns) e incluir nós fora de C no pc-componente.
            #
            # FIX: duas etapas separadas:
            #   1. pc-componente: amat=amat_C  (restrito a C, igual a "em P_C")
            #   2. bucket lookup: get_bucket(amat, comp) com o grafo completo
            #
            # Equivalente R: getPCComponentA(amat, amat_c, b_t) onde amat_c é induzido
            # em C, seguido de getBucket(amat, comp) com o amat completo.

            def _region_in_C(nodes: List[str]) -> Set[str]:
                pcc = get_pc_component_A(
                    amat_v=amat_C, amat=amat_C, nodes_a=nodes
                )
                region: Set[str] = set()
                for comp in pcc:
                    region.update(get_bucket(amat, comp))
                return region

            region_B: Set[str] = _region_in_C(sorted(B))

            if region_B == C:
                continue

            if verbose:
                print(f"Prop7 satisfied for bucket {sorted(B)}")
                print(f"  R_B          = {sorted(region_B)}")

            C_minus_region_B: Set[str] = C - region_B

            region_C_minus: Set[str] = _region_in_C(sorted(C_minus_region_B))

            region_inter: Set[str] = region_B & region_C_minus

            if verbose:
                print(f"  R_C\\R_B      = {sorted(region_C_minus)}")
                print(f"  R_B ∩ R_C\\R_B = {sorted(region_inter)}")

            # Chaves de intervenção para cada sub-query
            rb_key:    FrozenSet[str] = frozenset(V - region_B)
            rcmb_key:  FrozenSet[str] = frozenset(V - region_C_minus)
            rinter_key: FrozenSet[str] = frozenset(V - region_inter)

            identify(region_B,      T)
            identify(region_C_minus, T)
            identify(region_inter,  T)

            # Q[C] = (Q[R_B] * Q[R_{C\R_B}]) / Q[R_inter]
            def _fmt(key: FrozenSet[str]) -> str:
                interv = set(key)
                return f"P_{{{','.join(sorted(interv))}}}" if interv else "P"

            QExprList[interv_key] = (
                f"\\frac{{{_fmt(rb_key)} \\cdot {_fmt(rcmb_key)}}}"
                f"{{{_fmt(rinter_key)}}}"
            )
            QOpList[interv_key] = {
                "type": "prop7",
                "param": {
                    "num1": rb_key,
                    "num2": rcmb_key,
                    "den":  rinter_key,
                },
            }

            return  # FIX: return explícito — sem ele caía no raise

        # ------------------------------------------------------------------
        # Falha
        # ------------------------------------------------------------------

        raise RuntimeError(
            f"Q[{sorted(C)}] is not identifiable from Q[{sorted(T)}]"
        )

    # ------------------------------------------------------------------
    # Execução principal
    # ------------------------------------------------------------------

    try:
        identify(D, V)   # Computa Q[D] = P_{V\D}
        id_result = True
    except RuntimeError as err:
        if verbose:
            print("FAIL:", err)
        id_result = False

    # ------------------------------------------------------------------
    # String da query  P_X(Y)
    # Equivalente R: query <- paste0(Pinterv, "(", paste0(y, ...), ")")
    # ------------------------------------------------------------------

    query_str: str = (
        f"P_{{{','.join(sorted(X))}}}({','.join(sorted(Y))})"
        if X else
        f"P({','.join(sorted(Y))})"
    )

    if not id_result:
        return {"id": False, "query": query_str}

    # ------------------------------------------------------------------
    # Query final: P_X(Y) = Σ_{D\Y} Q[D]
    # Chave de Q[D]:  frozenset(V \ D)
    # Chave da query: frozenset(X)   (= V \ (V\X), interv = X)
    # Equivalente R:  QExprList[[query]] e QOpList[[query]]
    # ------------------------------------------------------------------

    QD_key:    FrozenSet[str] = frozenset(V - D)
    query_key: FrozenSet[str] = frozenset(X)

    if D_minus_Y:
        # Precisa somar sobre D \ Y.
        #
        # COLLISION BUG: when D = V \ X (all non-X nodes are ancestors of Y),
        # QD_key = frozenset(V - D) = frozenset(X) = query_key.
        # Writing QOpList[query_key] = sumset(interv=QD_key) creates a
        # self-referential cycle: query_key -> sumset -> query_key.
        # The evaluator then recurses infinitely and kills the Jupyter kernel.
        #
        # FIX: when QD_key == query_key, move the real Q[D] computation to
        # an intermediate key that cannot collide with any natural key
        # (natural keys are frozensets of variable names only).
        if QD_key == query_key:
            # Use a sentinel intermediate key for Q[D]
            qd_interv_key: FrozenSet = frozenset(QD_key | {"__qd_interv__"})
            if QD_key in QOpList:
                QOpList[qd_interv_key]   = QOpList.pop(QD_key)
                QExprList[qd_interv_key] = QExprList.pop(QD_key, "?")
        else:
            qd_interv_key = QD_key

        QOpList[query_key] = {
            "type": "sumset",
            "param": {
                "sumset": D_minus_Y,
                "interv": qd_interv_key,   # points to Q[D], never == query_key
            },
        }
        QExprList[query_key] = (
            f"\\sum_{{{','.join(sorted(D_minus_Y))}}}"
            + QExprList.get(qd_interv_key, "?")
        )
    else:
        # D = Y: a query é exatamente Q[D], copia a entrada
        QOpList[query_key]   = QOpList[QD_key]
        QExprList[query_key] = QExprList.get(QD_key, "?")
        # Remove a entrada duplicada com chave QD_key (≠ query_key)
        if QD_key != query_key:
            QOpList.pop(QD_key, None)
            QExprList.pop(QD_key, None)

    return {
        "id":        True,
        "query":     query_str,
        "query_key": query_key,
        "Qop":       QOpList,
        "Qexpr":     QExprList,
    }