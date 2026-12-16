def compile_qop(qop_dict, root_key):

    expr = _compile_node(qop_dict, root_key)
    expr = simplify(expr)
    return expr


def _compile_node(qop_dict, key):

    node = qop_dict[key]

    if node == 1:
        return {"type": "const", "value": 1.0}

    t = node["type"]

    if t == "prop6":
        return expand_prop6(node["param"])

    if t == "prop7":
        return expand_prop7(node["param"])

    if t == "sumset":
        return expand_sumset(qop_dict, key, node["param"])

    raise ValueError(f"Unknown node type: {t}")

def expand_prop6(param):

    numerator = {
        "type": "prob",
        "vars": sorted(param["num_var"]),
        "cond": sorted(param["interv"])
    }

    denominator = {
        "type": "prob",
        "vars": sorted(param["den_var"]),
        "cond": sorted(param["interv"] | param["den_cond"])
    }

    return {
        "type": "fraction",
        "num": numerator,
        "den": denominator
    }

def expand_prop7(param):

    factors = [{
        "type": "prob",
        "vars": param["num1"],
        "cond": []
    },
    {
        "type": "prob",
        "vars": param["num2"],
        "cond": []
    }
    ]

    numerator = {
        "type": "product",
        "factors": factors
    }
    

    denominator = {
        "type": "prob",
        "vars": param["den"],
        "cond": []
    }

    return {
        "type": "fraction",
        "num": numerator,
        "den": denominator
    }

def expand_sumset(qop_dict, root_key, param):

    sumset = param["sumset"]

    # Filtrar nós internos
    internal_keys = [
        k for k, v in qop_dict.items()
        if k != root_key and v != 1
    ]

    intervention_keys = param["interv"]

    factors = []

    for k in intervention_keys:
        compiled = compile_qop(qop_dict, k)
        factors.append(compiled)

    product_expr = {
        "type": "product",
        "factors": factors
    }

    return {
        "type": "sum",
        "sumset": sumset,
        "expr": product_expr
    }

def simplify(expr):

    prev = None
    current = expr

    while prev != current:

        prev = current

        current = _simplify_recursive(current)
        current = simplify_sums(current)
        current = normalize_to_single_fraction(current)
        current = cancel_global_fraction(current)
        current = rebuild_conditionals(current)

    return current

def simplify_sums(expr):

    if expr["type"] == "sum":

        sumset = set(expr["sumset"])
        inner = simplify(expr["expr"])  # importante!

        # -----------------------------
        # 1. Tirar constantes da soma
        # -----------------------------
        if inner["type"] == "fraction":

            num = inner["num"]
            den = inner["den"]

            den_vars = collect_vars(den)

            if sumset.isdisjoint(den_vars):

                return simplify({
                    "type": "fraction",
                    "num": {
                        "type": "sum",
                        "sumset": list(sumset),
                        "expr": num
                    },
                    "den": den
                })

        # -----------------------------
        # 2. Produto dentro da soma
        # -----------------------------
        if inner["type"] == "product":

            independent = []
            dependent = []

            for f in inner["factors"]:
                if sumset.intersection(collect_vars(f)):
                    dependent.append(f)
                else:
                    independent.append(f)

            if dependent:

                new_sum = {
                    "type": "sum",
                    "sumset": list(sumset),
                    "expr": {
                        "type": "product",
                        "factors": dependent
                    } if len(dependent) > 1 else dependent[0]
                }

                if independent:
                    return simplify({
                        "type": "product",
                        "factors": independent + [new_sum]
                    })

                return simplify(new_sum)

        # -----------------------------
        # 3. Marginalização direta
        # -----------------------------
        if inner["type"] == "prob":

            vars_set = set(inner["vars"])

            if sumset.issubset(vars_set):

                remaining = list(vars_set - sumset)

                if not remaining:
                    return {"type": "const", "value": 1.0}

                return {
                    "type": "prob",
                    "vars": sorted(remaining),
                    "cond": inner["cond"]
                }

        return {
            "type": "sum",
            "sumset": list(sumset),
            "expr": inner
        }

    return expr

def collect_vars(expr):

    if expr["type"] == "prob":
        return set(expr["vars"]) | set(expr["cond"])

    if expr["type"] == "product":
        s = set()
        for f in expr["factors"]:
            s |= collect_vars(f)
        return s

    if expr["type"] == "fraction":
        return collect_vars(expr["num"]) | collect_vars(expr["den"])

    return set()

def rebuild_conditionals(expr):

    t = expr["type"]

    if t == "prob" or t == "const":
        return expr

    if t == "product":
        return {
            "type": "product",
            "factors": [rebuild_conditionals(f) for f in expr["factors"]]
        }

    if t == "sum":
        return {
            "type": "sum",
            "sumset": expr["sumset"],
            "expr": rebuild_conditionals(expr["expr"])
        }

    if t == "fraction":

        num = rebuild_conditionals(expr["num"])
        den = rebuild_conditionals(expr["den"])

        if num["type"] == "prob" and den["type"] == "prob":

            if not num["cond"] and not den["cond"]:

                num_vars = set(num["vars"])
                den_vars = set(den["vars"])

                if den_vars.issubset(num_vars) and num_vars != den_vars:

                    remaining = sorted(list(num_vars - den_vars))

                    return {
                        "type": "prob",
                        "vars": remaining,
                        "cond": sorted(list(den_vars))
                    }

        return {
            "type": "fraction",
            "num": num,
            "den": den
        }

    return expr

def flatten_product(expr):
    if expr["type"] != "product":
        return [expr]

    factors = []
    for f in expr["factors"]:
        if f["type"] == "product":
            factors.extend(flatten_product(f))
        else:
            factors.append(f)
    return factors


def cancel_global_fraction(expr):

    if expr["type"] != "fraction":
        return expr

    num_factors = flatten_product(expr["num"])
    den_factors = flatten_product(expr["den"])

    remaining_num = []
    remaining_den = den_factors.copy()

    for nf in num_factors:
        if nf in remaining_den:
            remaining_den.remove(nf)
        else:
            remaining_num.append(nf)

    if not remaining_den:
        if len(remaining_num) == 0:
            return {"type": "const", "value": 1.0}
        if len(remaining_num) == 1:
            return remaining_num[0]
        return {"type": "product", "factors": remaining_num}

    return {
        "type": "fraction",
        "num": {"type": "product", "factors": remaining_num},
        "den": {"type": "product", "factors": remaining_den}
    }

def _simplify_recursive(expr):

    t = expr["type"]

    if t in ["const", "prob"]:
        return expr

    if t == "product":
        factors = [_simplify_recursive(f) for f in expr["factors"]]

        # remover 1
        factors = [
            f for f in factors
            if not (f["type"] == "const" and f["value"] == 1.0)
        ]

        if len(factors) == 0:
            return {"type": "const", "value": 1.0}

        if len(factors) == 1:
            return factors[0]

        return {"type": "product", "factors": factors}

    if t == "fraction":
        num = _simplify_recursive(expr["num"])
        den = _simplify_recursive(expr["den"])

        # 0 / X
        if num["type"] == "const" and num["value"] == 0:
            return num

        # X / 1
        if den["type"] == "const" and den["value"] == 1:
            return num

        # X / X
        if num == den:
            return {"type": "const", "value": 1.0}

        # expansão joint contra condicional
        expanded = expand_joint_against_conditional(num, den)
        if expanded is not None:
            return _simplify_recursive(expanded)

        return {"type": "fraction", "num": num, "den": den}

    if t == "sum":

        inner = _simplify_recursive(expr["expr"])
        sumset = set(expr["sumset"])

        # ------------------------------
        # Caso 1: ∑_z P(x,z) = P(x)
        # ------------------------------
        if inner["type"] == "prob":

            vars_set = set(inner["vars"])

            if sumset.issubset(vars_set):

                remaining = list(vars_set - sumset)

                if len(remaining) == 0:
                    return {"type": "const", "value": 1.0}

                return {
                    "type": "prob",
                    "vars": sorted(remaining),
                    "cond": inner["cond"]
                }

        # ------------------------------
        # Caso 2: ∑_z produto(...)
        # ------------------------------
        if inner["type"] == "product":

            independent = []
            dependent = []

            for f in inner["factors"]:
                if f["type"] == "prob" and sumset.intersection(set(f["vars"])):
                    dependent.append(f)
                else:
                    independent.append(f)

            if len(dependent) == 1 and dependent[0]["type"] == "prob":

                dep_vars = set(dependent[0]["vars"])

                if sumset.issubset(dep_vars):

                    remaining = list(dep_vars - sumset)

                    new_prob = {
                        "type": "prob",
                        "vars": sorted(remaining),
                        "cond": dependent[0]["cond"]
                    }

                    if len(independent) == 0:
                        return new_prob

                    return {
                        "type": "product",
                        "factors": independent + [new_prob]
                    }

        return {
            "type": "sum",
            "sumset": list(sumset),
            "expr": inner
        }

def expand_joint_against_conditional(num, den):

    if num["type"] != "prob" or den["type"] != "prob":
        return None

    num_vars = set(num["vars"])
    den_vars = set(den["vars"])
    den_cond = set(den["cond"])

    # caso P(A,B,C) / P(A|B,C)
    if den_vars.union(den_cond) == num_vars:

        remaining = list(num_vars - den_vars)

        return {
            "type": "fraction",
            "num": {
                "type": "product",
                "factors": [
                    den,
                    {
                        "type": "prob",
                        "vars": sorted(remaining),
                        "cond": []
                    }
                ]
            },
            "den": den
        }

    return None

def normalize_to_single_fraction(expr):

    if expr["type"] == "fraction":
        return expr

    if expr["type"] == "product":

        global_num = []
        global_den = []

        for f in expr["factors"]:
            f = normalize_to_single_fraction(f)

            if f["type"] == "fraction":
                global_num.append(f["num"])
                global_den.append(f["den"])
            else:
                global_num.append(f)

        return {
            "type": "fraction",
            "num": {
                "type": "product",
                "factors": global_num
            },
            "den": {
                "type": "product",
                "factors": global_den
            }
        }

    return {
        "type": "fraction",
        "num": expr,
        "den": {"type": "const", "value": 1.0}
    }

def cancel_global_fraction(expr):

    if expr["type"] != "fraction":
        return expr

    num = expr["num"]
    den = expr["den"]

    if num["type"] == "product":
        num_factors = list(num["factors"])
    else:
        num_factors = [num]

    if den["type"] == "product":
        den_factors = list(den["factors"])
    else:
        den_factors = [den]

    remaining_num = []
    remaining_den = den_factors.copy()

    for nf in num_factors:
        if nf in remaining_den:
            remaining_den.remove(nf)
        else:
            remaining_num.append(nf)

    if not remaining_den:
        if len(remaining_num) == 0:
            return {"type": "const", "value": 1.0}
        if len(remaining_num) == 1:
            return remaining_num[0]
        return {"type": "product", "factors": remaining_num}

    return {
        "type": "fraction",
        "num": {"type": "product", "factors": remaining_num},
        "den": {"type": "product", "factors": remaining_den}
    }

def expression_to_latex(expr):
    t = expr["type"]

    if t == "const":
        return str(expr["value"])

    if t == "prob":
        vars_str = ",".join(expr["vars"])
        cond = expr.get("cond", [])

        if cond:
            cond_str = ",".join(cond)
            return f"P({vars_str} \\mid {cond_str})"
        else:
            return f"P({vars_str})"

    if t == "fraction":
        num = expression_to_latex(expr["num"])
        den = expression_to_latex(expr["den"])
        return f"\\frac{{{num}}}{{{den}}}"

    if t == "product":
        factors = [
            expression_to_latex(f)
            for f in expr["factors"]
        ]
        return " \\cdot ".join(factors)

    if t == "sum":
        sumset = ",".join(expr["sumset"])
        inner = expression_to_latex(expr["expr"])
        return f"\\sum_{{{sumset}}} {inner}"

    raise ValueError("Unknown expression type")



def simplify(expr):

    prev = None
    current = expr

    while prev != current:
        prev = current

        #current = simplify_structural(current)
        current = simplify_full(current)

    return current


def simplify_structural(expr):

    prev = None
    current = expr

    while prev != current:
        prev = current
        current = simplify_step(current)

    return current

def simplify_full(expr):

    prev = None
    current = expr

    while prev != current:
        prev = current
        print(f"In: {current}")
        current = simplify_structural(current)
        print(f"Structural Simplification: {current}")
        current = eliminate_conditional_in_denominator(current)
        print(f"eliminate_conditional_in_denominator Simplification: {current}")
        #current = semantic_prob_simplify(current)
        print(f"semantic_prob_simplify Simplification: {current}")
        current = fraction_to_conditional(current)
        current = push_sum_through_fraction(current)
        print(f"push_sum_through_fraction Simplification: {current}")
        #current = sum_of_conditional(current)
        print(f"sum_of_conditional Simplification: {current}")
        #current = semantic_prob_simplify(current)
        #current = collapse_chain_rule(current)

    print(f"Out: {current}")
    return current

def simplify_step(expr):

    t = expr["type"]

    if t == "const":
        return expr

    if t == "prob":
        return simplify_prob(expr)

    if t == "fraction":
        return simplify_fraction(expr)

    if t == "product":
        return simplify_product(expr)

    if t == "sum":
        return simplify_sum(expr)

    return expr

def simplify_prob(expr):

    vars_ = sorted(set(expr["vars"]))
    cond_ = sorted(set(expr["cond"]))

    # remover redundância P(X | X,Z)
    vars_ = [v for v in vars_ if v not in cond_]

    # P(nothing | Z) = 1
    if len(vars_) == 0:
        return {"type": "const", "value": 1.0}

    return {
        "type": "prob",
        "vars": vars_,
        "cond": cond_
    }

def simplify_product(expr):

    factors = []

    for f in expr["factors"]:
        sf = simplify(f)

        if sf["type"] == "product":
            factors.extend(sf["factors"])
        else:
            factors.append(sf)

    # remover constantes 1
    factors = [f for f in factors
               if not (f["type"] == "const" and f["value"] == 1)]

    if not factors:
        return {"type": "const", "value": 1.0}

    if len(factors) == 1:
        return factors[0]

    return {"type": "product", "factors": factors}

def simplify_fraction(expr):

    num = simplify(expr["num"])
    den = simplify(expr["den"])

    # Cancelamento trivial
    if num == den:
        return {"type": "const", "value": 1.0}

    # CASO 1: P(A,B)/P(B|A) = P(A)
    if num["type"] == "prob" and den["type"] == "prob":

        num_vars = set(num["vars"])
        num_cond = set(num["cond"])

        den_vars = set(den["vars"])
        den_cond = set(den["cond"])

        # precisamos de P(V) no numerador (sem cond)
        if len(num_cond) == 0:

            # verificar se V = den_vars ∪ den_cond
            if num_vars == den_vars.union(den_cond):

                # resultado = P(den_cond)
                if len(den_cond) == 0:
                    return {"type": "const", "value": 1.0}

                return {
                    "type": "prob",
                    "vars": list(den_cond),
                    "cond": []
                }

    # CASO 2: regra condicional clássica
    if num["type"] == "prob" and den["type"] == "prob":

        if set(den["vars"]).issubset(set(num["vars"])) \
           and set(den["cond"]) == set(num["cond"]):

            new_vars = list(set(num["vars"]) - set(den["vars"]))

            return simplify_prob({
                "type": "prob",
                "vars": new_vars,
                "cond": num["cond"] + den["vars"]
            })

    return {
        "type": "fraction",
        "num": num,
        "den": den
    }

def simplify_sum(expr):

    inner = simplify(expr["expr"])
    sumset = set(expr["sumset"])

    # soma de constante
    if inner["type"] == "const":
        return inner

    # 🔥 CASO 1: sum_z P(X,z | Y)
    if inner["type"] == "prob":

        vars_ = set(inner["vars"])
        cond_ = set(inner["cond"])

        # remover variáveis marginalizadas
        new_vars = vars_ - sumset

        # se estamos somando todas as vars → 1
        if len(new_vars) == 0:
            return {"type": "const", "value": 1.0}

        return simplify_prob({
            "type": "prob",
            "vars": list(new_vars),
            "cond": list(cond_)
        })

    # 🔥 CASO 2: sum_z product(...)
    if inner["type"] == "product":

        factors = inner["factors"]

        # tentar integrar fator por fator
        new_factors = []
        remaining_sum = set(sumset)

        for f in factors:

            if f["type"] == "prob":

                vars_ = set(f["vars"])

                if vars_ & remaining_sum:
                    # marginalizar dentro do fator
                    new_vars = vars_ - remaining_sum

                    if len(new_vars) == 0:
                        # vira 1
                        continue

                    new_factors.append({
                        "type": "prob",
                        "vars": list(new_vars),
                        "cond": f["cond"]
                    })

                    remaining_sum -= vars_

                else:
                    new_factors.append(f)

            else:
                new_factors.append(f)

        if not new_factors:
            return {"type": "const", "value": 1.0}

        if len(new_factors) == 1:
            return simplify(new_factors[0])

        return simplify({
            "type": "product",
            "factors": new_factors
            })

    return {
        "type": "sum",
        "sumset": list(sumset),
        "expr": inner
    }

def fraction_to_conditional(expr):

    if expr["type"] != "fraction":
        return expr

    num = expr["num"]
    den = expr["den"]

    if num["type"] == "prob" and den["type"] == "prob":

        num_vars = set(num["vars"])
        num_cond = set(num["cond"])

        den_vars = set(den["vars"])
        den_cond = set(den["cond"])

        # Só funciona se forem conjuntas puras
        if not num_cond and not den_cond:

            if den_vars.issubset(num_vars):

                remaining = sorted(num_vars - den_vars)

                return {
                    "type": "prob",
                    "vars": remaining,
                    "cond": sorted(den_vars)
                }

    return expr

def sum_of_conditional(expr):

    if expr["type"] != "sum":
        return expr

    inner = expr["expr"]

    if inner["type"] != "prob":
        return expr
    
    print(f"Summing Conditionals: {expr}")

    vars_ = set(inner["vars"])
    cond_ = set(inner["cond"])
    sumset = set(expr["sumset"])

    # 🔴 REGRA CRÍTICA:
    # só pode marginalizar variáveis que estão em vars
    # e NÃO podem estar em cond
    if not sumset.issubset(vars_):
        return expr

    if sumset & cond_:
        return expr

    new_vars = sorted(vars_ - sumset)

    # Se eliminar todas as vars → resultado é 1
    if not new_vars:
        return {"type": "const", "value": 1.0}

    return {
        "type": "prob",
        "vars": new_vars,
        "cond": sorted(cond_)
    }

def push_sum_through_fraction(expr):

    if expr["type"] != "sum":
        return expr
    
    print(f"Sum to fraction in: {expr}")

    inner = expr["expr"]

    if inner["type"] == "fraction":

        num = inner["num"]
        den = inner["den"]
        sumset = set(expr["sumset"])

        # se denom não depende das variáveis somadas
        if den["type"] == "prob":
            den_vars = set(den["vars"]) | set(den["cond"])

            if sumset.isdisjoint(den_vars):

                return {
                    "type": "fraction",
                    "num": {
                        "type": "sum",
                        "sumset": list(sumset),
                        "expr": num
                    },
                    "den": den
                }
    print(f"Sum to fraction out: {expr}")

    return expr

def push_sum_through_fraction(expr):

    if expr["type"] != "sum":
        return expr

    inner = expr["expr"]

    if inner["type"] != "fraction":
        return expr

    num = inner["num"]
    den = inner["den"]

    if den["type"] != "prob":
        return expr
    
    print(f"push_sum_through_fraction {expr}")

    sumset = set(expr["sumset"])
    den_vars = set(den["vars"]) | set(den["cond"])

    independent = sorted(sumset - den_vars)
    dependent = sorted(sumset & den_vars)

    # nada pode ser empurrado
    if not independent:
        return expr

    # construir soma interna
    new_num = {
        "type": "sum",
        "sumset": independent,
        "expr": num
    }

    new_fraction = {
        "type": "fraction",
        "num": new_num,
        "den": den
    }

    # se ainda restam variáveis dependentes
    if dependent:
        return {
            "type": "sum",
            "sumset": dependent,
            "expr": new_fraction
        }

    return new_fraction

def eliminate_conditional_in_denominator(expr):

    if expr["type"] != "fraction":
        return expr

    num = expr["num"]
    den = expr["den"]

    if den["type"] == "prob" and den["cond"]:

        # P(t | w)  →  P(t,w) / P(w)
        joint = {
            "type": "prob",
            "vars": sorted(den["vars"] + den["cond"]),
            "cond": []
        }

        marginal = {
            "type": "prob",
            "vars": sorted(den["cond"]),
            "cond": []
        }

        # num / (joint / marginal)
        # → num * marginal / joint
        return {
            "type": "fraction",
            "num": {
                "type": "product",
                "factors": [num, marginal]
            },
            "den": joint
        }

    return expr

def normalize_product(expr):
    if expr["type"] == "product":
        return expr["factors"]
    return [expr]

def fraction_to_conditional_general(expr):

    if expr["type"] != "fraction":
        return expr

    num_factors = normalize_product(expr["num"])
    den_factors = normalize_product(expr["den"])

    new_num = []
    new_den = []
    converted = False

    for d in den_factors:

        matched = False

        if d["type"] == "prob" and not d["cond"]:
            d_vars = set(d["vars"])

            for i, n in enumerate(num_factors):
                if (
                    not converted and
                    n["type"] == "prob" and
                    not n["cond"] and
                    d_vars.issubset(set(n["vars"]))
                ):
                    remaining = sorted(set(n["vars"]) - d_vars)

                    new_num.append({
                        "type": "prob",
                        "vars": remaining,
                        "cond": sorted(d_vars)
                    })

                    num_factors.pop(i)
                    matched = True
                    converted = True
                    break

        if not matched:
            new_den.append(d)

    new_num.extend(num_factors)

    # reconstrução segura

    if not new_den:
        if len(new_num) == 1:
            return new_num[0]
        return {"type": "product", "factors": new_num}

    return {
        "type": "fraction",
        "num": (
            new_num[0] if len(new_num)==1
            else {"type":"product","factors":new_num}
        ),
        "den": (
            new_den[0] if len(new_den)==1
            else {"type":"product","factors":new_den}
        )
    }

def semantic_prob_simplify(expr):

    print(f"Input expression {expr}")
    if expr["type"] == "sum":
        return {
            "type": "sum",
            "sumset": expr["sumset"],
            "expr": semantic_prob_simplify(expr["expr"].copy())
        }

    #if expr["type"] == "product":
    #    return {
    #        "type": "product",
    #        "factors": [
    #            semantic_prob_simplify(f)
    #            for f in expr["factors"]
    #        ]
    #    }

    if expr["type"] == "fraction":
        print(f"before: {expr}")
       #expr = {
       #    "type": "fraction",
       #    "num": (expr["num"]),
       #    "den": (expr["den"])
       #}
#
        ## 2️⃣ Regras locais apenas no nível fraction
#
        #expr = eliminate_conditional_in_denominator(expr)
        expr = fraction_to_conditional_general(expr.copy())
        print(f"After: {expr}")

        return expr

    # 3️⃣ Outros tipos permanecem iguais
    return expr

def simplify(expr):

    prev = None
    current = expr

    while prev != current:
        prev = current

        #current = simplify_structural(current)
        current = simplify_full(current)

    return current


def simplify_structural(expr):

    prev = None
    current = expr

    while prev != current:
        prev = current
        current = simplify_step(current)

    return current

#def semantic_prob_simplify(expr):
#
#    prev = None
#    current = expr
#
#    while prev != current:
#        prev = current
#        current = eliminate_conditional_in_denominator(current)
#        current = push_sum_through_fraction(current)
#        current = fraction_to_conditional(current)
#        current = push_sum_through_fraction(current)
#        current = sum_of_conditional(current)
#        #current = fraction_product_to_conditional(current)
#
#        current = simplify_step(current)
#
#    return current

def simplify_full(expr):

    prev = None
    current = expr

    while prev != current:
        prev = current
        print(f"In: {current}")
        current = simplify_structural(current)
        print(f"Structural Simplification: {current}")
        current = eliminate_conditional_in_denominator(current)
        print(f"eliminate_conditional_in_denominator Simplification: {current}")
        #current = semantic_prob_simplify(current)
        print(f"semantic_prob_simplify Simplification: {current}")
        current = fraction_to_conditional(current)
        current = push_sum_through_fraction(current)
        print(f"push_sum_through_fraction Simplification: {current}")
        #current = sum_of_conditional(current)
        print(f"sum_of_conditional Simplification: {current}")
        #current = semantic_prob_simplify(current)
        #current = collapse_chain_rule(current)

    print(f"Out: {current}")
    return current

def simplify_step(expr):

    t = expr["type"]

    if t == "const":
        return expr

    if t == "prob":
        return simplify_prob(expr)

    if t == "fraction":
        return simplify_fraction(expr)

    if t == "product":
        return simplify_product(expr)

    if t == "sum":
        return simplify_sum(expr)

    return expr

def simplify_prob(expr):

    vars_ = sorted(set(expr["vars"]))
    cond_ = sorted(set(expr["cond"]))

    # remover redundância P(X | X,Z)
    vars_ = [v for v in vars_ if v not in cond_]

    # P(nothing | Z) = 1
    if len(vars_) == 0:
        return {"type": "const", "value": 1.0}

    return {
        "type": "prob",
        "vars": vars_,
        "cond": cond_
    }

def simplify_product(expr):

    factors = []

    for f in expr["factors"]:
        sf = simplify(f)

        if sf["type"] == "product":
            factors.extend(sf["factors"])
        else:
            factors.append(sf)

    # remover constantes 1
    factors = [f for f in factors
               if not (f["type"] == "const" and f["value"] == 1)]

    if not factors:
        return {"type": "const", "value": 1.0}

    if len(factors) == 1:
        return factors[0]

    return {"type": "product", "factors": factors}

def simplify_fraction(expr):

    num = simplify(expr["num"])
    den = simplify(expr["den"])

    # Cancelamento trivial
    if num == den:
        return {"type": "const", "value": 1.0}

    # CASO 1: P(A,B)/P(B|A) = P(A)
    if num["type"] == "prob" and den["type"] == "prob":

        num_vars = set(num["vars"])
        num_cond = set(num["cond"])

        den_vars = set(den["vars"])
        den_cond = set(den["cond"])

        # precisamos de P(V) no numerador (sem cond)
        if len(num_cond) == 0:

            # verificar se V = den_vars ∪ den_cond
            if num_vars == den_vars.union(den_cond):

                # resultado = P(den_cond)
                if len(den_cond) == 0:
                    return {"type": "const", "value": 1.0}

                return {
                    "type": "prob",
                    "vars": list(den_cond),
                    "cond": []
                }

    # CASO 2: regra condicional clássica
    if num["type"] == "prob" and den["type"] == "prob":

        if set(den["vars"]).issubset(set(num["vars"])) \
           and set(den["cond"]) == set(num["cond"]):

            new_vars = list(set(num["vars"]) - set(den["vars"]))

            return simplify_prob({
                "type": "prob",
                "vars": new_vars,
                "cond": num["cond"] + den["vars"]
            })

    return {
        "type": "fraction",
        "num": num,
        "den": den
    }

def simplify_sum(expr):

    inner = simplify(expr["expr"])
    sumset = set(expr["sumset"])

    # soma de constante
    if inner["type"] == "const":
        return inner

    # 🔥 CASO 1: sum_z P(X,z | Y)
    if inner["type"] == "prob":

        vars_ = set(inner["vars"])
        cond_ = set(inner["cond"])

        # remover variáveis marginalizadas
        new_vars = vars_ - sumset

        # se estamos somando todas as vars → 1
        if len(new_vars) == 0:
            return {"type": "const", "value": 1.0}

        return simplify_prob({
            "type": "prob",
            "vars": list(new_vars),
            "cond": list(cond_)
        })

    # 🔥 CASO 2: sum_z product(...)
    if inner["type"] == "product":

        factors = inner["factors"]

        # tentar integrar fator por fator
        new_factors = []
        remaining_sum = set(sumset)

        for f in factors:

            if f["type"] == "prob":

                vars_ = set(f["vars"])

                if vars_ & remaining_sum:
                    # marginalizar dentro do fator
                    new_vars = vars_ - remaining_sum

                    if len(new_vars) == 0:
                        # vira 1
                        continue

                    new_factors.append({
                        "type": "prob",
                        "vars": list(new_vars),
                        "cond": f["cond"]
                    })

                    remaining_sum -= vars_

                else:
                    new_factors.append(f)

            else:
                new_factors.append(f)

        if not new_factors:
            return {"type": "const", "value": 1.0}

        if len(new_factors) == 1:
            return simplify(new_factors[0])

        return simplify({
            "type": "product",
            "factors": new_factors
            })

    return {
        "type": "sum",
        "sumset": list(sumset),
        "expr": inner
    }

def fraction_to_conditional(expr):

    if expr["type"] != "fraction":
        return expr

    num = expr["num"]
    den = expr["den"]

    if num["type"] == "prob" and den["type"] == "prob":

        num_vars = set(num["vars"])
        num_cond = set(num["cond"])

        den_vars = set(den["vars"])
        den_cond = set(den["cond"])

        # Só funciona se forem conjuntas puras
        if not num_cond and not den_cond:

            if den_vars.issubset(num_vars):

                remaining = sorted(num_vars - den_vars)

                return {
                    "type": "prob",
                    "vars": remaining,
                    "cond": sorted(den_vars)
                }

    return expr

def sum_of_conditional(expr):

    if expr["type"] != "sum":
        return expr

    inner = expr["expr"]

    if inner["type"] != "prob":
        return expr
    
    print(f"Summing Conditionals: {expr}")

    vars_ = set(inner["vars"])
    cond_ = set(inner["cond"])
    sumset = set(expr["sumset"])

    # 🔴 REGRA CRÍTICA:
    # só pode marginalizar variáveis que estão em vars
    # e NÃO podem estar em cond
    if not sumset.issubset(vars_):
        return expr

    if sumset & cond_:
        return expr

    new_vars = sorted(vars_ - sumset)

    # Se eliminar todas as vars → resultado é 1
    if not new_vars:
        return {"type": "const", "value": 1.0}

    return {
        "type": "prob",
        "vars": new_vars,
        "cond": sorted(cond_)
    }

def push_sum_through_fraction(expr):

    if expr["type"] != "sum":
        return expr
    
    print(f"Sum to fraction in: {expr}")

    inner = expr["expr"]

    if inner["type"] == "fraction":

        num = inner["num"]
        den = inner["den"]
        sumset = set(expr["sumset"])

        # se denom não depende das variáveis somadas
        if den["type"] == "prob":
            den_vars = set(den["vars"]) | set(den["cond"])

            if sumset.isdisjoint(den_vars):

                return {
                    "type": "fraction",
                    "num": {
                        "type": "sum",
                        "sumset": list(sumset),
                        "expr": num
                    },
                    "den": den
                }
    print(f"Sum to fraction out: {expr}")

    return expr

def push_sum_through_fraction(expr):

    if expr["type"] != "sum":
        return expr

    inner = expr["expr"]

    if inner["type"] != "fraction":
        return expr

    num = inner["num"]
    den = inner["den"]

    if den["type"] != "prob":
        return expr
    
    print(f"push_sum_through_fraction {expr}")

    sumset = set(expr["sumset"])
    den_vars = set(den["vars"]) | set(den["cond"])

    independent = sorted(sumset - den_vars)
    dependent = sorted(sumset & den_vars)

    # nada pode ser empurrado
    if not independent:
        return expr

    # construir soma interna
    new_num = {
        "type": "sum",
        "sumset": independent,
        "expr": num
    }

    new_fraction = {
        "type": "fraction",
        "num": new_num,
        "den": den
    }

    # se ainda restam variáveis dependentes
    if dependent:
        return {
            "type": "sum",
            "sumset": dependent,
            "expr": new_fraction
        }

    return new_fraction

def eliminate_conditional_in_denominator(expr):

    if expr["type"] != "fraction":
        return expr

    num = expr["num"]
    den = expr["den"]

    if den["type"] == "prob" and den["cond"]:

        # P(t | w)  →  P(t,w) / P(w)
        joint = {
            "type": "prob",
            "vars": sorted(den["vars"] + den["cond"]),
            "cond": []
        }

        marginal = {
            "type": "prob",
            "vars": sorted(den["cond"]),
            "cond": []
        }

        # num / (joint / marginal)
        # → num * marginal / joint
        return {
            "type": "fraction",
            "num": {
                "type": "product",
                "factors": [num, marginal]
            },
            "den": joint
        }

    return expr

def normalize_product(expr):
    if expr["type"] == "product":
        return expr["factors"]
    return [expr]

def fraction_to_conditional_general(expr):

    if expr["type"] != "fraction":
        return expr

    num_factors = normalize_product(expr["num"])
    den_factors = normalize_product(expr["den"])

    new_num = []
    new_den = []
    converted = False

    for d in den_factors:

        matched = False

        if d["type"] == "prob" and not d["cond"]:
            d_vars = set(d["vars"])

            for i, n in enumerate(num_factors):
                if (
                    not converted and
                    n["type"] == "prob" and
                    not n["cond"] and
                    d_vars.issubset(set(n["vars"]))
                ):
                    remaining = sorted(set(n["vars"]) - d_vars)

                    new_num.append({
                        "type": "prob",
                        "vars": remaining,
                        "cond": sorted(d_vars)
                    })

                    num_factors.pop(i)
                    matched = True
                    converted = True
                    break

        if not matched:
            new_den.append(d)

    new_num.extend(num_factors)

    # reconstrução segura

    if not new_den:
        if len(new_num) == 1:
            return new_num[0]
        return {"type": "product", "factors": new_num}

    return {
        "type": "fraction",
        "num": (
            new_num[0] if len(new_num)==1
            else {"type":"product","factors":new_num}
        ),
        "den": (
            new_den[0] if len(new_den)==1
            else {"type":"product","factors":new_den}
        )
    }

def semantic_prob_simplify(expr):

    print(f"Input expression {expr}")
    if expr["type"] == "sum":
        return {
            "type": "sum",
            "sumset": expr["sumset"],
            "expr": semantic_prob_simplify(expr["expr"].copy())
        }

    #if expr["type"] == "product":
    #    return {
    #        "type": "product",
    #        "factors": [
    #            semantic_prob_simplify(f)
    #            for f in expr["factors"]
    #        ]
    #    }

    if expr["type"] == "fraction":
        print(f"before: {expr}")
       #expr = {
       #    "type": "fraction",
       #    "num": (expr["num"]),
       #    "den": (expr["den"])
       #}
#
        ## 2️⃣ Regras locais apenas no nível fraction
#
        #expr = eliminate_conditional_in_denominator(expr)
        expr = fraction_to_conditional_general(expr.copy())
        print(f"After: {expr}")

        return expr

    # 3️⃣ Outros tipos permanecem iguais
    return expr