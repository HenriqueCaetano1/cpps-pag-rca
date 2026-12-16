import pandas as pd
from dataclasses import dataclass
from typing import List

@dataclass
class Expr:
    op: str
    args: List

    def __repr__(self):
        if self.op == "P":
            return f"P({self.args})"
        if self.op == "SUM":
            return f"Σ_{self.args[0]}({self.args[1]})"
        if self.op == "PROD":
            return " * ".join(map(str, self.args))
        return f"{self.op}({self.args})"
    
class BaseFactor:
    def multiply(self, other):
        raise NotImplementedError

    def marginalize(self, vars):
        raise NotImplementedError

    def divide(self, other):
        raise NotImplementedError

    def apply_evidence(self, evidence):
        raise NotImplementedError

    def normalize(self):
        raise NotImplementedError
    

class DiscreteFactor(BaseFactor):

    def __init__(self, df):
        if "prob" not in df.columns:
            raise ValueError("Factor must contain 'prob' column")
        self.df = df.reset_index(drop=True)

    @property
    def variables(self):
        return [c for c in self.df.columns if c != "prob"]

    def copy(self):
        return DiscreteFactor(self.df.copy())

    def multiply(self, other):

        f1 = self.df.copy()
        f2 = other.df.copy()

        vars1 = set(self.variables)
        vars2 = set(other.variables)

        common = list(vars1 & vars2)

        if not common:
            f1["_tmp"] = 1
            f2["_tmp"] = 1
            merged = pd.merge(f1, f2, on="_tmp").drop(columns="_tmp")
        else:
            merged = pd.merge(f1, f2, on=common, how="inner")

        merged["prob"] = merged["prob_x"] * merged["prob_y"]

        result = merged.drop(columns=["prob_x", "prob_y"])
        return DiscreteFactor(result)

    def marginalize(self, vars):

        if isinstance(vars, str):
            vars = [vars]

        remaining = [c for c in self.variables if c not in vars]

        if not remaining:
            total = self.df["prob"].sum()
            return DiscreteFactor(pd.DataFrame({"prob": [total]}))

        result = (
            self.df
            .groupby(remaining, as_index=False)["prob"]
            .sum()
        )

        return DiscreteFactor(result)

    def divide(self, other):

        num = self.df.copy()
        den = other.df.copy()

        num_vars = [c for c in num.columns if c != "prob"]
        den_vars = [c for c in den.columns if c != "prob"]

        if not den_vars:
            scalar = den["prob"].iloc[0]
            num["prob"] /= scalar
            return DiscreteFactor(num)

        common = list(set(num_vars) & set(den_vars))

        merged = pd.merge(num, den, on=common, how="inner")

        merged["prob"] = merged["prob_x"] / merged["prob_y"]

        result = merged.drop(columns=["prob_x", "prob_y"])
        return DiscreteFactor(result)

    def apply_evidence(self, evidence):

        if evidence is None:
            return self.copy()

        result = self.df.copy()

        for var, val in evidence.items():
            if var in result.columns:
                result = result[result[var] == val]

        return DiscreteFactor(result.reset_index(drop=True))

    def normalize(self, target=None):

        df = self.df.copy()

        vars_ = self.variables

        if target is None:
            target = vars_[0]

        cond_vars = [v for v in vars_ if v != target]

        if not cond_vars:
            df["prob"] /= df["prob"].sum()
            return DiscreteFactor(df)

        df["prob"] = (
            df["prob"] /
            df.groupby(cond_vars)["prob"].transform("sum")
        )

        return DiscreteFactor(df)

    def __repr__(self):
        return repr(self.df)
    
    @property
    def values(self):
    
        vars_ = self.variables
    
        if vars_:
            df = self.df.sort_values(vars_)
        else:
            df = self.df
    
        return df["prob"].to_numpy()
        
class ConstExpr(Expr):

    def __init__(self, value):
        self.value = value

    def evaluate(self, engine, evidence=None):
        df = pd.DataFrame({"prob": [self.value]})
        return engine.factor_class(df)
    
class ProbExpr(Expr):

    def __init__(self, vars, cond=None):
        self.vars = vars
        self.cond = cond or []

    def evaluate(self, engine, evidence=None):

        key = f"P({','.join(self.vars)}"
        if self.cond:
            key += f"|{','.join(self.cond)}"
        key += ")"

        cpd = engine.cpds_dict[key]
        factor = engine.cpd_to_factor(cpd)

        return factor.apply_evidence(evidence)
    
class ProductExpr(Expr):

    def __init__(self, factors):
        self.factors = factors

    def evaluate(self, engine, evidence=None):

        evaluated = [
            f.evaluate(engine, evidence)
            for f in self.factors
        ]

        result = evaluated[0]
        for f in evaluated[1:]:
            result = result.multiply(f)

        return result
    
class SumExpr(Expr):

    def __init__(self, expr, sumset):
        self.expr = expr
        self.sumset = sumset

    def evaluate(self, engine, evidence=None):

        inner = self.expr.evaluate(engine, evidence)
        return inner.marginalize(self.sumset)
    
class FractionExpr(Expr):

    def __init__(self, num, den):
        self.num = num
        self.den = den

    def evaluate(self, engine, evidence=None):

        num_eval = self.num.evaluate(engine, evidence)
        den_eval = self.den.evaluate(engine, evidence)

        return num_eval.divide(den_eval)
    
class InferenceEngine:

    def __init__(self, cpds_dict, factor_class=DiscreteFactor):
        self.cpds_dict = cpds_dict
        self.factor_class = factor_class

    def cpd_to_factor(self, cpd):

        if isinstance(cpd, pd.Series):
            df = cpd.reset_index()
            df.columns = list(cpd.index.names) + ["prob"]
            return self.factor_class(df)

        if isinstance(cpd, pd.DataFrame):

            if isinstance(cpd.columns, pd.MultiIndex):

                df = (
                    cpd
                    .stack(list(range(cpd.columns.nlevels)))
                    .reset_index()
                )

                df.columns = (
                    list(cpd.index.names)
                    + list(cpd.columns.names)
                    + ["prob"]
                )

                return self.factor_class(df)

            if "prob" in cpd.columns:
                return self.factor_class(cpd)

            df = cpd.stack().reset_index()
            df.columns = (
                list(cpd.index.names)
                + list(cpd.columns.names)
                + ["prob"]
            )

            return self.factor_class(df)

        raise TypeError("Unsupported CPD type")
    
    def parse_expr(self, expr_dict):

        t = expr_dict["type"]

        if t == "const":
            return ConstExpr(expr_dict["value"])

        if t == "prob":
            return ProbExpr(
                vars=expr_dict["vars"],
                cond=expr_dict.get("cond", [])
            )

        if t == "product":
            return ProductExpr([
                self.parse_expr(f)
                for f in expr_dict["factors"]
            ])

        if t == "sum":
            return SumExpr(
                self.parse_expr(expr_dict["expr"]),
                expr_dict["sumset"]
            )

        if t == "fraction":
            return FractionExpr(
                self.parse_expr(expr_dict["num"]),
                self.parse_expr(expr_dict["den"])
            )

        raise ValueError(f"Unknown expression type: {t}")


    def evaluate(
        self,
        expr,
        evidence=None,
        target_state=None
    ):

        expr = self.parse_expr(expr)

        result = expr.evaluate(self, evidence)

        if target_state is None:
            return result

        # encontrar automaticamente a variável alvo
        vars_ = result.variables

        if len(vars_) != 1:
            raise ValueError(
                "Result contains multiple variables. "
                "Cannot infer target automatically."
            )

        target = vars_[0]

        return result.apply_evidence({target: target_state})