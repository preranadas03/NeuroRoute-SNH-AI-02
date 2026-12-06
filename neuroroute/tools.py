"""Safe symbolic math, equation solving, statistics, and unit conversion tool sandbox."""

import re
import statistics
from typing import Any, Dict, List, Optional

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


class SymbolicToolSandbox:
    """Executes deterministic mathematical, statistical, and conversion tools."""

    UNIT_FACTORS = {
        ("km", "mi"): lambda v: v * 0.621371,
        ("mi", "km"): lambda v: v * 1.60934,
        ("kg", "lb"): lambda v: v * 2.20462,
        ("lb", "kg"): lambda v: v * 0.453592,
        ("c", "f"): lambda v: (v * 9.0 / 5.0) + 32.0,
        ("f", "c"): lambda v: (v - 32.0) * 5.0 / 9.0,
        ("gb", "mb"): lambda v: v * 1024.0,
        ("mb", "gb"): lambda v: v / 1024.0,
        ("ms", "sec"): lambda v: v / 1000.0,
        ("sec", "ms"): lambda v: v * 1000.0,
        ("m", "ft"): lambda v: v * 3.28084,
        ("ft", "m"): lambda v: v * 0.3048,
    }

    def execute(self, query: str) -> Dict[str, Any]:
        """Inspect query and invoke the matching deterministic tool."""
        q = query.strip()
        q_lower = q.lower()

        # 1. Unit conversion
        unit_res = self._try_unit_conversion(q_lower)
        if unit_res:
            return unit_res

        # 2. Descriptive statistics
        stats_res = self._try_statistics(q_lower)
        if stats_res:
            return stats_res

        # 3. Derivative / integral
        calc_res = self._try_calculus(q_lower)
        if calc_res:
            return calc_res

        # 4. Equation solving (contains '=' or 'solve')
        eq_res = self._try_equation(q)
        if eq_res:
            return eq_res

        # 5. Arithmetic / algebraic expression
        expr_res = self._try_expression(q)
        if expr_res:
            return expr_res

        return {
            "invoked": False,
            "tool_name": "none",
            "status": "no_applicable_expression",
            "result": None,
            "formatted": "No deterministic symbolic expression detected.",
        }

    def _try_unit_conversion(self, q_lower: str) -> Optional[Dict[str, Any]]:
        m = re.search(
            r"(-?\d+(?:\.\d+)?)\s*(km|mi|kg|lb|c|f|gb|mb|ms|sec|m|ft)\s+(?:to|in|into)\s+(km|mi|kg|lb|c|f|gb|mb|ms|sec|m|ft)\b",
            q_lower,
        )
        if not m:
            return None
        val = float(m.group(1))
        src = m.group(2)
        dst = m.group(3)
        fn = self.UNIT_FACTORS.get((src, dst))
        if not fn:
            return None
        converted = round(fn(val), 4)
        return {
            "invoked": True,
            "tool_name": "unit_converter",
            "status": "success",
            "input": f"{val} {src} -> {dst}",
            "result": converted,
            "formatted": f"{val} {src} = {converted} {dst}",
        }

    def _try_statistics(self, q_lower: str) -> Optional[Dict[str, Any]]:
        if not re.search(r"\b(mean|average|median|std|stdev|variance|sum|min|max)\b", q_lower):
            return None
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", q_lower)]
        if len(nums) < 2:
            return None
        summary = {
            "count": len(nums),
            "sum": round(sum(nums), 4),
            "mean": round(statistics.mean(nums), 4),
            "median": round(statistics.median(nums), 4),
            "stdev": round(statistics.stdev(nums), 4) if len(nums) > 1 else 0.0,
            "min": min(nums),
            "max": max(nums),
        }
        return {
            "invoked": True,
            "tool_name": "statistics_engine",
            "status": "success",
            "input": nums,
            "result": summary,
            "formatted": (
                f"n={summary['count']}, mean={summary['mean']}, "
                f"median={summary['median']}, stdev={summary['stdev']}, sum={summary['sum']}"
            ),
        }

    def _try_calculus(self, q_lower: str) -> Optional[Dict[str, Any]]:
        diff_match = re.search(r"(?:derivative of|differentiate)\s+([a-z0-9\+\-\*/\^\(\)\s\.]+)", q_lower)
        if diff_match:
            expr_str = diff_match.group(1).strip().rstrip("?.!")
            try:
                x = sp.Symbol("x")
                expr = parse_expr(expr_str, transformations=TRANSFORMATIONS)
                deriv = sp.diff(expr, x)
                return {
                    "invoked": True,
                    "tool_name": "sympy_calculus",
                    "status": "success",
                    "input": f"d/dx({expr})",
                    "result": str(deriv),
                    "formatted": f"d/dx({expr}) = {deriv}",
                }
            except Exception:
                return None

        int_match = re.search(r"(?:integral of|integrate)\s+([a-z0-9\+\-\*/\^\(\)\s\.]+)", q_lower)
        if int_match:
            expr_str = int_match.group(1).strip().rstrip("?.!")
            try:
                x = sp.Symbol("x")
                expr = parse_expr(expr_str, transformations=TRANSFORMATIONS)
                integ = sp.integrate(expr, x)
                return {
                    "invoked": True,
                    "tool_name": "sympy_calculus",
                    "status": "success",
                    "input": f"∫({expr}) dx",
                    "result": f"{integ} + C",
                    "formatted": f"∫({expr}) dx = {integ} + C",
                }
            except Exception:
                return None
        return None

    def _try_equation(self, query: str) -> Optional[Dict[str, Any]]:
        # Strip leading natural-language verbs like "Solve", "Find x in", etc.
        cleaned_q = re.sub(r"^.*?\b(?:solve|equation|for\s+[a-zA-Z]\s+in)\b[:\s]*", "", query, flags=re.IGNORECASE)
        m = re.search(r"([a-zA-Z0-9\+\-\*/\^\(\)\s\.]+=[a-zA-Z0-9\+\-\*/\^\(\)\s\.]+)", cleaned_q)
        if not m:
            return None
        eq_raw = m.group(1).strip()
        try:
            lhs_s, rhs_s = eq_raw.split("=", 1)
            lhs = parse_expr(lhs_s.strip(), transformations=TRANSFORMATIONS)
            rhs = parse_expr(rhs_s.strip(), transformations=TRANSFORMATIONS)
            eq = sp.Eq(lhs, rhs)
            syms = sorted(list(eq.free_symbols), key=lambda s: s.name)
            if not syms:
                holds = bool(sp.simplify(lhs - rhs) == 0)
                return {
                    "invoked": True,
                    "tool_name": "sympy_verifier",
                    "status": "success",
                    "input": eq_raw,
                    "result": holds,
                    "formatted": f"Identity check ({eq_raw}): {holds}",
                }
            sol = sp.solve(eq, syms[0])
            return {
                "invoked": True,
                "tool_name": "sympy_solver",
                "status": "success",
                "input": eq_raw,
                "result": [str(s) for s in sol],
                "formatted": f"Solution for {syms[0]} in ({eq_raw}): {sol}",
            }
        except Exception:
            return None

    def _try_expression(self, query: str) -> Optional[Dict[str, Any]]:
        # Extract candidate arithmetic/math expressions like "24 * 17 + 8", "sqrt(144)", "15% of 240"
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", query.lower())
        if pct:
            p = float(pct.group(1))
            base = float(pct.group(2))
            val = round((p / 100.0) * base, 6)
            return {
                "invoked": True,
                "tool_name": "sympy_arithmetic",
                "status": "success",
                "input": f"{p}% of {base}",
                "result": val,
                "formatted": f"{p}% of {base} = {val}",
            }

        candidates: List[str] = re.findall(
            r"(?:sqrt|sin|cos|tan|log|exp)?\s*\(?\s*-?\d+(?:\.\d+)?(?:\s*[\+\-\*/\^]\s*\(?\s*-?\d+(?:\.\d+)?\s*\)?)+\)?",
            query,
        )
        if not candidates:
            func_match = re.search(r"\b(sqrt|sin|cos|tan|log|exp)\s*\(\s*-?\d+(?:\.\d+)?\s*\)", query.lower())
            if func_match:
                candidates = [func_match.group(0)]

        for cand in candidates:
            cleaned = cand.strip()
            try:
                expr = parse_expr(cleaned, transformations=TRANSFORMATIONS)
                exact = sp.simplify(expr)
                numeric = float(exact.evalf()) if exact.is_number else str(exact)
                if isinstance(numeric, float) and numeric.is_integer():
                    numeric = int(numeric)
                elif isinstance(numeric, float):
                    numeric = round(numeric, 6)
                return {
                    "invoked": True,
                    "tool_name": "sympy_arithmetic",
                    "status": "success",
                    "input": cleaned,
                    "result": numeric,
                    "formatted": f"{cleaned} = {numeric}",
                }
            except Exception:
                continue
        return None
