"""Deterministic scoring. Model output is parsed as data."""

import ast
import math
import operator
import re
import unicodedata
from urllib.parse import urlsplit

NUMBER = r"[+\-−]?(?:\d+(?:[.,]\d+)?|[.,]\d+)(?:[eE][+\-]?\d{1,3})?"
QUANTITY = re.compile(rf"(?P<value>{NUMBER})\s*(?P<unit>[^\d\s].*)?")
PREFIX = {"": 1, "p": 1e-12, "n": 1e-9, "u": 1e-6, "m": 1e-3,
          "k": 1e3, "M": 1e6, "G": 1e9}
BASE = ("A", "V", "C", "J", "W", "F", "Ω", "H", "Hz", "S", "s", "m")
FIXED = {"": ("scalar", 1), "dB": ("dB", 1), "%": ("%", 1), "°C": ("°C", 1),
         "m^2": ("area", 1), "cm^2": ("area", 1e-4), "mm^2": ("area", 1e-6),
         "V/s": ("slew", 1), "V/ms": ("slew", 1e3), "V/us": ("slew", 1e6),
         "byte/s": ("byte/s", 1), "bytes/s": ("byte/s", 1), "B/s": ("byte/s", 1)}


def quantity(text):
    match = QUANTITY.fullmatch(text.strip())
    if not match:
        raise ValueError("number_format")
    value = float(match["value"].replace(",", ".").replace("−", "-"))
    unit = (match["unit"] or "").replace(" ", "").replace("µ", "u").replace("μ", "u")
    unit = unit.replace("²", "^2").replace("ohms", "Ω").replace("ohm", "Ω")
    unit = unit.removesuffix(".")
    if not math.isfinite(value):
        raise ValueError("number_format")
    if unit in FIXED:
        dimension, factor = FIXED[unit]
    else:
        base = next((base for base in sorted(BASE, key=len, reverse=True) if unit.endswith(base)), "")
        prefix = unit.removesuffix(base)
        if not base or prefix not in PREFIX:
            raise ValueError("unit")
        dimension, factor = base, PREFIX[prefix]
    if not math.isfinite(value * factor):
        raise ValueError("number_format")
    return value * factor, dimension


def answer_text(raw):
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    labeled = re.findall(r"(?im)^\s*\**(?:resposta(?: final)?|(?:final )?answer)\s*:\s*(.+)$", raw)
    if labeled:
        raw = labeled[-1]
    raw = re.sub(r"^\x60\x60\x60\w*\n|\n\x60\x60\x60$", "", raw)
    return raw.strip().strip("*`").strip()


def expression_tree(text):
    if len(text) > 128:
        raise ValueError("expression_length")
    tree = ast.parse(text, mode="eval").body
    if sum(1 for _ in ast.walk(tree)) > 35:
        raise ValueError("expression_complexity")
    return tree


def symbolic(text, names):
    import sympy as sp

    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def build(node):
        if isinstance(node, ast.Name) and node.id in names:
            return sp.Symbol(node.id)
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10000:
            return sp.Integer(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -build(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](build(node.left), build(node.right))
        raise ValueError("symbolic_syntax")

    return build(expression_tree(text))


def restricted_python(text, x):
    def build(node):
        if isinstance(node, ast.Name) and node.id == "x":
            return x
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10000:
            return node.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"min", "max"}:
            if len(node.args) == 2 and not node.keywords:
                operation = min if node.func.id == "min" else max
                return operation(build(node.args[0]), build(node.args[1]))
        raise ValueError("code_syntax")

    return build(expression_tree(text))


def resistor(text):
    match = re.fullmatch(r"(R\w*)\s+(\w+)\s+(\w+)\s+(\d+(?:\.\d+)?)(meg|[kmunp]?)", text, re.I)
    if not match:
        raise ValueError("netlist_syntax")
    name, left, right, value, suffix = match.groups()
    value = float(value) * {"": 1, "k": 1e3, "meg": 1e6, "m": 1e-3,
                            "u": 1e-6, "n": 1e-9, "p": 1e-12}[suffix.lower()]
    return name.lower(), sorted((left.lower(), right.lower())), value


def citation(text):
    parts = urlsplit(text.strip().strip("<>"))
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.port:
        raise ValueError("citation_format")
    return parts.hostname.casefold(), parts.path.rstrip("/") or "/"


def grade(question, raw):
    text = answer_text(raw)
    kind, reference = question["evaluator"], question["reference"]
    if not text:
        return {"status": "incorrect", "reason": "empty", "incomplete": True}
    if kind == "rubric":
        return {"status": "review", "reason": "technical_rubric", "incomplete": None}
    extra = {}
    try:
        if kind == "numeric":
            wanted, basis = quantity(reference)
            actual, dimension = quantity(text)
            if basis != dimension:
                raise ValueError("unit")
            delta = abs(actual - wanted)
            relative = delta / abs(wanted) if wanted else None
            extra = {"absolute_error_si": delta, "relative_error": relative, "unit_dimension": basis}
            tolerance = question["tolerance"]
            if basis == "scalar" and wanted.is_integer():
                good = actual == wanted
            else:
                good = delta <= max(tolerance["absolute"], abs(wanted) * tolerance["relative"])
        elif kind == "choice":
            match = re.fullmatch(r"\(?([A-D])(?:\)|\.|:)?", text, re.I)
            if not match:
                raise ValueError("choice_format")
            good = match[1].upper() == reference
        elif kind == "exact":
            good = unicodedata.normalize("NFKC", text).casefold() == reference.casefold()
        elif kind == "reference":
            good = citation(text) == citation(reference)
        elif kind == "symbolic":
            import sympy as sp

            names = set(re.findall(r"\b[A-Za-z][A-Za-z0-9]*\b", reference))
            delta = symbolic(text, names) - symbolic(reference, names)
            good = sp.cancel(delta) == 0
        elif kind == "netlist":
            good = resistor(text) == resistor(reference)
        elif kind == "restricted_python":
            good = all(restricted_python(text, x) == restricted_python(reference, x)
                       for x in tuple(range(-1024, 1025)) + (-10001, 10001))
        else:
            raise RuntimeError(f"Avaliador sem implementação: {kind}")
    except (ValueError, SyntaxError, ZeroDivisionError) as error:
        reason = str(error) if isinstance(error, ValueError) else "expression_syntax"
        return {"status": "incorrect", "reason": reason, "incomplete": reason in {"number_format", "choice_format"}}
    return {"status": "correct" if good else "incorrect", "reason": "match" if good else "mismatch",
            "incomplete": False, "critical": bool(question["critical_errors"] and not good), **extra}
