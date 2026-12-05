"""Bounded SymPy arithmetic with SI dimensional propagation. No source code execution."""

import ast
import math
import re

import sympy as sp

ZERO = (0, 0, 0, 0, 0)  # V, A, s, m, K
V, A, S, M, K = [tuple(int(i == j) for i in range(5)) for j in range(5)]


def combine(left, right, multiplier=1):
    return tuple(a + multiplier * b for a, b in zip(left, right, strict=True))


def scaled(dimension, exponent):
    return tuple(value * exponent for value in dimension)


W = combine(V, A)
WB = combine(V, S)
UNITS = {
    "1": ZERO, "ppm": ZERO, "%": ZERO, "V": V, "A": A, "s": S, "m": M, "K": K, "degC": K,
    "W": W, "J": combine(W, S), "C": combine(A, S), "Hz": scaled(S, -1),
    "ohm": combine(V, A, -1), "F": combine(combine(A, S), V, -1),
    "H": combine(WB, A, -1), "Wb": WB, "T": combine(WB, scaled(M, 2), -1),
}
PREFIX = {"p": -12, "n": -9, "u": -6, "m": -3, "k": 3, "M": 6, "G": 9}
EXACT = {"ppm": sp.Rational("0.000001"), "%": sp.Rational("0.01")}
NUM = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?")


def unit(text):
    text = text.replace("µ", "u").replace("Ω", "ohm").replace("°C", "degC")
    if not text:
        return sp.S.One, ZERO
    factor = sp.S.One
    dimension = ZERO
    pieces = re.split(r"([*/])", text)
    for index in range(0, len(pieces), 2):
        term = pieces[index]
        match = re.fullmatch(r"([A-Za-z%]+|1)([23])?", term)
        if not match:
            raise ValueError(f"Unsupported unit: {text}")
        name, exponent = match.groups()
        sign = -1 if index and pieces[index - 1] == "/" else 1
        power = int(exponent or 1) * sign
        if name in UNITS:
            base = name
            ratio = EXACT.get(name, sp.S.One)
        elif name[0] in PREFIX and name[1:] in UNITS:
            base = name[1:]
            ratio = sp.Integer(10) ** PREFIX[name[0]]
        else:
            raise ValueError(f"Unsupported engineering unit: {name}")
        factor *= ratio ** power
        dimension = combine(dimension, UNITS[base], power)
    return factor, dimension


def quantity(text):
    parts = text.split(maxsplit=1)
    if not parts or len(parts[0]) > 32 or not NUM.fullmatch(parts[0]):
        raise ValueError(f"Invalid quantity: {text}")
    factor, dim = unit(parts[1] if len(parts) == 2 else "")
    return sp.Rational(parts[0]) * factor, dim


def evaluate(formula, values, output_unit):
    if len(formula) > 200 or len(values) > 12:
        raise ValueError("Expression exceeds the engineering grammar bounds")
    tree = ast.parse(formula, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression too complex")
    inputs = {name: quantity(value) for name, value in values.items()}
    referenced = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if set(inputs) - referenced:
        raise ValueError("Unused quantity in recipe")

    def visit(node):
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return sp.pi, ZERO
            if node.id in inputs:
                return inputs[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
            literal = ast.get_source_segment(formula, node)
            if literal and NUM.fullmatch(literal):
                return sp.Rational(literal), ZERO
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value, dim = visit(node.operand)
            return (-value if isinstance(node.op, ast.USub) else value), dim
        if isinstance(node, ast.BinOp):
            a, ad = visit(node.left)
            b, bd = visit(node.right)
            op = type(node.op)
            if op in {ast.Add, ast.Sub}:
                if ad != bd:
                    raise ValueError("Add/subtract dimension mismatch")
                return (a + b if op is ast.Add else a - b), ad
            if op is ast.Mult:
                return a * b, combine(ad, bd)
            if op is ast.Div:
                if b == 0:
                    raise ValueError("Zero denominator")
                return a / b, combine(ad, bd, -1)
            if op is ast.Pow:
                if bd != ZERO or b.is_Integer is not True or abs(b) > 32 or abs(a.evalf()) > 1e30:
                    raise ValueError("Unsupported exponent or base")
                return a ** b, scaled(ad, int(b))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
            value, dim = visit(node.args[0])
            name = node.func.id
            if name == "sqrt":
                return sp.sqrt(value), scaled(dim, sp.Rational(1, 2))
            functions = {"ln": sp.log, "exp": sp.exp, "ceil": sp.ceiling, "floor": sp.floor}
            if name in functions and dim == ZERO and abs(value.evalf()) < 1e30 and (name != "exp" or abs(value.evalf()) < 200):
                return functions[name](value), ZERO
        raise ValueError("Expression outside the engineering grammar")

    result, result_dim = visit(tree.body)
    factor, requested = unit(output_unit)
    if result_dim != requested:
        raise ValueError(f"Output dimension mismatch: {result_dim} versus {requested}")
    numeric = result / factor
    if numeric.is_real is not True or not math.isfinite(float(numeric)):
        raise ValueError("Invalid numerical solution")
    return numeric


def check_expected(formula, values, output_unit, reference):
    verified = evaluate(formula, values, output_unit)
    desired = sp.Rational(reference)
    matches = verified == desired if not output_unit and desired.is_Integer else math.isclose(
        float(verified), float(desired), rel_tol=0.001, abs_tol=1e-12,
    )
    if not matches:
        raise ValueError(f"Reference {reference} disagrees with independent calculation {float(verified):.9g}")
    return format(float(verified), ".9g")
