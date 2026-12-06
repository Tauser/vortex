"""VORTEX Forge · independent Python circuit solvers and a batch ngspice runner.

The solvers never read simulator output. ngspice is only used afterwards as a
second, independent implementation; a case is kept only when both agree.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

K_BOLTZ = 1.380649e-23
Q_CHARGE = 1.602176634e-19
VT_27C = K_BOLTZ * 300.15 / Q_CHARGE
GROUND = "0"


@dataclass(frozen=True)
class Element:
    name: str
    kind: str  # R, V, I, D, Q, L, C
    nodes: tuple[str, ...]
    value: float = 0.0
    params: tuple[tuple[str, float], ...] = ()

    def p(self, key, default=None):
        return dict(self.params).get(key, default)


def _index(elements):
    fixed = {e.nodes[0]: e.value for e in elements if e.kind == "V" and e.nodes[1] == GROUND}
    if any(e.kind == "V" and e.nodes[1] != GROUND for e in elements):
        raise ValueError("Only grounded voltage sources are supported")
    nodes = sorted({n for e in elements for n in e.nodes if n != GROUND and n not in fixed})
    return fixed, nodes, {n: i for i, n in enumerate(nodes)}


def _diode(v, is_, n):
    arg = min(v / (n * VT_27C), 200.0)
    current = is_ * math.expm1(arg)
    return current, is_ * math.exp(arg) / (n * VT_27C)


def bjt_currents(vbe, vbc, is_, bf, br=1.0):
    """Gummel-Poon with SPICE defaults (VAF=IKF=inf, ISE=ISC=0): transport Ebers-Moll."""
    ef, er = math.exp(min(vbe / VT_27C, 200.0)), math.exp(min(vbc / VT_27C, 200.0))
    ic = is_ * (ef - er) - is_ / br * (er - 1.0)
    ib = is_ / bf * (ef - 1.0) + is_ / br * (er - 1.0)
    return ic, ib


GMIN = 1e-12  # same junction shunt conductance SPICE adds by default


def dc_solve(elements, max_iter=800):
    """Damped Newton nodal analysis for R, grounded V, I, D and NPN Q elements.

    Falls back to source stepping when plain Newton does not converge.
    """
    try:
        return _dc_newton(elements, 1.0, None, max_iter)
    except (ArithmeticError, np.linalg.LinAlgError):
        guess = None
        for k in range(1, 41):
            out, guess = _dc_newton(elements, k / 40, guess, max_iter, return_x=True)
        return out


def _dc_newton(elements, scale, guess, max_iter, return_x=False):
    fixed, nodes, idx = _index(elements)
    fixed = {k: v * scale for k, v in fixed.items()}
    n = len(nodes)

    def volts(x):
        out = {GROUND: 0.0, **fixed}
        out.update({node: x[i] for node, i in idx.items()})
        return out

    def residual(x):
        v = volts(x)
        f = np.zeros(n)

        def leave(node, current):
            if node in idx:
                f[idx[node]] += current

        for e in elements:
            if e.kind == "R":
                a, b = e.nodes
                i = (v[a] - v[b]) / e.value
                leave(a, i)
                leave(b, -i)
            elif e.kind == "I":  # SPICE: current flows n+ -> source -> n-
                a, b = e.nodes
                leave(a, e.value * scale)
                leave(b, -e.value * scale)
            elif e.kind == "D":
                a, b = e.nodes
                i, _ = _diode(v[a] - v[b], e.p("IS"), e.p("N"))
                i += GMIN * (v[a] - v[b])
                leave(a, i)
                leave(b, -i)
            elif e.kind == "Q":
                c, b, em = e.nodes
                ic, ib = bjt_currents(v[b] - v[em], v[b] - v[c], e.p("IS"), e.p("BF"))
                ic -= GMIN * (v[b] - v[c])  # gmin across the base-collector junction
                ib += GMIN * (v[b] - v[em]) + GMIN * (v[b] - v[c])
                leave(c, ic)  # terminal currents flow into the device
                leave(b, ib)
                leave(em, -(ic + ib))
        return f

    x = np.full(n, 0.3) if guess is None else guess.copy()
    nonlinear = any(e.kind in "DQ" for e in elements)
    for _ in range(max_iter):
        f = residual(x)
        jac = np.zeros((n, n))
        h = 1e-7
        for j in range(n):
            step = np.zeros(n)
            step[j] = h
            jac[:, j] = (residual(x + step) - f) / h
        dx = np.linalg.solve(jac, -f)
        alpha, norm = 1.0, np.max(np.abs(f), initial=0)
        while nonlinear and alpha > 1e-6 and np.max(np.abs(residual(x + alpha * dx)), initial=0) > norm:
            alpha /= 2
        dx = alpha * dx
        x = x + dx
        if np.max(np.abs(dx), initial=0) < 1e-12:
            break
    else:
        raise ArithmeticError("Newton iteration did not converge")
    if np.max(np.abs(residual(x)), initial=0) > 1e-9:
        raise ArithmeticError("KCL residual too large")
    return (volts(x), x) if return_x else volts(x)


def ac_solve(elements, freq):
    """Complex nodal analysis with unit AC amplitude on grounded V/I sources."""
    fixed, nodes, idx = _index(elements)
    w = 2 * math.pi * freq
    n = len(nodes)
    y = np.zeros((n, n), dtype=complex)
    rhs = np.zeros(n, dtype=complex)
    vfix = {GROUND: 0j, **{k: complex(e.p("AC", 0.0)) for e in elements if e.kind == "V" for k in [e.nodes[0]]}}

    for e in elements:
        if e.kind in "RLC":
            z = {"R": e.value, "L": 1j * w * e.value, "C": 1 / (1j * w * e.value)}[e.kind]
            g = 1 / z
            a, b = e.nodes
            for p, q in ((a, b), (b, a)):
                if p in idx:
                    y[idx[p], idx[p]] += g
                    if q in idx:
                        y[idx[p], idx[q]] -= g
                    else:
                        rhs[idx[p]] += g * vfix[q]
        elif e.kind == "I":
            a, b = e.nodes
            amp = e.p("AC", 0.0)
            if a in idx:
                rhs[idx[a]] -= amp
            if b in idx:
                rhs[idx[b]] += amp
    sol = np.linalg.solve(y, rhs)
    return {**vfix, **{node: sol[i] for node, i in idx.items()}}


def rc_transient(elements, t):
    """Node voltages at time t after all grounded sources step on at t=0, capacitors at 0 V.

    Every unknown node must carry exactly one grounded capacitor (diagonal C).
    """
    fixed, nodes, idx = _index(elements)
    n = len(nodes)
    g = np.zeros((n, n))
    b = np.zeros(n)
    cap = np.zeros(n)
    for e in elements:
        if e.kind == "R":
            a, c = e.nodes
            cond = 1 / e.value
            for p, q in ((a, c), (c, a)):
                if p in idx:
                    g[idx[p], idx[p]] += cond
                    if q in idx:
                        g[idx[p], idx[q]] -= cond
                    else:
                        b[idx[p]] += cond * fixed.get(q, 0.0)
        elif e.kind == "I":  # step current source, n+ -> n-
            a, c = e.nodes
            if a in idx:
                b[idx[a]] -= e.value
            if c in idx:
                b[idx[c]] += e.value
        elif e.kind == "C":
            a, c = e.nodes
            if c != GROUND or a not in idx:
                raise ValueError("Capacitors must be grounded on unknown nodes")
            cap[idx[a]] += e.value
    if np.any(cap <= 0):
        raise ValueError("Each unknown node needs a grounded capacitor")
    v_inf = np.linalg.solve(g, b)
    s = np.diag(cap ** -0.5)
    lam, vec = np.linalg.eigh(s @ g @ s)
    # v(t) = v_inf + S V exp(-lam t) V^T S^-1 (v0 - v_inf), v0 = 0
    decay = vec @ np.diag(np.exp(-lam * t)) @ vec.T
    vt = v_inf + s @ decay @ np.diag(cap ** 0.5) @ (-v_inf)
    return {node: vt[i] for node, i in idx.items()}, 1 / lam.min(), {node: v_inf[i] for node, i in idx.items()}


# ----------------------------------------------------------------- ngspice

_EXE: list[str] | None = None
VALUE = re.compile(r"(?im)^\s*([a-z_][\w()#.,\[\]@:-]*)\s*=\s*([+\-]?\d[\d.]*(?:e[+\-]?\d+)?)")


def ngspice_command(executable=None, library_dir=None):
    root = Path(os.environ.get("VORTEX_NGSPICE_ROOT", "/home/tauser/projects/electronics-ai/.cache/ngspice36/portable/usr"))
    exe = Path(executable) if executable else root / "bin/ngspice"
    lib = Path(library_dir) if library_dir else root / "lib/x86_64-linux-gnu"
    prefix = ["/lib64/ld-linux-x86-64.so.2", "--library-path", str(lib)] if lib.is_dir() else []
    return [*prefix, str(exe)]


def init_worker(command):
    global _EXE
    _EXE = command


def spice_value(v):
    return f"{v:.12g}"


def run_ngspice(netlist: str, command=None, timeout=20):
    command = command or _EXE or ngspice_command()
    with tempfile.TemporaryDirectory(prefix="vortex-forge-") as work:
        deck = Path(work) / "c.cir"
        deck.write_text(netlist, encoding="ascii")
        run = subprocess.run([*command, "-n", "-b", deck.name], cwd=work, capture_output=True,
                             encoding="utf-8", errors="replace", timeout=timeout, check=False)
    text = run.stdout + run.stderr
    if run.returncode or re.search(r"(?im)^\s*(?:error|fatal)\b", text):
        raise RuntimeError(f"ngspice failed: {text[-400:]}")
    return {k.lower(): float(v) for k, v in VALUE.findall(text)}


def deck(title, elements, commands, models=()):
    lines = [f"* {title}"]
    for e in elements:
        a = " ".join(e.nodes)
        if not e.name.upper().startswith(e.kind):
            e = Element(e.kind + e.name, e.kind, e.nodes, e.value, e.params)
        if e.kind == "V":
            ac = e.p("AC")
            lines.append(f"{e.name} {a} dc {spice_value(e.value)}" + (f" ac {spice_value(ac)}" if ac else ""))
        elif e.kind == "I":
            ac = e.p("AC")
            lines.append(f"{e.name} {a} dc {spice_value(e.value)}" + (f" ac {spice_value(ac)}" if ac else ""))
        elif e.kind in "RLC":
            ic = " ic=0" if e.kind == "C" and e.p("IC0") else ""
            lines.append(f"{e.name} {a} {spice_value(e.value)}{ic}")
        elif e.kind == "D":
            lines.append(f"{e.name} {a} m{e.name.lower()}")
            lines.append(f".model m{e.name.lower()} d(is={spice_value(e.p('IS'))} n={spice_value(e.p('N'))})")
        elif e.kind == "Q":
            lines.append(f"{e.name} {a} m{e.name.lower()}")
            lines.append(f".model m{e.name.lower()} npn(is={spice_value(e.p('IS'))} bf={spice_value(e.p('BF'))})")
    lines += [*models, ".options reltol=1e-7 abstol=1e-15 vntol=1e-10", ".control", "set numdgt=12", *commands, "quit", ".endc", ".end"]
    return "\n".join(lines) + "\n"
