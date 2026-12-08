"""
Propagate parameter uncertainty through the pipeline model.

* compliance_current(): scales all rectifier currents until the least-protected point just meets
  a target ON potential (default: SAES-X-400 -1.2 V CSE). This answers the operator's question
  "if I just comply with SAES-X-400, what does the steel actually see?"
* ensemble(): runs a scenario for many parameter sets and returns arrays of outputs.
"""
import numpy as np
from scipy.optimize import brentq

from . import solver, classify as cl

KINETIC_KEYS = ("E_corr_t", "j_lim", "beta_a", "i0_H2", "beta_H2", "pH_s", "i0_O2", "beta_O2")
SCENARIO_KEYS = ("r_c", "f_hol", "d_hol", "rho_soil")


def with_params(case, p):
    kw = {k: v for k, v in p.items() if k in KINETIC_KEYS + SCENARIO_KEYS}
    return case.copy(**kw)


class Infeasible(Exception):
    """Target cannot be met within the current cap (e.g. a second station is needed)."""


def compliance_current(case, x, target=-1.2, tol_V=1e-4, I_cap=100.0):
    """Factor k on all drain currents so that max(V_on) == target. Returns (k, result).
    max(V_on) decreases monotonically with k: bracket by doubling from k = 1 (warm-starting each
    solve from the nearest previous solution), then Brent's method in log k.
    Raises Infeasible if the total current would exceed I_cap (stated assumption: 100 A per line)."""
    base = [(xd, I) for xd, I in case.drains]
    I0 = sum(I for _, I in base)
    lk_cap = np.log(I_cap / I0)
    cache = {}

    def run(lk):
        V0 = None
        if cache:
            near = min(cache, key=lambda q: abs(q - lk))
            V0 = cache[near].V_metal
        r = solver.solve(case.copy(drains=[(xd, np.exp(lk) * I) for xd, I in base]), x=x, V0=V0)
        if not r.converged:
            r = solver.solve(case.copy(drains=[(xd, np.exp(lk) * I) for xd, I in base]), x=x)
        if not r.converged:
            raise RuntimeError(f"solver did not converge at I = {np.exp(lk) * I0:.3g} A")
        cache[lk] = r
        return float(np.max(r.V_on) - target)

    a = min(0.0, lk_cap)
    fa = run(a)
    step = np.log(2.0) if fa > 0 else -np.log(2.0)
    b = min(a + step, lk_cap)
    fb = run(b)
    while fa * fb > 0:
        if fb > 0 and b >= lk_cap:
            raise Infeasible(f"far end cannot reach {target} V ON with <= {I_cap:.0f} A")
        a, fa = b, fb
        b = min(b + step, lk_cap) if step > 0 else b + step
        fb = run(b)
        if b < -30:
            raise RuntimeError("bracketing failed")
    lk = brentq(run, min(a, b), max(a, b), xtol=1e-9, rtol=1e-12)
    r = cache[lk] if lk in cache else None
    if r is None:
        run(lk)
        r = cache[lk]
    if abs(np.max(r.V_on) - target) > tol_V:
        raise RuntimeError("compliance search did not reach tolerance")
    return float(np.exp(lk)), r


def summarize(r, I_total):
    A, I_ = cl.aramco(r), cl.iso(r)
    D = cl.disagreement(r, n_sub=10)
    return dict(I_total=I_total,
                ON_min=float(r.V_on.min()), ON_max=float(r.V_on.max()),
                OFF_min=float(r.E_off.min()), OFF_max=float(r.E_off.max()),
                aramco_L_under=A["L_under"], aramco_L_over=A["L_over"],
                iso_L_under=I_["L_under"], iso_L_over=I_["L_over"], iso_L_adequate=I_["L_adequate"],
                false_pass_over=D["false_pass_over"], false_pass_under=D["false_pass_under"],
                ir_drop_drain=float(r.E_off[0] - r.V_on[0]))


def ensemble(base_case, param_sets, mode="fixed", x=None, n=801, target=-1.2):
    """mode='fixed': use the case's drain currents. mode='comply': scale currents to meet target."""
    if x is None:
        x = np.linspace(0, base_case.L, n)
    out = []
    for p in param_sets:
        c = with_params(base_case, p)
        if mode == "comply":
            try:
                k, r = compliance_current(c, x, target)
            except Infeasible:
                out.append(None)
                continue
            I_tot = k * sum(I for _, I in c.drains)
        else:
            r = solver.solve(c, x=x)
            I_tot = sum(I for _, I in c.drains)
        s = summarize(r, I_tot)
        s["_V_on"] = r.V_on
        s["_E_off"] = r.E_off
        out.append(s)
    ref = next(o for o in out if o is not None)
    res = {}
    for k in ref:
        if k.startswith("_"):
            res[k] = np.array([o[k] if o is not None else np.full_like(ref[k], np.nan) for o in out])
        else:
            res[k] = np.array([o[k] if o is not None else np.nan for o in out], dtype=float)
    res["feasible"] = np.array([o is not None for o in out])
    return res, x


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)
