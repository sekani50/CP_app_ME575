"""
Soil-effect model: the effect of the soil, and nothing else, on CP of a buried pipeline.

The pipeline, coating, kinetics and rectifier arrangement are held fixed (a reference line); only the soil
changes. For each soil (cpsim.soil.Soil, with measured or derived resistivity) it reports
  * the soil side   : resistivity (and its source), O2 supply, chloride, deposits, SRB, buffer, ISO soil criterion,
                      EFC/CEOCOR required current density and ON potential;
  * the pipe side   : current needed so the least-protected point just reaches the criterion
                      (fixed -0.85 V, and the soil-dependent ISO criterion), the ON reading there and its IR error,
                      over-protected length at that current, and the state of the line at a common reference
                      current (the current that just protects the reference soil).

The main CP model uses the same Soil through params.apply_soil (resistivity measured or derived).
"""
from dataclasses import dataclass
import numpy as np

from .params import Case, apply_soil, set_criterion, criterion_mode, iso_protection_potential, FIXED_EP, FIXED_EL
from .soil import Soil, pitting_risk
from . import solver, classify as cl
from .sources import dwight_vertical

# Standard groundbed placed in the same soil (for the soil study only): one vertical anode column,
# 30 m active length, 0.25 m backfill diameter (deep-well size), Dwight formula; back EMF 2 V (SAES-X-400 5.6.5).
BED_LENGTH, BED_DIAM, BACK_EMF = 30.0, 0.25, 2.0


def reference_line():
    """Fixed pipeline for the soil study: the project's example line (7.5 km, 0.273 m), aged coating
    (r_c 1e4 ohm m2, holiday fraction 1e-3, 50 mm holidays), one end-fed rectifier, representative
    calibrated kinetics (params.REGISTER). Only the soil changes."""
    return Case(drains=[(0.0, 1.0)])


def _solve(case, I):
    return solver.solve(case.copy(drains=[(x, I) for x, _ in case.drains]))


def required_current(case, Ep, lo=1e-4, hi=200.0, tol=1e-3):
    """Total rectifier current (A) at which the least-protected point's IR-free potential equals Ep.
    Bisection on log(I). Returns (I, result) or (inf, None) if not reachable below `hi`."""
    if np.max(_solve(case, hi).E_off) > Ep:
        return float("inf"), None
    a, b = np.log(lo), np.log(hi)
    for _ in range(60):
        m = 0.5 * (a + b)
        r = _solve(case, np.exp(m))
        if np.max(r.E_off) > Ep:
            a = m
        else:
            b = m
        if b - a < tol:
            break
    I = float(np.exp(b))
    return I, _solve(case, I)


def _line_stats(r, Ep, El):
    k = int(np.argmax(r.E_off))                     # least-protected point
    x = r.x
    w = np.gradient(x)
    L = x[-1] - x[0]
    return dict(x_worst=float(x[k]), on_worst=float(r.V_on[k]), off_worst=float(r.E_off[k]),
                ir_worst=float(r.E_off[k] - r.V_on[k]),
                on_min=float(np.min(r.V_on)), off_min=float(np.min(r.E_off)),
                pct_under=float(min(100.0, 100 * np.sum(w[r.E_off > Ep]) / L)),
                pct_over=float(min(100.0, 100 * np.sum(w[r.E_off < El]) / L)))


def _case(line, soil, deposits=True, scaling="physics", bed=None):
    case = apply_soil(line, soil, deposits=deposits, scaling=scaling)
    if bed is not None:
        # anode bed in the same soil: its soil-potential field along the pipe scales with the soil resistivity
        case = case.copy(beds=[bed] + [None] * (len(case.drains) - 1))
    return case


def assess(soil, line=None, I_ref=None, deposits=True, scaling="physics", bed=None):
    """Soil + pipe outputs for one soil. I_ref (A): common current for the fixed-current comparison.
    scaling: 'physics' (soil O2 supply) or 'design' (TM 5-811-7 table ratio); bed: sources.Bed or None (remote)."""
    line = reference_line() if line is None else line
    st = soil.state()
    case = _case(line, soil, deposits, scaling, bed)
    case_nodep = _case(line, soil, False, scaling, bed)
    gate = soil.deposit_gate
    out = dict(st)
    out["j_lim_TLM"] = case.j_lim
    for tag, Ep in (("fixed", FIXED_EP), ("soilcrit", st["iso_Ep"])):
        I, r = required_current(case, Ep)
        # deposit gate (14 Nov 2026): deposits form only where the steel is polarized to <= gate (Mjwana 2018). If the
        # line's median IR-free potential at this current is above the gate, deposits would not form: recompute without.
        used = bool(deposits and st["deposit_factor"] > 1.0)
        if used and gate is not None and r is not None and float(np.median(r.E_off)) > gate:
            I, r = required_current(case_nodep, Ep)
            used = False
        out[f"{tag}_deposits_used"] = used
        out[f"I_req_{tag}"] = I
        if r is not None:
            for k, v in _line_stats(r, Ep, FIXED_EL).items():
                out[f"{tag}_{k}"] = v
            out[f"{tag}_pitting"] = pitting_risk(out[f"{tag}_off_worst"], soil, Ep)
    if st["robust_Ep"] != st["iso_Ep"]:
        Ir, rr = required_current(case, st["robust_Ep"])
        if deposits and st["deposit_factor"] > 1.0 and gate is not None and rr is not None and float(np.median(rr.E_off)) > gate:
            Ir, _ = required_current(case_nodep, st["robust_Ep"])
        out["I_req_robust"] = Ir
    if bed is None:
        out["R_bed_ohm"] = float(dwight_vertical(st["rho_ohm_m"], BED_LENGTH, BED_DIAM))
        for tag in ("fixed", "soilcrit"):
            I = out[f"I_req_{tag}"]
            out[f"V_rect_{tag}"] = float(I * out["R_bed_ohm"] + BACK_EMF) if np.isfinite(I) else float("inf")
    else:
        from .sources import rectifier_voltage
        for tag, Ep in (("fixed", FIXED_EP), ("soilcrit", st["iso_Ep"])):
            I = out[f"I_req_{tag}"]
            if np.isfinite(I):
                rv = rectifier_voltage(_solve(case, I), bed)
                out[f"V_rect_{tag}"], out["R_bed_ohm"] = float(rv["V"]), float(rv["R_bed"])
            else:
                out[f"V_rect_{tag}"] = float("inf")
    if I_ref is not None:
        r = _solve(case, I_ref)
        for k, v in _line_stats(r, FIXED_EP, FIXED_EL).items():
            out[f"atref_{k}"] = v
        out["atref_pitting"] = pitting_risk(out["atref_off_worst"], soil, FIXED_EP)
    return out


def reference_current(soil, line=None, scaling="physics", bed=None):
    line = reference_line() if line is None else line
    I, _ = required_current(_case(line, soil, True, scaling, bed), FIXED_EP)
    return I
