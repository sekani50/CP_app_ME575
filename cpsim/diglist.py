"""
Defect-by-defect assessment and a prioritised dig list (the decision made after a DCVG/ACVG survey).

For each discrete defect at a given rectifier setting:
  ON potential at the defect location (what CIPS reads over it, including the defect's own soil gradient),
  IR-free potential of the exposed steel, current density, residual corrosion rate (Faraday on the Fe
  partial current), ISO status against the resistivity-dependent protection potential and the -1.2 V limit,
  Aramco status of the ON reading, and the "false pass" flag (ON passes Aramco, steel is under-protected).
With a kinetic ensemble: probability of under- and over-protection and the corrosion-rate spread, so the
ranking does not hinge on one parameter set.

Model-predicted DCVG %IR (approximate, for matching the list to a survey): the surface soil potential above
the defect, rho * dI / (2 pi (burial - D/2)), divided by the pipe-to-remote-earth swing dV_metal between
rectifier ON and OFF, x 100.

Priority classes
  1  dig / repair now : P(under-protected) >= 0.5
  2  investigate      : 0.1 <= P(under) < 0.5, or P(over-protected) >= 0.5 (disbondment / hydrogen risk)
  3  no action        : otherwise
Ranked within class by mean corrosion rate (class 1-2 under-protection) then by P(over).
"""
import numpy as np

from . import window as wd, uncertainty as uq, kinetics as kin
from .params import iso_protection_potential, REGISTER, over_limit

A_MIN = REGISTER["ARAMCO_ON_MIN"].value
ISO_EL = REGISTER["ISO_EL"].value


def assess(result):
    """Per-defect table (dict of arrays) from one solved Result."""
    d = result.defects
    if d is None:
        return None
    case = result.case
    Ep = iso_protection_potential(d["rho"], soil=case.soil, x=d["x"])
    cr = kin.corrosion_rate_um_y(d["E_off"], case)
    return dict(x=d["x"], d=d["d"], rho=d["rho"], I=d["I"], j=d["j"], V_on=d["V_on"], E_off=d["E_off"],
                Ep=Ep, cr=cr, iso_under=d["E_off"] > Ep, iso_over=d["E_off"] < over_limit(),
                aramco_pass=d["V_on"] <= A_MIN,
                false_pass=(d["V_on"] <= A_MIN) & (d["E_off"] > Ep))


def dcvg_ir(case, I_total, x=None):
    """Model-predicted DCVG %IR for each defect (rectifier ON at I_total vs OFF)."""
    r_on = wd.solve_at(case, I_total, x=x)
    r_off = wd.solve_at(case, 1e-9, x=x)
    don, doff = r_on.defects, r_off.defects
    k_on = [int(np.argmin(np.abs(r_on.x - xx))) for xx in don["x"]]
    k_off = [int(np.argmin(np.abs(r_off.x - xx))) for xx in don["x"]]
    dV = np.abs(r_on.V_metal[k_on] - r_off.V_metal[k_off])
    dI = don["I"] - doff["I"]
    surf = don["rho"] * dI / (2 * np.pi * (case.burial - 0.5 * case.D))
    return 100.0 * surf / np.maximum(dV, 1e-12)


def dig_list(case, I_total, param_sets=None, x=None, with_ir=True):
    """Assess every defect at a rectifier setting; optionally over a kinetic ensemble.
    Returns (rows sorted by priority, representative result)."""
    r = wd.solve_at(case, I_total, x=x)
    base = assess(r)
    n = len(base["x"])
    if param_sets:
        E, CR = [], []
        for p in param_sets:
            rr = wd.solve_at(uq.with_params(case, p), I_total, x=x)
            a = assess(rr)
            E.append(a["E_off"]); CR.append(a["cr"])
        E, CR = np.array(E), np.array(CR)
        P_under = np.mean(E > base["Ep"][None, :], axis=0)
        P_over = np.mean(E < over_limit(), axis=0)
        cr_mean, cr_p90 = CR.mean(axis=0), np.percentile(CR, 90, axis=0)
    else:
        P_under = base["iso_under"].astype(float)
        P_over = base["iso_over"].astype(float)
        cr_mean = cr_p90 = base["cr"]
    ir = dcvg_ir(case, I_total, x=x) if with_ir else np.full(n, np.nan)
    rows = []
    for i in range(n):
        if P_under[i] >= 0.5:
            cls, action = 1, "dig and repair coating"
        elif P_under[i] >= 0.1:
            cls, action = 2, "investigate: instant-OFF / coupon at this defect"
        elif P_over[i] >= 0.5:
            cls, action = 2, "investigate: over-polarised (check disbondment; lower current if line allows)"
        else:
            cls, action = 3, "no action"
        rows.append(dict(id=i + 1, label=getattr(case.defects[i], "label", ""), x=float(base["x"][i]),
                         d_mm=1e3 * float(base["d"][i]), rho=float(base["rho"][i]), dcvg_ir=float(ir[i]),
                         V_on=float(base["V_on"][i]), E_off=float(base["E_off"][i]), Ep=float(base["Ep"][i]),
                         I_mA=1e3 * float(base["I"][i]), cr=float(base["cr"][i]),
                         P_under=float(P_under[i]), P_over=float(P_over[i]),
                         cr_mean=float(cr_mean[i]), cr_p90=float(cr_p90[i]),
                         aramco_pass=bool(base["aramco_pass"][i]), false_pass=bool(base["false_pass"][i]),
                         cls=cls, action=action))
    rows.sort(key=lambda o: (o["cls"], -o["P_under"], -o["cr_mean"], -o["P_over"]))
    for rank, o in enumerate(rows, 1):
        o["rank"] = rank
    return rows, r


def repair(case, ids):
    """Case with the given defects (1-based ids in the case's own order) removed (coating repaired)."""
    keep = [d for i, d in enumerate(case.defects, 1) if i not in set(ids)]
    return case.copy(defects=keep)


def digs_needed(case, I_total, rows, param_sets=None, x=None, P_target=0.9):
    """Repair defects in dig-list order until every remaining defect is protected with
    probability >= P_target (or the list is exhausted). Returns history of (n_dug, worst P_under)."""
    order = [o["id"] for o in rows if o["cls"] <= 2 and o["P_under"] > 0]
    hist = []
    for n in range(0, len(order) + 1):
        c = repair(case, order[:n])
        if not c.defects:
            hist.append((n, 0.0)); break
        rr, _ = dig_list(c, I_total, param_sets, x=x, with_ir=False)
        worst = max(o["P_under"] for o in rr)
        hist.append((n, worst))
        if worst <= 1 - P_target:
            break
    return hist, order
