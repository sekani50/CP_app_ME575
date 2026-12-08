"""
The questions the app answers (docs/app_design.md sec. 3 and 5). No physics here: every number comes from cpsim.

Logic that cpsim holds only for one station is restated for several stations, and tests/test_app_engine.py requires the
result to equal the original exactly when there is one station:
  current_for        = soil_effect.required_current, segment_report.required_current_soil
  operating_window   = window.operating_window (with the limits of design sec. 4.1)
  setting_life       = segment_report.setting_life
  segment_report     = segment_report.report
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from cpsim import coating as co, segment_report as sr, solver, window as wd
from cpsim.params import FIXED_EL, FIXED_EP
from cpsim.soil import pitting_decision
from cpsim.sources import dwight_vertical

from . import inputs as ip, labels as lb

ON_UPPER_V = -3.0            # SAES-X-400; SAEP-333 gives no ON maximum
SAEP_ON = (-1.1, -1.0)       # SAEP-333 Table 1: non-sabkha, sabkha
X400_ON = -1.2               # SAES-X-400
N_X = 801
BALANCE_TOL_A = 1e-8         # largest current imbalance accepted at a node when no station is on


@dataclass(frozen=True)
class Criterion:
    key: str
    label: str
    on_min: str | None        # saep333 | x400 | None
    protection: str           # fixed | soil


CRITERIA = {
    "saep333": Criterion("saep333", "SAEP-333 ON minimum (−1.1 / −1.0 V) with IR-free −0.85 / −1.15 V", "saep333", "fixed"),
    "ir_free": Criterion("ir_free", "IR-free only (−0.85 / −1.15 V)", None, "fixed"),
    "soil": Criterion("soil", "Soil-specific IR-free criterion per segment, with −1.15 V", None, "soil"),
    "x400": Criterion("x400", "SAES-X-400 ON minimum (−1.2 V) with IR-free −0.85 / −1.15 V", "x400", "fixed"),
}
DEFAULT_CRITERION = "saep333"


class NoAnswer(Exception):
    """The model cannot answer this case; the message says why, and no number is shown."""


@dataclass
class Built:
    lc: ip.LineCase
    case: object
    states: list
    coatings: list
    route: object
    decisions: list


def build(lc, age=None, band=None):
    """Case for the line, with the stations that are on, each carrying its share of a total current of 1 A."""
    shares = lc.shares()
    if not shares:
        raise NoAnswer("All stations are switched off, so there is no current to search for.")
    case, states, coatings, route = sr.build(lc.line, lc.segs, age=age, band=band)
    case = case.copy(drains=[(km * 1e3, s) for km, s in shares])
    return Built(lc, case, states, coatings, route, lc.sabkha_decisions())


def scaled(case, I_total):
    return case.copy(drains=[(x, s * I_total) for x, s in case.drains])


def solve_total(case, I_total, n=None):
    c = scaled(case, I_total)
    return solver.solve(c) if n is None else solver.solve(c, n=n)


# ---- limits along the line --------------------------------------------------------------------------------------------
def on_minimum(b, cr, x):
    """ON minimum (V) at each x, or None when the criterion has no ON part."""
    if cr.on_min is None:
        return None
    if cr.on_min == "x400":
        return np.full_like(np.asarray(x, float), X400_ON)
    per_seg = np.array([SAEP_ON[1] if d.is_sabkha else SAEP_ON[0] for d in b.decisions])
    return per_seg[b.route.index(x)]


def protection_limit(b, cr, x):
    """IR-free protection limit (V) at each x."""
    x = np.asarray(x, float)
    if cr.protection == "fixed":
        return np.full_like(x, FIXED_EP)
    rho = b.case.field_at("rho_soil", b.route.x0)
    per_seg = np.array([s.iso_criterion(float(r)) for s, r in zip(b.route.soils, np.atleast_1d(rho))])
    return per_seg[b.route.index(x)]


def passes_protection(b, cr):
    return lambda r: bool(np.max(r.E_off - protection_limit(b, cr, r.x)) <= 0.0)


def passes_on(b, cr):
    return lambda r: bool(np.max(r.V_on - on_minimum(b, cr, r.x)) <= 0.0)


def current_for(case, passes, lo=1e-4, hi=200.0, tol=1e-3):
    """Lowest total current (A) that passes; inf if not reachable below hi. Bisection on log(I), as soil_effect."""
    if not passes(solve_total(case, hi)):
        return float("inf")
    a, b = np.log(lo), np.log(hi)
    for _ in range(60):
        m = 0.5 * (a + b)
        if passes(solve_total(case, float(np.exp(m)))):
            b = m
        else:
            a = m
        if b - a < tol:
            break
    return float(np.exp(b))


def _metric(b, cr):
    def m(r):
        lim = on_minimum(b, cr, r.x)
        return dict(aramco_min=float(np.max(r.V_on - lim)) if lim is not None else -1.0,
                    aramco_max=float(np.min(r.V_on) - ON_UPPER_V),
                    iso_min=float(np.max(r.E_off - protection_limit(b, cr, r.x))),
                    iso_max=float(np.min(r.E_off) - FIXED_EL))
    return m


def operating_window(b, cr, x=None, I_floor=1e-3, I_cap=ip.WINDOW_CAP_A):
    """window.operating_window, with this criterion's limits. In the result, 'aramco' is the ON part and 'iso' the IR-free part."""
    x = np.linspace(0.0, b.case.L, N_X) if x is None else x
    ev = wd._Evaluator(b.case, x)
    ev.metric = _metric(b, cr)
    lk_lo, lk_hi = np.log(I_floor / ev.I0), np.log(I_cap / ev.I0)

    def to_I(lk, kind):
        if lk == -np.inf:
            return I_floor if kind == "min" else 0.0
        return np.inf if lk == np.inf else float(np.exp(lk) * ev.I0)

    w = wd.Window(I_min_A=to_I(ev.crossing("aramco_min", lk_lo, lk_hi), "min"),
                  I_max_A=to_I(ev.crossing("aramco_max", lk_lo, lk_hi), "max"),
                  I_min_I=to_I(ev.crossing("iso_min", lk_lo, lk_hi), "min"),
                  I_max_I=to_I(ev.crossing("iso_max", lk_lo, lk_hi), "max"),
                  I_cap=I_cap, I_floor=I_floor)
    w.extra["n_solves"] = len(ev.cache)
    return w


def _kind(cr):
    return "both" if cr.on_min else "iso"


def _num(v):
    return None if v is None or not np.isfinite(v) else float(v)


def window_summary(w, cr):
    kind = _kind(cr)
    lo, hi = w.bounds(kind)
    exists = w.exists(kind)
    if exists:
        upper = ("the −1.15 V IR-free limit" if w.I_max_I <= w.I_max_A else "the −3.0 V ON limit") if np.isfinite(hi) else \
            f"the {w.I_cap:g} A search limit"
        reason = f"The upper end is set by {upper}."
    elif not np.isfinite(lo) or lo > w.I_cap:
        reason = f"No current up to the {w.I_cap:g} A search limit reaches the protection limit."
    else:
        reason = (f"No common range: protection needs at least {lo:.3g} A, but the limit on over-protection is reached at "
                  f"{hi:.3g} A.")
    return dict(criterion=cr.key, label=cr.label, lo_A=_num(lo), hi_A=_num(min(hi, w.I_cap)), hi_is_cap=bool(not np.isfinite(hi)),
                exists=bool(exists), setpoint_A=_num(w.setpoint(kind)), ratio=_num(w.margin_ratio(kind)), reason=reason,
                on_lo_A=_num(w.I_min_A) if cr.on_min else None, on_hi_A=_num(w.I_max_A), ir_lo_A=_num(w.I_min_I),
                ir_hi_A=_num(w.I_max_I))


# ---- what the pipe sees ----------------------------------------------------------------------------------------------
def _cell_widths(x):
    w = np.zeros_like(x)
    d = np.diff(x)
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


def assess(b, r, cr):
    """Lengths under / in window / over, the weakest point and the ON check, for one solution."""
    x, E, V = np.asarray(r.x), np.asarray(r.E_off), np.asarray(r.V_on)
    w = _cell_widths(x) / 1e3
    Ep = protection_limit(b, cr, x)
    under, over = E > Ep, E < FIXED_EL
    k = int(np.argmax(E - Ep))
    out = dict(under_km=float(w[under].sum()), over_km=float(w[over].sum()), in_window_km=float(w[~(under | over)].sum()),
               length_km=float(w.sum()), weakest_km=float(x[k] / 1e3), weakest_segment=b.route.soil_at(x[k]).name,
               weakest_E_off_V=float(E[k]), weakest_limit_V=float(Ep[k]), weakest_margin_V=float(Ep[k] - E[k]),
               most_negative_E_off_V=float(E.min()), ir_drop_max_V=float(np.max(E - V)), on_most_positive_V=float(V.max()),
               on_most_negative_V=float(V.min()))
    lim = on_minimum(b, cr, x)
    if lim is not None:
        out["on_short_km"] = float(w[V > lim].sum())
    out["on_beyond_upper_km"] = float(w[V < ON_UPPER_V].sum())
    return out


def profile_rows(b, r, cr, n=401):
    x = np.linspace(float(r.x[0]), float(r.x[-1]), n)
    E, V = np.interp(x, r.x, r.E_off), np.interp(x, r.x, r.V_on)
    Ep, lim = protection_limit(b, cr, x), on_minimum(b, cr, x)
    rows = []
    for i, xi in enumerate(x):
        state = "under" if E[i] > Ep[i] else "over" if E[i] < FIXED_EL else "in window"
        row = dict(km=float(xi / 1e3), ir_free_V=float(E[i]), on_V=float(V[i]), protection_limit_V=float(Ep[i]), state=state,
                   segment=b.route.soil_at(xi).name)
        if lim is not None:
            row["on_minimum_V"] = float(lim[i])
        rows.append(row)
    return rows


def _require(r):
    if not r.converged:
        raise NoAnswer("The solver did not converge for these inputs, so no result is shown.")
    return r


def _evidence(lc):
    return lb.OUTSIDE if any(i.outside_checked for i in ip.validate(lc)[1]) else lb.MODEL


def _sabkha_notes(lc):
    out, assumed = [], False
    for (_, s, _), d in zip(lc.segs, lc.sabkha_decisions()):
        out.append(f"{s.name}: {d.reason}.")
        assumed = assumed or d.assumption
    if assumed:
        out.append("Assumption: " + lb.SABKHA_SOURCE)
    return out


def assumptions(lc, cr, age=None):
    ln = lc.line
    band = "cautious band (coating worse than 9 in 10)" if ln["band"] == "low" else "central band"      # low = P10 (design value)
    out = [f"Criterion: {cr.label}.", lb.OVER,
           f"Coating {ln['coating']} + {ln['joint']}, age {ln['age'] if age is None else age:g} y, {band}, {ln['T']:g} °C.",
           lb.REMOTE_BED]
    if cr.on_min:
        out.append(lb.ON_UPPER)
    if cr.on_min == "saep333":
        out += _sabkha_notes(lc)
    if ip.station_share_note(lc):
        out.append(ip.station_share_note(lc))
    for (_, s, _) in lc.segs:
        if not s.has_chemistry():
            out.append(f"{s.name}: no pore-water chemistry, so hardness and chloride are unknown and treated conservatively.")
    out += [i.message for i in ip.validate(lc)[1] if i.outside_checked]
    return out


def _coupon_notes(lc, b, r):
    """SAEP-333 Table 1 note 6: FBE in sabkha, shown separately."""
    rows = []
    edges = lc.seg_edges_m()
    for i, ((_, s, over), d) in enumerate(zip(lc.segs, b.decisions)):
        if d.is_sabkha and over.get("coating", lc.line["coating"]) == "FBE":
            m = (r.x >= edges[i]) & (r.x <= edges[i + 1])
            E = float(np.max(r.E_off[m]))
            rows.append(dict(segment=s.name, least_negative_ir_free_V=E, coupon_off_limit_V=FIXED_EP,
                             model_meets_it="yes" if E <= FIXED_EP else "no"))
    return rows


# ---- tasks: each returns the record shown on a page ---------------------------------------------------------------------
DESIGN_KINDS = ("current_window", "remediation", "remedy_map", "design_length", "design_coating", "design_joint")   # results that give design advice


def _result(kind, answer, evidence, assumptions_, data=None, tables=None, limits=None):
    limits = list(limits or [])
    if kind in DESIGN_KINDS:
        from app import kinsets
        limits.append(kinsets.DESIGN_BOUND)          # Ade, 30 Nov 2026 (coating design note sec. 24.9)
    return dict(ok=True, kind=kind, answer=answer, evidence=evidence, assumptions=assumptions_, limits=limits,
                data=data or {}, tables=tables or {})


def _state_sentence(a, I):
    if a["under_km"] < 1e-6 and a["over_km"] < 1e-6:
        return f"At {I:.3g} A the whole line ({a['length_km']:.1f} km) is inside the IR-free window."
    parts = []
    if a["under_km"] >= 1e-6:
        parts.append(f"{a['under_km']:.2f} km is under-protected")
    if a["over_km"] >= 1e-6:
        parts.append(f"{a['over_km']:.2f} km is over-protected")
    return f"At {I:.3g} A " + " and ".join(parts) + f", out of {a['length_km']:.1f} km."


def free_corrosion(lc):
    """(Built, solution) with every station off. The solver's own residual is relative to the drain current, so at 0 A the current
    balance of each node is checked directly. Small currents along the steel between soils are part of the answer, not an error."""
    case, states, coatings, route = sr.build(lc.line, lc.segs)
    b = Built(lc, case, states, coatings, route, lc.sabkha_decisions())
    r = solver.solve(case.copy(drains=[(lc.stations[0].km * 1e3, 0.0)]), n=N_X)
    balance = r.i_line * _cell_widths(np.asarray(r.x))
    balance[:-1] += r.I_face
    balance[1:] -= r.I_face
    if not np.all(np.isfinite(balance)) or np.max(np.abs(balance)) > BALANCE_TOL_A:
        raise NoAnswer("With every station off the solver did not reach a balanced state, so no result is shown.")
    return b, r


def _free_corrosion_result(lc, cr):
    b, r = free_corrosion(lc)
    a = assess(b, r, cr)
    E_lo, E_hi = float(np.min(r.E_off)), float(np.max(r.E_off))
    potential = f"{E_hi:.3f} V" if E_hi - E_lo < 0.0005 else f"{E_lo:.3f} to {E_hi:.3f} V"
    if a["under_km"] >= a["length_km"] - 1e-6:
        state = f"so the whole line ({a['length_km']:.1f} km) is under-protected"
    else:
        state = f"so {a['under_km']:.2f} km of {a['length_km']:.1f} km is under-protected against the selected criterion"
    answer = f"All stations are off, so no protection current flows. The line sits at its free-corrosion potential, {potential} IR-free, {state}."
    stations = [dict(km=s.km, state="off", current_A=0.0) for s in lc.stations]
    return _result("protection", answer, _evidence(lc), assumptions(lc, cr),
                   dict(I_total_A=0.0, I_source="all stations are off", assess=a, criterion=cr.key, free_corrosion=True,
                        free_corrosion_V=[E_lo, E_hi], current_between_soils_A=float(np.max(np.abs(r.I_face)))),
                   dict(profile=profile_rows(b, r, cr), stations=stations), [lb.FREE_CORROSION])


def protection_now(lc, params, progress=lambda f, t="": None):
    cr = CRITERIA[params.get("criterion", DEFAULT_CRITERION)]
    if not lc.active():
        return _free_corrosion_result(lc, cr)
    else:
        b = build(lc)
        I = params.get("I_total_A")
        source = "the current entered on this page"
        if I is None:
            I = lc.setting_A()
            source = "the station currents on the input sheet"
        if I is None:
            progress(0.3, "Finding the operating window")
            w = window_summary(operating_window(b, cr), cr)
            if w["exists"]:
                I, source = w["setpoint_A"], "no setting given: middle of the operating window"
            else:
                I = current_for(b.case, passes_protection(b, cr))
                if not math.isfinite(I):
                    raise NoAnswer("No current up to 200 A protects the whole line, and no setting was given.")
                source = "no setting given and no common window: the current needed for protection"
        r = _require(solve_total(b.case, float(I), n=N_X))
    a = assess(b, r, cr)
    answer = _state_sentence(a, float(I)) + (f" The weakest point is at km {a['weakest_km']:.2f} ({a['weakest_segment']}), "
                                             f"at {a['weakest_E_off_V']:.3f} V IR-free.")
    if "on_short_km" in a and a["on_short_km"] > 1e-6:
        answer += f" {a['on_short_km']:.2f} km is short of the ON minimum."
    stations = [dict(km=s.km, state="on" if s.on else "off",
                     current_A=(float(I) * share if s.on else 0.0))
                for s, share in zip(lc.stations, _all_shares(lc))]
    tables = dict(profile=profile_rows(b, r, cr), stations=stations)
    coupons = _coupon_notes(lc, b, r)
    extra = [lb.COUPON_NOTE] if coupons else []
    if coupons:
        tables["coupon_check"] = coupons
    off = [s for s in lc.stations if not s.on]
    limits = (["The outage calculation uses this line's inputs. The Pipeline 2 outage test was made with the October "
               "code, not with this version."] if off else [])
    return _result("protection", answer, _evidence(lc), assumptions(lc, cr) + extra,
                   dict(I_total_A=float(I), I_source=source, assess=a, criterion=cr.key), tables, limits)


def _all_shares(lc):
    it = iter(lc.shares())
    return [next(it)[1] if s.on else 0.0 for s in lc.stations]


def bed_resistance(lc, route, km):
    return float(dwight_vertical(route.soil_at(km * 1e3).resistivity(), lc.bed["length_m"], lc.bed["diam_m"]))


def rectifier_rows(lc, route, I_total):
    rows = []
    for (km, share) in lc.shares():
        R = bed_resistance(lc, route, km)
        rows.append(dict(station_km=km, soil=route.soil_at(km * 1e3).name, current_A=share * I_total, bed_resistance_ohm=R,
                         rectifier_V=share * I_total * R + lc.bed["back_emf_V"]))
    return rows


def current_window(lc, params, progress=lambda f, t="": None):
    cr = CRITERIA[params.get("criterion", DEFAULT_CRITERION)]
    b = build(lc)
    b_lo = build(lc, band="low")
    rules = [("−0.85 V IR-free everywhere, central coating", b, CRITERIA["ir_free"], passes_protection),
             ("−0.85 V IR-free everywhere, " + lb.CAUTIOUS_LC, b_lo, CRITERIA["ir_free"], passes_protection),
             ("Each segment's own soil criterion", b, CRITERIA["soil"], passes_protection),
             ("SAEP-333 ON minimum (−1.1 / −1.0 V)", b, CRITERIA["saep333"], passes_on),
             ("SAES-X-400 ON minimum (−1.2 V)", b, CRITERIA["x400"], passes_on)]
    req = []
    for i, (name, bb, c, fn) in enumerate(rules):
        progress(0.05 + 0.65 * i / len(rules), f"Required current: {name}")
        req.append(dict(rule=name, required_A=_num(current_for(bb.case, fn(bb, c)))))
    wins = []
    for i, c in enumerate(CRITERIA.values()):
        progress(0.7 + 0.25 * i / len(CRITERIA), f"Operating window: {c.label}")
        wins.append(window_summary(operating_window(b, c), c))
    chosen = next(w for w in wins if w["criterion"] == cr.key)
    I_req = req[0]["required_A"]
    tables = dict(required_current=req, windows=wins)
    if I_req is not None:
        tables["rectifier_at_required"] = rectifier_rows(lc, b.route, I_req)
    if chosen["exists"]:
        tables["rectifier_at_setting"] = rectifier_rows(lc, b.route, chosen["setpoint_A"])
        hi = f"{chosen['hi_A']:.3g} A" + (" (search limit)" if chosen["hi_is_cap"] else "")
        answer = (f"Under the selected criterion the line can run between {chosen['lo_A']:.3g} A and {hi}. "
                  f"The suggested setting is {chosen['setpoint_A']:.3g} A.")
    else:
        answer = "Under the selected criterion no single setting keeps the whole line within limits. " + chosen["reason"]
    limits = ["The rectifier voltage covers the anode bed and back-EMF only. Cable and pipe-to-bed circuit resistance are not included."]
    return _result("current_window", answer, _evidence(lc), assumptions(lc, cr),
                   dict(criterion=cr.key, chosen=chosen, required_fixed_A=I_req), tables, limits)


def setting_life(lc, I, horizon, cr=None, band=None):
    """First year (from the sheet's age, yearly) the setting leaves −0.85 / −1.15 V IR-free, and where."""
    line = lc.line
    x = np.linspace(0.0, line["L"], sr.N_X)
    out = dict(years_from_now=None, age=None)
    on_first = None
    for k in range(int(horizon) + 1):
        age = line["age"] + k
        b = build(lc, age=age, band=band)
        r = solve_total(b.case, I, n=len(x))
        E = np.interp(x, r.x, r.E_off)
        under, over = E > FIXED_EP, E < FIXED_EL
        if cr is not None and cr.on_min and on_first is None:
            V = np.interp(x, r.x, r.V_on)
            bad = V > on_minimum(b, cr, x)
            if bad.any():
                on_first = dict(years_from_now=k, age=age, km=float(x[np.argmax(bad)] / 1e3))
        if out["years_from_now"] is None and (under.any() or over.any()):
            xu = float(x[np.argmax(under)]) if under.any() else None
            xo = float(x[np.argmax(over)]) if over.any() else None
            out = dict(years_from_now=k, age=age, x_under_m=xu, x_over_m=xo,
                       under_km=float(under.mean() * line["L"] / 1e3), over_km=float(over.mean() * line["L"] / 1e3))
            if cr is None or not cr.on_min or on_first is not None:
                break
    if cr is not None and cr.on_min:
        out["on_first"] = on_first
    return out


def _setting(lc, b):
    """The setting to follow: the operator's, else the middle of today's IR-free window, else the required current."""
    I = lc.setting_A()
    if I:
        return float(I), "operator's setting (input sheet)"
    lo, hi = operating_window(b, CRITERIA["x400"]).bounds("iso")     # same search path as window.operating_window
    if np.isfinite(lo) and np.isfinite(hi) and lo <= hi:
        return float(math.sqrt(lo * hi)), "no setting given: middle of today's window"
    return float(current_for(b.case, passes_protection(b, CRITERIA["ir_free"]))), "no setting given and no window: the required current"


def future(lc, params, progress=lambda f, t="": None):
    cr = CRITERIA[params.get("criterion", DEFAULT_CRITERION)]
    step = float(params.get("step_y", 5.0))
    horizon = float(params.get("horizon_y", lc.line["horizon"]))
    rating = params.get("rating_A")
    a0 = lc.line["age"]
    ages = list(np.arange(a0, a0 + horizon + 1e-9, step))
    rows = []
    for i, a in enumerate(ages):
        progress(0.05 + 0.75 * i / len(ages), f"Coating age {a:g} y")
        b, b_lo = build(lc, age=float(a)), build(lc, age=float(a), band="low")
        I_c = current_for(b.case, passes_protection(b, CRITERIA["ir_free"]))
        I_d = current_for(b_lo.case, passes_protection(b_lo, CRITERIA["ir_free"]))
        w = window_summary(operating_window(b, cr), cr)
        rows.append(dict(age_y=float(a), years_from_now=float(a - a0), required_central_A=_num(I_c), required_design_value_A=_num(I_d),
                         window_lo_A=w["lo_A"], window_hi_A=w["hi_A"], window_exists=w["exists"]))
    progress(0.82, "Following the setting year by year")
    b = build(lc)
    today = window_summary(operating_window(b, cr), cr)
    if not lc.setting_A() and today["exists"]:
        I, src = today["setpoint_A"], "no setting given: middle of today's window under the selected criterion"
    else:
        I, src = _setting(lc, b)
    if not math.isfinite(I):
        raise NoAnswer("No current up to 200 A protects the whole line today, so there is no setting to follow.")
    life = setting_life(lc, I, horizon, cr)
    if life["years_from_now"] is None:
        answer = f"The setting {I:.3g} A stays inside −0.85 / −1.15 V IR-free for the next {horizon:g} years."
    else:
        xx = life["x_under_m"] if life["x_under_m"] is not None else life["x_over_m"]
        kind = "under-protected" if life["x_under_m"] is not None else "over-protected"
        life["where"], life["where_km"] = b.route.soil_at(xx).name, xx / 1e3
        whole = max(life["under_km"], life["over_km"]) >= 0.99 * lc.line["L"] / 1e3
        place = "over the whole line at once" if whole else f"first at km {xx / 1e3:.2f} in {life['where']}"
        when = "already today" if life["years_from_now"] == 0 else f"in {life['years_from_now']} years (coating age {life['age']:g} y)"
        answer = f"The setting {I:.3g} A becomes {kind} {when}, {place}."
    runout = None
    if rating:
        runout = _runout(rows, float(rating))
        answer += (f" The {float(rating):g} A rating is enough for the {horizon:g} years shown." if runout["central_y"] is None and
                   runout["design_value_y"] is None else
                   f" The {float(rating):g} A rating runs out " + _runout_text(runout) + ".")
    return _result("future", answer, _evidence(lc), assumptions(lc, cr),
                   dict(I_set_A=I, I_source=src, life=life, runout=runout, rating_A=rating, criterion=cr.key),
                   dict(ageing=rows),
                   ["Ages are checked yearly for the setting and every " + f"{step:g} years for the required current.",
                    "The cautious-coating curve can be uneven, because that coating state is sampled separately at each age.",   # coating design note sec. 13, 22.5
                    "The ageing rates were checked against published data. The forecast for this line has no field comparison."])


def _runout(rows, rating):
    def first(key):
        prev = None
        for r in rows:
            v = r[key]
            if v is None or v > rating:
                if prev is None or v is None:
                    return r["years_from_now"]
                return prev["years_from_now"] + (rating - prev[key]) / (v - prev[key]) * (r["years_from_now"] - prev["years_from_now"])
            prev = r
        return None
    return dict(central_y=first("required_central_A"), design_value_y=first("required_design_value_A"))


def _runout_text(ro):
    parts = []
    if ro["central_y"] is not None:
        parts.append(f"in about {ro['central_y']:.0f} years for the central coating")
    if ro["design_value_y"] is not None:
        parts.append(f"in about {ro['design_value_y']:.0f} years with the cautious coating")
    return " and ".join(parts)


def report_dict(lc):
    """segment_report.report for one or several stations."""
    line, segs = lc.line, lc.segs
    b = build(lc)
    case, sts, cs, route = b.case, b.states, b.coatings, b.route
    b_lo = build(lc, band="low")
    x = np.linspace(0.0, line["L"], sr.N_X)
    fixed, soilc = CRITERIA["ir_free"], CRITERIA["soil"]
    I_req = current_for(case, passes_protection(b, fixed))
    I_req_lo = current_for(b_lo.case, passes_protection(b_lo, fixed))
    I_soil = current_for(case, passes_protection(b, soilc))
    lo_w, hi_w = operating_window(b, CRITERIA["x400"], x=x).bounds("iso")     # same search path as window.operating_window
    if line.get("I_set"):
        I_use, I_src = line["I_set"], "operator's setting (input sheet)"
    elif np.isfinite(lo_w) and np.isfinite(hi_w) and lo_w <= hi_w:
        I_use, I_src = float(math.sqrt(lo_w * hi_w)), "no setting given: middle of today's window"
    else:
        I_use, I_src = float(I_req), "no setting given and no window: the required current"
    r = solve_total(case, I_use, n=sr.N_X)
    rx, Eoff, Von, jh = (np.asarray(v) for v in (r.x, r.E_off, r.V_on, r.j_hol))
    km0 = lc.shares()[0][0]
    s0 = route.soil_at(km0 * 1e3)
    R_bed = float(dwight_vertical(s0.resistivity(), lc.bed["length_m"], lc.bed["diam_m"]))
    V_rect = max(row["rectifier_V"] for row in rectifier_rows(lc, route, I_req)) if np.isfinite(I_req) else float("inf")
    out = dict(line=dict(L_km=line["L"] / 1e3, D_m=line["D"], wall_mm=line["t"] * 1e3, drain_km=km0,
                         coating=line["coating"], joint=line["joint"], age_y=line["age"], T_C=line["T"],
                         I_req_fixed_A=float(I_req), I_req_fixed_design_value_A=float(I_req_lo), I_req_soil_criterion_A=I_soil,
                         window_A=[float(lo_w), float(hi_w)], I_evaluated_A=float(I_use), I_evaluated_source=I_src,
                         R_bed_ohm=R_bed, bed_soil=s0.name, V_rect_at_I_req_V=float(V_rect),
                         weakest_x_km=float(rx[int(np.argmax(Eoff))] / 1e3),
                         weakest_segment=route.soil_at(rx[int(np.argmax(Eoff))]).name,
                         horizon_y=line["horizon"], converged=bool(getattr(r, "converged", True))),
               segments=[])
    sl = setting_life(lc, I_use, line["horizon"])
    out["line"]["setting_life"] = sl
    if sl["years_from_now"] is not None:
        xx = sl["x_under_m"] if sl["x_under_m"] is not None else sl["x_over_m"]
        sl["where"], sl["where_km"] = route.soil_at(xx).name, xx / 1e3
    x_edges = list(route.x0) + [line["L"]]
    for i, (s, st, c) in enumerate(zip(route.soils, sts, cs)):
        m = (rx >= x_edges[i]) & (rx <= x_edges[i + 1])
        w = np.gradient(rx)[m]
        E, V = Eoff[m], Von[m]
        Ep = s.iso_criterion()
        dep = s.deposits(E_irfree=float(np.median(E)))
        srb, srb_why = s.srb_decision()
        j, o2_why = s.o2_decision()
        crit, crit_why = s.criterion_decision()
        pit, pit_why = pitting_decision(float(E.max()), s, Ep)
        st_s = s.state()
        rep = co.segment_report(c, soil=s, D=line["D"], E_min=float(E.min()), E_max=float(E.max()), wall_mm=line["t"] * 1e3)
        flags = []
        if not s.has_chemistry():
            flags.append("no pore-water chemistry: hardness, chloride, sulfate unknown -> treated as soft (no deposits), "
                         "pitting not assessable")
        if s.pH is None:
            flags.append("pH not given")
        elif s.pH < 5.5:
            flags.append(f"acidic soil (pH {s.pH:g}): buffer-capacity data needed")
        if s.rho_measured is None:
            flags.append("resistivity derived, not measured (x1.4 lab, about x3 field)")
        seg = dict(
            name=s.name, from_km=x_edges[i] / 1e3, to_km=x_edges[i + 1] / 1e3,
            soil=dict(rho_ohm_m=s.resistivity(), rho_source=st_s["rho_source"], tds_g_L=st_s["tds_g_L"],
                      saturation=s.saturation, porosity=s.porosity, texture=s.texture, T_C=s.T_C,
                      j_lim_O2_A_m2=j, o2_reason=o2_why, anoxic=s.anoxic(),
                      deposits=dep["quality"], deposits_form=dep["forms"], deposit_factor=dep["factor"], deposit_reason=dep["reason"],
                      srb=srb, srb_reason=srb_why, buffered=s.buffered(),
                      chloride_M=s.chloride_M(), hardness_fH=s.hardness_fH(),
                      pitting=pit, pitting_reason=pit_why,
                      temp_factor=s.temp_factor(), criterion_V=crit, criterion_reason=crit_why, robust_V=s.robust_potential(),
                      design_category=s.design_category(), efc_J_ref=st_s["efc_J_ref"], efc_E_ref=st_s["efc_E_ref"],
                      missing_data=flags),
            coating=dict(type=rep["type"], joint=rep["joint"], age_y=rep["age_y"], k_soil=rep["k_soil"], f_T=rep["f_T"],
                         t_eff=rep["t_eff"], R_eff=rep["R_eff"], R_eff_design_value=b_lo.states[i]["R_eff"],
                         n_hol_per_km=rep["n_hol_per_km"], joints_failed_per_km=rep["joints_failed_per_km"],
                         joints_failed_per_km_design_value=b_lo.states[i]["joints_failed_per_km"],
                         shielded_joints_per_km=rep["shielded_joints_per_km"], water=rep["water"],
                         disbondment=rep["disbondment"], disbondment_reasons=rep["disbondment_reasons"],
                         body_shielding=rep["body_shielding"], joint_shielding=rep.get("joint_shielding"),
                         joint_shielding_reasons=rep.get("joint_shielding_reasons", []),
                         joint_rate_mm_y=rep.get("joint_rate_mm_y"), over_T_limit=rep["over_T_limit"],
                         T_limit=rep["T_limit"], notes=rep["notes"]),
            pipe=dict(E_off_min=float(E.min()), E_off_max=float(E.max()), V_on_min=float(V.min()), V_on_max=float(V.max()),
                      IR_max_V=float(np.max(E - V)),
                      under_km=float(np.sum(w[E > FIXED_EP]) / 1e3), over_km=float(np.sum(w[E < FIXED_EL]) / 1e3),
                      under_own_criterion_km=float(np.sum(w[E > Ep]) / 1e3),
                      weakest_km=float(rx[m][int(np.argmax(E))] / 1e3), j_hol_max_A_m2=float(np.max(jh[m]))))
        out["segments"].append(seg)
    return out


EQUIVALENT_AGE = ("Equivalent age: the coating's age converted to the reference conditions of the ageing clock, dry desert soil (ρ ≥ 79 Ω·m) at or below the coating's "
                  "rated temperature. It is the calendar age × the soil factor × the temperature factor. The model code and the studies call it the effective age.")   # app design sec. 18


def equivalent_age_text(v):
    """The model's wording 'effective age' as 'equivalent age' (docs/app_design.md sec. 18). Other values are returned unchanged."""
    if not isinstance(v, str):
        return v
    v = v.replace("effective age", "equivalent age").replace("Effective age", "Equivalent age")
    # no internal codes on the pages (sec. 23): the model's 'design value (P10)' coating is the cautious coating
    v = v.replace("at the design value (P10)", "with the " + lb.CAUTIOUS_LC)
    v = v.replace("Design value = the sampled coating state at P10 of coating resistance", "Cautious coating = the sampled coating state that 9 in 10 coatings are better than")
    return v.replace("design value (P10)", lb.CAUTIOUS_LC).replace("central / design value", "central / cautious")


def equivalent_age_rows(rows):
    """The report rows with the column coating.t_eff named coating.equivalent_age_y and the wording changed, in the same column order."""
    return [{("coating.equivalent_age_y" if k == "coating.t_eff" else k): equivalent_age_text(v) for k, v in r.items()} for r in rows]


def segment_report(lc, params, progress=lambda f, t="": None):
    progress(0.1, "Building the per-segment report")
    rep = report_dict(lc)
    cr = CRITERIA[params.get("criterion", DEFAULT_CRITERION)]
    ln = rep["line"]
    sl = ln["setting_life"]
    decisions = lc.sabkha_decisions()
    sabkha_rows = [dict(segment=s["name"], sabkha="yes" if d.is_sabkha else "no", basis=d.reason,
                        assumption="yes" if d.assumption else "no",
                        saep333_on_minimum_V=SAEP_ON[1] if d.is_sabkha else SAEP_ON[0])
                   for s, d in zip(rep["segments"], decisions)]
    worst = ln["weakest_segment"]
    if sl["years_from_now"] is None:
        future_txt = f"It stays inside the window for the next {ln['horizon_y']:g} years."
    elif sl["years_from_now"] == 0:
        future_txt = "It does not stay inside the window even today."
    else:
        future_txt = f"It first leaves the window in {sl['years_from_now']} years, at km {sl['where_km']:.2f} in {sl['where']}."
    answer = f"At {ln['I_evaluated_A']:.3g} A the weakest segment is {worst}, at km {ln['weakest_x_km']:.2f}. {future_txt}"
    md = equivalent_age_text(sr.to_markdown(rep, "Per-segment report")).replace("\n## Coating\n", "\n## Coating\n\n" + EQUIVALENT_AGE + "\n", 1) + "\n\n## Sabkha decision per segment\n\n" + \
        "\n".join(f"- **{r['segment']}:** {r['sabkha']} ({r['basis']})" for r in sabkha_rows) + "\n"
    if len(lc.active()) > 1:
        md += "\n## Stations\n\n" + "\n".join(f"- km {km:g}: {100 * s:.0f} % of the total current" for km, s in lc.shares()) + "\n"
    return _result("segment_report", answer, _evidence(lc), assumptions(lc, cr),
                   dict(report=rep, markdown=md), dict(segments=equivalent_age_rows(sr.to_rows(rep)), sabkha=sabkha_rows))


TASKS = dict(protection=protection_now, current_window=current_window, future=future, segment_report=segment_report)
