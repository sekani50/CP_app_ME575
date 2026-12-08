"""
Combined per-segment report: soil (S4) + coating risk + what the pipe sees, for a route of segments
(main_model_plan sec. 4.1; Ade, 17 Nov 2026: plan approved, simple CSV input sheet now, markdown + CSV/JSON output).

Input sheet (CSV, one file; see read_sheet):
  one row with kind = line   : L_km, D_m, wall_mm, drain_km (default 0), I_set_A (optional: the operator's setting),
                                coating, joint, age_y, band (default central), T_C (line / coating temperature),
                                horizon_y (default 30: how far ahead to look for the setting failing)
  one row per kind = segment  : start_km, name, texture, porosity, saturation, rho_measured, tds, Ca, Mg, Na, K, Cl, SO4,
                                HCO3 (meq/L), extract_ec, water_wt, bulk_density, T_C (soil), depth, flow_m_day, srb,
                                eh_mV, pH; coating, joint, age_y (optional per segment, else the line's)
  Blank cells = not measured (the soil model then treats them conservatively and the report flags them).
Every reason string is produced by the same function that produces the value (Soil.srb_decision, o2_decision,
criterion_decision, deposits, pitting_decision; coating.segment_report), so text and number cannot disagree.
"""
import csv, json, math
import numpy as np

from . import coating as co, solver, window as wd
from .params import Case, SoilRoute, FIXED_EP, FIXED_EL
from .soil import Soil, pitting_decision
from .soil_effect import required_current, BED_LENGTH, BED_DIAM, BACK_EMF
from .sources import dwight_vertical

ION_KEYS = ("Ca", "Mg", "Na", "K", "Cl", "SO4", "HCO3")
SOIL_FLOAT = ("porosity", "saturation", "rho_measured", "tds", "extract_ec", "water_wt", "bulk_density", "T_C", "depth",
              "flow_m_day", "eh_mV", "pH")
N_X = 801


def _f(v):
    v = (v or "").strip()
    return None if v == "" else float(v)


def _b(v):
    v = (v or "").strip().lower()
    return None if v == "" else v in ("1", "true", "yes", "y", "positive")


def read_sheet(path):
    """Returns (line dict, list of (start_m, Soil, coating overrides dict))."""
    line, segs = None, []
    with open(path, newline="") as fh:
        for row in csv.DictReader(r for r in fh if not r.lstrip().startswith("#")):
            kind = (row.get("kind") or "").strip().lower()
            if kind == "line":
                line = dict(L=_f(row["L_km"]) * 1e3, D=_f(row["D_m"]), t=_f(row["wall_mm"]) / 1e3,
                            drain=(_f(row.get("drain_km")) or 0.0) * 1e3, I_set=_f(row.get("I_set_A")),
                            coating=row["coating"].strip(), joint=row["joint"].strip(), age=_f(row["age_y"]) or 0.0,
                            band=(row.get("band") or "central").strip() or "central", T=_f(row.get("T_C")) or 30.0,
                            horizon=_f(row.get("horizon_y")) or 30.0)
            elif kind == "segment":
                kw = {k: _f(row.get(k)) for k in SOIL_FLOAT}
                kw = {k: v for k, v in kw.items() if v is not None}
                ions = {k: _f(row.get(k)) for k in ION_KEYS}
                if any(v is not None for v in ions.values()):
                    kw["ions"] = {k: v for k, v in ions.items() if v is not None}     # blank = not measured
                if _b(row.get("srb")) is not None:
                    kw["srb"] = _b(row.get("srb"))
                tex = (row.get("texture") or "").strip()
                s = Soil(row["name"].strip(), tex or "sand", **kw)
                over = {k: row[k].strip() for k in ("coating", "joint") if row.get(k, "").strip()}
                if _f(row.get("age_y")) is not None:
                    over["age_y"] = _f(row["age_y"])
                segs.append((_f(row["start_km"]) * 1e3, s, over))
    if line is None or not segs:
        raise ValueError(f"{path}: needs one 'line' row and at least one 'segment' row")
    return line, sorted(segs, key=lambda t: t[0])


def write_sheet(path, line, segs, note=""):
    """Write an input sheet (used to export the study routes exactly; see scripts/make_route_sheets.py)."""
    cols = ["kind", "start_km", "name", "texture", *SOIL_FLOAT, *ION_KEYS, "srb", "coating", "joint", "age_y", "band",
            "L_km", "D_m", "wall_mm", "drain_km", "I_set_A", "horizon_y"]
    with open(path, "w", newline="") as fh:
        if note:
            fh.write("".join(f"# {l}\n" for l in note.splitlines()))
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow(dict(kind="line", L_km=line["L"] / 1e3, D_m=line["D"], wall_mm=line["t"] * 1e3,
                        drain_km=line.get("drain", 0.0) / 1e3, I_set_A=line.get("I_set") or "", coating=line["coating"],
                        joint=line["joint"], age_y=line["age"], band=line.get("band", "central"), T_C=line.get("T", 30.0),
                        horizon_y=line.get("horizon", 30.0)))
        for x0, s, over in segs:
            r = dict(kind="segment", start_km=x0 / 1e3, name=s.name, texture=s.texture, srb="" if s.srb is None else s.srb)
            for k in SOIL_FLOAT:
                v = getattr(s, k)
                r[k] = "" if v is None else v
            for k in ("extract_ec", "water_wt"):          # lab route: saturation is derived from water_wt
                if getattr(s, k) is not None:
                    r["saturation"] = ""
            if s.ions:
                for k in ION_KEYS:
                    v = s.ions.get(k)
                    r[k] = "" if v is None or (isinstance(v, float) and math.isnan(v)) else v
            r.update(over)
            w.writerow(r)


def build(line, segs, age=None, band=None):
    """Case (coating -> soil -> CP) and the per-segment coating states, at the given age (default the line's)."""
    a = line["age"] if age is None else age
    b = band or line["band"]
    route = SoilRoute([(x0, s) for x0, s, _ in segs])
    cs = [co.Coating(type=o.get("coating", line["coating"]), joint=o.get("joint", line["joint"]),
                     age_y=float(o.get("age_y", line["age"]) + (a - line["age"])), T_C=line["T"], band=b)
          for _, _, o in segs]
    case, sts = co.apply_coating_route(Case(L=line["L"], D=line["D"], t=line["t"], drains=[(line["drain"], 1.0)]),
                                       route, cs[0], coatings=cs)
    return case, sts, cs, route


def _ep_x(route, case, x):
    rho = case.field_at("rho_soil", x)
    return np.array([route.soil_at(xi).iso_criterion(ri) for xi, ri in zip(x, np.atleast_1d(rho))])


def required_current_soil(case, route, lo=1e-4, hi=200.0, tol=1e-3):
    """Current at which every point meets ITS segment's soil criterion (Soil.iso_criterion)."""
    def ok(I):
        r = solver.solve(case.copy(drains=[(case.drains[0][0], I)]))
        return bool(np.max(r.E_off - _ep_x(route, case, np.asarray(r.x))) <= 0.0)
    if not ok(hi):
        return float("inf")
    a, b = math.log(lo), math.log(hi)
    while b - a > tol:
        m = 0.5 * (a + b)
        if ok(math.exp(m)):
            b = m
        else:
            a = m
    return float(math.exp(b))


def _fails(case, I, x):
    r = solver.solve(case.copy(drains=[(case.drains[0][0], I)]), n=len(x))
    E = np.interp(x, r.x, r.E_off)
    return (E > FIXED_EP), (E < FIXED_EL)


def setting_life(line, segs, I, horizon):
    """First year (from the report age, yearly) the setting I leaves -0.85 / -1.15 V somewhere, and where."""
    x = np.linspace(0.0, line["L"], N_X)
    for k in range(int(horizon) + 1):
        age = line["age"] + k
        case = build(line, segs, age=age)[0]
        under, over = _fails(case, I, x)
        if under.any() or over.any():
            xu = float(x[np.argmax(under)]) if under.any() else None
            xo = float(x[np.argmax(over)]) if over.any() else None
            return dict(years_from_now=k, age=age, x_under_m=xu, x_over_m=xo,
                        under_km=float(under.mean() * line["L"] / 1e3), over_km=float(over.mean() * line["L"] / 1e3))
    return dict(years_from_now=None, age=None)


def report(line, segs):
    """Everything, as a dict (line summary + one entry per segment)."""
    case, sts, cs, route = build(line, segs)
    case_lo, sts_lo, _, _ = build(line, segs, band="low")
    x = np.linspace(0.0, line["L"], N_X)
    I_req, _ = required_current(case, FIXED_EP)
    I_req_lo, _ = required_current(case_lo, FIXED_EP)
    I_soil = required_current_soil(case, route)
    lo_w, hi_w = wd.operating_window(case, x=x).bounds("iso")
    if line.get("I_set"):
        I_use, I_src = line["I_set"], "operator's setting (input sheet)"
    elif np.isfinite(lo_w) and np.isfinite(hi_w) and lo_w <= hi_w:
        I_use, I_src = float(math.sqrt(lo_w * hi_w)), "no setting given: middle of today's window"
    else:
        I_use, I_src = float(I_req), "no setting given and no window: the required current"
    r = solver.solve(case.copy(drains=[(line["drain"], I_use)]), n=N_X)
    rx, Eoff, Von, jh = (np.asarray(v) for v in (r.x, r.E_off, r.V_on, r.j_hol))
    s0 = route.soil_at(line["drain"])
    R_bed = float(dwight_vertical(s0.resistivity(), BED_LENGTH, BED_DIAM))
    out = dict(line=dict(L_km=line["L"] / 1e3, D_m=line["D"], wall_mm=line["t"] * 1e3, drain_km=line["drain"] / 1e3,
                         coating=line["coating"], joint=line["joint"], age_y=line["age"], T_C=line["T"],
                         I_req_fixed_A=float(I_req), I_req_fixed_design_value_A=float(I_req_lo), I_req_soil_criterion_A=I_soil,
                         window_A=[float(lo_w), float(hi_w)], I_evaluated_A=float(I_use), I_evaluated_source=I_src,
                         R_bed_ohm=R_bed, bed_soil=s0.name,
                         V_rect_at_I_req_V=float(I_req * R_bed + BACK_EMF) if np.isfinite(I_req) else float("inf"),
                         weakest_x_km=float(rx[int(np.argmax(Eoff))] / 1e3),
                         weakest_segment=route.soil_at(rx[int(np.argmax(Eoff))]).name,
                         horizon_y=line["horizon"], converged=bool(getattr(r, "converged", True))),
               segments=[])
    out["line"]["setting_life"] = setting_life(line, segs, I_use, line["horizon"])
    if out["line"]["setting_life"]["years_from_now"] is not None:
        sl = out["line"]["setting_life"]
        xx = sl["x_under_m"] if sl["x_under_m"] is not None else sl["x_over_m"]
        sl["where"] = route.soil_at(xx).name
        sl["where_km"] = xx / 1e3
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
                         t_eff=rep["t_eff"], R_eff=rep["R_eff"], R_eff_design_value=sts_lo[i]["R_eff"],
                         n_hol_per_km=rep["n_hol_per_km"], joints_failed_per_km=rep["joints_failed_per_km"],
                         joints_failed_per_km_design_value=sts_lo[i]["joints_failed_per_km"],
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


def _fmt(v, p="{:.3g}"):
    if v is None:
        return "–"
    if isinstance(v, float) and not np.isfinite(v):
        return "∞" if v > 0 else "–"
    return p.format(v)


def _life_line(sl, ln):
    where = ("over the whole line at once" if max(sl["under_km"], sl["over_km"]) >= 0.99 * ln["L_km"]
             else f"first in {sl['where']} at {sl['where_km']:.2f} km")
    amount = f"{sl['under_km']:.1f} km under-, {sl['over_km']:.1f} km over-protected"
    if sl["years_from_now"] == 0:
        return f"- **That setting does not work even today:** {amount}, {where}."
    return f"- **That setting first fails in {sl['years_from_now']} y (age {sl['age']:g} y), {where}** ({amount} that year)."


def to_markdown(rep, title="Per-segment report"):
    L_, ln = [], rep["line"]
    sl = ln["setting_life"]
    L_ += [f"# {title}", "",
           f"Line {ln['L_km']:g} km × {ln['D_m']:g} m × {ln['wall_mm']:g} mm, drain at {ln['drain_km']:g} km; coating "
           f"{ln['coating']} + {ln['joint']}, age {ln['age_y']:g} y, {ln['T_C']:g} °C. Window −0.85 / −1.15 V IR-free.", "",
           "## Whole line", "",
           f"- **Current for −0.85 V everywhere:** {_fmt(ln['I_req_fixed_A'])} A (central); {_fmt(ln['I_req_fixed_design_value_A'])} A at the design value (P10).",
           f"- **Current for each segment's own soil criterion:** {_fmt(ln['I_req_soil_criterion_A'])} A.",
           f"- **Operating window (−0.85 / −1.15 V):** {_fmt(ln['window_A'][0])}–{_fmt(ln['window_A'][1])} A"
           + (" (no window: no single setting keeps the whole line inside)" if not ln['window_A'][0] <= ln['window_A'][1] else "") + ".",
           f"- **Setting evaluated:** {_fmt(ln['I_evaluated_A'])} A ({ln['I_evaluated_source']}).",
           f"- **Weakest point at that setting:** {ln['weakest_x_km']:.2f} km ({ln['weakest_segment']}).",
           f"- **Rectifier voltage at the required current:** {_fmt(ln['V_rect_at_I_req_V'])} V (deep bed 30 m × 0.25 m in "
           f"{ln['bed_soil']}, {_fmt(ln['R_bed_ohm'])} Ω, + 2 V back-emf).",
           (f"- **That setting stays inside the window for the next {ln['horizon_y']:g} y.**") if sl["years_from_now"] is None else
           _life_line(sl, ln), ""]
    segs = rep["segments"]
    L_ += ["## Soil", "", "| segment | km | ρ (Ω·m), source | O₂ supply (A/m²) | deposits | SRB | criterion (V) | chloride (M) | pitting | design category |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in segs:
        so = s["soil"]
        L_.append(f"| {s['name']} | {s['from_km']:g}–{s['to_km']:g} | {_fmt(so['rho_ohm_m'])}, {so['rho_source'].split(' ')[0]} | "
                  f"{_fmt(so['j_lim_O2_A_m2'])}{' (anoxic)' if so['anoxic'] else ''} | {so['deposits']} | {'likely' if so['srb'] else 'unlikely'} | "
                  f"{so['criterion_V']:.2f} | {_fmt(so['chloride_M'])} | {so['pitting']} | {so['design_category']} |")
    L_ += ["", "## Coating", "", "Design value = the sampled coating state at P10 of coating resistance (adopted reporting rule); its joint count is that state's, so it can be lower than the central one.", "",
           "| segment | ageing clock (soil × temp) | effective age (y) | R_eff (Ω·m²), central / design value | failed joints/km, central / design value | failed joints/km whose coating can shield CP | disbondment | shielding risk, body / joints |",
           "|---|---|---|---|---|---|---|---|"]
    for s in segs:
        c = s["coating"]
        L_.append(f"| {s['name']} | ×{c['k_soil']:.2f} × {c['f_T']:.2f} | {c['t_eff']:.1f} | {_fmt(c['R_eff'])} / {_fmt(c['R_eff_design_value'])} | "
                  f"{c['joints_failed_per_km']:.2f} / {c['joints_failed_per_km_design_value']:.2f} | {c['shielded_joints_per_km']:.2f} | "
                  f"{c['disbondment']} | {c['body_shielding']} / {c['joint_shielding'] or '–'} |")
    L_ += ["", f"## Pipe at {_fmt(ln['I_evaluated_A'])} A", "", "| segment | IR-free (V) | ON (V) | IR drop max (V) | km under / over (−0.85 / −1.15) | km under its own soil criterion | weakest at (km) | max current density at holidays (A/m²) |",
           "|---|---|---|---|---|---|---|---|"]
    for s in segs:
        p = s["pipe"]
        L_.append(f"| {s['name']} | {p['E_off_max']:.3f} … {p['E_off_min']:.3f} | {p['V_on_max']:.3f} … {p['V_on_min']:.3f} | {p['IR_max_V']:.3f} | "
                  f"{p['under_km']:.2f} / {p['over_km']:.2f} | {p['under_own_criterion_km']:.2f} | {p['weakest_km']:.2f} | {_fmt(p['j_hol_max_A_m2'])} |")
    L_ += ["", "## Why (segment by segment)", ""]
    for s in segs:
        so, c = s["soil"], s["coating"]
        L_ += [f"### {s['name']} ({s['from_km']:g}–{s['to_km']:g} km)",
               f"- **O₂ supply:** {so['o2_reason']}.",
               f"- **Deposits:** {so['deposits']} ({so['deposit_reason']}).",
               f"- **SRB:** {'likely' if so['srb'] else 'unlikely'} ({so['srb_reason']}); buffered: {'yes' if so['buffered'] else 'no'}.",
               f"- **Criterion {so['criterion_V']:.2f} V:** {so['criterion_reason']}; robust potential {so['robust_V']:.2f} V.",
               f"- **Pitting:** {so['pitting']} ({so['pitting_reason']}).",
               f"- **Coating:** {c['type']}, joints {c['joint']}; soil ageing ×{c['k_soil']:.2f}, temperature ×{c['f_T']:.2f}, water at the steel: {c['water']}."]
        if c["disbondment_reasons"]:
            L_.append("- **Disbondment (" + c["disbondment"] + "):** " + "; ".join(c["disbondment_reasons"]) + ".")
        if c["joint_shielding_reasons"]:
            L_.append("- **Joint shielding (" + str(c["joint_shielding"]) + "):** " + "; ".join(c["joint_shielding_reasons"]) + ".")
        for n in c["notes"]:
            L_.append(f"- **Note:** {n}.")
        for f in so["missing_data"]:
            L_.append(f"- **Missing data:** {f}.")
        L_.append("")
    return "\n".join(L_)


def to_rows(rep):
    """One flat CSV row per segment."""
    rows = []
    for s in rep["segments"]:
        r = dict(segment=s["name"], from_km=s["from_km"], to_km=s["to_km"])
        for grp in ("soil", "coating", "pipe"):
            for k, v in s[grp].items():
                r[f"{grp}.{k}"] = "; ".join(map(str, v)) if isinstance(v, (list, tuple)) else v
        rows.append(r)
    return rows


def write_outputs(rep, stem, title):
    open(stem + ".md", "w").write(to_markdown(rep, title) + "\n")
    rows = to_rows(rep)
    with open(stem + ".csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    json.dump(rep, open(stem + ".json", "w"), indent=1, default=lambda v: None if (isinstance(v, float) and not np.isfinite(v)) else
              (bool(v) if isinstance(v, np.bool_) else float(v)))
