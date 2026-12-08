"""
Stage 4: remediation options and design comparisons (docs/app_design.md sec. 11.2-11.3). No new physics: every number comes from cpsim.

Rules restated from the study scripts, which cannot be imported because they are built around their own cases:
  score, track, summary           scripts/run_c12_recoat_vs_cp.py, run_c12b_followup.py
  best_second_station             C12 option B
  block_search                    run_c12b_followup.block_search
  linear_layout, with_end_images  run_c12b_followup.linear_layout, run_c12c_closing.core_layout and with_images, mirrored per line end
  station_map, recoat_order       cpsim.remediation.second_station_search, coating_repair_greedy, for the selected criterion
  coating_point, joint_point      run_c6_coating_choice._point, run_c7_joint_choice._point
scripts/check_app_stage4.py compares them with the saved results of those studies.
"""
from __future__ import annotations

import math, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace

import numpy as np

from cpsim import ageing as ag, coating as co, remediation as rm, solver, sources as src
from cpsim.params import Case, FIXED_EL, FIXED_EP, SoilRoute, apply_soil, over_limit
from cpsim.soil_effect import required_current

from . import engine as en, inputs as ip, labels as lb

PIECE_M = 500.0                  # recoat piece, as C12
TARGET_MARGIN = 1.25             # window margin hi / lo that counts as enough, as C12
I_CAP = 100.0                    # A, as cpsim.window
N_WINDOW = 401                   # nodes of the window search, as C12
SPLITS = (0.3, 0.4, 0.5, 0.6, 0.7)
MAP_SPLITS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)        # as F15
BLOCKS_KM = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
RECOATS = {"as_new_fbe": ("FBE", "FBE"), "liquid_epoxy": ("liquid_epoxy", "liquid_epoxy")}
RECOAT_NAMES = {"as_new_fbe": "as-new FBE", "liquid_epoxy": "liquid epoxy"}
R_CORE = 1.3e-3                  # ohm/m, #6 AWG copper core (AnodeFlex 1500), as C12c
ANODE_RATING_MA_M = (80.0, 640.0)   # MATCOR ratings used in C12b
AGES_DESIGN = (0.0, 10.0, 20.0, 30.0)
L_MAX_AGE = 20.0                 # C6 reports the maximum length at 20 y
NO_COST = "Options are compared on protection only. There is no cost ranking, because no Saudi unit prices are available."


# ---- the line cut into pieces, each with its own coating ----------------------------------------------------------------
@dataclass
class Piece:
    a: float
    b: float
    seg: int
    soil: object


def pieces(lc):
    """500 m pieces as C12, also cut at the soil boundaries so that each piece has one soil."""
    L = float(lc.line["L"])
    route = SoilRoute([(x0, s) for x0, s, _ in lc.segs])
    edges = sorted(set(np.arange(0.0, L + 1e-6, PIECE_M).tolist()) | {float(x) for x, _, _ in lc.segs} | {L})
    return [Piece(a, b, int(route.index(0.5 * (a + b))), route.soils[int(route.index(0.5 * (a + b)))]) for a, b in zip(edges[:-1], edges[1:])]


def build_case(lc, ps, age, recoated=(), recoat=None, t0=None):
    """The line at this age. Recoated pieces carry the recoat, aged from t0; the others keep the coating on the sheet."""
    line = lc.line
    done = set(recoated)
    cs = []
    for k, p in enumerate(ps):
        if k in done:
            typ, joint = RECOATS[recoat]
            cs.append(co.Coating(type=typ, joint=joint, age_y=float(age - t0), T_C=line["T"], band=line["band"]))
        else:
            o = lc.segs[p.seg][2]
            cs.append(co.Coating(type=o.get("coating", line["coating"]), joint=o.get("joint", line["joint"]),
                                 age_y=float(o.get("age_y", line["age"]) + (age - line["age"])), T_C=line["T"], band=line["band"]))
    route = SoilRoute([(p.a, p.soil) for p in ps])
    case, _ = co.apply_coating_route(Case(L=line["L"], D=line["D"], t=line["t"], drains=[(0.0, 1.0)]), route, cs[0], coatings=cs)
    decisions = lc.sabkha_decisions()
    return en.Built(lc, case, [], cs, route, [decisions[p.seg] for p in ps])


def existing_drains(lc):
    return [(km * 1e3, s) for km, s in lc.shares()]


# ---- one year of one option -----------------------------------------------------------------------------------------------
def _kind(cr):
    return "both" if cr.on_min else "iso"


def _bounds(b, cr):
    # the IR-free criterion uses the limits of window.py, so that it follows the same search path as the studies
    use = en.CRITERIA["x400"] if cr.key == "ir_free" else cr
    return en.operating_window(b, use, x=np.linspace(0.0, b.case.L, N_WINDOW)).bounds(_kind(cr))


def fraction_in(b, cr, I):
    """(share of the length within the limits at total current I, solution)."""
    total = sum(d[1] for d in b.case.drains)
    r = solver.solve(b.case.copy(drains=[(d[0], d[1] * I / total) for d in b.case.drains]), n=801)
    x = np.linspace(0.0, b.case.L, 801)
    E = np.interp(x, r.x, r.E_off)
    good = (E <= en.protection_limit(b, cr, x)) & (E >= FIXED_EL)
    if cr.on_min:
        V = np.interp(x, r.x, r.V_on)
        good &= (V <= en.on_minimum(b, cr, x)) & (V >= en.ON_UPPER_V)
    return float(np.mean(good)), r


def score(b, cr):
    """(window margin hi / lo or 0, share of the length within limits at the best current, that current). As C12."""
    lo, hi = _bounds(b, cr)
    if np.isfinite(lo) and lo <= min(hi, I_CAP):
        top = min(hi, I_CAP)
        return top / lo, 1.0, float(np.sqrt(lo * top))
    p = hi if (np.isfinite(hi) and hi > 0) else (lo if np.isfinite(lo) else 1.0)
    q = lo if np.isfinite(lo) else I_CAP
    p, q = min(p, q), max(p, q)
    best = max(((fraction_in(b, cr, I)[0], I) for I in np.geomspace(p / 1.5, q * 1.5, 20)), key=lambda z: z[0])
    return 0.0, best[0], float(best[1])


def year_state(b, cr):
    ratio, frac, I = score(b, cr)
    _, r = fraction_in(b, cr, I)
    x, E = np.asarray(r.x), np.asarray(r.E_off)
    w = np.gradient(x)
    under, over = float(np.sum(w[E > en.protection_limit(b, cr, x)]) / 1e3), float(np.sum(w[E < FIXED_EL]) / 1e3)
    return dict(window=bool(ratio > 0), ratio=float(ratio), frac_in=float(frac), I_set=float(I), under_km=under, over_km=over,
                in_window_km=max(b.case.L / 1e3 - under - over, 0.0))


def track(lc, ps, cr, horizon, case_fn, recoated=(), recoat=None):
    t0 = lc.line["age"]
    rows = []
    for k in range(int(horizon) + 1):
        b = build_case(lc, ps, t0 + k, recoated, recoat, t0)
        rows.append(dict(year=k, age=t0 + k, **year_state(replace(b, case=case_fn(b.case)), cr)))
    return rows


def summary(rows):
    """As run_c12b_followup.summ: the years counted are 1 to the end of the period."""
    return dict(years=int(sum(r["window"] for r in rows[1:])), first_fail=next((r["year"] for r in rows if not r["window"]), None),
                kmy_under=float(sum(r["under_km"] for r in rows[1:])), kmy_over=float(sum(r["over_km"] for r in rows[1:])),
                I0=rows[0]["I_set"], IE=rows[-1]["I_set"], km_end=rows[-1]["in_window_km"])


# ---- the options ------------------------------------------------------------------------------------------------------------
def with_second_station(lc, x2, s):
    drains = [(x, (1.0 - s) * share) for x, share in existing_drains(lc)] + [(float(x2), s)]
    return lambda c: c.copy(drains=drains)


def best_second_station(lc, ps, cr, horizon, step_m, splits=SPLITS):
    """Position and split with the widest window in the end year, as C12 option B."""
    b_end = build_case(lc, ps, lc.line["age"] + horizon)
    have = [x for x, _ in existing_drains(lc)]
    best = None
    for x2 in np.arange(step_m, lc.line["L"] + 1.0, step_m):
        if any(abs(float(x2) - x) < 1.0 for x in have):
            continue
        for s in splits:
            sc = score(replace(b_end, case=with_second_station(lc, x2, s)(b_end.case)), cr)
            if best is None or (sc[0], sc[1]) > best[0]:
                best = ((sc[0], sc[1]), float(x2), float(s))
    if best is None:
        raise en.NoAnswer("There is no position left for a second station at this spacing.")
    return best[1], best[2]


def block_search(lc, ps, cr, horizon, recoat, case_fn):
    """Shortest single block giving a window with margin >= 1.25 in the end year, else the best share. As C12b."""
    t0 = lc.line["age"]
    tE = t0 + horizon
    n = len(ps)

    def at(blk):
        b = build_case(lc, ps, tE, blk, recoat, t0)
        return score(replace(b, case=case_fn(b.case)), cr)
    base = at([])
    if base[0] >= TARGET_MARGIN:
        return [], dict(ratio=base[0], frac=base[1], tried=0)
    sizes = sorted({int(round(k * 1000 / PIECE_M)) for k in BLOCKS_KM if k * 1000 <= lc.line["L"]} | {n})
    tried = []
    for size in sizes:
        best = None
        for st in range(0, n - size + 1):
            blk = list(range(st, st + size))
            sc = at(blk)
            tried.append((size, st, sc[0], sc[1]))
            if best is None or (sc[0], sc[1]) > (best[1][0], best[1][1]):
                best = (blk, sc)
        if best[1][0] >= TARGET_MARGIN:
            return best[0], dict(ratio=best[1][0], frac=best[1][1], tried=len(tried))
    top = max(tried, key=lambda t: (t[2], t[3], -t[0]))
    return list(range(top[1], top[1] + top[0])), dict(ratio=top[2], frac=top[3], tried=len(tried), no_window=True)


def linear_layout(lc, lateral, depth, spacing, core=False, d_backfill=0.10):
    """Anode along the whole line, fed at equal spacing. Pieces are also cut at soil boundaries and carry current in proportion to length."""
    L = float(lc.line["L"])
    n = max(int(round(L / spacing)), 1)
    edges = np.linspace(0.0, L, n + 1)
    extra = [float(x) for x, _, _ in lc.segs if x > 0 and np.min(np.abs(edges - x)) > 1e-6]
    unit = L / n
    if extra:
        edges = np.unique(np.r_[edges, extra])
    kw = dict(r_core=R_CORE, d_backfill=d_backfill) if core else {}
    drains = [(0.5 * (a + b), (b - a) / unit if extra else 1.0) for a, b in zip(edges[:-1], edges[1:])]
    beds = [src.LineBed(x1=float(a), x2=float(b), lateral=lateral, depth=depth, **kw) for a, b in zip(edges[:-1], edges[1:])]
    return drains, beds


def with_end_images(drains, beds, L, end_0, end_L):
    """Design sec. 4.2: an anode piece is mirrored only across a line end that is a symmetry plane. An image carries the current of
    its partner and has a 0 A drain, so it adds soil field and no pickup. With both ends symmetric this is C12c's with_images."""
    d2, b2 = list(drains), list(beds)
    for k, (bd, (xd, _)) in enumerate(zip(beds, drains)):
        sides = []
        if end_0 == "symmetry":
            sides.append((-bd.x2, -bd.x1, -xd))
        if end_L == "symmetry":
            sides.append((2 * L - bd.x2, 2 * L - bd.x1, 2 * L - xd))
        for lo, hi, xm in sides:
            b2.append(src.LineBed(x1=float(lo), x2=float(hi), lateral=bd.lateral, depth=bd.depth, r_core=bd.r_core, d_backfill=bd.d_backfill,
                                  x_feed=(None if bd.x_feed is None else (-bd.x_feed if xm < 0 else 2 * L - bd.x_feed)), n_sub=bd.n_sub, mirror_of=k))
            d2.append((float(min(max(xm, 0.0), L)), 0.0))
    return d2, b2


def _ends_text(lc):
    name = dict(real="real end", symmetry="symmetry plane")
    return f"km 0 is a {name[lc.end_0]} and the far end is a {name[lc.end_L]}"


def run_option(spec):
    """One option from start to finish. Runs in its own process, so it receives the input sheet as text."""
    lc = ip.from_sheet_text(spec["sheet"])
    cr = en.CRITERIA[spec["criterion"]]
    H = int(spec["horizon_y"])
    ps = pieces(lc)
    kind = spec["kind"]
    keep = lambda c: c.copy(drains=existing_drains(lc))
    out = dict(kind=kind, extra={})
    try:
        if kind == "retune":
            out.update(option="Re-tune the existing stations", detail="Total current re-tuned each year")
            rows = track(lc, ps, cr, H, keep)
        elif kind == "station":
            x2, s = best_second_station(lc, ps, cr, H, float(spec["x2_step_m"]))
            out.update(option="Second station", detail=f"At km {x2 / 1e3:g}, carrying {100 * s:.0f} % of the total current", extra=dict(x2_km=x2 / 1e3, split=s))
            rows = track(lc, ps, cr, H, with_second_station(lc, x2, s))
        elif kind == "recoat":
            recoat = spec["recoat"]
            blk, info = block_search(lc, ps, cr, H, recoat, keep)
            km = sum(ps[k].b - ps[k].a for k in blk) / 1e3
            if blk:
                where = f"{km:g} km of {RECOAT_NAMES[recoat]}, km {ps[blk[0]].a / 1e3:g} to {ps[blk[-1]].b / 1e3:g}"
                detail = where + (" (no block reaches a window margin of 1.25 in the end year, so this is the best block tested)" if info.get("no_window") else "")
            else:
                detail = "Not needed: the window margin in the end year is already at least 1.25"
            out.update(option=f"Recoat, {RECOAT_NAMES[recoat]}", detail=detail, extra=dict(km_recoated=km, recoated=blk, tried=info["tried"]))
            rows = track(lc, ps, cr, H, keep, blk, recoat)
        elif kind == "linear":
            drains, beds = linear_layout(lc, float(spec["lateral_m"]), float(spec["depth_m"]), float(spec["feed_m"]), bool(spec.get("core")),
                                         float(spec.get("d_backfill_m", 0.10)))
            n_feeds = len(drains)
            d2, b2 = with_end_images(drains, beds, lc.line["L"], lc.end_0, lc.end_L)
            current = "core drop" if spec.get("core") else "uniform current"
            out.update(option=f"Linear anode, {current}", detail=f"{n_feeds} feeds, {float(spec['lateral_m']):g} m from the pipe; {_ends_text(lc)}",
                       extra=dict(feeds=n_feeds, images=len(b2) - len(beds)))
            rows = track(lc, ps, cr, H, lambda c: c.copy(drains=d2, beds=b2))
            out["extra"]["mA_per_m_max"] = 1e3 * max(r["I_set"] for r in rows) / lc.line["L"]
        else:
            raise ValueError(kind)
    except (RuntimeError, en.NoAnswer) as e:
        out.setdefault("option", kind)
        out.update(failed=str(e), rows=[], summary=None)
        return out
    out.update(rows=rows, summary=summary(rows))
    return out


def _map(fn, jobs, progress, text):
    """Run independent jobs side by side when the computer allows it, and keep their order."""
    workers = min(max((os.cpu_count() or 2) - 2, 1), len(jobs))
    out = [None] * len(jobs)
    if workers < 2 or os.environ.get("CPSIM_APP_SERIAL"):
        for i, j in enumerate(jobs):
            progress(0.05 + 0.9 * i / len(jobs), f"{text}: {i + 1} of {len(jobs)}")
            out[i] = fn(j)
        return out
    with ProcessPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(fn, j): i for i, j in enumerate(jobs)}
        for n, f in enumerate(as_completed(running), start=1):
            out[running[f]] = f.result()
            progress(0.05 + 0.9 * n / len(jobs), f"{text}: {n} of {len(jobs)} finished")
    return out


def _option_row(o, base_years, H):
    if o.get("failed"):
        return dict(option=o["option"], detail=f"No result: {o['failed']}")
    s = o["summary"]
    return dict(option=o["option"], detail=o["detail"], years_with_window=s["years"], years_gained=s["years"] - base_years if base_years is not None else None,
                first_year_without="none" if s["first_fail"] is None else s["first_fail"], km_years_under=s["kmy_under"], km_years_over=s["kmy_over"],
                current_start_A=s["I0"], current_end_A=s["IE"], km_in_window_end=s["km_end"], mA_per_m_max=o["extra"].get("mA_per_m_max"))


def remediation(lc, params, progress=lambda f, t="": None):
    cr = en.CRITERIA[params.get("criterion", en.DEFAULT_CRITERION)]
    H = int(params.get("horizon_y", 20))
    chosen = list(params.get("options", ("station",)))
    if not lc.active():
        raise en.NoAnswer("All stations are switched off. Switch on at least one station on the Line setup page to compare remediation options.")
    if "linear" in chosen and (lc.end_0 is None or lc.end_L is None):
        raise en.NoAnswer("A linear anode needs an answer for each line end. On the Line setup page, say whether km 0 and the far end are real ends or symmetry planes.")
    base = dict(sheet=ip.to_sheet_text(lc), criterion=cr.key, horizon_y=H)
    keys = ("x2_step_m", "recoat", "lateral_m", "depth_m", "feed_m", "core", "d_backfill_m")
    specs = [dict(base, kind="retune")] + [dict(base, kind=k, **{p: params[p] for p in keys if p in params}) for k in chosen]
    results = _map(run_option, specs, progress, "Options")
    ref = results[0]
    base_years = ref["summary"]["years"] if ref.get("summary") else None
    rows = [_option_row(o, base_years, H) for o in results]
    yearly = [dict(option=o["option"], year=r["year"], window="yes" if r["window"] else "no", km_in_window=r["in_window_km"], setting_A=r["I_set"])
              for o in results for r in o["rows"]]
    done = [o for o in results if o.get("summary")]
    if base_years is None:
        answer = "Re-tuning could not be evaluated, so the options cannot be compared. " + ref.get("failed", "")
    elif base_years == H:
        answer = f"Re-tuning alone keeps a common window in all {H} years, so no option adds protected years."
    else:
        top = max(o["summary"]["years"] for o in done)
        names = ", ".join(o["option"] for o in done if o["summary"]["years"] == top)
        answer = (f"Re-tuning alone keeps a common window in {base_years} of {H} years. " +
                  (f"Most protected years: {names}, with {top} of {H}." if top > base_years else "None of the options tested adds protected years."))
    limits = [NO_COST]
    if "linear" in chosen:
        limits.append("Linear anode: each anode piece uses the resistivity at its own feed" + (", so on this mixed route the soil field is approximate." if len(lc.segs) > 1 else "."))
        limits.append(f"Linear anode: compare the current per metre with the product rating. The linear-anode study used {ANODE_RATING_MA_M[0]:g}-{ANODE_RATING_MA_M[1]:g} mA/m from MATCOR.")   # C12b
    if lc.end_0 == "symmetry" and any(abs(s.km) < 1e-9 for s in lc.active()):
        limits.append("The station at km 0 is on a symmetry plane, so its current here is only the part that feeds the modelled side.")
    notes = [f"Options are judged over {H} years from coating age {lc.line['age']:g} y, year by year, with the total current re-tuned each year.",
             "Years with a window count years 1 to the end of the period."]
    return en._result("remediation", answer, en._evidence(lc), en.assumptions(lc, cr) + notes,
                      dict(criterion=cr.key, horizon_y=H, options=[{k: v for k, v in o.items() if k != "rows"} for o in results]),
                      dict(options=rows, yearly=yearly), limits)


# ---- today's map: F15 and F16 for the selected criterion -------------------------------------------------------------------
WINDOW_RATIO_NOTE = "Window ratio above 1 = a window exists. Larger = wider window."


def window_limits(w, kind):
    """The window's low and high as Window.margin_ratio uses them (docs/app_design.md sec. 19.3), so ratio = high / low.
    A lower limit not reached within the cap is None (the ratio is then 0); a high limit beyond the cap is kept as the cap and flagged."""
    lo, hi = w.bounds(kind)
    beyond = bool(lo > w.I_cap)
    return dict(window_low_A=None if beyond else float(max(lo, w.I_floor)), window_high_A=float(min(hi, w.I_cap)),
                high_at_cap=bool(hi > w.I_cap), low_beyond_cap=beyond)


def limit_text(value, beyond, cap=ip.WINDOW_CAP_A):
    """A window limit for display: '> cap (100 A)' when the search found none below the cap."""
    return f"> cap ({cap:g} A)" if beyond else f"{value:.3g}"


def station_map(b, cr, x2_grid, splits=MAP_SPLITS, x=None, progress=lambda f, t="": None):
    """Window width for each position and split of a second station. Best = widest window, ties to the lower setting. As rm.second_station_search."""
    kind = _kind(cr)
    x = np.linspace(0.0, b.case.L, 801) if x is None else x
    base = b.case.drains
    table = []
    for i, x2 in enumerate(x2_grid):
        progress(0.05 + 0.5 * i / max(len(x2_grid), 1), f"Second station at km {x2 / 1e3:g}")
        for s in splits:
            drains = [(xd, (1.0 - s) * I) for xd, I in base] + [(float(x2), s)]
            w = en.operating_window(replace(b, case=b.case.copy(drains=drains)), cr, x=x)
            table.append(dict(x2=float(x2), split=float(s), ratio=w.margin_ratio(kind), exists=w.exists(kind), setpoint=w.setpoint(kind), **window_limits(w, kind)))
    pool = [t for t in table if t["exists"]] or table
    return max(pool, key=lambda t: (t["ratio"], -np.nan_to_num(t["setpoint"], nan=1e9))), table


def recoat_order(b, cr, repaired, seg_len=500.0, target=TARGET_MARGIN, max_steps=15, x=None, progress=lambda f, t="": None):
    """Which piece to recoat next, for the widest window. As rm.coating_repair_greedy."""
    kind = _kind(cr)
    x = np.linspace(0.0, b.case.L, 801) if x is None else x
    edges = np.arange(0.0, b.case.L + 1e-9, seg_len)
    if edges[-1] < b.case.L:
        edges = np.append(edges, b.case.L)
    cand = [(float(p), float(q)) for p, q in zip(edges[:-1], edges[1:])]

    def win(segs):
        return en.operating_window(replace(b, case=rm.with_repairs(b.case, segs, repaired) if segs else b.case), cr, x=x)
    w0 = win([])
    hist = [dict(step=0, added=None, km=0.0, ratio=w0.margin_ratio(kind), exists=w0.exists(kind), **window_limits(w0, kind))]
    chosen = []
    if hist[0]["ratio"] >= target:
        return hist
    for step in range(1, min(max_steps, len(cand)) + 1):
        progress(0.55 + 0.4 * step / max_steps, f"Recoat order, step {step}")
        best = None
        for seg in cand:
            if seg in chosen:
                continue
            w = win(chosen + [seg])
            if best is None or w.margin_ratio(kind) > best[1]:
                best = (seg, w.margin_ratio(kind), w)
        chosen.append(best[0])
        hist.append(dict(step=step, added=best[0], km=sum(q - p for p, q in chosen) / 1e3, ratio=best[1], exists=best[2].exists(kind), **window_limits(best[2], kind)))
        if best[1] >= target:
            break
    return hist


def new_coating_state(lc):
    """The recoat of the F16 rule: FBE with liquid-epoxy joints at age 0, central band."""
    st = co.state(co.Coating(type="FBE", joint="liquid_epoxy", age_y=0.0, T_C=lc.line["T"], band="central"), D=lc.line["D"], rho=100.0)
    return dict(r_c=float(st["r_c"]), f_hol=float(st["f_hol"]), d_hol=float(st["d_hol"]))


def remedy_map(lc, params, progress=lambda f, t="": None):
    cr = en.CRITERIA[params.get("criterion", en.DEFAULT_CRITERION)]
    if not lc.active():
        raise en.NoAnswer("All stations are switched off. Switch on at least one station on the Line setup page.")
    b = en.build(lc)
    step = float(params.get("x2_step_m", 500.0))
    have = [x for x, _ in b.case.drains]
    grid = [float(v) for v in np.arange(max(step, 1000.0), lc.line["L"] + 1.0, step) if all(abs(v - x) >= 1.0 for x in have)]
    if not grid:
        raise en.NoAnswer("There is no position left for a second station at this spacing.")
    best, table = station_map(b, cr, grid, progress=progress)
    hist = recoat_order(b, cr, new_coating_state(lc), seg_len=float(params.get("seg_m", 500.0)), max_steps=int(params.get("max_steps", 15)), progress=progress)
    first_ok = next((h for h in hist if h["exists"]), None)
    station = (f"The widest window with a second station is at km {best['x2'] / 1e3:g} carrying {100 * best['split']:.0f} % of the current "
               f"(window ratio, high ÷ low, {best['ratio']:.2f}" + (")." if best["exists"] else "), but no position and split tested gives a common window."))
    recoat = ("The line already has a window with enough margin, so no recoat is needed." if hist[0]["ratio"] >= TARGET_MARGIN else
              (f" A common window first appears after recoating {first_ok['km']:g} km." if first_ok and first_ok["step"] > 0 else
               " A window exists today." if first_ok else " Recoating up to the steps tested does not give a common window."))
    rows = [dict(second_station_km=t["x2"] / 1e3, share_pct=100 * t["split"], ratio=t["ratio"], window="yes" if t["exists"] else "no", window_low_A=t["window_low_A"], window_high_A=t["window_high_A"], high_at_cap=t["high_at_cap"], low_beyond_cap=t["low_beyond_cap"]) for t in table]
    order = [dict(step=h["step"], recoated_piece="–" if h["added"] is None else f"km {h['added'][0] / 1e3:g} to {h['added'][1] / 1e3:g}", km_recoated=h["km"],
                  ratio=h["ratio"], window="yes" if h["exists"] else "no", window_low_A=h["window_low_A"], window_high_A=h["window_high_A"], high_at_cap=h["high_at_cap"], low_beyond_cap=h["low_beyond_cap"]) for h in hist]
    return en._result("remedy_map", station + " " + recoat.strip(), en._evidence(lc), en.assumptions(lc, cr) +
                      ["This map is for today's coating. The comparison above follows the coating as it ages.",
                       "The recoat here is FBE with liquid-epoxy joints at age 0, as in the repair-options study."],   # F16
                      dict(criterion=cr.key, best=best), dict(station_map=rows, recoat_order=order), [NO_COST])


# ---- design: one soil at a time, end-fed, by the chain of C6 and C7 -----------------------------------------------------------
def point_case(geom, typ, joint, age, soil, band):
    c = co.Coating(type=typ, joint=joint, age_y=float(age), T_C=geom["T"], backfill="padded", band=band)
    case, st = co.apply_coating(Case(L=geom["L"], D=geom["D"], t=geom["t"], drains=[(0.0, 1.0)]), c, soil=soil)
    return apply_soil(case, soil), st, c


def _retuned(case, lo, hi, I_req):
    """(share in window, E_off, setting) at this year's re-tuned setting: the middle of the window, else the best of a scan. As C6, C7."""
    def frac(I):
        E = np.asarray(solver.solve(case.copy(drains=[(0.0, I)])).E_off)
        return float(np.mean((E <= FIXED_EP) & (E >= over_limit()))), E
    if np.isfinite(lo) and np.isfinite(hi) and lo <= hi:
        I_t = float(np.sqrt(lo * hi))
        return (*frac(I_t), I_t)
    base = I_req if np.isfinite(I_req) else lo
    return max((frac(float(I)) + (float(I),) for I in base * np.logspace(-0.5, 0.5, 21)), key=lambda z: z[0])


def _window_at(geom, typ, joint, soil, band, age, x):
    from cpsim import window as wd
    case, st, c = point_case(geom, typ, joint, age, soil, band)
    return case, st, c, wd.operating_window(case, x=x)


def coating_case(job):
    """One coating in one soil: the rows at the ticked ages (as run_c6_coating_choice._point) and, when every_year is set, the yearly check
    of docs/app_design.md sec. 20.2 from the first to the last ticked age."""
    geom, typ, joint, soil, band, ages, every_year = job
    x = np.linspace(0.0, geom["L"], 801)
    ticked = [float(a) for a in ages]
    years = sorted(set(ticked) | (set(float(y) for y in np.arange(ticked[0], ticked[-1] + 1e-9, 1.0)) if every_year else set()))
    setting, rows, retune_by, closes, w = None, [], None, None, None
    for age in years:
        case, st, c, w = _window_at(geom, typ, joint, soil, band, age, x)
        lo, hi = w.bounds("iso")
        window = bool(np.isfinite(lo) and np.isfinite(hi) and lo <= hi)
        if setting is None:
            setting = float(np.sqrt(lo * hi)) if window else float(lo)
        if retune_by is None and not bool(np.isfinite(lo) and lo <= setting <= hi):
            retune_by = age
        if closes is None and not w.exists("iso"):
            closes = age
        if age not in ticked:
            continue
        I_req, _ = required_current(case, FIXED_EP)
        inwin, E, I_t = _retuned(case, lo, hi, I_req)
        row = dict(age=float(age), R_eff=float(st["R_eff"]), I_req=float(I_req), I_lo=float(lo), I_hi=float(hi), setting=setting,
                   ok=bool(np.isfinite(lo) and lo <= setting <= hi), I_retuned=float(I_t), frac_in_window=inwin)
        rep = co.segment_report(c, soil=soil, D=geom["D"], E_min=float(E.min()), E_max=float(E.max()), wall_mm=geom["t"] * 1e3)
        row.update(body_shielding=rep["body_shielding"], joint_shielding=rep.get("joint_shielding"), disbondment=rep["disbondment"],
                   joints_failed_per_km=float(rep["joints_failed_per_km"]), over_T_limit=bool(rep["over_T_limit"] or rep["joint_over_T"]))
        if float(age) == L_MAX_AGE:
            row["L_max_km"] = float(ag.max_length(case, "iso")[0] / 1e3)
        rows.append(row)
    return dict(rows=rows, retune_by_age=retune_by, window_closes_age=closes, window_ratio_last=float(w.margin_ratio("iso")), years_checked=len(years))


def coating_point(job):
    """One coating in one soil over the ticked ages only. As run_c6_coating_choice._point (compared with C6 in scripts/check_app_stage4.py)."""
    return coating_case(tuple(job) + (False,))["rows"]


SOLVER_FAILED = "no result: solver did not converge"


def _guarded(fn, job):
    """A solver error in one case becomes a marked result, so the other cases are kept (docs/app_design.md sec. 20.2)."""
    try:
        return fn(job)
    except RuntimeError as e:
        return dict(solver_error=str(e))


def coating_case_guarded(job):
    return _guarded(coating_case, job)


def joint_point_guarded(job):
    return _guarded(joint_point, job)


def joint_point(job):
    """One joint coating in one soil at one age. As run_c7_joint_choice._point."""
    geom, typ, joint, soil, band, age = job
    from cpsim import window as wd
    case, st, c = point_case(geom, typ, joint, age, soil, band)
    I_req, _ = required_current(case, FIXED_EP)
    lo, hi = wd.operating_window(case, x=np.linspace(0.0, geom["L"], 801)).bounds("iso")
    frac, E, I_t = _retuned(case, lo, hi, I_req)
    rep = co.segment_report(c, soil=soil, D=geom["D"], E_min=float(E.min()), E_max=float(E.max()), wall_mm=geom["t"] * 1e3)
    return dict(I_req=float(I_req), I_retuned=float(I_t), frac_in_window=frac, joints_failed_per_km=float(rep["joints_failed_per_km"]),
                shielded_failed_per_km=float(rep["shielded_joints_per_km"]), joint_shielding=rep.get("joint_shielding"),
                joint_rate_mm_y=rep.get("joint_rate_mm_y"), years_to_20pct=rep.get("joint_years_to_20pct_wall"), joint_over_T=bool(rep["joint_over_T"]))


def length_point(job):
    geom, typ, joint, soil, band, age = job
    return float(ag.max_length(point_case(geom, typ, joint, age, soil, band)[0], "iso")[0])


def _geom(lc, L_km=None):
    """Pipe and temperature of the line in use. L_km sets the length for one comparison only; the line in use is not changed."""
    if L_km is not None and not float(L_km) > 0:
        raise en.NoAnswer("The line length must be above 0 km.")
    return dict(L=float(L_km) * 1e3 if L_km is not None else float(lc.line["L"]), D=float(lc.line["D"]), t=float(lc.line["t"]), T=float(lc.line["T"]))


def line_soils(lc, names=None):
    """The different soils of the line, in route order."""
    seen, out = set(), []
    for _, s, _ in lc.segs:
        if s.name not in seen and (not names or s.name in names):
            seen.add(s.name)
            out.append(s)
    return out


BANDS = (("central", "Central"), ("low", lb.CAUTIOUS))      # low = P10 of coating resistance (the design value)
DESIGN_NOTE = ("Each soil is taken on its own, as a uniform end-fed line, because the search assumes one station at km 0 and the same soil along the line. "
               "The backfill is padded, as in the recorded coating and joint choice studies.")      # C6, C7


def _length_text(km):
    if not math.isfinite(km):
        return "beyond 200 km"
    return "under 0.5 km" if km <= 0 else f"{km:.1f} km"


def design_length(lc, params, progress=lambda f, t="": None):
    ages = [float(a) for a in params.get("ages", (lc.line["age"], L_MAX_AGE))]
    geom, soils = _geom(lc), line_soils(lc, params.get("soils"))
    jobs = [(geom, lc.line["coating"], lc.line["joint"], s, band, a) for s in soils for band, _ in BANDS for a in ages]
    res = iter(_map(length_point, jobs, progress, "Maximum length"))
    rows = []
    for s in soils:
        for band, label in BANDS:
            for a in ages:
                km = next(res) / 1e3
                rows.append(dict(soil=s.name, resistivity_ohm_m=float(s.resistivity()), coating_band=label, coating_age_y=a, max_length_km=km if math.isfinite(km) else None,
                                 max_length=_length_text(km)))
    worst = [r for r in rows if r["coating_band"] == "Central" and r["coating_age_y"] == max(ages)]
    low = min(worst, key=lambda r: math.inf if r["max_length_km"] is None else r["max_length_km"])
    answer = f"At coating age {max(ages):g} y the shortest protected length with one station is {low['max_length']}, in {low['soil']} (central coating)."
    return en._result("design_length", answer, en._evidence(lc), en.assumptions(lc, en.CRITERIA["ir_free"]) + [DESIGN_NOTE],
                      dict(ages=ages), dict(max_length=rows), ["The search covers lengths from 0.5 km to 200 km, within the 100 A limit of the window search."])


NOT_WITHIN = "not within the ages shown"
DAY_ONE_HELP = "Setting fixed at the middle of the first age's window and never changed; checked every year."


def _failed_note(cases):
    return [f"No result for {name}: the solver did not converge ({msg})." for name, msg in cases]


def design_coating(lc, params, progress=lambda f, t="": None):
    ages = [float(a) for a in params.get("ages", AGES_DESIGN)]
    options = [tuple(o) for o in params.get("coatings", (("FBE", "visco_elastic"), ("FBE", "liquid_epoxy"), ("3LPE", "HSS")))]
    bands = params.get("bands", ("central",))
    geom, soils = _geom(lc, params.get("L_km")), line_soils(lc, params.get("soils"))
    jobs = [(geom, t, j, s, band, ages, True) for t, j in options for s in soils for band in bands]
    res = iter(_map(coating_case_guarded, jobs, progress, "Coating comparison"))
    summary_rows, yearly, failed = [], [], []
    for t, j in options:
        for s in soils:
            for band in bands:
                out = next(res)
                name = f"{co.TYPES[t].name} + {co.JOINTS[j].name}"
                base = dict(coating=name, soil=s.name, band=dict(BANDS)[band])
                if "solver_error" in out:
                    failed.append((f"{name} in {s.name}", out["solver_error"]))
                    summary_rows.append(dict(base, current_first_A=None, current_last_A=None, setting_fails_at_age_y=SOLVER_FAILED, retuning_stops_at_age_y=None,
                                             in_window_last_pct=None, window_ratio_last=None, max_length_20y=None, body_shielding=None, joint_shielding=None,
                                             disbondment=None, over_temperature_limit=None))
                    continue
                rows = out["rows"]
                last = rows[-1]
                summary_rows.append(dict(base, current_first_A=rows[0]["I_req"], current_last_A=last["I_req"],
                                         setting_fails_at_age_y=NOT_WITHIN if out["retune_by_age"] is None else out["retune_by_age"],
                                         retuning_stops_at_age_y=NOT_WITHIN if out["window_closes_age"] is None else out["window_closes_age"],
                                         in_window_last_pct=100 * last["frac_in_window"], window_ratio_last=out["window_ratio_last"],
                                         max_length_20y=_length_text(next((r["L_max_km"] for r in rows if "L_max_km" in r), float("nan"))) if any("L_max_km" in r for r in rows) else "–",
                                         body_shielding=last["body_shielding"], joint_shielding=last["joint_shielding"], disbondment=last["disbondment"],
                                         over_temperature_limit="yes" if last["over_T_limit"] else "no"))
                yearly += [dict(coating=name, soil=s.name, band=dict(BANDS)[band], age_y=r["age"], required_A=r["I_req"]) for r in rows]
    done = [r for r in summary_rows if r["current_last_A"] is not None]
    if not done:
        raise en.NoAnswer("The solver did not converge for any coating and soil chosen. " + " ".join(_failed_note(failed)))
    lowest = min(done, key=lambda r: r["current_last_A"])
    answer = f"At coating age {ages[-1]:g} y the lowest current is {lowest['current_last_A']:.3g} A, with {lowest['coating']} in {lowest['soil']}."
    notes = [DESIGN_NOTE, f"Line length for this comparison: {geom['L'] / 1e3:g} km (the line in use is {lc.line['L'] / 1e3:g} km).",
             "Day-one setting: fixed at the middle of the first age's window and never changed. It is checked every year from the first to the last age shown, "
             "against that year's −0.85 / −1.15 V IR-free window.",
             "Re-tuning: each year the setting is moved to the middle of that year's window. It stops working in the first year the window closes (low above high), checked every year. "
             "The in-window share is at the last age, after re-tuning."]
    return en._result("design_coating", answer, en._evidence(lc), en.assumptions(lc, en.CRITERIA["ir_free"]) + notes,
                      dict(ages=ages, L_km=geom["L"] / 1e3, failed=[n for n, _ in failed]), dict(coatings=summary_rows, current_by_age=yearly),
                      _failed_note(failed) + [NO_COST.replace("Options are", "Coatings are")])


def design_joint(lc, params, progress=lambda f, t="": None):
    age = float(params.get("age_y", L_MAX_AGE))
    joints = list(params.get("joints", ("visco_elastic", "liquid_epoxy", "FBE", "HSS", "tape")))
    band = params.get("band", "central")
    geom, soils = _geom(lc, params.get("L_km")), line_soils(lc, params.get("soils"))
    jobs = [(geom, lc.line["coating"], j, s, band, age) for j in joints for s in soils]
    res = iter(_map(joint_point_guarded, jobs, progress, "Joint comparison"))
    rows, failed = [], []
    for j in joints:
        for s in soils:
            d = next(res)
            if "solver_error" in d:
                failed.append((f"{co.JOINTS[j].name} in {s.name}", d["solver_error"]))
                rows.append(dict(joint=co.JOINTS[j].name, soil=s.name, failed_joints_per_km=None, shielded_failed_joints_per_km=None, joint_shielding=SOLVER_FAILED,
                                 rate_under_shielding_mm_y=None, years_to_20pct_wall=None, over_temperature_limit=None))
                continue
            rate, yrs = d["joint_rate_mm_y"], d["years_to_20pct"]
            rows.append(dict(joint=co.JOINTS[j].name, soil=s.name, failed_joints_per_km=d["joints_failed_per_km"], shielded_failed_joints_per_km=d["shielded_failed_per_km"],
                             joint_shielding=d["joint_shielding"], rate_under_shielding_mm_y="–" if not rate else f"{rate[0]:.2f} to {rate[1]:.2f}",
                             years_to_20pct_wall="–" if not yrs else f"{yrs[0]:.0f} to " + (f"{yrs[1]:.0f}" if yrs[1] < 100 else "no limit"),
                             over_temperature_limit="yes" if d["joint_over_T"] else "no"))
    done = [r for r in rows if r["shielded_failed_joints_per_km"] is not None]
    if not done:
        raise en.NoAnswer("The solver did not converge for any joint and soil chosen. " + " ".join(_failed_note(failed)))
    worst = max(done, key=lambda r: r["shielded_failed_joints_per_km"])
    best = min(r["shielded_failed_joints_per_km"] for r in done)
    clear = sorted({r["joint"] for r in done if r["shielded_failed_joints_per_km"] == best})
    answer = (f"At coating age {age:g} y the most shielded failed joints are with {worst['joint']} in {worst['soil']}, {worst['shielded_failed_joints_per_km']:.1f} per km. "
              f"Fewest ({best:.1f} per km): {', '.join(clear)}.")
    return en._result("design_joint", answer, en._evidence(lc), en.assumptions(lc, en.CRITERIA["ir_free"]) +
                      [DESIGN_NOTE, "Shielded failed joints are failed joints whose coating blocks CP, so CP cannot reach the corrosion site.",
                       f"Line length for this comparison: {geom['L'] / 1e3:g} km (the line in use is {lc.line['L'] / 1e3:g} km)."],
                      dict(age_y=age, band=band, L_km=geom["L"] / 1e3, failed=[n for n, _ in failed]), dict(joints=rows), _failed_note(failed) + [NO_COST.replace("Options are", "Joints are")])


TASKS = dict(remediation=remediation, remedy_map=remedy_map, design_length=design_length, design_coating=design_coating, design_joint=design_joint)
