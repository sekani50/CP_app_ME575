"""
Remediation options, each re-solved through the model before it is recommended.

  1. Adjust output       : operate at the window setpoint (if a window exists).
  2. Second station      : add a drain point at x2 carrying a share s of the total current;
                           search x2 and s for the widest combined window.
  3. Coating repair      : greedy targeting - repeatedly recoat the segment whose repair widens
                           the window most, until a window with the required margin exists.

Repaired coating (assumed): r_c = 5e4 ohm m^2 (new FBE, Kennelley et al. 1993 fit) and holiday
fraction 1e-5 (near-holiday-free new coating). Both are stated assumptions.
"""
import numpy as np

from . import window as wd, classify as cl

REPAIRED = dict(r_c=5.0e4, f_hol=1.0e-5)


def evaluate_setpoint(case, w, criteria="both", x=None):
    """Solve at the window setpoint and classify (proof that the fix works in the model)."""
    I = w.setpoint(criteria)
    if not np.isfinite(I):
        return None
    r = wd.solve_at(case, I, x=x)
    return dict(I_total=I, result=r, aramco=cl.aramco(r), iso=cl.iso(r))


# ---------------------------------------------------------------------------
# 2. second station
# ---------------------------------------------------------------------------
def second_station_search(case, x2_grid=None, split_grid=(0.3, 0.4, 0.5, 0.6, 0.7), criteria="both",
                          x=None, I_cap=100.0):
    """Main station stays at its location carrying (1 - s) of the total; a new station at x2 carries s.
    Returns (best, table). best = widest window (largest I_max/I_min); ties -> lower setpoint current."""
    if x2_grid is None:
        x2_grid = np.arange(1000.0, case.L + 1.0, 500.0)
    x0 = case.drains[0][0]
    table = []
    for x2 in x2_grid:
        for s in split_grid:
            c2 = case.copy(drains=[(x0, 1.0 - s), (float(x2), s)])
            w = wd.operating_window(c2, x=x, I_cap=I_cap)
            table.append(dict(x2=float(x2), split=float(s), window=w, ratio=w.margin_ratio(criteria),
                              exists=w.exists(criteria), setpoint=w.setpoint(criteria), case=c2))
    feas = [t for t in table if t["exists"]]
    pool = feas if feas else table
    best = max(pool, key=lambda t: (t["ratio"], -np.nan_to_num(t["setpoint"], nan=1e9)))
    return best, table


# ---------------------------------------------------------------------------
# 3. coating repair targeting
# ---------------------------------------------------------------------------
def _piecewise(base, segments, new_value):
    """Field equal to new_value on repaired segments, base elsewhere (base: scalar or callable)."""
    segs = list(segments)

    def f(xx):
        xx = np.asarray(xx, dtype=float)
        b = base(xx) if callable(base) else np.full_like(xx, float(base))
        m = np.zeros_like(xx, dtype=bool)
        for a, c in segs:
            m |= (xx >= a) & (xx <= c)
        return np.where(m, new_value, b)
    return f


def with_repairs(case, segments, repaired=REPAIRED):
    kw = {k: _piecewise(getattr(case, k), segments, v) for k, v in repaired.items()}
    return case.copy(**kw)


def coating_repair_greedy(case, seg_len=500.0, criteria="both", target_ratio=1.25, max_steps=10,
                          x=None, repaired=REPAIRED, I_cap=100.0):
    """Greedy: at each step recoat the one segment that maximises the window ratio.
    Stops when ratio >= target_ratio (window with that current margin) or max_steps."""
    edges = np.arange(0.0, case.L + 1e-9, seg_len)
    if edges[-1] < case.L:
        edges = np.append(edges, case.L)
    cand = [(float(a), float(b)) for a, b in zip(edges[:-1], edges[1:])]
    chosen, history = [], []
    w0 = wd.operating_window(case, x=x, I_cap=I_cap)
    history.append(dict(step=0, segments=[], km=0.0, ratio=w0.margin_ratio(criteria),
                        exists=w0.exists(criteria), window=w0))
    if w0.margin_ratio(criteria) >= target_ratio:
        return history
    for step in range(1, max_steps + 1):
        best = None
        for seg in cand:
            if seg in chosen:
                continue
            w = wd.operating_window(with_repairs(case, chosen + [seg], repaired), x=x, I_cap=I_cap)
            rt = w.margin_ratio(criteria)
            if best is None or rt > best[1]:
                best = (seg, rt, w)
        chosen.append(best[0])
        history.append(dict(step=step, segments=sorted(chosen), km=sum(b - a for a, b in chosen) / 1e3,
                            ratio=best[1], exists=best[2].exists(criteria), window=best[2]))
        if best[1] >= target_ratio:
            break
    return history


# ---------------------------------------------------------------------------
# 4. supplementary galvanic (Mg) anodes
# ---------------------------------------------------------------------------
def add_group(case, x_g, n):
    """Return a case with n more anodes at x_g (merged into an existing group at the same place)."""
    from . import sources as src
    groups = [src.GalvanicGroup(**{**g.__dict__}) for g in case.galvanic]
    for g in groups:
        if abs(g.x - x_g) < 1e-6:
            g.n += n
            break
    else:
        groups.append(src.GalvanicGroup(x=float(x_g), n=int(n)))
    return case.copy(galvanic=groups)


def galvanic_greedy(case, positions, n_per_group=4, criteria="both", max_groups=6, x=None, I_cap=100.0,
                    I_floor=1e-3):
    """Greedy: at each step add n_per_group anodes at the position that widens the window most."""
    hist = []
    w0 = wd.operating_window(case, x=x, I_cap=I_cap, I_floor=I_floor)
    hist.append(dict(step=0, case=case, groups=[], ratio=w0.margin_ratio(criteria), exists=w0.exists(criteria), window=w0))
    cur = case
    for step in range(1, max_groups + 1):
        best = None
        for xp in positions:
            c = add_group(cur, xp, n_per_group)
            w = wd.operating_window(c, x=x, I_cap=I_cap, I_floor=I_floor)
            rt = w.margin_ratio(criteria)
            if best is None or rt > best[1]:
                best = (c, rt, w)
        cur = best[0]
        hist.append(dict(step=step, case=cur, groups=[(g.x, g.n) for g in cur.galvanic], ratio=best[1],
                         exists=best[2].exists(criteria), window=best[2]))
    return hist


def galvanic_life(case, I_rect, param_sets=None, x=None):
    """Current and life of each group at a rectifier setting; with param_sets, the ensemble minimum life."""
    from . import uncertainty as uq
    sets = param_sets if param_sets else [None]
    lives, currents = [], []
    for p in sets:
        c = uq.with_params(case, p) if p else case
        r = wd.solve_at(c, I_rect, x=x) if I_rect > 0 else None
        Ig = r.I_galv
        currents.append(Ig)
        lives.append([g.life_years(i) for g, i in zip(case.galvanic, Ig)])
    lives = np.array(lives)
    return dict(I_galv=np.array(currents), life=lives, min_life=lives.min(axis=1))


# ---------------------------------------------------------------------------
# design under uncertainty
# ---------------------------------------------------------------------------
def ensemble_windows(case, param_sets, x=None, I_cap=100.0):
    from . import uncertainty as uq
    return [wd.operating_window(uq.with_params(case, p), x=x, I_cap=I_cap) for p in param_sets]


def robust_setpoint(windows, criteria="both", I_lo=0.05, I_hi=100.0, n=600):
    """Current that lies inside the window for the largest share of ensemble members.
    Returns (I*, P) with I* the geometric centre of the best-coverage interval."""
    I = np.logspace(np.log10(I_lo), np.log10(I_hi), n)
    cover = np.zeros(n)
    for w in windows:
        lo, hi = w.bounds(criteria)
        if lo <= hi:
            cover += (I >= lo) & (I <= hi)
    P = cover / len(windows)
    best = P.max()
    if best == 0:
        return np.nan, 0.0
    idx = np.flatnonzero(P == best)
    # longest contiguous run of best coverage
    runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    run = max(runs, key=len)
    return float(np.sqrt(I[run[0]] * I[run[-1]])), float(best)


def robust_second_station(case, param_sets, table, criteria="both", top=6, x=None):
    """Re-rank the best `top` configurations (by representative window ratio) by the probability
    that one fixed current works across the ensemble."""
    cand = sorted(table, key=lambda t: -t["ratio"])[:top]
    out = []
    for t in cand:
        ws = ensemble_windows(t["case"], param_sets, x=x)
        I, P = robust_setpoint(ws, criteria)
        out.append(dict(x2=t["x2"], split=t["split"], ratio=t["ratio"], I=I, P=P, case=t["case"]))
    return max(out, key=lambda o: (o["P"], o["ratio"])), out


def robust_repair(case, param_sets, history, criteria="both", P_target=0.9, x=None, repaired=REPAIRED):
    """Walk the greedy repair history (fewest km first) and return the first step whose robust
    setpoint works for >= P_target of the ensemble (or the best step if none reaches it).
    repaired: the recoated coating state (added 18 Nov 2026 so the coating-model runs can pass their own; default unchanged)."""
    best = None
    for h in history:
        if not h["exists"]:
            continue
        ws = ensemble_windows(with_repairs(case, h["segments"], repaired), param_sets, x=x)
        I, P = robust_setpoint(ws, criteria)
        rec = dict(step=h["step"], segments=h["segments"], km=h["km"], I=I, P=P)
        if best is None or P > best["P"]:
            best = rec
        if P >= P_target:
            return rec
    return best
