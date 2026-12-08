"""
Operating window: the range of rectifier current that keeps the WHOLE line within limits.

All drain currents are scaled together by one factor (their ratio is fixed by the case), so
the window is reported as a range of TOTAL current.

Bounds (each found by bracketing + Brent's method; every metric falls monotonically as the
current rises, because more current makes every potential more negative):
  Aramco SAES-X-400 (ON):   I_min_A : most positive ON point reaches -1.2 V
                            I_max_A : most negative ON point reaches -3.0 V
  ISO 15589-1 (IR-free):    I_min_I : most positive (E_off - E_p) reaches 0
                            I_max_I : most negative E_off reaches -1.2 V
  Combined:                 [max(I_min_A, I_min_I), min(I_max_A, I_max_I)]
A window "exists" if lower <= upper and lower <= the current cap.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import brentq

from . import solver
from .params import REGISTER, iso_protection_potential, over_limit

A_MIN, A_MAX = REGISTER["ARAMCO_ON_MIN"].value, REGISTER["ARAMCO_ON_MAX"].value
ISO_EL = REGISTER["ISO_EL"].value


def scaled(case, k):
    return case.copy(drains=[(xd, k * I) for xd, I in case.drains])


def _metrics(case, x):
    def m(r):
        ISO_EL = over_limit()
        Ep = iso_protection_potential(case.field_at("rho_soil", r.x), soil=case.soil, x=r.x)   # r.x may be locally refined
        if r.defects is not None:                                      # discrete defects are exposed steel too
            Epd = iso_protection_potential(r.defects["rho"], soil=case.soil, x=r.defects["x"])
            return dict(aramco_min=float(np.max(r.V_on) - A_MIN),
                        aramco_max=float(np.min(r.V_on) - A_MAX),
                        iso_min=float(max(np.max(r.E_off - Ep), np.max(r.defects["E_off"] - Epd))),
                        iso_max=float(min(np.min(r.E_off), np.min(r.defects["E_off"])) - ISO_EL))
        return dict(aramco_min=float(np.max(r.V_on) - A_MIN),
                    aramco_max=float(np.min(r.V_on) - A_MAX),
                    iso_min=float(np.max(r.E_off - Ep)),
                    iso_max=float(np.min(r.E_off) - ISO_EL))
    return m


class _Evaluator:
    """Caches solves by log-current and warm-starts from the nearest previous solution."""
    def __init__(self, case, x):
        self.case, self.x = case, x
        self.I0 = sum(I for _, I in case.drains)
        self.cache = {}
        self.metric = _metrics(case, x)

    def at(self, lk):
        if lk in self.cache:
            return self.cache[lk]
        V0 = None
        if self.cache:
            near = min(self.cache, key=lambda q: abs(q - lk))
            V0 = self.cache[near][0].V_metal
        r = solver.solve(scaled(self.case, np.exp(lk)), x=self.x, V0=V0)
        if not r.converged:
            r = solver.solve(scaled(self.case, np.exp(lk)), x=self.x)
        if not r.converged:
            raise RuntimeError(f"solver did not converge at I = {np.exp(lk) * self.I0:.3g} A")
        out = (r, self.metric(r))
        self.cache[lk] = out
        return out

    def crossing(self, key, lk_lo, lk_hi):
        """log-current where metric[key] crosses 0 (metric decreases with current).
        Returns -inf if already <= 0 at lk_lo, +inf if still > 0 at lk_hi."""
        f = lambda lk: self.at(lk)[1][key]
        flo, fhi = f(lk_lo), f(lk_hi)
        if flo <= 0:
            return -np.inf
        if fhi > 0:
            return np.inf
        # coarse scan to bracket robustly, then Brent
        grid = np.linspace(lk_lo, lk_hi, 9)
        vals = [f(g) for g in grid]
        for a, b, fa, fb in zip(grid[:-1], grid[1:], vals[:-1], vals[1:]):
            if fa > 0 >= fb:
                return brentq(f, a, b, xtol=1e-6)
        return np.inf


@dataclass
class Window:
    I_min_A: float
    I_max_A: float
    I_min_I: float
    I_max_I: float
    I_cap: float
    I_floor: float
    extra: dict = field(default_factory=dict)

    def bounds(self, criteria="both"):
        if criteria == "aramco":
            return self.I_min_A, self.I_max_A
        if criteria == "iso":
            return self.I_min_I, self.I_max_I
        return max(self.I_min_A, self.I_min_I), min(self.I_max_A, self.I_max_I)

    def exists(self, criteria="both"):
        lo, hi = self.bounds(criteria)
        return bool(lo <= hi and lo <= self.I_cap)

    def setpoint(self, criteria="both"):
        """Recommended operating current: geometric middle of the window (equal ratio margin)."""
        lo, hi = self.bounds(criteria)
        if not self.exists(criteria):
            return np.nan
        hi = min(hi, self.I_cap)
        return float(np.sqrt(max(lo, self.I_floor) * hi))

    def margin_ratio(self, criteria="both"):
        """Width of the window as I_max / I_min (> 1 means a window exists; larger is more robust).
        Values < 1 measure how far apart the bounds are (how 'impossible' it is)."""
        lo, hi = self.bounds(criteria)
        lo = max(lo, self.I_floor)
        hi = min(hi, self.I_cap)
        return float(hi / lo) if lo > 0 else np.inf

    def as_dict(self):
        d = dict(I_min_A=self.I_min_A, I_max_A=self.I_max_A, I_min_I=self.I_min_I, I_max_I=self.I_max_I,
                 I_cap=self.I_cap)
        for c in ("aramco", "iso", "both"):
            lo, hi = self.bounds(c)
            d[f"{c}_lo"], d[f"{c}_hi"] = lo, hi
            d[f"{c}_exists"] = self.exists(c)
            d[f"{c}_setpoint"] = self.setpoint(c)
            d[f"{c}_ratio"] = self.margin_ratio(c)
        return d


def operating_window(case, x=None, n=801, I_floor=1e-3, I_cap=100.0):
    """Current bounds (total A) for one case. Bounds outside [I_floor, I_cap] are reported as
    I_floor (already satisfied with negligible current) or inf (not reachable within the cap)."""
    if x is None:
        x = np.linspace(0, case.L, n)
    ev = _Evaluator(case, x)
    lk_lo, lk_hi = np.log(I_floor / ev.I0), np.log(I_cap / ev.I0)

    def to_I(lk, kind):
        if lk == -np.inf:
            return I_floor if kind == "min" else 0.0
        if lk == np.inf:
            return np.inf
        return float(np.exp(lk) * ev.I0)

    w = Window(I_min_A=to_I(ev.crossing("aramco_min", lk_lo, lk_hi), "min"),
               I_max_A=to_I(ev.crossing("aramco_max", lk_lo, lk_hi), "max"),
               I_min_I=to_I(ev.crossing("iso_min", lk_lo, lk_hi), "min"),
               I_max_I=to_I(ev.crossing("iso_max", lk_lo, lk_hi), "max"),
               I_cap=I_cap, I_floor=I_floor)
    w.extra["n_solves"] = len(ev.cache)
    return w


def solve_at(case, I_total, x=None, n=801):
    """Solve the case with the drain currents rescaled to a given total."""
    if x is None:
        x = np.linspace(0, case.L, n)
    I0 = sum(I for _, I in case.drains)
    return solver.solve(scaled(case, I_total / I0), x=x)
