"""
Coating ageing over the design life.

Assumed degradation law (stated assumption, to be replaced by site data when available):
log-linear in time between a new-coating state and the aged state used throughout this project,
    log10 r_c(t)   = log10 r_c0 + (log10 r_c_end - log10 r_c0) * t / t_end
    log10 f_hol(t) = log10 f0   + (log10 f_end  - log10 f0)   * t / t_end
with r_c0 = 5e4 ohm m2, f0 = 1e-5 (new FBE, same values as the 'repaired' coating), and
r_c_end = 1e3 ohm m2, f_end = 2e-3 (the aged coating of cases A-C) at t_end.
Default t_end = 54.6 y: anchored to the field observation that a coating going from 98 % to 80 %
efficiency over 40 years needs ~20x the original CP current (Huck 2016, World Pipelines); the
anchoring is done in scripts/run_benchmarks.py (B6). PESSIMISTIC = t_end 25 y (the first assumption,
~69x in 25 y on the desert route) is kept as a sensitivity case. Exponential decay of
coating resistance (linear in log) is the usual form used to describe field data
(e.g. coating breakdown factors in DNV-RP-B401 / ISO 15589-2 grow with time; our law is the
onshore analogue and is an assumption). Values beyond t_end are extrapolated and clipped to
r_c >= 1e2 ohm m2, f_hol <= 1e-2.

Outputs: window and required current versus time, the year a single station stops working,
and the longest line one station can protect, L_max(t, rho), by bisection on L.
"""
from dataclasses import dataclass
import numpy as np

from . import window as wd


@dataclass
class AgeingModel:
    rc0: float = 5.0e4
    rc_end: float = 1.0e3
    f0: float = 1.0e-5
    f_end: float = 2.0e-3
    t_end: float = 54.6

    def at(self, t):
        s = t / self.t_end
        rc = 10 ** (np.log10(self.rc0) + (np.log10(self.rc_end) - np.log10(self.rc0)) * s)
        f = 10 ** (np.log10(self.f0) + (np.log10(self.f_end) - np.log10(self.f0)) * s)
        return float(max(rc, 1e2)), float(min(f, 1e-2))


PESSIMISTIC = AgeingModel(t_end=25.0)

# ADNOC-anchored FBE law (added 2026-10-15). ADNOC AGES-SP-07-001 Rev 1 Table 6 gives *average* (effective) FBE coating
# resistances R_eff = dE / j_total with dE = 0.45 V: 22,500 ohm m2 'initial' (= 0.45 V / 0.02 mA/m2, Table 5, from
# ISO 15589-1:2015 Formula 6) and 9,000 ohm m2 'final' (ADNOC operational experience) over the 30-y ICCP design life
# (sec. 21.3). Our model splits the current into coating film (0.45/r_c) and holidays (f * j_bare(-0.95 V)); with the
# T5 median j_bare(-0.95) = 0.0356 A/m2 and the holiday path of the default law (f0 1e-5, x18.4 in 30 y),
# R_eff(0) = 22,500 and R_eff(30) = 9,000 give r_c0 = 22,910 and r_c_end = 10,360 ohm m2 (see effective_resistance).
# Note: ADNOC Table 5 'final' current density (0.4 mA/m2, ISO 'conservative') implies R_eff ~1,125 ohm m2, i.e. faster
# ageing; the default (Huck-anchored) law sits between the two (R_eff ~5,300 at 30 y). ADNOC_FBE is used for FBE
# validation cases (Aramco Pipeline 2, FBE 2022); the default law is kept for the generic study.
ADNOC_FBE = AgeingModel(rc0=2.291e4, rc_end=1.036e4, f0=1.0e-5, f_end=1.84e-4, t_end=30.0)


def effective_resistance(model, t, j_h=0.0356, dE=0.45):
    """ADNOC/ISO-style average coating resistance dE / j_total at age t (desert, k = 1); j_h = holiday current
    density at -0.95 V (A/m2)."""
    rc, f = model.at(t)
    return dE / ((1.0 - f) * dE / rc + f * j_h)


@dataclass
class SoilAgeing:
    """Soil-dependent ageing rate (added 2026-10-14). The coating at age t in soil rho is in the state the base law
    reaches at k(rho) * t, with k = max(1, (rho0 / rho)^m): wetter, more conductive soil ages the coating faster.
    Calibrated on Saudi Aramco corridor data (scripts/run_corridor.py, F29; fit in scripts/run_ageing_soil.py):
      CENTRAL  both tests (coverage after 15 y, Almalki & Dakwar 2023; current per km, Almalki 2025): rho0 79, m 0.40
               -> k(6) 2.8, k(20) 1.7, k(45) 1.25, k >= 80 ohm m = 1 (desert unchanged, so the Huck anchor still holds)
      LOW      current-per-km test only: rho0 77, m 0.30 -> k(6) 2.2, k(20) 1.5
      HIGH     coverage test only:       rho0 741, m 0.24 -> k(6) 3.1, k(45) 1.9, k(300) 1.24
    Field coverage is also shortened by bonds, solar outages and shielding, so HIGH overstates degradation."""
    rho0: float = 79.0
    m: float = 0.40
    rho_min: float = 6.0        # lowest resistivity in the calibration data; k is held constant below it (no extrapolation)

    def k(self, rho):
        r = np.maximum(np.asarray(rho, dtype=float), self.rho_min)
        return np.maximum(1.0, (self.rho0 / r) ** self.m)


class _AgedField:
    """Picklable callable: coating property (0 = r_c, 1 = f_hol) along a route whose resistivity varies."""
    def __init__(self, rho, soil, model, t, which):
        self.rho, self.soil, self.model, self.t, self.which = rho, soil, model, t, which

    def __call__(self, x):
        te = self.soil.k(self.rho(x)) * self.t
        return np.array([self.model.at(v)[self.which] for v in np.atleast_1d(te)])


SOIL_NONE = SoilAgeing(rho0=1e-9, m=0.0)
SOIL_CENTRAL = SoilAgeing(79.0, 0.40)
SOIL_LOW = SoilAgeing(77.0, 0.30)
SOIL_HIGH = SoilAgeing(741.0, 0.24)


def aged(case, t, model=None, soil=None):
    """Coating state at age t. soil=None keeps the original uniform law (backward compatible); a SoilAgeing makes
    r_c and f_hol follow the local resistivity (callables of x when rho varies along the route)."""
    model = model or AgeingModel()
    if soil is None:
        rc, f = model.at(t)
        return case.copy(r_c=rc, f_hol=f)
    rho = case.rho_soil
    if callable(rho):
        return case.copy(r_c=_AgedField(rho, soil, model, t, 0), f_hol=_AgedField(rho, soil, model, t, 1))
    rc, f = model.at(float(soil.k(rho)) * t)
    return case.copy(r_c=rc, f_hol=f)


def max_length(case, criteria="both", L_lo=500.0, L_hi=200e3, rel_tol=0.02, n=801, I_cap=100.0, I_floor=1e-3):
    """Longest line (single drain at x = 0) for which a window exists for `criteria` within the cap.
    Assumes feasibility is monotone in L (a longer line attenuates more). Returns (L_max, window).
    I_floor (added 17 Nov for C11; default unchanged): currents below it count as 'negligible'. With the default 1 mA a
    new 3LPE line of a few hundred metres needs less than that, the window looks empty and L_max came out 0; pass a
    smaller floor for very good coatings (C11 uses 3e-5 A; at 1e-5 A and below the solver does not converge)."""
    def ok(L):
        c = case.copy(L=float(L), drains=[(0.0, 1.0)])
        w = wd.operating_window(c, x=np.linspace(0, L, n), I_cap=I_cap, I_floor=I_floor)
        return w.exists(criteria), w

    good, w_lo = ok(L_lo)
    if not good:
        return 0.0, w_lo
    good, w_hi = ok(L_hi)
    if good:
        return np.inf, w_hi
    lo, hi, w_best = L_lo, L_hi, w_lo
    while hi / lo > 1 + rel_tol:
        mid = np.sqrt(lo * hi)
        g, w = ok(mid)
        if g:
            lo, w_best = mid, w
        else:
            hi = mid
    return float(lo), w_best
