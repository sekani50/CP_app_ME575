"""
Steel/soil interface kinetics and the local holiday solve.

Net cathodic current density on bare steel (A/m^2, cathodic positive), after
Kennelley et al. (1993) and Riemer & Orazem (2005):

    j_h(E) = j_O2(E) + j_H2(E) - j_Fe(E)

    j_Fe = j_lim * 10^((E - E_corr_t)/beta_a)                    iron oxidation (measurable form)
    1/j_O2 = 1/j_lim + 1/[i0_O2 * 10^(-(E - E_O2)/beta_O2)]      O2 reduction, diffusion-capped
    j_H2 = i0_H2 * (10^(-(E - E_H2)/beta_H2) - 1)  for E < E_H2   water reduction (0 above E_H2)

E is the IR-free (polarized) potential of the steel at the holiday, V vs CSE.

Holiday IR drop (Newman 1966 disc spreading resistance R = rho/(2d)):
    V_on = E - j_h(E) * r_s,     r_s = pi * d * rho_soil / 8   [ohm m^2]
"""
import numpy as np
from scipy.optimize import brentq

LN10 = np.log(10.0)


_XMAX = 250.0   # cap on decimal exponents: keeps trial Newton steps finite (10^250 < float max)


def _p10(x):
    return 10.0 ** np.minimum(x, _XMAX)


def _terms(E, c):
    """Current components (A/m^2, all positive) and their derivatives d/dE. Overflow-safe."""
    E = np.asarray(E, dtype=float)
    jFe = c.j_lim * _p10((E - c.E_corr_t) / c.beta_a)
    dFe = jFe * LN10 / c.beta_a

    # O2: j = j_lim / (1 + u),  u = (j_lim / i0) * 10^((E - E_O2)/beta)  (u -> 0 deep in CP range)
    u = (c.j_lim / c.i0_O2) * _p10((E - c.E_O2) / c.beta_O2)
    jO2 = c.j_lim / (1.0 + u)
    dO2 = -c.j_lim * u * (LN10 / c.beta_O2) / (1.0 + u) ** 2

    eta = E - c.E_H2
    on = eta < 0.0
    e10 = _p10(-np.where(on, eta, 0.0) / c.beta_H2)
    jH2 = np.where(on, c.i0_H2 * (e10 - 1.0), 0.0)
    dH2 = np.where(on, -c.i0_H2 * e10 * LN10 / c.beta_H2, 0.0)
    return jFe, jO2, jH2, dFe, dO2, dH2


def j_bare(E, c):
    """Net cathodic current density on bare steel and its derivative dj/dE."""
    jFe, jO2, jH2, dFe, dO2, dH2 = _terms(E, c)
    return jO2 + jH2 - jFe, dO2 + dH2 - dFe


def j_components(E, c):
    jFe, jO2, jH2, *_ = _terms(E, c)
    return dict(Fe=jFe, O2=jO2, H2=jH2)


def free_corrosion_potential(c):
    """E where net current on bare steel is zero (computed, not imposed)."""
    return brentq(lambda e: float(j_bare(e, c)[0]), -1.5, 0.2, xtol=1e-12)


def spreading_r(d_hol, rho_soil):
    """Area-specific holiday spreading resistance, ohm m^2 (Newman 1966)."""
    return np.pi * np.asarray(d_hol) * np.asarray(rho_soil) / 8.0


def solve_holiday(V, r_s, c, E_corr=None, tol=1e-11, maxit=300):
    """
    Solve g(E) = E - r_s j_h(E) - V = 0 for the IR-free holiday potential E at every node.
    g is strictly increasing (dj/dE < 0), so the root is unique and bracketed by
    [min(V, Ecorr), max(V, Ecorr)]. For V < Ecorr the lower end is tightened with a bound from
    hydrogen evolution: j(E) <= (Ecorr - V)/r_s and, for E < Ecorr, j >= j_H2(E) - j_Fe(Ecorr), hence
        E >= E_H2 - beta_H2 * log10(1 + ((Ecorr - V)/r_s + j_Fe(Ecorr))/i0_H2).
    Safeguarded (bracketed) Newton, vectorised; raises if any node fails to converge.
    Returns E, j_h(E), dE/dV.
    """
    V = np.asarray(V, dtype=float)
    r_s = np.broadcast_to(np.asarray(r_s, dtype=float), V.shape).astype(float)
    if E_corr is None:
        E_corr = free_corrosion_potential(c)
    lo = np.minimum(V, E_corr)
    hi = np.maximum(V, E_corr)
    with np.errstate(divide="ignore", invalid="ignore"):
        jmax = np.where(r_s > 0, np.maximum(E_corr - V, 0.0) / r_s, np.inf)
        jFe_c = float(np.max(j_components(E_corr, c)["Fe"]))
        lb = c.E_H2 - c.beta_H2 * np.log10(1.0 + (jmax + jFe_c) / c.i0_H2) - 1e-6
    lo = np.where(np.isfinite(lb), np.maximum(lo, np.minimum(lb, hi)), lo)
    E = 0.5 * (lo + hi)
    for _ in range(maxit):
        j, dj = j_bare(E, c)
        g = E - r_s * j - V
        if np.max(np.abs(g)) < tol:          # converged: keep the current E
            break
        lo = np.where(g < 0, E, lo)
        hi = np.where(g > 0, E, hi)
        gp = 1.0 - r_s * dj
        En = E - g / gp
        bad = (En < lo) | (En > hi) | ~np.isfinite(En)
        En = np.where(bad, 0.5 * (lo + hi), En)
        done = np.abs(g) < tol                 # nodes already converged stay put
        E = np.where(done, E, En)
    j, dj = j_bare(E, c)
    resid = np.max(np.abs(E - r_s * j - V)) if E.size else 0.0
    if not np.isfinite(resid) or resid > 1e-8:
        raise RuntimeError(f"holiday solve did not converge (max |g| = {resid:.2e} V)")
    dEdV = 1.0 / (1.0 - r_s * dj)
    return E, j, dEdV


def corrosion_rate_um_y(E, c):
    """Residual iron dissolution rate at IR-free potential E (Faraday's law)."""
    from .params import UM_PER_YEAR_PER_A_M2
    return j_components(E, c)["Fe"] * UM_PER_YEAR_PER_A_M2
