"""
Site-calibration mode: fit the model to a close-interval potential survey of the actual line.

What is fitted (everything else comes from the soil survey, pipe data and the lab-calibrated kinetics):
    log10 r_c   per segment     (coating resistance)
    log10 f_hol per segment     (holiday area fraction)
    log10 j_lim (global)        (oxygen limiting current - the most site-dependent kinetic parameter)

Data: ON and instant-OFF potentials at survey points, at one or more rectifier currents.
Objective: weighted least squares (measurement noise sigma) plus a weak prior on every log-parameter
(sigma_prior decades around the starting value). The prior only matters for parameters the data
cannot see, and it keeps them at the prior instead of letting them drift to the bounds.
Uncertainty: Gauss-Newton covariance (J^T J)^-1 at the optimum, in decades.

Instant-OFF is taken as the model's IR-free holiday potential E_off (the coating carries a negligible
share of the current, so the instant-off reading over a coated line is dominated by the holidays).
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares

from . import solver, window as wd


def piecewise(edges, values):
    edges, values = np.asarray(edges, float), np.asarray(values, float)

    def f(xx):
        idx = np.clip(np.searchsorted(edges, np.asarray(xx, float), side="right") - 1, 0, len(values) - 1)
        return values[idx]
    return f


@dataclass
class Survey:
    I_total: float
    x: np.ndarray
    V_on: np.ndarray
    E_off: np.ndarray
    sigma: float = 0.010


def synthetic_survey(case, I_total, x_meas, sigma=0.010, rng=None, x=None):
    r = wd.solve_at(case, I_total, x=x)
    rng = rng if rng is not None else np.random.default_rng()
    on = np.interp(x_meas, r.x, r.V_on) + rng.normal(0, sigma, len(x_meas))
    off = np.interp(x_meas, r.x, r.E_off) + rng.normal(0, sigma, len(x_meas))
    return Survey(I_total, np.asarray(x_meas, float), on, off, sigma)


@dataclass
class FitResult:
    edges: np.ndarray
    log_rc: np.ndarray
    log_f: np.ndarray
    log_jlim: float
    sd: np.ndarray                 # 1-sigma of all parameters, decades (rc..., f..., jlim)
    rms_mV: float
    case: object
    nfev: int
    extra: dict = field(default_factory=dict)


def _unpack(p, m):
    return p[:m], p[m:2 * m], p[2 * m]


def build(template, edges, log_rc, log_f, log_jlim):
    return template.copy(r_c=piecewise(edges, 10.0 ** np.asarray(log_rc)),
                         f_hol=piecewise(edges, 10.0 ** np.asarray(log_f)),
                         j_lim=10.0 ** float(log_jlim))


def fit(template, surveys, edges, x=None, start=None, sigma_prior=1.0,
        bounds_rc=(1.0, 7.0), bounds_f=(-6.0, -1.0), bounds_jlim=(-3.3, -1.5), fit_jlim=True):
    """edges: segment boundaries (len m+1, from 0 to L)."""
    edges = np.asarray(edges, float)
    m = len(edges) - 1
    if x is None:
        x = np.linspace(0, template.L, 801)
    if start is None:
        rc0 = np.log10(template.r_c) if np.isscalar(template.r_c) else 3.0
        f0 = np.log10(template.f_hol) if np.isscalar(template.f_hol) else -3.0
        start = np.r_[np.full(m, rc0), np.full(m, f0), np.log10(template.j_lim)]
    p0 = np.array(start, float)
    lo = np.r_[np.full(m, bounds_rc[0]), np.full(m, bounds_f[0]), bounds_jlim[0] if fit_jlim else p0[-1] - 1e-9]
    hi = np.r_[np.full(m, bounds_rc[1]), np.full(m, bounds_f[1]), bounds_jlim[1] if fit_jlim else p0[-1] + 1e-9]
    p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
    prior = p0.copy()
    cache = {}

    def model(p):
        key = p.tobytes()
        if key not in cache:
            c = build(template, edges, *_unpack(p, m))
            out = []
            for s in surveys:
                V0 = cache.get(("V0", s.I_total))
                r = solver.solve(wd.scaled(c, s.I_total / sum(I for _, I in c.drains)), x=x, V0=V0)
                cache[("V0", s.I_total)] = r.V_metal
                out.append((np.interp(s.x, r.x, r.V_on), np.interp(s.x, r.x, r.E_off)))
            cache[key] = out
        return cache[key]

    def resid(p):
        out = model(p)
        parts = [np.r_[(on - s.V_on) / s.sigma, (off - s.E_off) / s.sigma] for (on, off), s in zip(out, surveys)]
        reg = (p - prior) / sigma_prior
        if not fit_jlim:
            reg[-1] = 0.0
        return np.concatenate(parts + [reg])

    sol = least_squares(resid, p0, bounds=(lo, hi), x_scale=1.0, diff_step=1e-4, xtol=1e-8, ftol=1e-10, max_nfev=400)
    J = sol.jac
    try:
        cov = np.linalg.pinv(J.T @ J)
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        sd = np.full(len(p0), np.nan)
    n_data = sum(2 * len(s.x) for s in surveys)
    data_res = sol.fun[:n_data] * np.concatenate([[s.sigma] * (2 * len(s.x)) for s in surveys])
    lrc, lf, lj = _unpack(sol.x, m)
    return FitResult(edges=edges, log_rc=lrc, log_f=lf, log_jlim=float(lj), sd=sd,
                     rms_mV=float(np.sqrt(np.mean(data_res ** 2)) * 1e3),
                     case=build(template, edges, lrc, lf, lj), nfev=sol.nfev,
                     extra=dict(cost=float(sol.cost), status=int(sol.status)))


def predict(case, I_total, x_meas, x=None):
    r = wd.solve_at(case, I_total, x=x)
    return r, np.interp(x_meas, r.x, r.V_on), np.interp(x_meas, r.x, r.E_off)
