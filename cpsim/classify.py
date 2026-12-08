"""
Protection-state classification along the pipeline.

Two frameworks, applied to the right quantity each:
  * Saudi Aramco SAES-X-400 (2005) 5.5 - ON potential (current applied):
        under  : V_on more positive than -1.2 V
        adequate: -3.0 <= V_on <= -1.2 V
        over   : V_on more negative than -3.0 V
  * ISO 15589-1 - IR-free (instant-off / polarized) potential:
        under  : E more positive than E_p (-0.85 V; -0.75/-0.65 V in resistive soil; -0.95 V SRB)
        adequate: -1.2 <= E <= E_p
        over   : E more negative than -1.2 V (limiting critical potential)

Lengths are exact for the piecewise-linear profile: every threshold crossing inside every
grid interval is located by linear interpolation, so non-monotonic profiles (several
crossings) are handled correctly.
"""
import numpy as np
from .params import REGISTER, iso_protection_potential, over_limit

UNDER, ADEQUATE, OVER = "under", "adequate", "over"


def _crossings(x0, x1, g0, g1):
    """Location of g = 0 inside [x0, x1] for linear g, or None."""
    if (g0 > 0) != (g1 > 0) and g0 != g1:
        s = g0 / (g0 - g1)
        if 0.0 < s < 1.0:
            return x0 + s * (x1 - x0)
    return None


def classify_profile(x, v, t_under, t_over):
    """
    v       : potential along the line (V CSE)
    t_under : threshold above which (more positive) the pipe is under-protected (scalar or array)
    t_over  : threshold below which (more negative) the pipe is over-protected (scalar or array)
    Returns dict with lengths, percentages, contiguous segments and worst points.
    """
    x = np.asarray(x, float)
    v = np.asarray(v, float)
    tu = np.broadcast_to(np.asarray(t_under, float), v.shape)
    to = np.broadcast_to(np.asarray(t_over, float), v.shape)

    def cls_at(val, a, b):
        return UNDER if val > a else (OVER if val < b else ADEQUATE)

    segments = []
    lengths = {UNDER: 0.0, ADEQUATE: 0.0, OVER: 0.0}
    for k in range(len(x) - 1):
        pts = [x[k], x[k + 1]]
        for g in ((v - tu), (v - to)):
            c = _crossings(x[k], x[k + 1], g[k], g[k + 1])
            if c is not None:
                pts.append(c)
        pts = sorted(pts)
        for a, b in zip(pts[:-1], pts[1:]):
            if b <= a:
                continue
            s = (0.5 * (a + b) - x[k]) / (x[k + 1] - x[k])
            val = v[k] + s * (v[k + 1] - v[k])
            cu = tu[k] + s * (tu[k + 1] - tu[k])
            co = to[k] + s * (to[k + 1] - to[k])
            cl = cls_at(val, cu, co)
            lengths[cl] += b - a
            if segments and segments[-1][2] == cl and abs(segments[-1][1] - a) < 1e-9:
                segments[-1] = (segments[-1][0], b, cl)
            else:
                segments.append((a, b, cl))
    Ltot = x[-1] - x[0]
    i_pos, i_neg = int(np.argmax(v)), int(np.argmin(v))
    return dict(
        L_under=lengths[UNDER], L_adequate=lengths[ADEQUATE], L_over=lengths[OVER],
        pct_under=100 * lengths[UNDER] / Ltot, pct_adequate=100 * lengths[ADEQUATE] / Ltot,
        pct_over=100 * lengths[OVER] / Ltot,
        segments=segments,
        most_positive=(x[i_pos], v[i_pos]), most_negative=(x[i_neg], v[i_neg]),
    )


def aramco(res):
    return classify_profile(res.x, res.V_on,
                            REGISTER["ARAMCO_ON_MIN"].value, REGISTER["ARAMCO_ON_MAX"].value)


def iso(res, srb=False, resistivity_dependent=True):
    if resistivity_dependent:
        Ep = iso_protection_potential(res.case.field_at("rho_soil", res.x), srb=srb, soil=res.case.soil, x=res.x)
    else:
        Ep = REGISTER["ISO_EP_SRB"].value if srb else REGISTER["ISO_EP"].value
    return classify_profile(res.x, res.E_off, Ep, over_limit())


def point_class(v, t_under, t_over):
    return np.where(np.asarray(v) > t_under, UNDER, np.where(np.asarray(v) < t_over, OVER, ADEQUATE))


def disagreement(res, n_sub=50, **iso_kw):
    """Length where the two frameworks disagree, e.g. Aramco 'adequate' but ISO 'under' or 'over'
    ('false pass'). Evaluated on a refined sampling (resolution = min grid spacing / n_sub)."""
    xs = np.unique(np.concatenate([np.linspace(a, b, n_sub + 1)
                                   for a, b in zip(res.x[:-1], res.x[1:])]))
    von = np.interp(xs, res.x, res.V_on)
    eoff = np.interp(xs, res.x, res.E_off)
    Ep = iso_protection_potential(res.case.field_at("rho_soil", xs), srb=iso_kw.get("srb", False),
                                  soil=res.case.soil, x=xs)
    ca = point_class(von, REGISTER["ARAMCO_ON_MIN"].value, REGISTER["ARAMCO_ON_MAX"].value)
    ci = point_class(eoff, Ep, over_limit())
    mid = 0.5 * (xs[1:] + xs[:-1])
    w = np.diff(xs)
    ca_m = np.array(ca[:-1]); ci_m = np.array(ci[:-1])
    out = {}
    for a in (UNDER, ADEQUATE, OVER):
        for b in (UNDER, ADEQUATE, OVER):
            out[(a, b)] = float(np.sum(w[(ca_m == a) & (ci_m == b)]))
    out["false_pass_under"] = out[(ADEQUATE, UNDER)]
    out["false_pass_over"] = out[(ADEQUATE, OVER)]
    return out
