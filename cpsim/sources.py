"""
Current sources outside the pipe: impressed-current anode beds and galvanic (Mg) anodes.

Anode-bed soil field (point source in a uniform half-space; image method for the soil surface):
    Phi(P) = I rho / (4 pi) * [ 1/r1 + 1/r2 ],   r1, r2 = distances from P to the source and its image
For a source at the surface this reduces to Phi = I rho / (2 pi r) - the formula behind
SAES-X-400 Table V (structure theoretical potential limited to 3 V in 30 ohm m soil).
The pipe "sees" the bed through its pipe-to-soil potential  psi = V_metal - Phi(x).

Galvanic anode (non-polarising, constant potential; Peabody's driving-voltage design method):
    I_g = n * max(V_metal(x_g) - Phi_beds(anode) - E_a, 0) / R_a
    R_a = rho / (2 pi l) * [ln(8 l / d) - 1]        (Dwight 1936, single vertical anode)
Mg potential -1.70 V CSE and consumption 7.71 kg/(A y) from SAES-X-400 (2005) Table IV.

Rectifier voltage (SAES-X-400 5.6.5): V = I (R_bed + R_cable) + 2.0 V back EMF + |V_metal(drain)|.

Stated assumptions: uniform soil between source and pipe (resistivity taken at the source
location); one-way coupling (the pipe's own current does not distort the source field);
parallel anodes in a group do not interact (R_a / n; slightly optimistic at close spacing).
"""
from dataclasses import dataclass
import numpy as np

MG_POTENTIAL = -1.70          # V CSE, SAES-X-400 Table IV
MG_CONSUMPTION = 7.71         # kg/(A y), efficiency-corrected, SAES-X-400 Table IV
MG_UTILISATION = 0.85         # SAES-X-400 Table IV commentary
BACK_EMF = 2.0                # V, SAES-X-400 5.6.5


def point_source_potential(I, rho, dx, lateral, z_src, z_obs):
    """Soil potential at an observation point from a point current source in a half-space."""
    r1 = np.sqrt(dx ** 2 + lateral ** 2 + (z_src - z_obs) ** 2)
    r2 = np.sqrt(dx ** 2 + lateral ** 2 + (z_src + z_obs) ** 2)
    r1 = np.maximum(r1, 0.05)                       # avoid the singular point
    return I * rho / (4 * np.pi) * (1.0 / r1 + 1.0 / r2)


# ---------------------------------------------------------------------------
# two-layer soil (horizontal layers: rho1 from the surface to depth h, rho2 below)
# Image series (Sunde 1949; Tagg 1964; IEEE Std 80), k = (rho2 - rho1)/(rho2 + rho1):
#   source and observer in layer 1:
#     V = I rho1/(4 pi) sum_{n=-inf..inf} k^|n| [1/sqrt(r^2+(zo-zs+2nh)^2) + 1/sqrt(r^2+(zo+zs+2nh)^2)]
#   one point in layer 1 (depth z1), the other in layer 2 (depth z2), by reciprocity:
#     V = I rho1 (1+k)/(4 pi) sum_{n>=0} k^n [1/sqrt(r^2+(z2-z1+2nh)^2) + 1/sqrt(r^2+(z2+z1+2nh)^2)]
# Verified: potential and normal current continuous at z = h; k = 0 gives the uniform half-space.
# Stated limits: |k| clipped at 0.995 (resistivity ratio <= ~400); observers (the pipe) must lie in layer 1.
# ---------------------------------------------------------------------------
K_CLIP = 0.995


def _k(rho1, rho2):
    return float(np.clip((rho2 - rho1) / (rho2 + rho1), -K_CLIP, K_CLIP))


def _nmax(k, tol=1e-12, cap=20000):
    return int(min(cap, max(50, np.ceil(np.log(tol) / np.log(max(abs(k), 1e-12))))))


def two_layer_potential(I, rho1, rho2, h, dx, lateral, z_src, z_obs):
    """Potential at observers (layer 1, depth z_obs) from a point source at depth z_src (either layer)."""
    dx = np.atleast_1d(np.asarray(dx, dtype=float))
    r2 = dx ** 2 + lateral ** 2
    k = _k(rho1, rho2)
    if z_obs >= h:
        raise ValueError("observer must lie in the top layer (pipe burial < layer-1 thickness)")
    if z_src < h:                                         # both in layer 1
        n = np.arange(-_nmax(k), _nmax(k) + 1)
        w = k ** np.abs(n)
        a = (z_obs - z_src + 2 * n * h) ** 2
        b = (z_obs + z_src + 2 * n * h) ** 2
        S = (w[None, :] * (1 / np.sqrt(r2[:, None] + a[None, :]) + 1 / np.sqrt(r2[:, None] + b[None, :]))).sum(axis=1)
        S = np.where(r2 + (z_obs - z_src) ** 2 < 0.05 ** 2, np.nan, S)
        V = I * rho1 / (4 * np.pi) * S
    else:                                                 # source in layer 2
        n = np.arange(0, _nmax(k) + 1)
        w = k ** n
        a = (z_src - z_obs + 2 * n * h) ** 2
        b = (z_src + z_obs + 2 * n * h) ** 2
        S = (w[None, :] * (1 / np.sqrt(r2[:, None] + a[None, :]) + 1 / np.sqrt(r2[:, None] + b[None, :]))).sum(axis=1)
        V = I * rho1 * (1 + k) / (4 * np.pi) * S
    return V


def source_potential(I, rho_local, dx, lateral, z_src, z_obs, layers=None):
    """Dispatch: uniform half-space (layers None) or two-layer soil. rho_local = top-layer resistivity."""
    if not layers:
        return np.atleast_1d(point_source_potential(I, rho_local, dx, lateral, z_src, z_obs))
    return two_layer_potential(I, rho_local, layers["rho2"], layers["h"], dx, lateral, z_src, z_obs)


def wenner_apparent(a, rho1, rho2, h):
    """Wenner-array apparent resistivity over two-layer soil (spacing a), Tagg (1964)."""
    a = np.atleast_1d(np.asarray(a, dtype=float))
    k = _k(rho1, rho2)
    n = np.arange(1, _nmax(k) + 1)
    t = (2 * n[None, :] * h / a[:, None]) ** 2
    return rho1 * (1 + 4 * (k ** n[None, :] * (1 / np.sqrt(1 + t) - 1 / np.sqrt(4 + t))).sum(axis=1))


def fit_two_layer(a, rho_a, x0=None):
    """Least-squares fit of (rho1, rho2, h) to a Wenner sounding (log-residuals). Returns dict with 1-sigma."""
    from scipy.optimize import least_squares
    a, rho_a = np.asarray(a, float), np.asarray(rho_a, float)
    if x0 is None:
        x0 = [np.log(rho_a[0]), np.log(rho_a[-1]), np.log(np.median(a))]
    res = lambda p: np.log(wenner_apparent(a, np.exp(p[0]), np.exp(p[1]), np.exp(p[2]))) - np.log(rho_a)
    sol = least_squares(res, x0, xtol=1e-12, ftol=1e-12)
    J = sol.jac
    s2 = np.sum(sol.fun ** 2) / max(len(a) - 3, 1)
    cov = np.linalg.pinv(J.T @ J) * s2
    sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    return dict(rho1=float(np.exp(sol.x[0])), rho2=float(np.exp(sol.x[1])), h=float(np.exp(sol.x[2])),
                sd_log=sd.tolist(), rms_log=float(np.sqrt(np.mean(sol.fun ** 2))))


def _seg(r, z, za, zb):
    """Integral of 1/distance over a vertical segment za..zb seen from radius r, depth z."""
    return np.arcsinh((zb - z) / r) - np.arcsinh((za - z) / r)


def rod_resistance(rho1, length, diameter, z_centre, layers=None, m=60):
    """Resistance to remote earth of a vertical rod: uniform line source (analytic segments, imaged in the surface
    and, for two-layer soil, in the interface), potential averaged over the rod surface (Dwight's method).
    Two-layer: computed when the rod lies in layer 1; a rod wholly in layer 2 uses Dwight with rho2
    (local-medium approximation, stated)."""
    z1, z2 = z_centre - length / 2, z_centre + length / 2
    zo = z1 + (np.arange(m) + 0.5) / m * length
    a = diameter / 2
    if layers and z1 >= layers["h"]:
        return dwight_vertical(layers["rho2"], length, diameter)
    if layers and z2 >= layers["h"]:
        raise ValueError("rod crosses the layer interface")
    if layers:
        k, h = _k(rho1, layers["rho2"]), layers["h"]
        n = np.arange(-_nmax(k), _nmax(k) + 1)
    else:
        k, h, n = 0.0, 1.0, np.array([0])
    w = np.where(n == 0, 1.0, k ** np.abs(n.astype(float)))
    S = np.zeros(m)
    for ni, wi in zip(n, w):
        S += wi * (_seg(a, zo, z1 - 2 * ni * h, z2 - 2 * ni * h) + _seg(a, zo, -z2 - 2 * ni * h, -z1 - 2 * ni * h))
    V = rho1 / (4 * np.pi * length) * S
    return float(np.mean(V))


def dwight_vertical(rho, length, diameter):
    """Resistance to remote earth of a single vertical rod/column (Dwight 1936), ohm."""
    return rho / (2 * np.pi * length) * (np.log(8 * length / diameter) - 1.0)


@dataclass
class Bed:
    """Impressed-current anode bed attached to a drain point (same index in case.drains)."""
    lateral: float = 75.0       # m, horizontal distance from the pipe axis
    depth: float = 2.0          # m, depth of the current centre (surface bed ~2 m; deep bed 30-100 m)
    length: float = 30.0        # m, active length (for bed resistance)
    diameter: float = 0.25      # m, backfill column diameter
    R_cable: float = 0.3        # ohm, cables (assumed)


def line_source_potential(I, rho, x, x1, x2, lateral, z_src, z_obs):
    """Soil potential at observers (position x along the pipe axis, depth z_obs, lateral 0) from a current I spread
    uniformly along a straight line x1..x2 parallel to the pipe at `lateral` and depth z_src, in a uniform half-space
    (surface image). Closed form of the integral of point_source_potential:
        Phi = (I / l) rho / (4 pi) * sum_{r in (r1, r2)} [asinh((x - x1) / r) - asinh((x - x2) / r)]
    r1 = sqrt(lateral^2 + (z_src - z_obs)^2), r2 = sqrt(lateral^2 + (z_src + z_obs)^2). Added 17 Nov 2026 (C12 follow-up,
    linear anode; check: tests/test_line_source.py against a sum of point sources)."""
    x = np.asarray(x, dtype=float)
    ell = float(x2 - x1)
    r1 = max(np.hypot(lateral, z_src - z_obs), 0.05)
    r2 = np.hypot(lateral, z_src + z_obs)
    f = lambda r: np.arcsinh((x - x1) / r) - np.arcsinh((x - x2) / r)
    return I / ell * rho / (4 * np.pi) * (f(r1) + f(r2))


@dataclass
class LineBed:
    """Linear (continuous) anode attached to a drain point (same index in case.drains): the drain's current leaves the
    soil uniformly along x1..x2, parallel to the pipe at `lateral` and `depth`; it returns to the pipe at the drain.
    Uniform soil only (resistivity taken at the drain); header-cable voltage drop neglected (Peabody: check in design).
    Added 17 Nov 2026 for the C12 follow-up (design note sec. 21.3)."""
    x1: float = 0.0
    x2: float = 1000.0
    lateral: float = 2.0
    depth: float = 1.5
    # optional core (header) drop (17 Nov 2026, design note sec. 21.5): with r_core set, the current leaves unevenly,
    # attenuating from the feed like a leaky conductor: density ~ cosh(a (l_s - d)) / cosh(a l_s) on each side,
    # a = sqrt(r_core / r_leak), r_leak = R_h * length, R_h from MIL-HDBK-1004/10 eq. (10) (Dwight, horizontal anode).
    r_core: float = None        # ohm/m, e.g. 1.3e-3 for a #6 AWG copper core (AnodeFlex 1500, ~13 mm2)
    d_backfill: float = 0.10    # m, backfill column diameter (not given by the data sheets; run as a range)
    x_feed: float = None        # m, feed position (default: middle)
    n_sub: int = 200            # uniform sub-segments used to build the uneven line field
    # image across a symmetry plane (17 Nov 2026): the field of this bed uses the current of drain `mirror_of` and its own
    # drain carries 0 A, so the image adds soil field near the plane but no current to the modelled pipe. Used where a
    # half-model ends at a symmetry plane (station, or midway between stations) and the real anode continues through it.
    mirror_of: int = None


def horizontal_anode_resistance(rho, length, depth, diameter):
    """MIL-HDBK-1004/10 eq. (10) (Dwight), single horizontal anode, SI form:
    R_h = rho / (2 pi L) [ln((4L + 4 sqrt(s^2 + L^2)) / d) + s / L - sqrt(s^2 + L^2) / L - 1], s = 2 x depth."""
    L, s = float(length), 2.0 * float(depth)
    q = np.sqrt(s ** 2 + L ** 2)
    return rho / (2 * np.pi * L) * (np.log((4 * L + 4 * q) / diameter) + s / L - q / L - 1.0)


def line_bed_weights(bed, rho):
    """(sub-segment edges, current fractions) of a LineBed in soil of resistivity rho."""
    edges = np.linspace(bed.x1, bed.x2, bed.n_sub + 1)
    xc = 0.5 * (edges[1:] + edges[:-1])
    if bed.r_core is None:
        return edges, np.full(bed.n_sub, 1.0 / bed.n_sub)
    L = bed.x2 - bed.x1
    xf = 0.5 * (bed.x1 + bed.x2) if bed.x_feed is None else bed.x_feed
    r_leak = horizontal_anode_resistance(rho, L, bed.depth, bed.d_backfill) * L
    a = np.sqrt(bed.r_core / r_leak)
    ls = np.where(xc < xf, xf - bed.x1, bed.x2 - xf)
    d = np.abs(xc - xf)
    w = np.cosh(a * (ls - d)) / np.cosh(a * ls)
    return edges, w / w.sum()


@dataclass
class GalvanicGroup:
    x: float                    # m, connection point on the pipe
    n: int = 1                  # number of anodes in the group (treated as parallel, non-interacting)
    E_a: float = MG_POTENTIAL
    lateral: float = 3.0        # m from the pipe axis
    depth: float = 1.5          # m
    length: float = 0.76        # m, packaged anode + backfill column (assumed, typical 17 lb Mg)
    diameter: float = 0.20      # m
    mass: float = 7.7           # kg per anode (17 lb)
    spacing: float = 5.0        # m between anodes of the group, laid parallel to the pipe (assumed)

    def positions(self):
        return self.x + (np.arange(self.n) - (self.n - 1) / 2.0) * self.spacing

    def field_per_amp(self, rho, xx, z_obs, layers=None):
        """Soil potential along the pipe per ampere of group current (current shared equally)."""
        return sum(source_potential(1.0 / self.n, rho, xx - xa, self.lateral, self.depth, z_obs, layers)
                   for xa in self.positions())

    def resistance(self, rho):
        return dwight_vertical(rho, self.length, self.diameter) / self.n

    def life_years(self, I):
        """Design life from consumption (SAES Table IV): n * m * u / (C * I)."""
        I = max(I, 1e-12)
        return self.n * self.mass * MG_UTILISATION / (MG_CONSUMPTION * I)


@dataclass
class Defect:
    """A discrete coating defect (e.g. from a DCVG/ACVG survey) treated as a bare-steel disc.
    Its current obeys the same kinetics as the smeared holidays, through its own Newman spreading
    resistance R = rho/(2 d); its soil field (a point sink on the pipe surface) acts on the pipe and
    on other defects nearby. Its own field is already inside R, so it is excluded at its own node."""
    x: float                    # m along the line
    d: float = 0.05             # m, equivalent circular diameter of the exposed steel
    label: str = ""

    @property
    def area(self):
        return np.pi * self.d ** 2 / 4.0


def softplus(z, w=1e-3):
    """Smooth max(z, 0) with width w (keeps Newton's Jacobian continuous)."""
    zz = np.asarray(z, dtype=float) / w
    val = w * (np.maximum(zz, 0.0) + np.log1p(np.exp(-np.abs(zz))))   # overflow-safe, exact for large z
    return val, 0.5 * (1.0 + np.tanh(0.5 * zz))


def rectifier_voltage(result, bed, drain_index=0):
    case = result.case
    xd, I = case.drains[drain_index]
    rho = float(case.field_at("rho_soil", np.array([xd]))[0])
    layers = getattr(case, "layers", None)
    R_bed = rod_resistance(rho, bed.length, bed.diameter, max(bed.depth, bed.length / 2), layers) if layers \
        else dwight_vertical(rho, bed.length, bed.diameter)
    k = int(np.argmin(np.abs(result.x - xd)))
    V_metal = float(result.V_metal[k])
    return dict(V=I * (R_bed + bed.R_cable) + BACK_EMF + abs(V_metal), R_bed=R_bed,
                I=I, V_metal_drain=V_metal)
