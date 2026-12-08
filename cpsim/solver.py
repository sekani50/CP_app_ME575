"""
1-D transmission-line model (TLM) of a cathodically protected pipeline.

Unknown: V(x) = pipe-to-remote-earth (ON) potential, V vs CSE.
Axial steel current I(x), positive when flowing toward x = 0 (toward the drain).

    dV/dx = r' I                       (Ohm's law in the steel wall)
    dI/dx = -i'(V)                     (current picked up from soil per metre)

    i'(V) = pi D [ f * j_h(E) + (1 - f) * (E_corr - V) / r_c ]     (nonlinear mode)
    i'(V) = (E_ref - V) / R_L'                                      (linear mode, verification)

Boundary/source conditions: no current at the ends (insulating joints); every drain point
(rectifier connection) removes current S from the steel.

Discretisation: cell-vertex finite volume on an arbitrary (non-uniform) grid. For node k
    R_k = I_{k+1/2} - I_{k-1/2} + i'(V_k) dx_k - S_k = 0,     I_{k+1/2} = (V_{k+1}-V_k)/(r' h_{k+1/2})
with I_{-1/2} = I_{N+1/2} = 0. Solved by damped Newton-Raphson; the Jacobian is tridiagonal,
so each step is a banded solve (O(N)).
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.integrate import solve_bvp

from . import kinetics as kin
from . import sources as src
from .params import SHE_TO_CSE


# ---------------------------------------------------------------------------
# grid
# ---------------------------------------------------------------------------
def make_grid(L, n=2001, drains=(), refine=True, h_min=0.5):
    """Uniform grid, optionally with geometric clustering toward drain points.
    Drain locations are always grid nodes."""
    x = np.linspace(0.0, L, n)
    pts = [x]
    if refine:
        for xd, _ in drains:
            # geometric spacing h_min, 1.2 h_min, ... out to ~ 5% of L on each side
            s, h, acc = [], h_min, 0.0
            while acc < 0.05 * L:
                acc += h
                s.append(acc)
                h *= 1.2
            s = np.array(s)
            pts.append(np.clip(xd + s, 0, L))
            pts.append(np.clip(xd - s, 0, L))
    pts.append(np.array([xd for xd, _ in drains], dtype=float))
    x = np.unique(np.round(np.concatenate(pts), 9))
    return x


def _cluster(xc, L, h_min=0.5, reach=150.0):
    s, h, acc = [], h_min, 0.0
    while acc < reach:
        acc += h
        s.append(acc)
        h *= 1.15
    s = np.array(s)
    # the centre is clipped too (fix 17 Nov 2026): an image anode beyond the pipe ends put its end point outside [0, L]
    # and the mesh, and so the modelled pipe, grew to -20 ... 40 km (diag_c12c_images_window_part2.log)
    return [np.clip(xc + s, 0, L), np.clip(xc - s, 0, L), np.clip(np.array([xc]), 0, L)]


def refine_for_sources(case, x):
    """Add geometric clusters (0.5 m minimum spacing) around galvanic anodes and around drains
    whose bed is close enough to put a localised soil field on the pipe."""
    pts = [np.asarray(x, dtype=float)]
    for g in case.galvanic:
        for xa in g.positions():
            pts += _cluster(float(xa), case.L)
    for df in getattr(case, "defects", []):
        pts += _cluster(float(df.x), case.L, h_min=0.05, reach=25.0)
    if case.beds:
        for (xd, _), bed in zip(case.drains, case.beds):
            if isinstance(bed, src.LineBed):      # refine at the ends of a linear anode, where its field changes
                for xe in (bed.x1, bed.x2):
                    pts += _cluster(float(xe), case.L, h_min=0.5, reach=10 * max(bed.lateral, 1.0))
                continue
            if bed is not None and np.hypot(bed.lateral, bed.depth) < 2000:
                pts += _cluster(xd, case.L, h_min=max(0.5, 0.05 * np.hypot(bed.lateral, bed.depth)),
                                reach=10 * np.hypot(bed.lateral, bed.depth))
    if len(pts) == 1:
        return pts[0]
    return _merge_close(np.unique(np.round(np.concatenate(pts), 9)), 0.025)


def _merge_close(x, tol):
    """Drop nodes closer than tol to the previous kept node (near-coincident nodes create huge face
    conductances and a round-off floor in the residual). End points are kept."""
    keep = [x[0]]
    for v in x[1:-1]:
        if v - keep[-1] >= tol:
            keep.append(v)
    if x[-1] - keep[-1] < tol and len(keep) > 1:
        keep[-1] = x[-1]
    else:
        keep.append(x[-1])
    return np.array(keep)


@dataclass
class Result:
    x: np.ndarray            # node positions, m
    V_on: np.ndarray         # ON potential (pipe to remote earth), V CSE
    E_off: np.ndarray        # IR-free (polarized) holiday potential, V CSE
    i_line: np.ndarray       # current picked up per metre, A/m (cathodic +)
    j_hol: np.ndarray        # holiday current density, A/m^2
    j_coat: np.ndarray       # coating current density, A/m^2
    I_face: np.ndarray       # axial current at cell faces, A (toward x=0 positive)
    x_face: np.ndarray
    E_corr: float
    total_drain: float
    total_pickup: float
    iterations: int
    residual: float
    case: object = None
    V_metal: np.ndarray = None   # steel potential vs remote earth (= V_on when sources are remote)
    defects: dict = None         # per-defect results: x, d, I (A, pickup), psi, E_off, j (A/m2)
    Phi: np.ndarray = None       # soil potential at the pipe from anode beds + galvanic anodes, V
    I_galv: list = None          # current from each galvanic anode group, A

    @property
    def converged(self):
        return bool(np.isfinite(self.residual) and self.residual < 1e-6)

    @property
    def conservation_error(self):
        return abs(self.total_pickup - self.total_drain) / max(abs(self.total_drain), 1e-30)


# ---------------------------------------------------------------------------
# kinetics varying along the line (soil route): j_lim / i0_H2 may be callables of x
# ---------------------------------------------------------------------------
KIN_VARYING = ("j_lim", "i0_H2", "beta_H2", "pH_s", "E_corr_t")


class _NodeKin:
    """Kinetic parameters at a set of nodes (arrays), with the same attribute names as Case."""
    def __init__(self, case, x):
        for k in ("E_corr_t", "beta_a", "j_lim", "pH_s", "i0_O2", "beta_O2", "i0_H2", "beta_H2"):
            setattr(self, k, case.field_at(k, x) if k in KIN_VARYING else getattr(case, k))
        # Nernst at the node's interfacial pH (same formulas as Case.E_O2 / Case.E_H2)
        self.E_O2 = 1.229 - 0.0592 * self.pH_s - SHE_TO_CSE
        self.E_H2 = -0.0592 * self.pH_s - SHE_TO_CSE

    def take(self, idx):
        o = object.__new__(_NodeKin)
        o.__dict__.update({k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()})
        return o


def kinetics_vary(case):
    return any(callable(getattr(case, k)) for k in KIN_VARYING)


def node_free_corrosion(nk):
    """E_corr at every node; computed once per distinct (j_lim, i0_H2, beta_H2, pH_s) set."""
    J, H, B, P, C = np.broadcast_arrays(nk.j_lim, nk.i0_H2, nk.beta_H2, nk.pH_s, nk.E_corr_t)
    out = np.empty(J.shape)
    cache = {}
    for i, key in enumerate(zip(J.ravel(), H.ravel(), B.ravel(), P.ravel(), C.ravel())):
        if key not in cache:
            one = nk.take(i)
            one.j_lim, one.i0_H2, one.beta_H2, one.pH_s, one.E_corr_t = (float(v) for v in key)
            one.E_O2 = 1.229 - 0.0592 * one.pH_s - SHE_TO_CSE
            one.E_H2 = -0.0592 * one.pH_s - SHE_TO_CSE
            cache[key] = kin.free_corrosion_potential(one)
        out.ravel()[i] = cache[key]
    return out


# ---------------------------------------------------------------------------
# leakage law
# ---------------------------------------------------------------------------
def _setup_fields(case, x):
    f = case.field_at("f_hol", x)
    r_c = case.field_at("r_c", x)
    rho = case.field_at("rho_soil", x)
    d = case.field_at("d_hol", x)
    return dict(f=f, r_c=r_c, rho=rho, r_s=kin.spreading_r(d, rho))


def leakage(V, case, F, E_corr, kc=None):
    """Return i'(V) [A/m], d i'/dV [A/(m V)], E_off, j_hol, j_coat."""
    if case.mode == "linear":
        il = (case.E_ref_lin - V) / case.R_L_lin
        return il, np.full_like(V, -1.0 / case.R_L_lin), V.copy(), np.zeros_like(V), np.zeros_like(V)
    piD = np.pi * case.D
    f, r_c, r_s = F["f"], F["r_c"], F["r_s"]
    kc = case if kc is None else kc
    jc = (E_corr - V) / r_c
    if np.any(f > 0):
        E, jh, dEdV = kin.solve_holiday(V, r_s, kc, E_corr=E_corr)
        dj, = (kin.j_bare(E, kc)[1],)
        djh_dV = dj * dEdV
    else:
        E, jh, djh_dV = V.copy(), np.zeros_like(V), np.zeros_like(V)
    il = piD * (f * jh + (1 - f) * jc)
    dil = piD * (f * djh_dV - (1 - f) / r_c)
    E_off = np.where(f > 0, E, V)
    return il, dil, E_off, jh, jc


# ---------------------------------------------------------------------------
# external source fields
# ---------------------------------------------------------------------------
def bed_field(case, x):
    """Soil potential along the pipe from the impressed-current anode beds (0 if remote)."""
    phi = np.zeros_like(np.asarray(x, dtype=float))
    if not case.beds:
        return phi
    for (xd, I), bed in zip(case.drains, case.beds):
        if bed is None:
            continue
        rho = float(case.field_at("rho_soil", np.array([xd]))[0])
        if isinstance(bed, src.LineBed):          # linear anode (17 Nov 2026): uniform line source, uniform soil only
            if getattr(case, "layers", None) is not None:
                raise ValueError("LineBed supports uniform soil only")
            if bed.mirror_of is not None:         # image across a symmetry plane: field only, current of its partner
                I = case.drains[bed.mirror_of][1]
            edges, wts = src.line_bed_weights(bed, rho)
            if bed.r_core is None:
                phi = phi + src.line_source_potential(I, rho, x, bed.x1, bed.x2, bed.lateral, bed.depth, case.burial)
            else:                                 # uneven leakage (core drop): sum of uniform sub-segments
                for a_, b_, wk in zip(edges[:-1], edges[1:], wts):
                    phi = phi + src.line_source_potential(I * wk, rho, x, a_, b_, bed.lateral, bed.depth, case.burial)
            continue
        phi = phi + src.source_potential(I, rho, x - xd, bed.lateral, bed.depth, case.burial, getattr(case, "layers", None))
    return phi


def _galvanic_setup(case, x):
    out = []
    for g in case.galvanic:
        rho = float(case.field_at("rho_soil", np.array([g.x]))[0])
        out.append(dict(k=int(np.argmin(np.abs(x - g.x))), R=g.resistance(rho), E_a=g.E_a,
                        G=g.field_per_amp(rho, x, case.burial, getattr(case, "layers", None))))
    return out


def _defect_setup(case, x):
    out = []
    for df in getattr(case, "defects", []):
        rho = float(case.field_at("rho_soil", np.array([df.x]))[0])
        out.append(dict(k=int(np.argmin(np.abs(x - df.x))), A=df.area, r_s=float(kin.spreading_r(df.d, rho)),
                        # defect fields act over metres: local (top-layer) resistivity, uniform-soil Green's function
                        G=src.point_source_potential(1.0, rho, x - df.x, 0.5 * case.D, case.burial, case.burial)))
    return out


# ---------------------------------------------------------------------------
# Newton solver
# ---------------------------------------------------------------------------
def solve(case, x=None, n=2001, tol=1e-9, maxit=200, V0=None, verbose=False):
    """V below is the steel (metal) potential vs remote earth; the interface sees
    psi = V - Phi, where Phi is the soil potential imposed by anode beds and galvanic anodes.
    With remote sources (Phi = 0) this is exactly the classical TLM. The reported V_on is psi
    (what a surface reference electrode above the pipe measures)."""
    if x is None:
        x = make_grid(case.L, n, case.drains)
    x = refine_for_sources(case, np.asarray(x, dtype=float))
    N = len(x)
    h = np.diff(x)                                   # face spacings
    dx = np.zeros(N)                                 # control-volume widths
    dx[:-1] += 0.5 * h
    dx[1:] += 0.5 * h
    rp = case.r_axial
    cond = 1.0 / (rp * h)                            # face conductances, S

    S = np.zeros(N)
    for xd, Id in case.drains:
        k = int(np.argmin(np.abs(x - xd)))
        S[k] += Id
    S_tot = S.sum()

    F = _setup_fields(case, x)
    varying = case.mode != "linear" and kinetics_vary(case)
    if varying:
        KC = _NodeKin(case, x)
        E_corr = node_free_corrosion(KC)
    else:
        KC = case
        E_corr = case.E_ref_lin if case.mode == "linear" else kin.free_corrosion_potential(case)
    Phi_b = bed_field(case, x)
    gal = _galvanic_setup(case, x)
    dfs = _defect_setup(case, x)
    mg, md = len(gal), len(dfs)
    m = mg + md
    # point currents q (unknowns): galvanic groups (current leaving the pipe, soil field +) then
    # defects (current picked up, soil field -)
    kk = np.array([g["k"] for g in gal] + [d["k"] for d in dfs], dtype=int)
    sgn = np.r_[np.ones(mg), -np.ones(md)]
    Gs = (np.array([g["G"] for g in gal] + [d["G"] for d in dfs]).T * sgn) if m else np.zeros((N, 0))
    A_d = np.array([d["A"] for d in dfs])
    rs_d = np.array([d["r_s"] for d in dfs])
    kd = kk[mg:]
    KCd = KC.take(kd) if varying else case
    Ecd = E_corr[kd] if varying else E_corr
    Gd = Gs[kd, :].copy() if md else np.zeros((0, m))       # field at each defect from every point source
    if md:
        Gd[np.arange(md), mg + np.arange(md)] = 0.0         # own field is inside the spreading resistance

    def point_eqs(V, q):
        Fp, dFdV, dFdq = np.zeros(m), np.zeros(m), np.eye(m)
        for j, g in enumerate(gal):
            sp, sig = src.softplus(V[g["k"]] - Phi_b[g["k"]] - g["E_a"])
            Fp[j], dFdV[j] = q[j] - sp / g["R"], -sig / g["R"]
        dd = None
        if md:
            psi = V[kd] - Phi_b[kd] - Gd @ q
            Ed, jd, dEdV = kin.solve_holiday(psi, rs_d, KCd, E_corr=Ecd)
            djd = kin.j_bare(Ed, KCd)[1] * dEdV            # d j / d psi
            Fp[mg:] = q[mg:] - A_d * jd
            dFdV[mg:] = -A_d * djd
            dFdq[mg:, :] += (A_d * djd)[:, None] * Gd
            dd = dict(psi=psi, E_off=Ed, j=jd)
        return Fp, dFdV, dFdq, dd

    def residual(V, q):
        Phi = Phi_b + Gs @ q
        il, dil, E, jh, jc = leakage(V - Phi, case, F, E_corr, KC)
        Iface = cond * np.diff(V)
        R = il * dx - S
        R[:-1] += Iface
        R[1:] -= Iface
        np.add.at(R, kk, -sgn * q)
        Fp, dFdV, dFdq, dd = point_eqs(V, q)
        return dict(R=R, il=il, dil=dil, E=E, jh=jh, jc=jc, Iface=Iface, Phi=Phi,
                    Fp=Fp, dFdV=dFdV, dFdq=dFdq, dd=dd)

    # initial guess: uniform pipe-to-soil potential that balances the rectifier current (0-D)
    if V0 is None:
        Ecs = float(np.mean(E_corr))                     # scalar for the bracket (E_corr may vary by node)

        def bal(v):
            il = leakage(np.full(N, v), case, F, E_corr, KC)[0]
            return np.sum(il * dx) - S_tot
        v0 = Ecs
        if S_tot > 0:
            lo = Ecs - 300.0
            while bal(lo) < 0 and lo > Ecs - 1e7:      # expand for extreme current / coating cases
                lo = Ecs - 10.0 * (Ecs - lo)
            try:
                v0 = brentq(bal, lo, Ecs + 0.5, xtol=1e-10)
            except ValueError:
                v0 = Ecs - 0.3
        V = np.full(N, v0) + Phi_b
    else:
        V = np.array(V0, dtype=float)
    q = np.zeros(m)
    if m:
        q = q - point_eqs(V, q)[0]                       # uncoupled point currents at the initial V

    st = residual(V, q)

    def norm(st):
        return np.sqrt(np.sum(st["R"] ** 2) + np.sum(st["Fp"] ** 2))

    for it in range(1, maxit + 1):
        scale = max(abs(S_tot) + float(np.sum(np.abs(q))), 1e-12)
        ab = np.zeros((3, N))
        ab[1] = st["dil"] * dx
        ab[1, :-1] -= cond
        ab[1, 1:] -= cond
        ab[0, 1:] = cond                              # super-diagonal
        ab[2, :-1] = cond                             # sub-diagonal
        if m:
            # [B C; Rr D] [dV; dq] = -[R; F]  solved by Schur complement on the small point block
            C = -(st["dil"] * dx)[:, None] * Gs
            C[kk, np.arange(m)] -= sgn
            sol = solve_banded((1, 1), ab, np.column_stack([-st["R"], C]))
            y0, Z = sol[:, 0], sol[:, 1:]
            Sc = st["dFdq"] - st["dFdV"][:, None] * Z[kk, :]
            dq = np.linalg.solve(Sc, -st["Fp"] - st["dFdV"] * y0[kk])
            dV = y0 - Z @ dq
        else:
            dV, dq = solve_banded((1, 1), ab, -st["R"]), np.zeros(0)
        mx = np.max(np.abs(dV))
        cap = max(0.3, 0.5 * np.max(np.abs(V - st["Phi"] - E_corr)))   # relative cap
        if mx > cap:
            dV *= cap / mx
            dq *= cap / mx
        r0 = norm(st)
        lam = 1.0
        while True:
            Vn, qn = V + lam * dV, q + lam * dq
            stn = residual(Vn, qn)
            if norm(stn) < r0 * (1 - 1e-4 * lam) or lam < 1e-4:
                break
            lam *= 0.5
        V, q, st = Vn, qn, stn
        step = np.max(np.abs(lam * dV))
        res = max(np.max(np.abs(st["R"])), np.max(np.abs(st["Fp"])) if m else 0.0) / scale
        if verbose:
            print(it, res, step)
        if (res < tol and step < 1e-9) or step < 1e-13:
            break
    it_total = it

    Ig, Id = q[:mg], q[mg:]
    scale = max(abs(S_tot) + float(np.sum(np.abs(q))), 1e-12)
    res = max(np.max(np.abs(st["R"])), np.max(np.abs(st["Fp"])) if m else 0.0) / scale
    dres = None
    if md:
        dres = dict(x=np.array([d.x for d in case.defects]), d=np.array([d.d for d in case.defects]),
                    I=Id.copy(), psi=st["dd"]["psi"], E_off=st["dd"]["E_off"], j=st["dd"]["j"],
                    V_on=(V - st["Phi"])[kd], rho=np.array([float(case.field_at("rho_soil", np.array([d.x]))[0])
                                                             for d in case.defects]))
    return Result(x=x, V_on=V - st["Phi"], E_off=st["E"], i_line=st["il"], j_hol=st["jh"], j_coat=st["jc"],
                  I_face=st["Iface"], x_face=0.5 * (x[1:] + x[:-1]),
                  E_corr=E_corr if not varying else float(np.mean(E_corr)),
                  total_drain=S_tot + float(np.sum(Ig)), total_pickup=float(np.sum(st["il"] * dx) + np.sum(Id)),
                  iterations=it_total, residual=float(res), case=case,
                  V_metal=V, Phi=st["Phi"], I_galv=[float(i) for i in Ig], defects=dres)


# ---------------------------------------------------------------------------
# Independent cross-check: SciPy collocation BVP solver (single drain at x = 0)
# ---------------------------------------------------------------------------
def solve_bvp_check(case, n=400, tol=1e-6):
    assert len(case.drains) == 1 and case.drains[0][0] == 0.0, "cross-check supports one drain at x=0"
    I0 = case.drains[0][1]
    rp = case.r_axial
    E_corr = case.E_ref_lin if case.mode == "linear" else kin.free_corrosion_potential(case)

    def fun(xx, y):
        F = _setup_fields(case, xx)
        il = leakage(y[0], case, F, E_corr)[0]
        return np.vstack([rp * y[1], -il])

    def bc(ya, yb):
        return np.array([ya[1] - I0, yb[1]])

    xx = np.linspace(0, case.L, n)
    guess = solve(case, x=xx)
    y0 = np.vstack([guess.V_on + 0.02, np.interp(xx, guess.x_face, guess.I_face)])
    sol = solve_bvp(fun, bc, xx, y0, tol=tol, max_nodes=200000)
    return sol
