"""
Parameter register for the CP transmission-line model.

Every parameter carries: value, units, plausible range, a source tag, and a citation.
Source tags:
    "standard"    - taken from a standard (SAES-X-400, ISO 15589-1 via secondary sources)
    "literature"  - taken from a published paper / textbook
    "derived"     - computed by us from cited values (calculation shown in note)
    "calibrated"  - to be fixed by the calibration step (value here is a starting guess)
    "assumed"     - engineering assumption, stated in the report, tested in sensitivity runs
    "scenario"    - case-specific input (pipe geometry, soil survey, rectifier setting)

All potentials are in volts vs saturated Cu/CuSO4 (CSE).
Current density sign convention: cathodic current INTO the steel is POSITIVE.
"""
from dataclasses import dataclass, field, replace
from typing import Optional, Tuple
import os
import numpy as np


@dataclass(frozen=True)
class P:
    value: float
    units: str
    tag: str
    source: str
    range: Optional[Tuple[float, float]] = None
    note: str = ""


# ---------------------------------------------------------------------------
# Kinetic ensembles (docs/coating_model_design.md sec. 24, 24.9). Two named calibrations of the bare-steel kinetics:
#   K1: targets T1-T3 (cpsim.calibrate.run(200000, seed=1)); 50 sets. The values are those of every study up to K2
#       Stage A (run log 1-80). Kept so that each recorded result can be reproduced: CPSIM_KINETICS=K1.
#   K2: targets T1-T5 (adds T4, Noor et al. 2023 free-corrosion rate, and T5, Brenna et al. 2017 hydrogen at -1.321 V;
#       cpsim.calibrate.run(200000, seed=1, use_T4=True, use_T5=True), widened hydrogen priors PRIORS_T5); 1,452 accepted,
#       200 sets. Representative = Calibration.representative(), the accepted set closest to the accepted medians.
#       Default since K2 Stage B (Ade, 29 Nov 2026).
# The active one is chosen once, at import, by the environment variable CPSIM_KINETICS (K1 or K2; unset = K2).
# ---------------------------------------------------------------------------
KINETICS = {
    "K1": dict(E_corr_t=-0.682, beta_a=0.1047, j_lim=0.00401, pH_s=8.46, i0_O2=1.88e-06, beta_O2=0.164, i0_H2=0.01124, beta_H2=0.289),
    "K2": dict(E_corr_t=-0.6870636322314414, beta_a=0.10467262746311015, j_lim=0.009729652314439688, pH_s=8.897004855446333,
               i0_O2=4.734899936206336e-07, beta_O2=0.1383496295483866, i0_H2=0.0037555018379662438, beta_H2=0.13900747756113574),
}
KINETICS_LABEL = {
    "K1": "K1: kinetics calibrated to targets T1-T3, 50 sets (the kinetics of the recorded studies up to 29 Nov 2026)",
    "K2": "K2: kinetics calibrated to targets T1-T5 (adds the measured free-corrosion rate and hydrogen current), 200 sets",
}
DEFAULT_KINETICS = "K2"
ACTIVE = os.environ.get("CPSIM_KINETICS", "").strip() or DEFAULT_KINETICS
if ACTIVE not in KINETICS:
    raise ValueError(f"CPSIM_KINETICS must be K1 or K2, not {ACTIVE!r}")
_KIN = KINETICS[ACTIVE]
_K2_NOTE = " K2: representative of the T1-T5 calibration (sec. 24.9)." if ACTIVE == "K2" else ""
_H2_RANGE = dict(i0_H2=(1e-5, 0.05), beta_H2=(0.10, 0.33)) if ACTIVE == "K2" else dict(i0_H2=(0.004, 0.05), beta_H2=(0.24, 0.33))

# ---------------------------------------------------------------------------
# REGISTER (defaults). Edit here, never inside the solver.
# Kinetic defaults = representative member of the active calibrated ensemble (above): the accepted set closest to the
# accepted medians. The 'range' given for kinetic entries is the literature prior that was sampled.
# ---------------------------------------------------------------------------
REGISTER = {
    # --- pipe (scenario: Al-Hazzaa & Al-Abdullatif 2010 example line) -------------
    "D":          P(0.273, "m", "scenario", "Al-Hazzaa & Al-Abdullatif (2010) example pipe"),
    "t":          P(0.00635, "m", "scenario", "Al-Hazzaa & Al-Abdullatif (2010) example pipe"),
    "L":          P(7500.0, "m", "scenario", "Al-Hazzaa & Al-Abdullatif (2010) example line length"),
    "rho_steel":  P(1.7e-7, "ohm m", "literature", "Typical carbon steel; Peabody (2001)",
                    (1.6e-7, 2.0e-7), "Handoff PDF value was garbled; confirm from course notes"),

    # --- soil ------------------------------------------------------------------------
    "rho_soil":   P(20.0, "ohm m", "scenario", "50 mS/m example soil (Al-Hazzaa 2010)",
                    (0.7, 1000.0),
                    "Jeddah extracts 0.71-39.5 ohm m (Noor et al. 2023, Table 2) are lower bounds"),

    # --- coating ---------------------------------------------------------------------
    "r_c":        P(1.0e4, "ohm m^2", "assumed", "Fingas (2024) field range <1e2 to >1e6; "
                    "Kennelley et al. (1993) new FBE fit ~5e4; aged/degraded <5e3 (PNGRB/GAIL)",
                    (1.0e3, 1.0e6), "Base case = aged coating"),
    "f_hol":      P(1.0e-3, "-", "assumed", "Holiday (bare) area fraction",
                    (0.0, 0.05)),
    "d_hol":      P(0.05, "m", "assumed", "Representative holiday diameter", (0.005, 0.3)),

    # --- bare-steel kinetics (holidays) -----------------------------------------------
    # Anodic (iron) term written in measurable form: j_Fe = j_lim * 10^((E - E_corr_t)/beta_a)
    # so that the free-corrosion potential lands near E_corr_t under cathodic (O2) control.
    "E_corr_t":   P(_KIN["E_corr_t"], "V CSE", "calibrated",
                    "Noor et al. (2023) OCP -502..-613 mV Ag/AgCl -> approx -0.62..-0.73 V CSE",
                    (-0.73, -0.62)),
    "beta_a":     P(_KIN["beta_a"], "V/dec", "calibrated", "Noor et al. (2023) Table 5: 57-157 mV/dec on X36 in Jeddah soil solutions",
                    (0.05, 0.16)),
    "j_lim":      P(_KIN["j_lim"], "A/m^2", "calibrated",
                    "Bare-steel demand 4.3-16.1 mA/m2 (MP design table); SAES-X-400 Table I 20 mA/m2; "
                    "Kennelley (1993) fit implies 1-6.5 mA/m2 for scale-covered steel",
                    (0.001, 0.030), "Riemer & Orazem (2005): must be determined per location"),
    "pH_s":       P(_KIN["pH_s"], "-", "calibrated",
                    "Interfacial pH at the steel. Bulk Jeddah extracts pH 5.7-7.9 (Noor et al. 2023); "
                    "cathodic reactions alkalinise the surface under CP (Politecnico di Milano 2017, 'Effect of intermittent cathodic protection on potential and corrosion rate of carbon steel in soil simulating solution')",
                    (7.0, 10.0), "Sets E_O2 and E_H2 by Nernst: E = E0 - 0.059 pH - 0.316 (SHE->CSE)"),
    "i0_O2":      P(_KIN["i0_O2"], "A/m^2", "calibrated", "van Ede & Angst (2023): 1e-8..5e-4 on carbon steel",
                    (1e-8, 5e-4), "Insensitive at CP potentials (O2 on diffusion plateau)"),
    "beta_O2":    P(_KIN["beta_O2"], "V/dec", "calibrated", "van Ede & Angst (2023): ~0.06 to >0.20",
                    (0.06, 0.25)),
    "i0_H2":      P(_KIN["i0_H2"], "A/m^2", "calibrated", "van Ede & Angst (2023) carbon steel 0.004-0.05; "
                    "K2 prior widened to Brenna et al. (2017)" + _K2_NOTE, _H2_RANGE["i0_H2"]),
    "beta_H2":    P(_KIN["beta_H2"], "V/dec", "calibrated", "van Ede & Angst (2023) carbon steel 0.24-0.33; "
                    "K2 prior 0.10-0.33 (Brenna et al. 2017: 0.12)" + _K2_NOTE, _H2_RANGE["beta_H2"]),

    # --- protection criteria ---------------------------------------------------------
    "ARAMCO_ON_MIN":  P(-1.2, "V CSE", "standard", "SAES-X-400 (2005) 5.5: pipelines ON between -1.2 and -3.0 V"),
    "ARAMCO_ON_MAX":  P(-3.0, "V CSE", "standard", "SAES-X-400 (2005) 5.5"),
    "ISO_EP":         P(-0.85, "V CSE", "standard", "ISO 15589-1:2015 IR-free protection potential (aerated soil)"),
    "ISO_EP_SRB":     P(-0.95, "V CSE", "standard", "ISO 15589-1 / NACE SP0169 anaerobic or SRB soils"),
    "ISO_EL":         P(-1.20, "V CSE", "standard", "ISO 15589-1 limiting critical potential (coating disbondment / H)"),

    # --- sources (anode beds, galvanic anodes) -----------------------------------------
    "MG_POTENTIAL":   P(-1.70, "V CSE", "standard", "SAES-X-400 (2005) Table IV, magnesium"),
    "MG_CONSUMPTION": P(7.71, "kg/(A y)", "standard", "SAES-X-400 (2005) Table IV (efficiency-corrected)"),
    "MG_UTILISATION": P(0.85, "-", "standard", "SAES-X-400 (2005) Table IV commentary (designer's discretion)"),
    "DESIGN_LIFE":    P(20.0, "y", "standard", "SAES-X-400 (2005) 5.3.1-5.3.2 minimum design life"),
    "TABLE_V_BASIS":  P(3.0, "V", "standard", "SAES-X-400 (2005) 5.6.3 note 1: structure theoretical potential <= 3 V at 3000 ohm cm; "
                        "35 A->35 m, 50->75, 100->150, 150->225 m (rated output)"),
    "BACK_EMF":       P(2.0, "V", "standard", "SAES-X-400 (2005) 5.6.5 rectifier circuit back EMF"),
    "MG_ANODE":       P(7.7, "kg", "assumed", "17 lb packaged Mg anode, 0.76 m x 0.20 m backfill column, 5 m spacing, 3 m from pipe"),
    "CABLE_R":        P(5.3e-4, "ohm/m", "assumed", "35 mm2 Cu header cable (~0.52 ohm/km) for the bed-distance trade-off"),

    # --- residual corrosion definition ------------------------------------------------
    "CR_PROTECTED":   P(10.0, "um/y", "standard", "ISO 15589-1:2015 protection = corrosion < 10 um/y"),
}

FARADAY = 96485.33212
SHE_TO_CSE = 0.316          # V: E(CSE) = E(SHE) - 0.316
# 1 A/m2 of Fe -> Fe2+ = M/(nF rho) = 55.845e-3/(2*96485*7870) m/s
UM_PER_YEAR_PER_A_M2 = 55.845e-3 / (2 * FARADAY * 7870.0) * 3.15576e7 * 1e6  # ~1160 um/y


# ---------------------------------------------------------------------------
# Criterion switch (decided by Ade 2026-11-13):
#   "fixed"  - main result: IR-free -0.85 V protection, -1.15 V over-protection, whatever the soil
#   "soil"   - soil-effect study only: ISO 15589-1 soil-dependent protection potential computed by
#              cpsim.soil.Soil.iso_criterion (aeration, resistivity, SRB, temperature); same -1.15 V limit
#   "legacy" - behaviour of all results produced before 2026-11-13 (resistivity bands, -1.20 V limit);
#              kept as an option for comparison. Default switched to "fixed" on 13 Nov (Ade's decision).
# ---------------------------------------------------------------------------
_CRITERION = {"mode": "fixed"}
FIXED_EP, FIXED_EL = -0.85, -1.15


def set_criterion(mode):
    if mode not in ("legacy", "fixed", "soil"):
        raise ValueError(mode)
    _CRITERION["mode"] = mode


def criterion_mode():
    return _CRITERION["mode"]


def over_limit():
    """IR-free over-protection limit of the active criterion."""
    return REGISTER["ISO_EL"].value if _CRITERION["mode"] == "legacy" else FIXED_EL


def iso_protection_potential(rho_soil, srb=False, soil=None, x=None):
    """IR-free protection potential of the active criterion.
    legacy: ISO 15589-1 / EN 12954 resistivity bands -0.85 V (rho < 100 ohm m), -0.75 V (100-1000), -0.65 V (>1000);
            -0.95 V if SRB.
    fixed : -0.85 V (-0.95 V only if srb=True is passed explicitly).
    soil  : cpsim.soil.Soil.iso_criterion of the case's soil (needs soil=...), evaluated at the given rho."""
    rho = np.asarray(rho_soil, dtype=float)
    mode = _CRITERION["mode"]
    if mode == "fixed":
        return np.full_like(rho, REGISTER["ISO_EP_SRB"].value if srb else FIXED_EP)
    if mode == "soil":
        if soil is None:
            raise ValueError("criterion mode 'soil' needs the case's Soil (case.soil)")
        if isinstance(soil, SoilRoute):
            if x is None:
                raise ValueError("a soil route needs the positions x")
            xs = np.broadcast_to(np.asarray(x, dtype=float), rho.shape)
            return np.array([soil.soil_at(xi).iso_criterion(ri) for xi, ri in zip(xs.ravel(), rho.ravel())],
                            dtype=float).reshape(rho.shape)
        return np.vectorize(lambda r: soil.iso_criterion(r))(rho).astype(float)
    if srb:
        return np.full_like(rho, REGISTER["ISO_EP_SRB"].value)
    return np.where(rho < 100.0, -0.85, np.where(rho < 1000.0, -0.75, -0.65))


@dataclass
class Case:
    """A complete, solvable scenario. Arrays may be given per node to vary along the route."""
    L: float = REGISTER["L"].value
    D: float = REGISTER["D"].value
    t: float = REGISTER["t"].value
    rho_steel: float = REGISTER["rho_steel"].value
    rho_soil: object = REGISTER["rho_soil"].value      # scalar or callable(x) -> array
    r_c: object = REGISTER["r_c"].value
    f_hol: object = REGISTER["f_hol"].value
    d_hol: object = REGISTER["d_hol"].value
    # kinetics
    E_corr_t: float = REGISTER["E_corr_t"].value
    beta_a: float = REGISTER["beta_a"].value
    j_lim: float = REGISTER["j_lim"].value
    pH_s: float = REGISTER["pH_s"].value
    i0_O2: float = REGISTER["i0_O2"].value
    beta_O2: float = REGISTER["beta_O2"].value
    i0_H2: float = REGISTER["i0_H2"].value
    beta_H2: float = REGISTER["beta_H2"].value
    # drains: list of (x position [m], current [A]) - current leaving steel to rectifier
    drains: list = field(default_factory=lambda: [(0.0, 0.5)])
    # 'nonlinear' (full kinetics) or 'linear' (constant leakage resistance, for verification)
    mode: str = "nonlinear"
    R_L_lin: float = None          # ohm m, only for mode='linear'
    E_ref_lin: float = -0.68       # V, only for mode='linear'
    # anode beds: None = remote earth (classical TLM); else list of sources.Bed, one per drain
    beds: list = None
    # supplementary galvanic anodes: list of sources.GalvanicGroup
    galvanic: list = field(default_factory=list)
    burial: float = 1.5            # m, depth of the pipe axis (assumed)
    # two-layer soil: None (uniform) or dict(rho2=..., h=...); rho_soil is then the TOP layer (it may vary along
    # the route); the pipe, holidays and defects sit in the top layer. Affects anode-bed and galvanic soil fields.
    layers: dict = None
    # discrete coating defects: list of sources.Defect (on top of the smeared holiday fraction)
    defects: list = field(default_factory=list)
    # soil description (cpsim.soil.Soil) when the case was built from soil properties (apply_soil)
    soil: object = None

    @property
    def E_O2(self):
        """O2/OH- equilibrium, V CSE (Nernst, 25 C): 1.229 - 0.0592 pH (SHE) - 0.316."""
        return 1.229 - 0.0592 * self.pH_s - SHE_TO_CSE

    @property
    def E_H2(self):
        """H2O/H2 equilibrium, V CSE (Nernst, 25 C, 1 atm H2): -0.0592 pH (SHE) - 0.316."""
        return -0.0592 * self.pH_s - SHE_TO_CSE

    @property
    def r_axial(self):
        """Longitudinal steel resistance per unit length, ohm/m: rho / [pi (D - t) t]."""
        return self.rho_steel / (np.pi * (self.D - self.t) * self.t)

    def field_at(self, name, x):
        v = getattr(self, name)
        if callable(v):
            return np.asarray(v(x), dtype=float)
        return np.full_like(np.asarray(x, dtype=float), float(v))

    def copy(self, **kw):
        return replace(self, **kw)


def register_table():
    """Rows for the report's parameter table."""
    rows = []
    for k, p in REGISTER.items():
        rows.append(dict(name=k, value=p.value, units=p.units, tag=p.tag,
                         range=p.range, source=p.source, note=p.note))
    return rows


# ---------------------------------------------------------------------------
# Soil -> case (soil study). Uniform soil along the line in this version.
# ---------------------------------------------------------------------------
REF_J_O2 = 0.25   # A/m2: O2 supply of the reference soil = median of 41 Eastern Province soils at field
                  # capacity, 1 m (Al-Saeedi 2022 + Gadala 2016 law, cpsim.soil). The calibrated j_lim
                  # (aged, film-covered steel) is taken to belong to this reference soil.


def apply_soil(case, soil, ref_j=REF_J_O2, deposits=True, scaling="physics", E_irfree=None):
    """Return a copy of `case` whose soil inputs come from a cpsim.soil.Soil:
    rho_soil = soil.resistivity() (derived, never given);
    j_lim    = calibrated j_lim x (soil O2 supply / reference soil O2 supply);
    f_hol    = holiday fraction / deposit factor (deposits cover bare steel);
    soil     = the Soil (used by criterion mode 'soil').
    Only the RELATIVE O2 supply is taken from the soil; the absolute level stays the calibrated one."""
    st = soil.state()
    # deposits: optionally gated by the IR-free potential the steel actually reaches (cpsim.soil.deposits)
    k = (soil.deposits(E_irfree)["factor"] if E_irfree is not None else st["deposit_factor"]) if deposits else 1.0
    # O2 / demand scaling relative to the reference soil:
    #   physics: soil O2 supply / reference supply (Gadala, Cook & Knight, Larche)
    #   design : TM 5-811-7 design-table ratio for the soil's row (upper bound; wet soil higher, SRB much higher)
    o2 = st["j_lim_O2"] / ref_j if scaling == "physics" else soil_design_ratio(soil)
    tk = st["temp_kinetics"]                    # temperature factors on the kinetics (rules: j_lim and i0_H2 only)
    # calcareous deposits cover the bare steel: they cut ALL cathodic current (O2 and H2), modelled as a
    # smaller active holiday area (EFC / MP: deposits lower current demand 2-4x)
    f_hol = case.f_hol / k if not callable(case.f_hol) else (lambda x, f=case.f_hol: f(x) / k)
    # iron term: j_Fe = j_lim 10^((E - E_corr_t)/beta_a) scales with j_lim; under temp_rule 'physics' it must change by
    # the iron Arrhenius factor only -> shift E_corr_t to cancel the O2 temperature factor and apply tk["fe"]
    # the net O2 change with temperature = the physics factor x the soil O2 law's own T term (Gadala T^1.5), so compare
    # with the same soil at the 30 C reference
    if soil.temp_rule == "physics":
        from dataclasses import replace as _rep
        from .soil import T_REF_C
        o2_T = st["j_lim_O2"] * tk["j_lim"] / _rep(soil, T_C=T_REF_C).j_lim_o2()
        dE = -case.beta_a * np.log10(tk["fe"] / o2_T)
    else:
        dE = 0.0
    return case.copy(rho_soil=float(st["rho_ohm_m"]), j_lim=float(case.j_lim * o2 * tk["j_lim"]),
                     i0_H2=float(case.i0_H2 * tk["i0_H2"]), beta_H2=float(case.beta_H2 * tk["beta_H2"]),
                     pH_s=float(case.pH_s * tk["pH_s"]), E_corr_t=float(case.E_corr_t + dE), f_hol=f_hol, soil=soil)


def soil_design_ratio(soil):
    from .soil import DESIGN_RATIO
    return DESIGN_RATIO[soil.design_category()]


class SoilRoute:
    """Soil that changes along the line: segments [(x_start, Soil), ...], each soil runs to the next x_start."""
    def __init__(self, segments):
        segs = sorted(segments, key=lambda t: t[0])
        self.x0 = np.array([float(a) for a, _ in segs])
        self.soils = [b for _, b in segs]

    def index(self, x):
        return np.clip(np.searchsorted(self.x0, np.asarray(x, dtype=float), side="right") - 1, 0, len(self.soils) - 1)

    def soil_at(self, x):
        return self.soils[int(self.index(x))]


def apply_route(case, route, ref_j=REF_J_O2, deposits=True, scaling="physics"):
    """Main-model link for a soil route: every soil field becomes a step function of x (resistivity measured or
    derived, O2 supply, temperature, deposits), and the route is attached for the soil criterion."""
    per = [apply_soil(case, s, ref_j=ref_j, deposits=deposits, scaling=scaling) for s in route.soils]
    rho = np.array([c.rho_soil for c in per])
    jl = np.array([c.j_lim for c in per])
    i0 = np.array([c.i0_H2 for c in per])
    bh = np.array([c.beta_H2 for c in per])
    ph = np.array([c.pH_s for c in per])
    ec = np.array([c.E_corr_t for c in per])
    fh = np.array([c.f_hol for c in per]) if not callable(case.f_hol) else None
    if fh is None:
        raise ValueError("apply_route needs a scalar holiday fraction on the template case")
    step = lambda arr: (lambda x, a=arr: a[route.index(x)])
    # beta_H2 and pH_s change only under temp_rule 'physics' with different temperatures; keep them scalar otherwise
    extra = {}
    if np.ptp(bh) > 0:
        extra["beta_H2"] = step(bh)
    elif bh.size:
        extra["beta_H2"] = float(bh[0])
    if np.ptp(ec) > 0:
        extra["E_corr_t"] = step(ec)
    elif ec.size:
        extra["E_corr_t"] = float(ec[0])
    if np.ptp(ph) > 0:
        extra["pH_s"] = step(ph)
    elif ph.size:
        extra["pH_s"] = float(ph[0])
    return case.copy(rho_soil=step(rho), j_lim=step(jl), i0_H2=step(i0), f_hol=step(fh), soil=route, **extra)
