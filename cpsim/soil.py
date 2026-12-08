"""
Soil calculator: from measured soil properties to everything the CP model needs.

Resistivity is an OUTPUT here (never an input), as agreed for the soil study. Every
relation is taken from the evidence review docs/soil_factors_evidence.md (v7); the section
or source is named next to each one.

Chain
  1. pore water  : ions (meq/L) or TDS (g/L) -> conductivity sigma_w (S/m, 25 C)
  2. bulk        : Archie  sigma_b = sigma_w * phi^m * S^n + sigma_surface   (sec. 4)
  3. temperature : sigma(T) = sigma_25 * (1 + 0.02 (T - 25))                 (sec. 4; Gadala 2016)
  4. oxygen      : air-filled porosity a = phi (1 - S)
                   D = D0 (T/298)^1.5 * a^(5/3)            sand  (Gadala 2016)
                   D = D0 (T/298)^1.5 * a^2.51 * phi^-2    clay (Gadala 2016); loam uses the sand law
                   j_lim = 4 F D C / depth,  D0 = 1e-6 m2/s, C = 9 mol/m3
                   anoxic below a_crit (Cook & Knight 2015): sand 0.138, loam 0.108, clay 0.060
  5. criteria    : ISO 15589-1 soil-dependent protection potential (sec. 3)
  6. EFC/CEOCOR  : J_ref = a + b + c (d + e);  E_ref = E_IRfree - J_ref * pi d rho / 8
  7. roles of chloride, hardness / calcareous deposits, buffer, SRB (sec. 2 Routes C, D)

Units: concentrations meq/L, TDS g/L, resistivity ohm m, current density A/m2, potentials V CSE.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np

FARADAY = 96485.33212

# --- constants with their sources -------------------------------------------------------
D0_O2 = 1.0e-6        # m2/s at 298 K, effective O2 diffusivity reference (Gadala et al. 2016, Table 3)
C_O2_SURFACE = 9.0    # mol/m3 at the ground surface (Gadala et al. 2016)
TEMP_COEF = 0.02      # 1/K conductivity temperature coefficient (sec. 4; Gadala 2016)
# Cook & Knight (2015): air-filled porosity below which O2 is used up before pipe depth
A_CRIT = {"sand": 0.138, "loam": 0.108, "clay": 0.060}
# Archie exponents: m (cementation) and n (saturation). m: unconsolidated sand ~1.3, loam ~1.5, clay ~1.8
# (ASSUMED, varied in studies). n = 2 (textbook Archie; CRIM with insulating matrix also gives 2 - Tarchi 2023).
# Checked on Noor & Al-Moubaraki 2014 (3 Saudi soils x 5 water contents, salts known from 1:5 extracts) with the
# salts DILUTED by the added water: leave-one-soil-out fit n = 1.8-1.9, held-out error x1.2-1.8 (13 Nov 2026).
# The earlier n = 1.05 had been fitted with the pore-water salinity held fixed (no dilution) - superseded.
ARCHIE_M = {"sand": 1.3, "loam": 1.5, "clay": 1.8}
ARCHIE_N = 2.0
# Lab 1:5 soil:water extracts dissolve more salt (gypsum, slow-dissolving salts) than the soil water holds:
# fraction of extract salts in the pore water, fitted on Noor 2014 (leave-one-soil-out 0.25-0.35).
EXTRACT_AVAIL = 0.30
# Wet-soil O2 supply floor: saturated static soil still draws 0.01-0.02 A/m2 (Larche 2016; sec. 2 Route B)
J_SAT_STATIC = 0.01   # A/m2, lower end
# O2 carried by flowing pore water (rain percolation, fluctuating water table): j = 4 F C_w q eta.
# C_w = 0.25 mol/m3 (air-saturated water ~8 mg/L); eta = fraction of the carried O2 reduced on the steel,
# 0.005 = fit to Larche 2016 (0.15-0.2 A/m2 at 0.4 mm/s; ~1 A/m2 at 1.5 mm/s in coarse sand -> eta 0.0045-0.007).
C_O2_WATER = 0.25
ETA_FLOW = 0.005
# Calcareous deposit current-demand divisors (research note 13 Nov, Q1): Kang, Hong & Kim 2021 (synthetic soil
# solution, EIS): CaCO3 x3.2, CaCO3+Mg(OH)2 x1.9, Mg(OH)2 x1.3. Onset: months in soil/sediment (Rousseau 2010).
DEPOSIT_GOOD, DEPOSIT_POOR, DEPOSIT_ONSET = 3.0, 1.3, 6.0     # before 14 Nov (kept for overrides / old results)
# 14 Nov 2026 (docs/papers/research_2026-11-14_temperature_deposits_srb.md): deposits act by COVERING the steel
# (EFC/CEOCOR 2021: factor = 1/(1 - coverage)); measured coverage in soil water <= 60 % at strong polarization after a
# week, 0 % at -0.7..-1.1 V SCE (Mjwana 2018). Kang 2021's 3.2 / 1.3 were charge-transfer-resistance ratios in 1000 ppm
# Ca/Mg, not current reductions. The calibrated kinetics already contain field ageing/films, so the factor is relative
# to a typical field soil. Coverage: CaCO3-rich 0.4 (x1.67; upper 0.6 -> x2.5), Mg(OH)2-rich/porous 0.2 (x1.25).
DEPOSIT_COVER_GOOD, DEPOSIT_COVER_POOR = 0.4, 0.2
DEPOSIT_GATE_V = -0.95    # V CSE: deposits counted only where the steel is polarized at least this far (Mjwana 2018)
# Temperature factor on cathodic current demand above 30 C, per 10 C (research note Q3; Kim & Kim 2001):
TEMP_RULES = {"none": 0.0, "kim": 0.09, "iso": 0.25, "peabody": 1.0}
# 14 Nov 2026 (scripts/check_temperature_physics.py): 'peabody' (x2 per 10 C) contradicts both the physics and the one
# measurement (Kim & Kim 2001: x1.78 from 25 to 95 C at -1.43 V; Peabody would give x128) -> kept only so older results
# reproduce; NOT a bound. Defensible band at -0.85 V: 'kim' (low) to 'iso' (high, default).
TEMP_UNSUPPORTED = ("peabody",)
# temp_rule = "physics": each part from its own physics (sources in check_temperature_physics.py), reference 30 C:
#   O2 (diffusion-limited): transport only - gas path D ~ T^1.75 (Fuller) x c_O2 ~ (P - p_vap)/T; dissolved path
#   D ~ T/mu (Stokes-Einstein) x Henry solubility (van 't Hoff 1700 K, Sander 2015) x (P - p_vap);
#   H2 (activation): i0 Arrhenius, Ea 30 kJ/mol (HER on steel 19-34 kJ/mol, Oradea 2009; 31 kJ/mol ISIJ Int. 2021);
#   Tafel slope ~ T; E_H2 Nernst slope ~ T. Reproduces Kim & Kim 2001 (x1.78, 25-95 C at -1.43 V) with nothing fitted under K1.
#   NOT VALIDATED under K1 or K2 (the K1 agreement with Kim & Kim was a cancellation; coating design note sec. 24.9, run log 83).
#   Under K1: Arrhenius x10, slope x0.38, pH x0.39 -> x1.74; under K2 (steeper H2 slope): x0.28. Diagnostic: scripts/diag/diag_k2_kim2001.py.
EA_H2 = 30.0e3        # J/mol
# Iron dissolution, Arrhenius (14 Nov 2026): Kim & Kim 2001 corrosion at fixed -0.85 V gives ~31-33 kJ/mol (25-80 C);
# X52 in near-neutral soil 30-50 C 43-47 kJ/mol (review mdpi 2624-5558/7/3/46, its ref. 41) -> central 38 (31-45).
EA_FE = 38.0e3        # J/mol
BETA_A_REF = 0.1047   # V/dec, calibrated anodic slope (params.REGISTER["beta_a"]); used for the physics criterion
T_REF_CRIT_C = 25.0   # C, temperature at which -0.85 V is the protection potential (standards' reference)


def fe_factor(T_C, Tref_C, Ea=EA_FE):
    """Arrhenius factor on iron dissolution between Tref and T."""
    return float(np.exp(-Ea / 8.314 * (1.0 / (T_C + 273.15) - 1.0 / (Tref_C + 273.15))))


def physics_protection_potential(T_C, Ea=EA_FE, beta_a=BETA_A_REF, Ep_ref=-0.85):
    """Potential that keeps iron dissolution at its T_REF_CRIT_C rate at Ep_ref: Ep_ref - beta_a log10(F_Fe).
    Gives -1.8 / -2.2 / -2.5 mV/C for Ea 31 / 38 / 45 kJ/mol near 30-56 C (Morgan 1993: -2 mV/C)."""
    if T_C <= T_REF_CRIT_C:
        return Ep_ref
    return Ep_ref - beta_a * np.log10(fe_factor(T_C, T_REF_CRIT_C, Ea))
T_REF_C = 30.0        # C, reference of all temperature rules (ISO: increase above 30 C)
P_ATM_KPA = 101.325


def _mu_water(Tk):                       # Pa s, Vogel-type fit (0-100 C)
    return 2.414e-5 * 10 ** (247.8 / (Tk - 140.0))


def _p_vap(Tk):                          # kPa, Antoine (water, 1-100 C)
    return 0.133322 * 10 ** (8.07131 - 1730.63 / (233.426 + (Tk - 273.15)))


def o2_factor_dissolved(T_C, Tref_C=T_REF_C):
    Tk, Tr = T_C + 273.15, Tref_C + 273.15
    D = (Tk / _mu_water(Tk)) / (Tr / _mu_water(Tr))
    C = np.exp(1700.0 * (1 / Tk - 1 / Tr)) * (P_ATM_KPA - _p_vap(Tk)) / (P_ATM_KPA - _p_vap(Tr))
    return float(D * C)


def o2_factor_gas(T_C, Tref_C=T_REF_C):
    Tk, Tr = T_C + 273.15, Tref_C + 273.15
    return float((Tk / Tr) ** 0.75 * (P_ATM_KPA - _p_vap(Tk)) / (P_ATM_KPA - _p_vap(Tr)))
# Design-practice current densities for uncoated steel, mid-range ratio to 'neutral soil' (TM 5-811-7 Table 2-2):
DESIGN_RATIO = {"neutral": 1.0, "aerated": 2.6, "wet": 3.7, "acidic": 9.5, "srb": 25.0}
# Equivalent weights (g/eq) to turn meq/L into g/L for TDS
EQ_WT = {"Ca": 20.04, "Mg": 12.15, "Na": 22.99, "K": 39.10, "Cl": 35.45, "SO4": 48.03, "HCO3": 61.02}
CATIONS = ("Ca", "Mg", "Na", "K")
ANIONS = ("Cl", "SO4", "HCO3")

# NaCl solution conductivity, mass % -> mS/cm at 20 C (CRC Handbook of Chemistry and Physics,
# 'Electrical conductivity of aqueous solutions'). Used as the pore-water curve because Saudi
# soil waters and brines are Na-Cl dominated (Smith 1981; Noor 2014). Corrected to 25 C below.
_NACL_PCT = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 25.0])
_NACL_MS_CM_20C = np.array([8.2, 16.0, 30.2, 70.1, 126.0, 171.0, 204.0, 222.0])


def sigma_water_from_tds(tds_g_L):
    """Pore-water conductivity at 25 C (S/m) from total dissolved solids (g/L).
    Dilute (< 5 g/L): 0.15 S/m per g/L (Annan, via Tarchi 2023; agrees with the NaCl curve within ~10 %).
    Above: NaCl curve (CRC), which flattens towards saturation (~22 S/m), so brines are not over-predicted."""
    tds = np.asarray(tds_g_L, dtype=float)
    pct = tds / 10.0                                    # g/L -> mass % (density ~1; brine density error < 20 %)
    s20 = np.interp(np.log(np.clip(pct, 1e-6, None)), np.log(_NACL_PCT), _NACL_MS_CM_20C,
                    left=np.nan, right=_NACL_MS_CM_20C[-1]) / 10.0      # S/m at 20 C
    s25 = s20 * (1 + TEMP_COEF * 5.0)
    dilute = 0.15 * tds
    return np.where(pct < _NACL_PCT[0], dilute, s25)


def tds_from_ec(sigma_S_m):
    """Inverse of sigma_water_from_tds (25 C): TDS g/L giving the conductivity sigma (S/m)."""
    from scipy.optimize import brentq
    return brentq(lambda t: float(sigma_water_from_tds(t)) - sigma_S_m, 1e-6, 400.0)


def tds_from_ions(ions):
    """g/L from a dict of meq/L (missing ions count as zero)."""
    return sum(ions.get(k, 0.0) * EQ_WT[k] for k in EQ_WT) / 1000.0


@dataclass
class Soil:
    """Soil description as a field engineer may have it.
    Resistivity: give `rho_measured` if it was measured (Wenner / soil box); otherwise it is DERIVED from
    porosity, saturation, pore-water salts (ions or TDS), texture and temperature.
    Everything resistivity cannot tell (O2 supply, chloride, hardness / deposits, SRB, buffer) always comes
    from the other soil properties; a property not measured is reported as unknown and handled conservatively."""
    name: str = "soil"
    texture: str = "sand"          # sand | loam | clay  (sets Archie m, O2 diffusivity law, anoxia threshold)
    porosity: float = 0.35         # water-accessible porosity (theta_s), -   (Al-Saeedi 2022: 0.20-0.57)
    saturation: float = 0.2        # degree of water saturation S, -   (Tarchi 2023 dunes 0.01-0.11)
    ions: Optional[dict] = None    # pore water, meq/L: Ca, Mg, Na, K, Cl, SO4, HCO3
    tds: Optional[float] = None    # pore water TDS, g/L (used if ions is None)
    T_C: float = 30.0              # soil temperature at pipe depth, C
    depth: float = 1.5             # m, pipe depth (O2 diffusion path length)
    flow_m_day: float = 0.0        # groundwater / percolation flow at the pipe, m/day (EFC term d)
    bedding_mm: float = 0.5        # largest grain of the bedding around the pipe, mm (EFC term e; SAES-L-450 sand pad)
    srb: Optional[bool] = None     # sulfate-reducing bacteria present (measured, e.g. ADNOC SRB test); None = infer
    eh_mV: Optional[float] = None  # measured soil redox potential, mV vs SHE (< 100 SRB likely, > 400 unlikely)
    srb_max_T_C: Optional[float] = None   # option: SRB unlikely at the pipe surface above this temperature (45-50 C)
    co2_source: bool = False       # biological CO2 source (organic soil / SRB) -> buffered (Kajiyama 1999)
    sigma_surface: float = 0.0     # S/m, clay surface conduction (Waxman-Smits type), 0 for clean sand
    age_months: float = 120.0      # time under CP (calcareous deposits need months; Rousseau 2010)
    archie_m: Optional[float] = None
    archie_n: float = ARCHIE_N
    rho_measured: Optional[float] = None   # ohm m, field-measured resistivity (used instead of the derived value)
    # lab route (what a soil lab usually reports): 1:5 extract EC + gravimetric water content
    extract_ec: Optional[float] = None     # dS/m (= mS/cm) of a 1:5 soil:water extract
    water_wt: Optional[float] = None       # gravimetric water content, kg water / kg dry soil (sets saturation)
    bulk_density: Optional[float] = None   # g/cm3 (default 2.65 (1 - porosity))
    pH: Optional[float] = None             # native soil pH (secondary under CP: sec. 5); acidic < 5.5 flagged
    # scenario settings (evidence ranges in the research note of 13 Nov)
    deposit_cover_good: float = DEPOSIT_COVER_GOOD   # coverage fraction, CaCO3-rich deposits (0.4 central, 0.6 upper)
    deposit_cover_poor: float = DEPOSIT_COVER_POOR   # coverage fraction, Mg(OH)2-rich / porous deposits
    deposit_good: Optional[float] = None   # override: divisor for CaCO3-rich deposits (old default 3.0; 1-4 studied)
    deposit_poor: Optional[float] = None   # override: divisor for porous deposits (old default 1.3)
    deposit_gate: float = DEPOSIT_GATE_V   # V CSE, deposits only where polarized at least this far (None = no gate)
    deposit_onset: float = DEPOSIT_ONSET   # months under CP before deposits count (3-12 studied)
    temp_rule: str = "iso"                 # temperature on current demand: none | kim | iso | physics (not validated, K1 or K2) | peabody (unsupported)
    temp_criterion: str = "iso"            # soil criterion with temperature: iso (-0.95 V above 60 C) | morgan (-2 mV/C)
                                           # | physics (Arrhenius iron, EA_FE; 14 Nov 2026)
    ea_fe: float = EA_FE                   # J/mol, iron dissolution activation energy (31-45 kJ/mol evidence band)

    def __post_init__(self):
        if self.water_wt is not None:
            rb = self.bulk_density if self.bulk_density is not None else 2.65 * (1 - self.porosity)
            self.saturation = min(self.water_wt * rb / self.porosity, 1.0)
        if self.extract_ec is not None and self.ions is None and self.tds is None:
            w = self.water_wt if self.water_wt is not None else \
                self.saturation * self.porosity / (self.bulk_density or 2.65 * (1 - self.porosity))
            self.tds = EXTRACT_AVAIL * 5.0 * tds_from_ec(self.extract_ec / 10.0) / max(w, 1e-4)

    def has_chemistry(self):
        return self.ions is not None or self.tds is not None

    # ---------------- pore water ----------------
    def pore_tds(self):
        if self.ions is not None:
            return tds_from_ions(self.ions)
        if self.tds is None:
            if self.rho_measured is None:
                raise ValueError(f"{self.name}: give pore-water ions or TDS, or a measured resistivity")
            return float("nan")          # chemistry unknown: never inferred from resistivity
        return float(self.tds)

    def ion(self, k):
        """meq/L of one ion; NaCl-equivalent split when only TDS is known (Cl only)."""
        if self.ions is not None:
            return float(self.ions.get(k, 0.0))
        if self.tds is None:
            return float("nan")
        if k == "Cl":
            return self.pore_tds() * 1000.0 / 58.44      # all TDS as NaCl -> meq/L Cl
        return float("nan")

    def sigma_water(self):
        """S/m at the soil temperature."""
        return float(sigma_water_from_tds(self.pore_tds())) * (1 + TEMP_COEF * (self.T_C - 25.0))

    # ---------------- bulk resistivity ----------------
    def m(self):
        return self.archie_m if self.archie_m is not None else ARCHIE_M[self.texture]

    def resistivity(self):
        """Measured resistivity if given, else derived (Archie + optional surface conduction) at T_C."""
        if self.rho_measured is not None:
            return float(self.rho_measured)
        return self.derived_resistivity()

    def derived_resistivity(self):
        if not self.has_chemistry():
            return float("nan")
        s = max(self.saturation, 1e-6)
        surf = self.sigma_surface * (1 + TEMP_COEF * (self.T_C - 25.0)) * s
        sig = self.sigma_water() * self.porosity ** self.m() * s ** self.archie_n + surf
        return 1.0 / sig

    # ---------------- oxygen ----------------
    def air_porosity(self):
        return self.porosity * (1.0 - self.saturation)

    def o2_diffusivity(self):
        a = max(self.air_porosity(), 0.0)
        DT = D0_O2 * ((self.T_C + 273.15) / 298.15) ** 1.5
        # Gadala gives sand and clay laws only; loam uses the sand law (the clay law's phi^-2 term makes a
        # loose loam diffuse faster than sand at the same air porosity, which is not supported).
        if self.texture in ("sand", "loam"):
            return DT * a ** (5.0 / 3.0)
        return DT * a ** 2.51 * self.porosity ** -2

    def anoxic(self):
        return self.air_porosity() < A_CRIT[self.texture]

    def j_lim_o2(self):
        """O2 limiting current density on fresh bare steel at pipe depth, A/m2.
        Gas-phase diffusion (Gadala 2016); if anoxic (Cook & Knight 2015) the measured saturated-static
        value (Larche 2016) is used; plus O2 carried by flowing water (Larche 2016 fit)."""
        return self.o2_decision()[0]

    def o2_decision(self):
        """(O2 limiting current density A/m2, reason) - the single code path of j_lim_o2 (17 Nov 2026)."""
        j = 4 * FARADAY * self.o2_diffusivity() * C_O2_SURFACE / self.depth
        if self.anoxic():
            base = J_SAT_STATIC
            why = (f"anoxic: air-filled porosity {self.air_porosity():.3f} < {A_CRIT[self.texture]} ({self.texture}); "
                   f"saturated-static value {J_SAT_STATIC} A/m2")
        else:
            base = max(j, J_SAT_STATIC)
            why = (f"gas diffusion through air-filled porosity {self.air_porosity():.3f} over {self.depth:g} m "
                   f"(D {self.o2_diffusivity():.2e} m2/s)")
        jf = self.j_flow()
        if jf > 0:
            why += f" + O2 carried by flowing water {jf:.3g} A/m2 ({self.flow_m_day:g} m/day)"
        return base + jf, why

    def j_flow(self):
        q = self.flow_m_day / 86400.0
        return 4 * FARADAY * C_O2_WATER * q * ETA_FLOW

    # ---------------- chemistry roles ----------------
    def hardness_fH(self):
        """French degrees (1 degF = 0.2 meq/L Ca+Mg). NaN if only TDS known."""
        return (self.ion("Ca") + self.ion("Mg")) / 0.2

    def chloride_M(self):
        return self.ion("Cl") / 1000.0

    def srb_present(self):
        """SRB at the pipe (14 Nov 2026 rule; research note of that date):
        1. a measured SRB test (srb=True/False) decides;
        2. option srb_max_T_C: above it SRB are unlikely at the pipe surface (biofilm activity falls above ~45 C);
        3. a measured redox potential decides when clear: Eh < +100 mV SHE -> likely, > +400 mV -> unlikely;
        4. otherwise the low-Eh proxy: wet (S >= 0.8) AND stagnant (flow < 1 m/day) AND sulfate present (>= 0.2 meq/L;
           SRB need little sulfate and Saudi soils are sulfate-rich, so the earlier 2 meq/L did not bind).
        Evidence: Castro SRB in 15/17 Saudi soils; SRB need anoxic wet conditions (Kajiyama 1999; de Romero 2008).
        The decision and its reason come from srb_decision() (17 Nov 2026, per-segment report; same rule)."""
        return self.srb_decision()[0]

    def srb_decision(self):
        """(SRB likely?, reason) - the single code path of the SRB rule (see srb_present)."""
        if self.srb is not None:
            return bool(self.srb), f"measured SRB test: {'positive' if self.srb else 'negative'}"
        if self.srb_max_T_C is not None and self.T_C > self.srb_max_T_C:
            return False, f"hot line: {self.T_C:g} C above the {self.srb_max_T_C:g} C SRB cut-off"
        if self.eh_mV is not None:
            if self.eh_mV < 100.0:
                return True, f"measured Eh {self.eh_mV:g} mV SHE < +100 mV"
            if self.eh_mV > 400.0:
                return False, f"measured Eh {self.eh_mV:g} mV SHE > +400 mV"
        so4 = self.ion("SO4")
        # SRB are anaerobic: wet AND stagnant (flowing water re-oxygenates; Larche 2016 DO 7-8 ppm in flow)
        stagnant = self.flow_m_day < 1.0
        wet = self.saturation >= 0.8
        sul = bool(np.isfinite(so4) and so4 >= 0.2)
        ok = bool(wet and stagnant and sul)
        why = (f"proxy (no test, no Eh): {'wet' if wet else 'not wet'} (S {self.saturation:.2f}), "
               f"{'stagnant' if stagnant else 'flowing'} ({self.flow_m_day:g} m/day), "
               + (f"sulfate {so4:.3g} meq/L" if np.isfinite(so4) else "sulfate unknown"))
        return ok, why

    def deposits(self, E_irfree=None):
        """Calcareous deposits under CP (sec. 2 Route C; v6-v7 rule; coverage basis 14 Nov 2026).
        Form only if wet (S >= 0.8), hard (>= 15 degF), after >= 6 months (Rousseau 2010), and - if the IR-free
        potential is given - only where it is at or below deposit_gate (Mjwana 2018). Factor = 1/(1 - coverage).
        Quality: carbonate-poor (HCO3 < 1 meq/L) or sulfate-rich (SO4 > HCO3 * 10) -> mainly porous Mg(OH)2
        (Tavassolian 2026; Smith 1981 brine). Chloride > 1 M degrades deposits (Peabody)."""
        h = self.hardness_fH()
        wet = self.saturation >= 0.8
        hard = np.isfinite(h) and h >= 15.0
        if not (wet and hard):
            return dict(forms=False, quality="none", factor=1.0,
                        reason="dry" if not wet else "soft or unknown hardness")
        if self.age_months < self.deposit_onset:
            return dict(forms=False, quality="not yet", factor=1.0, reason=f"< {self.deposit_onset:g} months under CP")
        if E_irfree is not None and self.deposit_gate is not None and E_irfree > self.deposit_gate:
            return dict(forms=False, quality="not polarized enough", factor=1.0,
                        reason=f"IR-free {E_irfree:.3f} V above {self.deposit_gate:.2f} V")
        hco3, so4 = self.ion("HCO3"), self.ion("SO4")
        poor = (np.isfinite(hco3) and hco3 < 1.0) or (np.isfinite(so4) and np.isfinite(hco3) and so4 > 10 * hco3)
        quality = "Mg(OH)2-rich, porous" if poor else "CaCO3-rich, protective"
        if poor:
            factor = self.deposit_poor if self.deposit_poor is not None else 1.0 / (1.0 - self.deposit_cover_poor)
        else:
            factor = self.deposit_good if self.deposit_good is not None else 1.0 / (1.0 - self.deposit_cover_good)
        if self.chloride_M() > 1.0:
            factor = 1.0 + (factor - 1.0) * 0.5
            quality += "; degraded by Cl > 1 M"
        return dict(forms=True, quality=quality, factor=factor, reason="wet + hard")

    def buffered(self):
        """Strong buffering against the CP pH rise needs a CO2 source (Kajiyama 1999). Dissolved HCO3 in Saudi
        soils (1-4 meq/L) alone is weak (Msallamova 2015: pH still reached 11.8)."""
        return bool(self.co2_source or (self.srb_present() and self.ion("HCO3") >= 4.0))

    # ---------------- temperature ----------------
    def temp_factor(self):
        """Multiplier on cathodic current demand: (1 + f)^((T - 30)/10) above 30 C (ISO 15589-1 design rule form).
        For temp_rule 'physics' this returns the H2 exchange-current factor (see temp_kinetics for all parts)."""
        if self.temp_rule == "physics":
            return self.temp_kinetics()["i0_H2"]
        f = TEMP_RULES[self.temp_rule]
        return (1.0 + f) ** (max(self.T_C - 30.0, 0.0) / 10.0)

    def temp_kinetics(self):
        """Factors on the calibrated kinetics (calibration reference 30 C): j_lim (O2), i0_H2, beta_H2, pH_s, fe (iron).
        USE temp_rule 'physics' WITH temp_criterion 'physics' (or 'morgan'): against a FIXED -0.85 V target the physics
        kinetics inherit an artefact (the calibrated H2 term sits ~34 mV from E_H2 and drops out as E_H2 shifts with T),
        giving LESS current when hot (14 Nov 2026: 0.28 A at 56 C vs 0.65 A at 30 C). Temperature acts mainly through the
        iron term, i.e. through the protection potential (check_temperature_criterion.py).
        Rules: one factor on j_lim and i0_H2. Physics: O2 transport by path, Arrhenius H2, Tafel slope and Nernst ~ T."""
        if self.temp_rule != "physics":
            f = self.temp_factor()
            return dict(j_lim=f, i0_H2=f, beta_H2=1.0, pH_s=1.0, fe=f)    # rules: iron scales with j_lim (as before)
        Tk, Tr = self.T_C + 273.15, T_REF_C + 273.15
        # O2: weight the gas and dissolved paths by their share of this soil's supply. The gas path in j_lim_o2
        # already carries Gadala's (T/298)^1.5; divide it out so the physics factor replaces it.
        j_gas = 0.0 if self.anoxic() else max(4 * FARADAY * self.o2_diffusivity() * C_O2_SURFACE / self.depth - J_SAT_STATIC, 0.0)
        j_tot = self.j_lim_o2()
        gadala = (Tk / 298.15) ** 1.5 / (Tr / 298.15) ** 1.5
        f_o2 = (j_gas * o2_factor_gas(self.T_C) / gadala + (j_tot - j_gas) * o2_factor_dissolved(self.T_C)) / j_tot
        return dict(j_lim=float(f_o2), i0_H2=float(np.exp(-EA_H2 / 8.314 * (1 / Tk - 1 / Tr))),
                    beta_H2=Tk / Tr, pH_s=Tk / Tr, fe=fe_factor(self.T_C, T_REF_C, self.ea_fe))

    def design_category(self):
        """Row of the design-practice table this soil falls in (for the 'design' bound)."""
        if self.srb_present():
            return "srb"
        if self.pH is not None and self.pH < 5.0:
            return "acidic"
        if self.saturation >= 0.8:
            return "wet"
        if not self.anoxic() and self.saturation < 0.3:
            return "aerated"
        return "neutral"

    # ---------------- criteria ----------------
    def iso_criterion(self, rho=None):
        """ISO 15589-1 soil-dependent IR-free protection potential (sec. 3)."""
        return self.criterion_decision(rho)[0]

    def criterion_decision(self, rho=None):
        """(criterion V CSE, reason) - the single code path of iso_criterion (17 Nov 2026)."""
        rho = self.resistivity() if rho is None else rho
        if self.srb_present():
            return -0.95, "SRB likely (" + self.srb_decision()[1] + ")"
        if self.temp_criterion == "physics" and self.T_C > T_REF_CRIT_C:
            return float(physics_protection_potential(self.T_C, self.ea_fe)), f"temperature {self.T_C:g} C (physics rule)"
        if self.temp_criterion == "morgan" and self.T_C > 25.0:
            return min(-0.85 - 0.002 * (self.T_C - 25.0), -0.85), f"temperature {self.T_C:g} C (Morgan -2 mV/C)"      # Morgan 1993 (via Kim & Kim 2001)
        if self.T_C > 60.0:
            return -0.95, f"temperature {self.T_C:g} C > 60 C (ISO 15589-1)"
        aerated_sand = (self.texture == "sand") and not self.anoxic()
        if aerated_sand and rho > 1000.0:
            return -0.65, f"aerated sand, rho {rho:.3g} > 1000 ohm m (ISO; valid for well-bedded defects only)"
        if aerated_sand and rho >= 100.0:
            return -0.75, f"aerated sand, rho {rho:.3g} in 100-1000 ohm m (ISO; valid for well-bedded defects only)"
        return -0.85, "standard value (aerobic, < 40 C, no SRB)"

    def robust_potential(self):
        """Potential for robust protection beyond the standard (Kajiyama & Okamura 1999): in SRB soil buffered by
        CO2/HCO3 + Ca the pH at the steel stayed 8.2-8.5 down to -1.1 V; protection robust only below -1.1 V.
        Returns -1.10 for buffered SRB soil, otherwise the ISO criterion."""
        if self.srb_present() and self.buffered():
            return -1.10
        return self.iso_criterion()

    # ---------------- EFC / CEOCOR ----------------
    def efc(self, defect_cm2=1.0, E_irfree=-0.85):
        """EFC/CEOCOR (2021) semi-empirical required current density and required ON potential."""
        a = 0.01 if defect_cm2 < 1 else (0.03 if defect_cm2 < 10 else 0.1)
        j = self.j_lim_o2()
        b = 0.01 if j < 0.01 else (0.1 if j < 0.1 else 1.0)
        c = 0.0 if self.hardness_fH() >= 15.0 else 1.0       # NaN (unknown) -> soft (conservative)
        d = 0.0 if self.flow_m_day < 0.1 else (0.1 if self.flow_m_day < 1.0 else 1.0)
        e = 0.0 if self.bedding_mm < 1.0 else (0.1 if self.bedding_mm <= 10.0 else 1.0)
        J = a + b + c * (d + e)
        dia = 2.0 * np.sqrt(defect_cm2 * 1e-4 / np.pi)
        rho = self.resistivity()
        E_ref = E_irfree - J * np.pi * dia * rho / 8.0
        return dict(a=a, b=b, c=c, d=d, e=e, J_ref=J, E_ref=E_ref, d_m=dia)

    # ---------------- everything ----------------
    def state(self, defect_cm2=1.0):
        rho = self.resistivity()
        dep = self.deposits()
        out = dict(
            rho_source="measured" if self.rho_measured is not None else "derived from soil properties",
            rho_derived=self.derived_resistivity(),
            chemistry="measured" if self.has_chemistry() else "unknown (conservative: soft, no deposits)",
            acidic=bool(self.pH is not None and self.pH < 5.5),
            name=self.name, texture=self.texture, porosity=self.porosity, saturation=self.saturation,
            tds_g_L=self.pore_tds(), sigma_w_S_m=self.sigma_water(), rho_ohm_m=rho,
            air_porosity=self.air_porosity(), anoxic=self.anoxic(),
            D_O2_m2_s=self.o2_diffusivity(), j_lim_O2=self.j_lim_o2(),
            j_lim_with_deposits=self.j_lim_o2() / dep["factor"],
            hardness_fH=self.hardness_fH(), chloride_M=self.chloride_M(),
            deposits=dep["quality"], deposit_factor=dep["factor"],
            srb=self.srb_present(), buffered=self.buffered(),
            iso_Ep=self.iso_criterion(rho), robust_Ep=self.robust_potential(),
            temp_factor=self.temp_factor(), temp_kinetics=self.temp_kinetics(), design_category=self.design_category(),
        )
        out.update({f"efc_{k}": v for k, v in self.efc(defect_cm2).items()})
        return out


def pitting_risk(E_irfree, soil, Ep=None):
    """Chloride role at the steel (sec. 2 Route D): with the pH raised (E <= Ep) CP pushes Cl- away and
    pitting needs > 1 M Cl- (Angst; EFC Fig. 16). Risk = steel not polarized to Ep AND Cl- high, or Cl- > 1 M
    and buffered soil (pH cannot rise)."""
    return pitting_decision(E_irfree, soil, Ep)[0]


def pitting_decision(E_irfree, soil, Ep=None):
    """(level, reason) - the single code path of pitting_risk (17 Nov 2026)."""
    Ep = soil.iso_criterion() if Ep is None else Ep
    cl = soil.chloride_M()
    pol = f"IR-free {E_irfree:.3f} V {'at or below' if E_irfree <= Ep else 'above'} the criterion {Ep:.2f} V"
    if not np.isfinite(cl):
        return ("unknown (no pore-water chemistry)" if E_irfree <= Ep else "high (not polarized; Cl unknown)"), pol + "; chloride unknown"
    if E_irfree > Ep and cl >= 0.1:
        return "high", pol + f"; chloride {cl:.3g} M >= 0.1 M"
    if cl > 1.0 and soil.buffered():
        return "high", pol + f"; chloride {cl:.3g} M > 1 M in buffered soil (pH cannot rise)"
    if cl > 1.0:
        return "watch", pol + f"; chloride {cl:.3g} M > 1 M"
    return "low", pol + f"; chloride {cl:.3g} M"
