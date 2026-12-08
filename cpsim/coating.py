"""
Coating-effect model (separate model, like cpsim.soil). Written 14 Nov 2026 from
docs/coating/coating_model_design.md (decisions D1-D13, sec. 7) and the evidence in
docs/coating/coating_factors_evidence.md (section numbers quoted as "ev. sec. N").

What it does
------------
Coating inputs (type, joint coating, age, temperature, construction quality, backfill) plus the soil the pipe sits
in -> the three per-node fields the CP model already uses (no solver change, design sec. 7.1):
    r_c   [ohm m2]  film + distributed degradation in parallel: 1 / (1/r_film + g_dist(t))
    f_hol [-]       bare fraction from discrete holidays: n_hol(t) * A_hol / (pi D * 1000 m)
    d_hol [m]       representative holiday diameter (spreading resistance)
and a coating report per segment: state now, current demand in the ADNOC/ISO convention, field joints, disbondment
likelihood, shielding risk and the expected corrosion rate under a shielded disbondment, with the reasons.

Three-part coating (D2, ev. sec. 12.1):
  1. intact film (lab value, carries almost no current: FBE >= 1e7 ohm m2, ev. sec. 17.5);
  2. distributed degradation: the part that ages, sets the total current (anchored to the type's effective
     resistance at age 0, D11);
  3. discrete holidays: counted per km (construction quality, D12), half of them at joints in the field data.

Ageing clock (D6, D7, sec. 7.3): effective age t_e = k(rho) * f_T(T) * t
  k(rho)  soil-dependent ageing, recovered F30 law (cpsim.ageing.SOIL_CENTRAL; low/high bounds)
  f_T(T)  Arrhenius, Ea 45 kJ/mol (26-71 band, water diffusion in epoxy, ev. sec. 12.2).
          Option (a), Ade 15 Nov (design note sec. 17): NO thermal speed-up at or below the coating's rated limit for the
          soil (T_wet in sabkha / wet ground, T_dry otherwise); above it, Arrhenius counted from the limit,
          f = exp(Ea/R (1/T_lim - 1/T)). Basis: Fore & Varughese 2006 (FBE 28 y at ~50 C in good condition: the old
          clock, referenced to 30 C for every coating, put it at the floor); Kehr & Enos 2000 (FBE good below 65 C);
          failures above the limit (Morsi 1998 FBE + HSS 90 C; 3LPP 110 C Abu Dhabi; high-Tg FBE 95-110 C, Sue & Chang).
          Coatings with no limit in the catalogue (coal tar) get no thermal speed-up (stated). Joints: the same rule
          with the joint coating's T_limit. Switch: "T1" in CPSIM_COATING_FIXES (default on).
          Reference changed from the design note's 25 C to 30 C (= cpsim.soil.T_REF_C, the typical Saudi soil
          temperature at pipe depth that the field anchors were measured at), so a normal buried line ages at the
          catalogue rate and only hot lines age faster. Recorded in the design note.
  r_dist(t) = R_floor + (r_dist,0 - R_floor) exp(-alpha t_e)   (floor added 14 Nov, ev. sec. 18.1)
  n_hol(t)  = min(cap, n_hol,0 exp(alpha_h t_e))              (alpha_h 0.05, cap 100/km, ev. sec. 18.1)

Field joints (D5, D13): P_fail(t) = P_max(S) [1 - exp(-(t_j/tau)^beta)], t_j = f_T * t.
  tau = 8 y (FBE / liquid epoxy joints), 12 y (tape / heat-shrink sleeve): Aramco 'effective service life'
  (Dakwar et al., AMPP C2025-00150), read as the characteristic life (assumption). beta 3 (assumed S-shape, 2-4).
  P_max (fix F1, 15 Nov, ev. sec. 19.1): 0.02 normal ground -> 0.05 wet (saturation 0.3 -> 0.8, or rho < 20 when
  no Soil is given), from Saudi repair shares (Almalki 2025 Table 6: 0.6 % of joints on FBE lines, 1.1 % on the tape
  line after 36-50 y) x2-3 for failed-but-not-yet-corroded joints. Above the joint coating's temperature limit P_max
  returns to 0.45 -> 0.70 (massive failures of hot sleeves: Morsi 1998, Melot/Total 2009). The earlier 0.45-0.70 for
  all joints misread Wang et al. 2018, whose 58 % is among ILI-flagged excavations, not all joints.
  A failed non-shielding joint adds a holiday; a failed shielding joint is a shielded-risk site.

Uncertainty band (fix F3, 15 Nov, ev. sec. 19.3-19.4): band "low" / "high" are the coating states at the 10th / 90th
percentile of R_eff over N_SAMPLE parameter sets drawn independently from per-type ranges (SAMPLE_RANGES: R0, alpha,
floor, holiday size, holiday growth, joint P_max scale, soil-ageing law 1:2:1), not the old corners where every
pessimistic value was stacked. BAND_METHOD = "corner" restores the old behaviour (traceability). "central" is the
deterministic catalogue path in both methods.

Extruded PE in wet terrain (fix F2, 15 Nov, ev. sec. 19.2): where saturation >= 0.8 or rho < 20 the extruded-PE
entry uses wet_alpha / wet_floor (Aramco P3: fine in dry/rocky ground, massive failure in wadi + sabkha; mastic
adhesive loses shear strength when hot). wet_floor 250 ohm m2 is anchored to corridor segment 5 (calibration).

Shielding risk (D8, design sec. 7.3 table; ev. sec. 12.4, 17.1). Refinement made while coding (recorded in the
design note): water at the steel has THREE classes, not two:
  dry       saturation < 0.3 and no wet-dry season: corrosion is water-limited (FBE fine 22 y in dry Gulf soil,
            Al-Sahari & Toor 2022; sand corrosion threshold S_r ~0.5, Azoor via the 2026 review) -> at most moderate
  stagnant  saturation >= 0.8, flow < 1 m/day, no wet-dry: chemistry protects if the holiday is <= -1.08 V
            (Perdomo & Song 2000)
  renewed   wet-dry season, flow >= 1 m/day, or moist unsaturated (0.3-0.8): fresh O2 -> high for shielding classes

Everything here is a rule built from the cited evidence, not a calibrated statistical model; evidence scores are in
ev. sec. 14. No value in this file is fitted to the validation data sets of ev. sec. 13.6.
"""
import os
from dataclasses import dataclass, field, replace
from typing import Optional
import numpy as np

from .ageing import SOIL_CENTRAL, SOIL_LOW, SOIL_HIGH, SoilAgeing

R_GAS = 8.314
EA_COAT = 45e3            # J/mol, central (ev. sec. 12.2: 26-71 kJ/mol, typical 45-50)
EA_BAND = (26e3, 71e3)
T_REF_COAT_C = 30.0
DE_CONV = 0.45            # V, ADNOC AGES-SP-07-001 Table 6 note ii (-0.95 - (-0.50))
J_H_CONV = 0.0356         # A/m2, holiday current density at -0.95 V (T5 median; cpsim.ageing.effective_resistance)
OVERPROTECT_V = -1.20     # V CSE IR-free: disbondment grows beyond this (Trautman 1998; Papavinasam; ev. sec. 13.5)
SHIELD_OK_V = -1.08       # V CSE IR-free at the holiday: crevice chemistry protective (Perdomo & Song 2000)
SHIELD_WEAK_V = -0.93     # V CSE: 'may not achieve adequate' modification (Perdomo & Song 2000)
JOINT_LEN_M = 12.0
BAND = ("low", "central", "high")      # low = pessimistic coating (fast ageing, low resistance, many holidays)
# reporting (15 Nov, design note sec. 14): main band P10 / P90 ("low" / "high", fixed before validation); sensitivity
# P5 / P95 (appendix); design value = the high-demand edge ("low" = P10 of coating resistance).
# Expected case for Saudi lines = "central" (Ade's decision 15 Nov, option b of sec. 14.3): the ADNOC-anchored path fits
# the Aramco corridor (test 1: 14 / 49 km vs field 10 / 40) where the sampled P50 does not (37 / 100 km); P50 is shown
# as the median of the wider, mostly non-Saudi population behind the band.
EXPECTED_CASE = "central"
REPORT_BANDS = ("p05", "low", "p50", "central", "high", "p95")
# fixes of 15 Nov (design note sec. 12-13), switchable to re-run each step: CPSIM_COATING_FIXES="F3" / "F3,F1" / ...
# default: all three. F3 = sampled band, F1 = joint P_max from Saudi data, F2 = extruded-PE wet state.
FIXES = frozenset(f.strip() for f in os.environ.get("CPSIM_COATING_FIXES", "F1,F2,F3,T1").split(",") if f.strip())
# T1 = temperature clock option (a) of design note sec. 17 (15 Nov)


@dataclass(frozen=True)
class CoatingType:
    name: str
    r_film: float                  # ohm m2, intact film (lab, wet)
    R0: tuple                      # ohm m2 effective at age 0 (ADNOC/ISO 0.45 V convention): (low, central, high)
    alpha: tuple                   # 1/y ageing rate of the distributed part: (high-ageing, central, low-ageing)
    shield: str                    # low | moderate | high (PRCI class via Dakwar 2026 Table 8)
    T_dry: Optional[float]         # C, max service temperature dry soil
    T_wet: Optional[float]         # C, max service temperature sabkha / immersed
    bonded: bool                   # bonded coatings do not wrinkle under soil stress
    life_y: float                  # y, effective life used only in the disbondment points rule
    source: str
    wet_alpha: Optional[tuple] = None   # (low, central, high-band) alpha in wet terrain (fix F2), None = same as dry
    wet_floor: Optional[tuple] = None   # (low, central, high-band) floor in wet terrain (fix F2)
    T_caution: Optional[float] = None   # C, above this a stated warning is reported (mechanism not modelled)
    caution: str = ""


@dataclass(frozen=True)
class JointType:
    name: str
    tau_y: float
    shield: str
    T_limit: Optional[float]
    bonded: bool
    source: str


# ---- catalogue (design sec. 3; every value with its source) --------------------------------------------------------
TYPES = {
    "FBE": CoatingType(
        "FBE", 1e7, (4.5e3, 2.25e4, 5.0e4), (0.11, 0.07, 0.05), "low", 93.0, 65.0, True, 20.0,
        "R0: ADNOC AGES-SP-07-001 T6 22,500 (central, D11); Aramco SAES-X-400 0.10 mA/m2 -> 4,500 (pessimistic); "
        "Kennelley 1993 new-FBE fit ~5e4 (optimistic). alpha: ev. sec. 5 cluster 0.05-0.11. Film: MECC2023-20099 "
        "1-5e11 ohm cm2. T: SAES-H-002 APCS-104A 93 C dry / 65 C sabkha. Shield: low (Norsworthy 2009; Kehr)."),
    "liquid_epoxy": CoatingType(
        "liquid epoxy", 1e7, (6.0e2, 2.25e3, 5.0e3), (0.11, 0.07, 0.05), "low", 120.0, 90.0, True, 15.0,
        "R0: ISO/ADNOC 0.2 mA/m2 -> 2,250; Aramco 0.75 mA/m2 -> 600; ADNOC T6 final 5,000. T: SAES-H-002 APCS-113A "
        "120/90 C. Shield: low (Al-Borno MECC2018; Dakwar 2026 T8)."),
    "3LPE": CoatingType(
        "3LPE", 1e13, (3.0e4, 4.5e5, 3.0e6), (0.09, 0.07, 0.05), "moderate", 80.0, 80.0, True, 25.0,
        "R0: ADNOC T6 450,000; Neizvestny 2026 'satisfactory' floor 3e4 and 'excellent' 3e6. alpha: Neizvestny 2025 "
        "0.05-0.09 (field 3LPE). Film: HDPE ~1e17 ohm cm2. T: ADNOC AGES-SP-07-002 80 C. Shield: moderate (Dakwar T8)."),
    "extruded_PE": CoatingType(
        "extruded PE (2-layer)", 1e13, (3.0e4, 4.5e5, 3.0e6), (0.16, 0.10, 0.07), "high", 60.0, 60.0, False, 15.0,
        "LOW EVIDENCE. R0 as 3LPE (no data). alpha above 3LPE: Aramco P3 lost adhesion, severe damage in sabkha/wadi "
        "(Almalki 2025). T 60 C assumed (PE-adhesive systems). Shield: high (Dakwar T8; Almalki 2025). "
        "WET TERRAIN (F2, 15 Nov): alpha 0.20/0.16/0.10, floor 100/250/500 (Almalki P3 seg. 5 wadi+sabkha: 11.6 % of "
        "joints repaired, ~250 ohm m2 if all delivered current was needed; Guan 2007: mastic adhesive lap shear "
        "0.5-1 N/cm2 at 70 C). Calibration, low evidence.",
        wet_alpha=(0.20, 0.16, 0.10), wet_floor=(100.0, 250.0, 500.0)),
    "PE_tape": CoatingType(
        "PE tape", 1e10, (2.0e3, 1.0e4, 5.0e4), (0.16, 0.10, 0.07), "high", 55.0, 55.0, False, 12.0,
        "R0 central 1e4 with alpha 0.10 -> ~820 at 25 y, inside McKelvey 2025 aged range 300-5,000 and near Aramco "
        "design 1.25 mA/m2 (~360). T: 50-60 C (Al-Sahari & Toor 2022). Shield: high; wrinkles (Papavinasam 2009)."),
    "coal_tar": CoatingType(
        "coal tar / asphalt enamel", 3e5, (3.0e3, 1.0e4, 3.0e4), (0.10, 0.07, 0.05), "moderate", None, None, False, 20.0,
        "r_film: von Baeckmann T5-1 bitumen ~3e5. R0 ~1e4 in service (von Baeckmann). alpha 0.07 -> ~300 at 50 y "
        "(McKelvey 2025 300-5,000). Shield: moderate; cracked old coal tar can become non-shielding (Norsworthy 09116)."),
}
# C6 additions (15 Nov, design note sec. 15; ev. sec. 20). LOW EVIDENCE: same ageing values as the parent type (no
# data that they age differently); only the service limits differ.
TYPES["FBE_HT"] = replace(
    TYPES["FBE"], name="FBE high-Tg (APCS-104B)", T_dry=125.0, T_wet=90.0,
    source="As FBE (104A) for resistance and ageing (no data otherwise). T: SAES-H-002 (2012) APCS-104B 125 C dry / "
           "90 C sabkha, 'hot operating pipe such as Khuff and gas pipeline'. Sue & Chang (PHMSA c. 2009): high-Tg FBE "
           "wet adhesion falls fast at 95-110 C; CD 7.5 mm at 110 C vs 5.0 at 95 C (28 d). LOW EVIDENCE.")
TYPES["3LPP"] = replace(
    TYPES["3LPE"], name="3LPP", T_dry=105.0, T_wet=105.0, T_caution=100.0,
    caution="3LPP above ~100 C: topcoat cracking by thermo-oxidative embrittlement is not modelled; 3LPP cracked at 110 C "
            "in Abu Dhabi after 4 y (Sue & Chang, PHMSA c. 2009)",
    source="As 3LPE for resistance and ageing (no 3LPP field CP data). T: SAES-H-002 (2012) APCS-115 -20 to 105 C, "
           "'particularly in Subkha and for elevated temperatures'; ADNOC AGES-SP-07-002 110 C. Shield: moderate "
           "('three-layer polyolefin', Dakwar 2026 T8; note 'polypropylene' alone is listed high). LOW EVIDENCE.")

JOINTS = {
    "FBE": JointType("FBE joint", 8.0, "low", 93.0, True, "tau: Dakwar 2025 FBE + elastomeric 8 y (assumption)."),
    "liquid_epoxy": JointType("liquid epoxy joint", 8.0, "low", 90.0, True, "tau 8 y as FBE joint (assumption)."),
    "HSS": JointType("heat-shrink sleeve", 12.0, "high", 55.0, False,
                     "tau: Dakwar 2025 tape + HSS 12 y. T: ADNOC lab failure at 55 C (Morsi 1998); Total 50-60 C."),
    "tape": JointType("tape joint", 12.0, "high", 55.0, False, "tau: Dakwar 2025 12 y; T 50-60 C."),
    "visco_elastic": JointType("visco-elastic + tape (APCS-113C)", 12.0, "moderate", 70.0, False,
                               "LOW EVIDENCE: tau 12 y assumed; T: SAES-H-002 113C 70 C; shielding uncertain. "
                               "Saudi default buried girth-weld coating (SAES-H-002 2012 sec. 5.4.2; C6 default)."),
    # C6 additions (15 Nov)
    "FBE_HT": JointType("FBE 104B girth weld (hot lines)", 8.0, "low", 125.0, True,
                        "LOW EVIDENCE: tau as FBE joint; T: SAES-H-002 sec. 5.4.2 note 2, APCS-104B on hot lines, 125 C."),
    "PP_sleeve": JointType("3LPP heat-shrink sleeve (09-SAMSS-114)", 12.0, "high", 105.0, False,
                           "LOW EVIDENCE: tau as HSS; T limit set to the 3LPP limit (sleeve rating in 09-SAMSS-114 not "
                           "accessible); shielding high as HSS (Dakwar 2026 T8)."),
}

# holidays per km at construction (D12): good = Neizvestny 2026 (1.45/km, controlled 3LPE), poor = Masilela &
# Pereira (19/km per pipe, new FBE before repair), average 5/km (between; default)
HOLIDAYS_PER_KM = {"good": 1.5, "average": 5.0, "poor": 19.0}
BACKFILL_FACTOR = {"padded": 1.0, "native_sand": 1.0, "rock": 2.0}   # rock x2: ASSUMPTION (no data, ev. sec. 13.2)
# holiday growth and cap (ev. sec. 18.1, 14 Nov): average 5/km new -> ~50/km after ~45 y on old lines (Saudi ~4/km/line,
# Gasunie 52-70/km, Aramco worst 60/km) -> alpha_h ~0.05 /y (0.03-0.08); cap ~100/km (70-200). Replaces the first
# build's 0.097 /y (inherited from the old law, gave 17,000/km in sabkha at 30 y)
ALPHA_H = (0.08, 0.05, 0.03)
HOL_CAP = (200.0, 100.0, 70.0)
# floor of the distributed-degradation resistance (ev. sec. 18.1): measured old-line current densities cluster at
# 0.4-0.9 mA/m2 (GAIL coal tar 30-42 y; Aramco sabkha 0.86) -> 500-1,100 ohm m2; lowest credible ~100-300
R_FLOOR = (100.0, 500.0, 1000.0)
D_HOL = (0.07, 0.03, 0.01)         # m: central ~7 cm2 (dug defects 4.7-42 cm2, Neizvestny 2026); low band = bigger
# joint P_max (fix F1, 15 Nov, ev. sec. 19.1): Saudi repairs x2-3; over the joint coating's T limit: massive (Wang
# 0.45-0.70, Morsi, Total). Old values P_MAX_DRY/WET = 0.45/0.70 for every joint misread Wang 2018.
P_MAX_HOT_DRY, P_MAX_HOT_WET = 0.45, 0.70
P_MAX_DRY, P_MAX_WET = (0.02, 0.05) if "F1" in FIXES else (P_MAX_HOT_DRY, P_MAX_HOT_WET)
BETA_JOINT = (2.0, 3.0, 4.0)

# ---- sampled uncertainty band (fix F3, 15 Nov) ---------------------------------------------------------------------
BAND_METHOD = "sampled" if "F3" in FIXES else "corner"   # "sampled" (percentile states) | "corner" (old)
N_SAMPLE = 200
SAMPLE_SEED = 15
BAND_PCT = {"p05": 5.0, "low": 10.0, "p50": 50.0, "high": 90.0, "p95": 95.0}
# ranges drawn independently (log-uniform for R0, floor, d_hol, p_max_scale; uniform for alpha, alpha_h).
# FBE from FBE-specific field evidence (ev. sec. 19.3-19.4): R0 1e4-2e5 (ADNOC/ISO design 22,500 to Banach/Kehr best
# lines ~1e5+), alpha 0.03-0.10 (ADNOC operational 0.031 to ISO design 0.10; Banach 0.078), floor 300-1,000 (lowest
# credible aged 300, McKelvey). Other types: the catalogue's own low-high values; floor 100-1,000 for non-bonded.
SAMPLE_RANGES = {
    "FBE": dict(R0=(1.0e4, 2.0e5), alpha=(0.03, 0.10), floor=(300.0, 1000.0)),
    "liquid_epoxy": dict(R0=(6.0e2, 5.0e3), alpha=(0.05, 0.11), floor=(300.0, 1000.0)),
    "3LPE": dict(R0=(3.0e4, 3.0e6), alpha=(0.05, 0.09), floor=(300.0, 1000.0)),
    "3LPP": dict(R0=(3.0e4, 3.0e6), alpha=(0.05, 0.09), floor=(300.0, 1000.0)),        # as 3LPE (C6, 15 Nov)
    "FBE_HT": dict(R0=(1.0e4, 2.0e5), alpha=(0.03, 0.10), floor=(300.0, 1000.0)),      # as FBE (C6, 15 Nov)
    "extruded_PE": dict(R0=(3.0e4, 3.0e6), alpha=(0.07, 0.16), floor=(100.0, 1000.0),
                        wet_alpha=(0.10, 0.20), wet_floor=(100.0, 500.0)),
    "PE_tape": dict(R0=(2.0e3, 5.0e4), alpha=(0.07, 0.16), floor=(100.0, 1000.0)),
    "coal_tar": dict(R0=(3.0e3, 3.0e4), alpha=(0.05, 0.10), floor=(100.0, 1000.0)),
}
SAMPLE_COMMON = dict(d_hol=(0.01, 0.07), alpha_h=(0.03, 0.08), p_max_scale=(0.5, 3.0))


def _bi(band):
    return {"low": 0, "central": 1, "high": 2, "p05": 0, "p95": 2, "p50": 1}[band]


def f_T(T_C, Ea=EA_COAT, Tref_C=T_REF_COAT_C):
    """Arrhenius factor on the ageing clock (1 at the reference temperature)."""
    return float(np.exp(Ea / R_GAS * (1.0 / (Tref_C + 273.15) - 1.0 / (T_C + 273.15))))


def holiday_fraction(n_per_km, d_hol, D):
    """Bare area fraction from n holidays per km of diameter d_hol on a pipe of outside diameter D."""
    return n_per_km * np.pi * d_hol ** 2 / 4.0 / (np.pi * D * 1000.0)


def effective_resistance(r_c, f, dE=DE_CONV, j_h=J_H_CONV):
    """ADNOC / ISO 'average coating resistance' dE / j_total (same convention as cpsim.ageing)."""
    return dE / ((1.0 - f) * dE / r_c + f * j_h)


@dataclass
class Coating:
    """Coating inputs for one line (or one segment). Overrides (measured data) replace the catalogue (D4)."""
    type: str = "FBE"
    joint: str = "HSS"
    age_y: float = 0.0
    T_C: Optional[float] = None          # operating temperature at the coating; None = the soil's T_C
    quality: str = "average"             # good | average | poor (D12)
    backfill: str = "native_sand"        # padded | native_sand | rock
    joint_len_m: float = JOINT_LEN_M
    band: str = "central"                # low (pessimistic) | central | high
    soil_ageing: Optional[SoilAgeing] = None   # None = by band: low->SOIL_HIGH, central->SOIL_CENTRAL, high->SOIL_LOW
    Ea: Optional[float] = None
    d_hol: Optional[float] = None
    # measured-data overrides (D4)
    R_eff_measured: Optional[float] = None     # ohm m2 effective (0.45 V convention) at age R_measured_age_y
    R_measured_age_y: Optional[float] = None
    n_hol_measured: Optional[float] = None     # holidays per km (DCVG) at the current age
    alpha_measured: Optional[float] = None     # 1/y from a rectifier-current history
    joint_fail_measured: Optional[float] = None  # fraction of joints failed at the current age (digs)
    # parameter overrides used by the sampled band (fix F3); also usable directly
    R_floor: Optional[float] = None            # ohm m2 floor of the distributed part
    alpha_h: Optional[float] = None            # 1/y holiday growth
    p_max_scale: Optional[float] = None        # multiplies the joint P_max

    def ctype(self):
        return TYPES[self.type]

    def jtype(self):
        return JOINTS[self.joint] if self.joint else None


def _soil_ageing(c):
    if c.soil_ageing is not None:
        return c.soil_ageing
    return {"low": SOIL_HIGH, "central": SOIL_CENTRAL, "high": SOIL_LOW, "p05": SOIL_HIGH, "p50": SOIL_CENTRAL,
            "p95": SOIL_LOW}[c.band]


def _water_class(soil, wet_dry):
    if soil is None:
        return "unknown"
    S, q = float(soil.saturation), float(soil.flow_m_day)
    if wet_dry or q >= 1.0 or 0.3 <= S < 0.8:
        return "renewed"
    if S >= 0.8:
        return "stagnant"
    return "dry"


def _p_max(soil, rho=None, hot=False):
    lo, hi = (P_MAX_HOT_DRY, P_MAX_HOT_WET) if hot else (P_MAX_DRY, P_MAX_WET)
    if soil is None:
        if "F1" in FIXES and rho is not None and rho < 20.0:
            return hi
        return 0.5 * (lo + hi)
    s = np.clip((float(soil.saturation) - 0.3) / 0.5, 0.0, 1.0)
    return lo + (hi - lo) * s


def _state_det(c, soil=None, D=0.273, rho=None, wet_dry=False):
    """Deterministic coating state: catalogue values of the band index (central, or the old corners), with any
    overrides on the Coating."""
    ct, jt, b = c.ctype(), c.jtype(), _bi(c.band)
    if rho is None:
        rho = float(soil.resistivity()) if soil is not None else 100.0
    if not np.isfinite(rho):
        raise ValueError("soil resistivity is undefined: give the Soil ions, tds, extract_ec or rho_measured")
    T = c.T_C if c.T_C is not None else (float(soil.T_C) if soil is not None else T_REF_COAT_C)
    Ea = c.Ea if c.Ea is not None else EA_COAT
    k = float(_soil_ageing(c).k(rho))
    # wet terrain (sabkha / saturated / conductive): temperature limits, extruded-PE wet state (F2), joint P_max (F1)
    wet = soil is not None and (float(soil.saturation) >= 0.8 or rho < 20.0)       # temperature limits (as before)
    wet_terrain = (soil is not None and float(soil.saturation) >= 0.8) or rho < 20.0  # also without a Soil (F2)
    T_lim = ct.T_wet if wet else ct.T_dry
    over_T = T_lim is not None and T > T_lim
    joint_over_T = jt is not None and jt.T_limit is not None and T > jt.T_limit
    # temperature clock: option (a) T1 (no speed-up up to the rated limit) or the old common Arrhenius from 30 C
    if "T1" in FIXES:
        fT = float(f_T(T, Ea, Tref_C=T_lim)) if over_T else 1.0
        fT_j = float(f_T(T, Ea, Tref_C=jt.T_limit)) if joint_over_T else 1.0
    else:
        fT = fT_j = float(f_T(T, Ea))
    te = k * fT * c.age_y
    wet_state = wet_terrain and ct.wet_alpha is not None and "F2" in FIXES
    alpha_cat = ct.wet_alpha[b] if wet_state else ct.alpha[b]
    alpha = c.alpha_measured if c.alpha_measured is not None else alpha_cat
    d_hol = c.d_hol if c.d_hol is not None else D_HOL[b]
    alpha_h = c.alpha_h if c.alpha_h is not None else ALPHA_H[b]
    # --- discrete holidays ---
    n0 = HOLIDAYS_PER_KM[c.quality] * BACKFILL_FACTOR[c.backfill]
    n_body = min(HOL_CAP[b], n0 * np.exp(alpha_h * te))
    # --- joints ---
    jpk = 1000.0 / c.joint_len_m
    t_j = fT_j * c.age_y
    pmax = _p_max(soil, rho, hot=joint_over_T) * (c.p_max_scale if c.p_max_scale is not None else 1.0)
    pmax = min(pmax, 1.0)
    if c.joint_fail_measured is not None:
        p_fail = float(c.joint_fail_measured)
    elif jt is not None:
        p_fail = pmax * (1.0 - np.exp(-(t_j / jt.tau_y) ** BETA_JOINT[b]))
    else:
        p_fail = 0.0
    failed = jpk * p_fail
    shielded_joints = failed if (jt is not None and jt.shield in ("high", "moderate")) else 0.0
    n_hol = n_body + (failed if (jt is not None and jt.shield == "low") else 0.0)
    if c.n_hol_measured is not None:
        n_hol = float(c.n_hol_measured)
    f = float(holiday_fraction(n_hol, d_hol, D))
    f0 = float(holiday_fraction(n0, d_hol, D))
    # --- distributed degradation, anchored so R_eff(age 0) = R0 (D11) or to the measured value ---
    if c.R_eff_measured is not None:
        t_m = c.R_measured_age_y if c.R_measured_age_y is not None else c.age_y
        R_anchor, t_anchor = float(c.R_eff_measured), k * fT * t_m
        f_anchor = float(holiday_fraction(min(HOL_CAP[b], n0 * np.exp(alpha_h * t_anchor)), d_hol, D))
    else:
        R_anchor, t_anchor, f_anchor = ct.R0[b], 0.0, f0
    g_tot = (DE_CONV / R_anchor - f_anchor * J_H_CONV) / ((1.0 - f_anchor) * DE_CONV)   # 1 / r_c at the anchor
    r_anchor = 1.0 / max(g_tot - 1.0 / ct.r_film, 1e-12)          # distributed resistance at the anchor
    floor_cat = ct.wet_floor[b] if wet_state else R_FLOOR[b]
    r_fl = min(c.R_floor if c.R_floor is not None else floor_cat, r_anchor)
    r_dist0 = r_fl + (r_anchor - r_fl) * np.exp(alpha * t_anchor)   # back to age 0 on the floored law
    r_dist = r_fl + (r_dist0 - r_fl) * np.exp(-alpha * te)
    g_dist = 1.0 / r_dist
    r_c = 1.0 / (1.0 / ct.r_film + g_dist)
    R_eff = float(effective_resistance(r_c, f))
    j_design = DE_CONV / R_eff * 1e3      # mA/m2 in the 0.45 V convention
    return dict(
        type=ct.name, joint=(jt.name if jt else None), age_y=c.age_y, band=c.band, T_C=T, rho=rho,
        k_soil=k, f_T=fT, f_T_joint=fT_j, t_eff=te, alpha=alpha, R_floor=float(r_fl),
        r_c=float(r_c), f_hol=f, d_hol=float(d_hol), R_eff=R_eff, j_design_mA_m2=float(j_design),
        n_hol_per_km=float(n_hol), n_hol_body_per_km=float(n_body), joints_per_km=jpk, joint_fail=float(p_fail),
        joints_failed_per_km=float(failed), shielded_joints_per_km=float(shielded_joints),
        water=_water_class(soil, wet_dry), T_limit=T_lim, over_T_limit=bool(over_T), joint_over_T=bool(joint_over_T),
        caution=(ct.caution if ct.T_caution is not None and T >= ct.T_caution else ""),
        wet_or_sabkha=bool(wet), wet_state=bool(wet_state), joint_p_max=float(pmax), shield_class=ct.shield, joint_shield=(jt.shield if jt else None),
        bonded=ct.bonded, joint_bonded=(jt.bonded if jt else None))


_SAMPLES = {}


def band_samples(c, n=None, seed=None):
    """Parameter sets for the sampled band (fix F3): list of dicts of Coating overrides, drawn independently from
    SAMPLE_RANGES[type] and SAMPLE_COMMON (log-uniform for R0, floor, d_hol, p_max_scale; uniform for alpha, alpha_h;
    soil-ageing law high/central/low with probability 1/4, 1/2, 1/4). Fixed seed: the same sets for every age and soil.
    Measured overrides on the Coating are kept (not sampled)."""
    n = n or N_SAMPLE
    seed = SAMPLE_SEED if seed is None else seed
    key = (c.type, n, seed)
    if key not in _SAMPLES:
        rng = np.random.default_rng(seed)
        r = SAMPLE_RANGES[c.type]
        logu = lambda lo_hi: np.exp(rng.uniform(np.log(lo_hi[0]), np.log(lo_hi[1]), n))
        uni = lambda lo_hi: rng.uniform(lo_hi[0], lo_hi[1], n)
        d = dict(R0=logu(r["R0"]), alpha=uni(r["alpha"]), floor=logu(r["floor"]),
                 d_hol=logu(SAMPLE_COMMON["d_hol"]), alpha_h=uni(SAMPLE_COMMON["alpha_h"]),
                 p_max_scale=logu(SAMPLE_COMMON["p_max_scale"]),
                 soil=rng.choice(3, n, p=[0.25, 0.5, 0.25]))
        if "wet_alpha" in r:
            d["wet_alpha"], d["wet_floor"] = uni(r["wet_alpha"]), logu(r["wet_floor"])
        _SAMPLES[key] = d
    return _SAMPLES[key]


def _sample_coating(c, d, i, wet_state):
    laws = (SOIL_HIGH, SOIL_CENTRAL, SOIL_LOW)
    kw = dict(band="central")
    if c.R_eff_measured is None:
        kw.update(R_eff_measured=float(d["R0"][i]), R_measured_age_y=0.0)
    if c.alpha_measured is None:
        kw["alpha_measured"] = float(d["wet_alpha"][i] if wet_state else d["alpha"][i])
    if c.R_floor is None:
        kw["R_floor"] = float(d["wet_floor"][i] if wet_state else d["floor"][i])
    if c.d_hol is None:
        kw["d_hol"] = float(d["d_hol"][i])
    if c.alpha_h is None:
        kw["alpha_h"] = float(d["alpha_h"][i])
    if c.p_max_scale is None:
        kw["p_max_scale"] = float(d["p_max_scale"][i])
    if c.soil_ageing is None:
        kw["soil_ageing"] = laws[int(d["soil"][i])]
    return replace(c, **kw)


def state(c, soil=None, D=0.273, rho=None, wet_dry=False):
    """Coating state of one segment. soil: cpsim.soil.Soil (resistivity, saturation, flow, temperature); rho overrides
    the soil resistivity for the ageing clock. Returns a dict with the CP fields and the report items.
    band "central": catalogue path. band "low" / "high": with BAND_METHOD "sampled" (default), the state of the
    parameter set at the 10th / 90th percentile of R_eff (fix F3); with "corner", the old corner values.
    The sampled state also carries R_eff_P10_P50_P90."""
    if c.band == "central" or BAND_METHOD == "corner":
        # corner method: p05 / p95 = the low / high corners, p50 = central (old behaviour has no percentiles)
        return _state_det(c, soil=soil, D=D, rho=rho, wet_dry=wet_dry)
    probe = _state_det(replace(c, band="central"), soil=soil, D=D, rho=rho, wet_dry=wet_dry)
    d = band_samples(c)
    sts = [_state_det(_sample_coating(c, d, i, probe["wet_state"]), soil=soil, D=D, rho=rho, wet_dry=wet_dry)
           for i in range(len(d["R0"]))]
    R = np.array([s["R_eff"] for s in sts])
    target = np.percentile(R, BAND_PCT[c.band])
    i = int(np.argmin(np.abs(R - target)))
    st = dict(sts[i])
    st["band"] = c.band
    st["R_eff_P10_P50_P90"] = tuple(float(v) for v in np.percentile(R, [10, 50, 90]))
    st["sample_index"] = i
    return st


def apply_coating(case, c, soil=None, rho=None, wet_dry=False):
    """Main-model link for one segment: copy of `case` with r_c, f_hol, d_hol from the coating model.
    Call BEFORE cpsim.params.apply_soil (apply_soil divides f_hol by the deposit factor)."""
    st = state(c, soil=soil, D=case.D, rho=rho, wet_dry=wet_dry)
    return case.copy(r_c=st["r_c"], f_hol=st["f_hol"], d_hol=st["d_hol"]), st


class _CoatingField:
    """Picklable callable: one coating-state field (r_c, f_hol or d_hol) along a line whose resistivity rho(x) varies
    (no Soil objects, e.g. the mixed route C). States are cached per distinct resistivity value."""
    def __init__(self, rho, c, D, key):
        self.rho, self.c, self.D, self.key, self._cache = rho, c, D, key, {}

    def __call__(self, x):
        r = np.atleast_1d(np.asarray(self.rho(x), dtype=float))
        out = np.empty_like(r)
        for v in np.unique(r):
            if v not in self._cache:
                self._cache[v] = state(self.c, D=self.D, rho=float(v))[self.key]
            out[r == v] = self._cache[v]
        return out


def apply_coating_field(case, c):
    """Coating state for a case given by resistivity only (scalar or callable rho_soil): every point ages on its own
    soil clock k(rho(x)). Joint P_max uses the unknown-saturation value. Returns a copy of case (re-run plan R3)."""
    rho = case.rho_soil
    if callable(rho):
        return case.copy(**{k: _CoatingField(rho, c, case.D, k) for k in ("r_c", "f_hol", "d_hol")})
    st = state(c, D=case.D, rho=float(rho))
    return case.copy(r_c=st["r_c"], f_hol=st["f_hol"], d_hol=st["d_hol"])


def apply_coating_route(case, route, c, wet_dry=None, deposits=True, scaling="physics", coatings=None):
    """Soil route + coating: every soil segment gets its own coating state (soil-dependent ageing, saturation for the
    joints), then the soil link (cpsim.params.apply_route) is applied. coatings: optional list of Coating, one per
    segment (different coating types along the line); wet_dry: optional list of bools per segment."""
    from .params import apply_route, apply_soil
    n = len(route.soils)
    cs = coatings if coatings is not None else [c] * n
    wd = wet_dry if wet_dry is not None else [False] * n
    sts = [state(ci, soil=s, D=case.D, wet_dry=w) for ci, s, w in zip(cs, route.soils, wd)]
    rc = np.array([s["r_c"] for s in sts])
    fc = np.array([s["f_hol"] for s in sts])
    dh = np.array([s["d_hol"] for s in sts])
    # deposit factor per segment (apply_soil divides f_hol by it): take it from a unit holiday fraction
    kdep = np.array([apply_soil(case.copy(f_hol=1.0), s, deposits=deposits, scaling=scaling).f_hol for s in route.soils])
    out = apply_route(case.copy(f_hol=1.0), route, deposits=deposits, scaling=scaling)
    step = lambda arr: (lambda x, a=arr: a[route.index(x)])
    d_field = step(dh) if np.ptp(dh) > 0 else float(dh[0])
    return out.copy(r_c=step(rc), f_hol=step(fc * kdep), d_hol=d_field), sts


# ---- risk rules ---------------------------------------------------------------------------------------------------
_LEVEL = ["low", "moderate", "high"]


def _up(level, n=1):
    return _LEVEL[min(2, _LEVEL.index(level) + n)]


def shielding_risk(shield_class, water, E_hol_max, over_T=False):
    """Design sec. 7.3 table (with the dry class added while coding). E_hol_max: least negative IR-free holiday
    potential in the segment (V CSE), from the CP model. Returns (level, rate_mm_y (lo, hi), reasons)."""
    why = []
    if shield_class == "low":
        lvl, rate = "low", (0.0, 0.025)
        why.append("coating lets CP through when disbonded (pH 9-12 under blisters; Norsworthy 2009)")
    elif water == "dry":
        lvl, rate = ("moderate" if shield_class == "high" else "low"), (0.0, 0.05)
        why.append("dry soil: little water reaches the steel under a disbondment (water-limited)")
    elif water == "renewed":
        lvl, rate = "high", (0.15, 0.35)
        why.append("water at the steel is renewed (wet-dry season, flow or moist unsaturated soil): fresh O2 keeps "
                   "corrosion going under a shielding disbondment whatever the potential (Total/GdF; Perdomo 2001)")
    else:   # stagnant or unknown
        if E_hol_max is not None and E_hol_max <= SHIELD_OK_V:
            lvl, rate = ("moderate" if shield_class == "high" else "low"), (0.02, 0.13)
            why.append(f"stagnant saturated water and holiday at {E_hol_max:.2f} V <= -1.08 V: deaeration and high pH "
                       "protect the disbondment (Perdomo & Song 2000)")
        else:
            lvl, rate = ("high" if shield_class == "high" else "moderate"), (0.13, 0.35)
            e = "unknown" if E_hol_max is None else f"{E_hol_max:.2f} V"
            why.append(f"holiday potential {e} not <= -1.08 V: crevice chemistry not established (Perdomo & Song 2000)")
    if over_T and shield_class == "low":
        # Validation sec. 10 (D3, Norsworthy NACE 09043 case 11): hot (~77 C) Saudi FBE in sabkha blistered but had
        # no corrosion beneath -- CP still reaches the steel, so heat raises disbondment (disbondment rule), not
        # shielding. Ade's decision (c), 14 Nov: no step-up for non-shielding coatings.
        why.append("above the coating's temperature limit: more disbondment expected (see disbondment rating), but a "
                   "non-shielding coating still passes CP, so the shielding level is not raised (Norsworthy 2009 case 11)")
    elif over_T:
        lvl = _up(lvl)
        rate = (rate[0] * 2, rate[1] * 2)
        why.append("above the coating's temperature limit: x2 corrosion above 30 C rule of thumb (Total) and faster "
                   "disbondment")
    return lvl, rate, why


def disbondment_likelihood(st, E_min=None, soil_texture=None):
    """Points rule (design sec. 7.3); each point with its reason. 0 low, 1-2 medium, >= 3 high."""
    ct = TYPES[[k for k, v in TYPES.items() if v.name == st["type"]][0]]
    pts, why = 0, []
    t_half = np.log(2.0) / st["alpha"]
    if st["t_eff"] > 2.0 * t_half:
        pts += 1
        why.append(f"effective age {st['t_eff']:.0f} y > two halvings of the coating resistance ({2*t_half:.0f} y)")
    if st["over_T_limit"]:
        pts += 2
        why.append(f"operating {st['T_C']:.0f} C above the coating limit {st['T_limit']:.0f} C (SAES-H-002 / ADNOC)")
    if st["rho"] < 20.0:
        pts += 1
        why.append(f"soil {st['rho']:.3g} ohm m < 20 (sabkha-like; Dakwar 2026 'severe'; salt crystallisation, Castro)")
    if not ct.bonded and soil_texture in ("clay", "loam") or (not ct.bonded and st["rho"] < 20.0):
        pts += 1
        why.append("non-bonded coating in clay/marl/sabkha: soil stress (Papavinasam 2009; KOC)")
    if E_min is not None and E_min < OVERPROTECT_V:
        pts += 1
        why.append(f"over-protection {E_min:.2f} V < -1.20 V IR-free: more cathodic disbondment (Trautman 1998)")
    lvl = "low" if pts == 0 else ("medium" if pts <= 2 else "high")
    return lvl, pts, why


def segment_report(c, soil=None, D=0.273, E_min=None, E_max=None, wet_dry=False, wall_mm=None, rho=None):
    """Coating report for one segment (design sec. 7, ev. sec. 15). E_min / E_max: most / least negative IR-free
    holiday potential in the segment from the CP model (None if not solved yet)."""
    st = state(c, soil=soil, D=D, rho=rho, wet_dry=wet_dry)
    rep = dict(st)
    dl, pts, dwhy = disbondment_likelihood(st, E_min, getattr(soil, "texture", None))
    rep.update(disbondment=dl, disbondment_points=pts, disbondment_reasons=dwhy)
    body = shielding_risk(st["shield_class"], st["water"], E_max, st["over_T_limit"])
    rep.update(body_shielding=body[0], body_rate_mm_y=body[1], body_shielding_reasons=body[2])
    if st["joint_shield"] is not None:
        jt = shielding_risk(st["joint_shield"], st["water"], E_max, st["joint_over_T"])
        rep.update(joint_shielding=jt[0], joint_rate_mm_y=jt[1], joint_shielding_reasons=jt[2])
        if wall_mm and jt[1][1] > 0:
            rep["joint_years_to_20pct_wall"] = (0.2 * wall_mm / jt[1][1], 0.2 * wall_mm / max(jt[1][0], 1e-6))
    notes = []
    if st["type"].startswith("coal tar"):
        notes.append("aged coal tar may now be non-shielding if cracked; check the pH under the coating at digs "
                     "(pH ~10 protected vs pH 5 active, Norsworthy 09116)")
    if st.get("caution"):
        notes.append(st["caution"])
    if c.backfill == "rock":
        notes.append("rock / high-resistance backfill can itself shield CP (Norsworthy 09116; Dakwar 2026)")
    if E_min is not None and E_min < OVERPROTECT_V:
        notes.append("over-protection at holidays: coating damage risk")
    notes.append("potentials cannot show corrosion under shielding disbondments: criteria may be met while it proceeds "
                 "(Norsworthy 09043 case 6)")
    rep["notes"] = notes
    return rep


def format_report(rep):
    """Plain-text lines for one segment report."""
    L = [f"Coating {rep['type']} (joints: {rep['joint']}), age {rep['age_y']:.0f} y, band {rep['band']}",
         f"  ageing clock: soil x{rep['k_soil']:.2f} (rho {rep['rho']:.3g} ohm m), temperature x{rep['f_T']:.2f} "
         f"({rep['T_C']:.0f} C) -> effective age {rep['t_eff']:.1f} y",
         f"  r_c {rep['r_c']:.3g} ohm m2; holidays {rep['n_hol_per_km']:.1f}/km (body {rep['n_hol_body_per_km']:.1f}); "
         f"f_hol {rep['f_hol']:.2e}; d_hol {rep['d_hol']*100:.0f} cm",
         f"  average coating resistance (0.45 V convention) {rep['R_eff']:.3g} ohm m2 = {rep['j_design_mA_m2']:.3f} mA/m2"
         f" (SAES-X-400 design 0.10)",
         f"  joints {rep['joints_per_km']:.0f}/km, failed {100*rep['joint_fail']:.0f} % = {rep['joints_failed_per_km']:.1f}/km"
         f", shielded-risk {rep['shielded_joints_per_km']:.1f}/km",
         f"  water at the steel: {rep['water']}; temperature limit {rep['T_limit']} C"
         f"{' EXCEEDED' if rep['over_T_limit'] else ''}",
         f"  disbondment likelihood: {rep['disbondment']}" + "".join(f"\n    - {w}" for w in rep['disbondment_reasons']),
         f"  shielding risk (body): {rep['body_shielding']}, {rep['body_rate_mm_y'][0]:.2f}-{rep['body_rate_mm_y'][1]:.2f} mm/y"]
    if "joint_shielding" in rep:
        L.append(f"  shielding risk (joints): {rep['joint_shielding']}, {rep['joint_rate_mm_y'][0]:.2f}-"
                 f"{rep['joint_rate_mm_y'][1]:.2f} mm/y" + "".join(f"\n    - {w}" for w in rep['joint_shielding_reasons']))
    L += [f"  note: {n}" for n in rep["notes"]]
    return "\n".join(L)
