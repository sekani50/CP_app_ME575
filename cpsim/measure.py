"""
What field instruments read, as opposed to the true IR-free potential, plus a hydrogen-kinetics variant
benchmarked on laboratory over-protection data.

Source: Brenna, Beretta, Uglietti, Lazzari, Pedeferri & Ormellese (2017), Cathodic protection monitoring of
buried carbon steel pipeline: measurement and interpretation of instant-off potential, Corrosion Engineering,
Science and Technology, doi:10.1080/1478422X.2016.1262096. Carbon steel in 30 ohm m soil-simulating solution,
Luggin-capillary IR-free reference:
  * E_IR-free = -1.064 V CSE: protection current = O2 limiting current, 0.4 A/m2 initial, 0.15 A/m2 after 24 h;
    instant-off equals IR-free within 0.1 s (+54 mV at 1 s).
  * E_IR-free = -1.321 V CSE (over-protection): ~10 A/m2 (H2 evolution, Tafel); instant-off = -1.119 V,
    i.e. ~200 mV more positive than the true IR-free potential, because the hydrogen activation overvoltage
    disappears within milliseconds. Their interpretation (Eq. 5): Delta = b log10(i / i_L,O2), b = 0.12 V/dec.

1. H2 variant: hydrogen Tafel slope 0.12 V/decade (Brenna's value) with i0_H2 chosen per parameter set so that the
   bare-steel current at -1.321 V CSE equals 10 A/m2. Near -0.85 V hydrogen is negligible, so calibration targets
   T1-T3 are (re)checked, not refitted.
2. Instant-off reading: E_read = E_IR-free + beta_H2 * log10(1 + j_H2 / j_O2). When hydrogen dominates this is
   Brenna's Eq. 5 (b log(i / i_L,O2)); when oxygen dominates it tends to E_IR-free (O2 concentration overvoltage
   decays slowly in soil). The reading is monotonic but SATURATES deep in over-protection near the potential
   where H2 and O2 currents are equal (Brenna's Eq. 8), so below that floor an instant-off reading carries
   almost no information about how over-protected the steel is.
3. Mixed instant-off over several defects (equalising currents): area-weighted mean of the defects' IR-free
   potentials (Barlo & Fessler 1983, as used by Brenna et al.).
"""
import numpy as np
from scipy.optimize import brentq

from . import kinetics as kin
from .calibrate import TARGETS

BRENNA = dict(E_O2_lim=-1.064, j_O2_24h=0.15, j_O2_init=0.4, E_over=-1.321, j_over=10.0, E_off_over=-1.119,
              delta_measured=0.202, beta=0.12, rho=30.0)


def h2_variant(case, beta=0.12, E_ref=BRENNA["E_over"], j_ref=BRENNA["j_over"]):
    """Copy of case with beta_H2 = beta and i0_H2 such that j_bare(E_ref) = j_ref."""
    def f(log_i0):
        c = case.copy(beta_H2=beta, i0_H2=10.0 ** log_i0)
        return float(kin.j_bare(np.array([E_ref]), c)[0][0]) - j_ref
    lg = brentq(f, -12.0, 2.0, xtol=1e-10)
    return case.copy(beta_H2=beta, i0_H2=10.0 ** lg)


def meets_targets(case):
    """Calibration targets T1-T3 for one parameter set."""
    Ec = kin.free_corrosion_potential(case)
    j85 = float(kin.j_bare(np.array([-0.85]), case)[0][0])
    fe85 = float(kin.j_components(np.array([-0.85]), case)["Fe"][0])
    lo, hi = TARGETS["E_corr"]
    jl, jh = TARGETS["j085"]
    return bool(lo <= Ec <= hi and jl <= j85 <= jh and fe85 <= TARGETS["jFe085_max"])


def instant_off(E_irfree, case):
    """What an instant-off reading shows for a true IR-free potential (array)."""
    E = np.asarray(E_irfree, dtype=float)
    comp = kin.j_components(E, case)
    return E + case.beta_H2 * np.log10(1.0 + comp["H2"] / np.maximum(comp["O2"], 1e-30))


def reading_floor(case, E_deep=-2.5):
    """Most negative instant-off reading the steel can show (saturation level)."""
    return float(instant_off(np.array([E_deep]), case)[0])


def irfree_from_reading(E_read, case, E_on=None):
    """Invert instant_off: true IR-free potential behind a field instant-off reading (scalar).
    If the ON reading is given, the answer is bounded by it (IR-free cannot be more negative than ON)."""
    lo = -3.0 if E_on is None else E_on
    g = lambda e: float(instant_off(np.array([e]), case)[0]) - E_read
    if g(lo) > 0:
        return lo
    return brentq(g, lo, E_read + 1e-9, xtol=1e-6)


def mixed_off(E_irfree_defects, areas):
    """Area-weighted instant-off over several defects (equalising currents, Barlo & Fessler 1983)."""
    E, A = np.asarray(E_irfree_defects), np.asarray(areas)
    return float(np.sum(E * A) / np.sum(A))
