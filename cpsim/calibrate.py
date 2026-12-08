"""
Set-based calibration of the bare-steel kinetics (Monte Carlo acceptance / "behavioural" sets).

Why set-based: the kinetic law has more uncertain parameters than we have independent targets,
and the literature ranges span orders of magnitude (van Ede & Angst 2023). Instead of forcing a
single "best" value, we sample every parameter across its literature range (prior) and KEEP
EVERY COMBINATION that satisfies all targets. The accepted ensemble is then propagated through
the pipeline model, so every result is reported with its uncertainty.

Targets (all independent of the pipeline model):
  T1  free-corrosion potential in the Noor et al. (2023) band, converted to CSE:
      OCP -502..-613 mV vs Ag/AgCl(sat. KCl)  ->  -0.621..-0.732 V CSE   (E_CSE = E_AgCl - 0.119)
  T2  net cathodic current on bare steel at E = -0.85 V CSE in 4.3..16.1 mA/m2
      (typical bare-steel CP current requirement, neutral soil; Materials Performance design table)
  T3  residual Fe dissolution at -0.85 V <= 8.6 mA/m2 (= 10 um/y, ISO 15589-1:2015 definition)
  T4  (optional variant) free-corrosion rate 10.96..20.42 um/y = Noor et al. (2023) Table 3 first-year
      weight-loss penetration. Not used: Table 5 PDP i_corr, which is inconsistent with the paper's
      own EIS (Stern-Geary) and weight-loss rates by one to two orders of magnitude.
  T5  (optional variant, hydrogen evolution) bare-steel current at -1.321 V CSE in 3..30 A/m2: a factor 3 around
      the ~10 A/m2 measured by Brenna et al. (2017, Corros. Eng. Sci. Technol., Luggin IR-free, 30 ohm m
      soil-simulating solution). With T5 the hydrogen priors are widened to beta_H2 0.10-0.33 V/dec and
      i0_H2 1e-5..5e-2 A/m2 (PRIORS_T5), so Brenna's Tafel slope (0.12 V/dec) is admissible.
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import qmc

from .params import SHE_TO_CSE, UM_PER_YEAR_PER_A_M2
from . import kinetics as kin

# name: (low, high, scale, source)
PRIORS = {
    "E_corr_t": (-0.76, -0.58, "lin", "anodic anchor; wider than the T1 band, which is checked on the computed E_corr"),
    "j_lim":    (1e-3, 3e-2, "log", "1-6.5 mA/m2 scale-covered (Kennelley 1993) to 20 mA/m2 (SAES-X-400 Table I)"),
    "beta_a":   (0.05, 0.16, "lin", "Noor et al. (2023) Table 5: 57-157 mV/dec measured on X36 in Jeddah soil solutions"),
    "i0_H2":    (0.004, 0.05, "log", "carbon steel, near-neutral (van Ede & Angst 2023)"),
    "beta_H2":  (0.24, 0.33, "lin", "carbon steel, near-neutral (van Ede & Angst 2023)"),
    "pH_s":     (7.0, 10.0, "lin", "bulk pH ~7 (Noor 2023) up to alkalinised surface under CP"),
    "i0_O2":    (1e-8, 5e-4, "log", "carbon steel, neutral (van Ede & Angst 2023)"),
    "beta_O2":  (0.06, 0.25, "lin", "iron/steel, neutral (van Ede & Angst 2023)"),
}

TARGETS = dict(E_corr=(-0.732, -0.621), j085=(4.3e-3, 16.1e-3), jFe085_max=8.6e-3, j1321=(3.0, 30.0),
               CR_free=(10.96, 20.42))   # T4 (optional): Noor et al. (2023) Table 3 first-year weight-loss
                                         # penetration, um/y (80-week immersion in Jeddah soil solutions)


class _Vec:
    """Kinetic parameter container holding arrays (one entry per sample)."""
    def __init__(self, d):
        self.__dict__.update(d)
        self.E_O2 = 1.229 - 0.0592 * self.pH_s - SHE_TO_CSE
        self.E_H2 = -0.0592 * self.pH_s - SHE_TO_CSE


PRIORS_T5 = dict(PRIORS)
PRIORS_T5["i0_H2"] = (1e-5, 0.05, "log", "widened to include Brenna et al. (2017) hydrogen kinetics (b = 0.12 V/dec)")
PRIORS_T5["beta_H2"] = (0.10, 0.33, "lin", "0.12 V/dec (Brenna et al. 2017) to 0.33 (van Ede & Angst 2023)")


def sample(n, seed=1, priors=None):
    priors = priors or PRIORS
    names = list(priors)
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    out = {}
    for i, k in enumerate(names):
        lo, hi, sc, _ = priors[k]
        out[k] = 10 ** (np.log10(lo) + u[:, i] * (np.log10(hi) - np.log10(lo))) if sc == "log" \
            else lo + u[:, i] * (hi - lo)
    return out


def free_corrosion_vec(P, lo=-1.5, hi=0.2, it=80):
    """Vectorised bisection for j_bare(E) = 0 (j decreases monotonically with E)."""
    n = len(P.j_lim)
    a, b = np.full(n, lo), np.full(n, hi)
    for _ in range(it):
        m = 0.5 * (a + b)
        j = kin.j_bare(m, P)[0]
        a = np.where(j > 0, m, a)      # still net cathodic -> E_corr is more positive
        b = np.where(j > 0, b, m)
    return 0.5 * (a + b)


def evaluate(samples):
    P = _Vec(samples)
    Ec = free_corrosion_vec(P)
    j85 = kin.j_bare(np.full_like(Ec, -0.85), P)[0]
    comp = kin.j_components(np.full_like(Ec, -0.85), P)
    jFe85 = comp["Fe"]
    t1 = (Ec >= TARGETS["E_corr"][0]) & (Ec <= TARGETS["E_corr"][1])
    t2 = (j85 >= TARGETS["j085"][0]) & (j85 <= TARGETS["j085"][1])
    t3 = jFe85 <= TARGETS["jFe085_max"]
    cr_free = kin.j_components(Ec, P)["Fe"] * UM_PER_YEAR_PER_A_M2
    t4 = (cr_free >= TARGETS["CR_free"][0]) & (cr_free <= TARGETS["CR_free"][1])
    j1321 = kin.j_bare(np.full_like(Ec, -1.321), P)[0]
    t5 = (j1321 >= TARGETS["j1321"][0]) & (j1321 <= TARGETS["j1321"][1])
    return dict(E_corr=Ec, j085=j85, jFe085=jFe85, H2_085=comp["H2"], O2_085=comp["O2"],
                CR_free_um_y=cr_free, j1321=j1321, t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, accept=t1 & t2 & t3)


@dataclass
class Calibration:
    samples: dict
    metrics: dict
    priors: dict = None

    def _priors(self):
        return self.priors or PRIORS

    @property
    def accepted(self):
        m = self.metrics["accept"]
        return {k: v[m] for k, v in self.samples.items()}

    def n_accepted(self):
        return int(self.metrics["accept"].sum())

    def representative(self):
        """Accepted sample closest to the accepted marginal medians (normalised, log for log priors)."""
        acc = self.accepted
        z = []
        for k, (lo, hi, sc, _) in self._priors().items():
            v = acc[k]
            if sc == "log":
                v, lo, hi = np.log10(v), np.log10(lo), np.log10(hi)
            z.append((v - np.median(v)) / (hi - lo))
        i = int(np.argmin(np.sum(np.square(z), axis=0)))
        return {k: float(acc[k][i]) for k in self._priors()}

    def table(self):
        acc = self.accepted
        rows = []
        for k, (lo, hi, sc, src) in self._priors().items():
            v = acc[k]
            rows.append(dict(name=k, prior=(lo, hi, sc), p05=float(np.percentile(v, 5)),
                             p50=float(np.median(v)), p95=float(np.percentile(v, 95)), source=src))
        return rows


def run(n=200000, seed=1, use_T4=False, use_T5=False):
    """use_T4=True adds the Noor et al. weight-loss free-corrosion rate; use_T5=True adds the Brenna et al.
    hydrogen-evolution target and samples the widened hydrogen priors."""
    s = sample(n, seed, PRIORS_T5 if use_T5 else None)
    m = evaluate(s)
    if use_T4:
        m["accept"] = m["accept"] & m["t4"]
    if use_T5:
        m["accept"] = m["accept"] & m["t5"]
    return Calibration(samples=s, metrics=m, priors=PRIORS_T5 if use_T5 else PRIORS)


# ---------------------------------------------------------------------------
# Named ensembles (docs/coating_model_design.md sec. 24.9): the kinetic sets of K1 and K2, the same draws as
# scripts/run_sources.ensemble (K1) and scripts/run_k2_kinetics.py (K2).
# ---------------------------------------------------------------------------
ENSEMBLES = dict(K1=dict(use_T4=False, use_T5=False, n_sets=50), K2=dict(use_T4=True, use_T5=True, n_sets=200))
SEED_SAMPLE, SEED_DRAW = 1, 21


def calibration(name):
    e = ENSEMBLES[name]
    return run(200000, seed=SEED_SAMPLE, use_T4=e["use_T4"], use_T5=e["use_T5"])


def ensemble(name=None, C=None):
    """The kinetic sets of ensemble `name` (default: the active one, cpsim.params.ACTIVE), as a list of dicts."""
    from .params import ACTIVE
    name = name or ACTIVE
    C = C or calibration(name)
    acc = C.accepted
    idx = np.random.default_rng(SEED_DRAW).choice(len(acc["j_lim"]), ENSEMBLES[name]["n_sets"], replace=False)
    return [{k: float(acc[k][i]) for k in C._priors()} for i in idx]
