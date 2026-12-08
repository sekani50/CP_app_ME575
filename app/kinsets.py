"""
The calibrated kinetic sets of the active ensemble (docs/app_design.md sec. 13.1; coating design note sec. 24.9), saved after the first use
because the calibration takes about 13 s. K2 (default): 200 sets, targets T1-T5. K1 (CPSIM_KINETICS=K1): the 50 sets of C10 and F13-F16.
The saved file is keyed on the code that produces the sets, so a change to that code makes the app calibrate again.
"""
from __future__ import annotations

import hashlib, json, os

import numpy as np

from cpsim import calibrate as cb, params as pm, uncertainty as uq
from cpsim.params import Case

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ACTIVE = pm.ACTIVE                      # K1 or K2, chosen by CPSIM_KINETICS at import (unset: K2)
N_SETS = cb.ENSEMBLES[ACTIVE]["n_sets"]
LABEL = pm.KINETICS_LABEL[ACTIVE]     # internal (has codes); pages use KINETICS_TEXT


# What the pages show (docs/app_design.md sec. 23: no internal codes on the pages; the names K1 / K2 stay internal).
KINETICS_TEXT = {
    "K1": "Steel chemistry: earlier calibration to three measurements (50 versions), the one the recorded studies used",
    "K2": "Steel chemistry: calibrated to five laboratory and field measurements (200 versions)",
}


def kinetics_label(name=None):
    """What a result page shows: which kinetics it used. A saved result without a name was calculated before K2 (K1)."""
    if name is None:
        return "Steel chemistry: earlier calibration (result calculated before 29 Nov 2026)"
    return KINETICS_TEXT[name]


# coating design note sec. 24.9 / app design sec. 22.1-23: one sentence wherever design advice is given (K2 = current, K1 = earlier)
DESIGN_BOUND = ("For design, check under-protection with the current steel chemistry and over-protection with the earlier one; "
                "together they bound the uncertain hydrogen reaction at very negative potential.")
SOIL_O2, STUDIES = "soil_o2", "studies"
DEFAULT_RULE = SOIL_O2
RULES = {SOIL_O2: "Keep each soil's oxygen supply (default; differs from the recorded studies)",
         STUDIES: "Earlier oxygen rule: each version replaces it (reproduces the recorded survey and operating-window studies)"}
REFERENCE_J_LIM = Case().j_lim      # A/m2, the calibration reference soil
DIFFERS = "Differs from the recorded survey and operating-window studies"
# decision 1 (docs/app_design.md sec. 15.2); studies C10 and F13-F16 used the replace rule
LIMIT_SOIL_O2 = ("Each version of the steel chemistry keeps the soil's oxygen supply: its oxygen limit is multiplied by this soil's limit divided by that of the calibration reference soil. "
                 "The recorded survey and operating-window studies replaced the soil's value, so results here can differ from those studies.")
LIMIT_REPLACE = ("Earlier oxygen rule: each version of the steel chemistry replaces the line's values, as in the recorded survey and operating-window studies, so the soil's own oxygen supply is not kept. "
                 "Sabkha then behaves as aerated soil, and the dune loses its high oxygen supply.")



REFERENCE = {k: float(getattr(Case(), k)) for k in uq.KINETIC_KEYS}     # calibration reference: the values every line is built from


def _mult(line, p_k, ref):
    """set x (line / reference), elementwise; exact where the set is the reference or the line carries no adjustment."""
    if p_k == ref:
        return line
    v = np.asarray(line, dtype=float)
    out = np.where(v == ref, p_k, p_k * v / ref)
    return out if out.ndim else float(out)


def _ecorr(line, p_e, ref_e, ratio_ba):
    """set + (line - reference) x (set beta_a / reference beta_a): the 'physics' temperature shift is proportional to beta_a."""
    if p_e == ref_e and ratio_ba == 1.0:
        return line
    v = np.asarray(line, dtype=float)
    out = np.where(v == ref_e, p_e, p_e + (v - ref_e) * ratio_ba)
    return out if out.ndim else float(out)


class Adjusted:
    """A kinetic field along a line with a set applied: the set's value with the line's own soil / temperature adjustment kept."""

    def __init__(self, field, key, p_k, ratio_ba=1.0):
        self.field, self.key, self.p_k, self.ratio_ba = field, key, p_k, ratio_ba

    def __call__(self, x):
        v = self.field(x)
        if self.key == "E_corr_t":
            return _ecorr(v, self.p_k, REFERENCE["E_corr_t"], self.ratio_ba)
        return _mult(v, self.p_k, REFERENCE[self.key])


class ScaledJLim(Adjusted):
    """The oxygen limit along a line: the set's j_lim times the soil's factor at each point (decision 1)."""

    def __init__(self, field, j_set):
        super().__init__(field, "j_lim", j_set)


def apply_set(case, p, rule=DEFAULT_RULE):
    """The case with one kinetic set. STUDIES: the set replaces the line's values (uncertainty.with_params).
    SOIL_O2 (default): the set replaces the reference values and every point keeps its own soil and temperature adjustment
    (decision 1 applied to all kinetic terms, coating design note sec. 24.7)."""
    if rule not in RULES:
        raise ValueError(f"unknown kinetic-set rule: {rule}")
    out = uq.with_params(case, p)
    if rule == STUDIES:
        return out
    ratio_ba = float(p.get("beta_a", REFERENCE["beta_a"])) / REFERENCE["beta_a"]
    kw = {}
    for k in uq.KINETIC_KEYS:
        if k not in p:
            continue
        f, pk = getattr(case, k), float(p[k])
        if k == "j_lim" and callable(f):
            kw[k] = ScaledJLim(f, pk)
        elif callable(f):
            kw[k] = Adjusted(f, k, pk, ratio_ba)
        elif k == "E_corr_t":
            kw[k] = _ecorr(float(f), pk, REFERENCE[k], ratio_ba)
        else:
            kw[k] = _mult(float(f), pk, REFERENCE[k])
    return out.copy(**kw)


def rule_limit(rule):
    return LIMIT_SOIL_O2 if rule == SOIL_O2 else LIMIT_REPLACE


def _key():
    h = hashlib.sha256()
    for f in ("calibrate.py", "kinetics.py", "params.py"):
        with open(os.path.join(ROOT, "cpsim", f), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def _path():
    name = "kinetic_sets_50.json" if ACTIVE == "K1" else f"kinetic_sets_{ACTIVE}_{N_SETS}.json"
    return os.path.join(ROOT, "results", "app_state", name)


def calibrated():
    """The sets of the active ensemble (cpsim.calibrate.ensemble; K1 as scripts/run_sources.ensemble does)."""
    return cb.ensemble(ACTIVE)


def sets():
    key = _key()
    try:
        with open(_path()) as fh:
            d = json.load(fh)
        if d["key"] == key and len(d["sets"]) == N_SETS:
            return d["sets"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    out = calibrated()
    try:
        os.makedirs(os.path.dirname(_path()), exist_ok=True)
        tmp = f"{_path()}.{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(key=key, sets=out), fh)
        os.replace(tmp, _path())
    except OSError:
        pass                      # not saved: the next run calibrates again
    return out
