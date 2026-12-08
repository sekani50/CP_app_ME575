"""ON / OFF -> IR-free converter, protection classes and remediation for CP test posts.

Python version of the engine used by the web analyser (https://sekani50.github.io/cp-analyser/).
History: the converter was first written in Python (cpsim.on2off, cpsim.remedy, screens), then ported to JavaScript
for the web page (engine.js). The Python source of that stage was lost when a cloud workspace was reset (Nov 2026);
this module was ported back from engine.js, line by line, with the same random-number generator and the same order
of random draws, so it reproduces the web page's numbers (checked by tests/test_converter_parity.py).

Model (v10 coupon regimes + pipe reading + multimeter correction):
  * kinetics: Fe dissolution (Tafel), O2 reduction with a diffusion limit, H2 evolution (Tafel), pH-shifted
    equilibrium potentials; 30 calibrated parameter sets (converter_model.json, exported from the calibration);
  * coupon: E - RA*rho*j(E) = ON solved for the polarized potential E;
  * read-out by soil regime: rho <= 10 ohm m pH-persistent reading; rho >= 100 ohm m higher O2 supply (dry);
    in between the H2 activation overvoltage is lost at the instant-off; pipe readings keep it;
  * multimeter OFF: corrected by +25..70 mV of depolarization;
  * classes against the IR-free window (default -0.85 / -1.15 V CSE); SAEP-333 ON criterion reported beside it.

Usage:
  python -m cpsim.converter SURVEY.csv|xlsx [-o REPORT.xlsx] [--criterion -0.85] [--over -1.15]
                                            [--reading coupon|pipe] [--method logger|oscilloscope|dvm] [--draws 8]
"""
from __future__ import annotations

import json
import math
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
M: dict | None = None
LN10 = math.log(10)
XMAX = 250
SHE = 0.316
NAN = float("nan")


def load_model(path: str | None = None) -> dict:
    """Load the calibrated parameter sets and constants (converter_model.json)."""
    global M
    with open(path or os.path.join(_HERE, "converter_model.json")) as f:
        M = json.load(f)
    _cache.clear()
    return M


def fin(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------- random numbers (mulberry32, same as the web page)
class Rng:
    def __init__(self, seed: int = 7):
        self.a = seed & 0xFFFFFFFF
        self.spare = None

    @staticmethod
    def _imul(x, y):
        r = (x * y) & 0xFFFFFFFF
        return r - 0x100000000 if r >= 0x80000000 else r

    def u(self) -> float:
        a = self.a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        self.a = a
        s = a - 0x100000000 if a >= 0x80000000 else a          # signed 32-bit like JS "| 0"
        t = self._imul(s ^ ((a >> 15) & 0xFFFFFFFF), 1 | s)
        tu = t & 0xFFFFFFFF
        t2 = self._imul(t ^ (tu >> 7), 61 | t)
        t = ((t + t2) & 0xFFFFFFFF) ^ (t & 0xFFFFFFFF)
        t &= 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296

    def unif(self, lo, hi):
        return lo + (hi - lo) * self.u()

    def logu(self, lo, hi):
        return math.exp(math.log(lo) + self.u() * (math.log(hi) - math.log(lo)))

    def norm(self):
        if self.spare is not None:
            s, self.spare = self.spare, None
            return s
        while True:
            x = 2 * self.u() - 1
            y = 2 * self.u() - 1
            r = x * x + y * y
            if not (r >= 1 or r == 0):
                break
        f = math.sqrt(-2 * math.log(r) / r)
        self.spare = y * f
        return x * f

    def pick(self, arr):
        return arr[math.floor(self.u() * len(arr))]


# ---------------------------------------------------------------- kinetics
def _p10(x):
    return math.pow(10, min(x, XMAX))


def terms(E, c):
    EO2 = 1.229 - 0.0592 * c["pH_s"] - SHE
    EH2 = -0.0592 * c["pH_s"] - SHE
    jFe = c["j_lim"] * _p10((E - c["E_corr_t"]) / c["beta_a"])
    uu = (c["j_lim"] / c["i0_O2"]) * _p10((E - EO2) / c["beta_O2"])
    jO2 = c["j_lim"] / (1 + uu)
    eta = E - EH2
    jH2 = c["i0_H2"] * (_p10(-eta / c["beta_H2"]) - 1) if eta < 0 else 0.0
    return jFe, jO2, jH2


def j_bare(E, c):
    jFe, jO2, jH2 = terms(E, c)
    return jO2 + jH2 - jFe


def free_corr(c):
    lo, hi = -1.5, 0.2
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if j_bare(m, c) > 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


_cache: dict = {}


def coupon_params(p, jl, native):
    key = (p["_i"], jl, native)
    if key in _cache:
        return _cache[key]
    q = dict(p)
    if jl is not None:
        k = jl / p["j_lim"]
        q["j_lim"] = jl
        q["E_corr_t"] = p["E_corr_t"] - p["beta_a"] * math.log10(k)
    if native is not None and fin(native):
        for _ in range(4):
            q["E_corr_t"] += native - free_corr(q)
    if len(_cache) > 200000:
        _cache.clear()
    _cache[key] = q
    return q


def e_coupon(V, rho, c):
    RA = M["RA_COUPON"] * rho
    lo, hi = -3.0, 0.2
    for _ in range(70):
        m = 0.5 * (lo + hi)
        if m - RA * j_bare(m, c) - V < 0:
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def instant_off(E, c):
    jFe, jO2, jH2 = terms(E, c)
    return E + c["beta_H2"] * math.log10(1 + jH2 / max(jO2, 1e-30))


def ph_read(E, c, j1):
    j1d, pA, j2, pB = M["PH_J"]
    slope = (pB - pA) / math.log10(j2 / j1d)
    j = max(j_bare(E, c), 0)
    ph = pA + slope * math.log10(max(j, 1e-9) / j1)
    ph = min(max(ph, c["pH_s"]), M["PH_MAX"])
    return max(E, -0.0592 * ph - SHE)


# ---------------------------------------------------------------- helpers
def quantile(sorted_vals, q):
    if not sorted_vals:
        return NAN
    i = (len(sorted_vals) - 1) * q
    a, b = math.floor(i), math.ceil(i)
    return sorted_vals[a] + (sorted_vals[b] - sorted_vals[a]) * (i - a)


def median(vals):
    return quantile(sorted(vals), 0.5)


def _js_round2(x):
    return math.floor(x * 100 + 0.5) / 100


def _num_str(x):
    """Format a number the way JavaScript prints it (1981 -> '1981', 41.4 -> '41.4')."""
    if float(x).is_integer():
        return str(int(x))
    return repr(float(x))


def rho_range(row):
    rho = row.get("rho")
    if fin(rho) and rho > 0:
        return {"label": f"{_num_str(float(f'{rho:.3g}'))} ohm m (measured)", "lo": rho, "hi": rho}
    sc = (row.get("soil") or "").lower().strip()
    if re.search(r"sab?kha|subkha|sebkha", sc) and not re.search(r"non", sc):
        return {"label": "class sabkha (1-10 ohm m)", "lo": 1, "hi": 10}
    if re.search(r"non", sc):
        return {"label": "class non-sabkha (15-470 ohm m)", "lo": 15, "hi": 470}
    for k, v in (M.get("SAUDI_SOILS") or {}).items():
        if sc == k:
            return {"label": f"Saudi soil '{k}'", "lo": v / 1.5, "hi": v * 1.5}
    return {"label": "unknown (5-470 ohm m)", "lo": 5, "hi": 470}


# ---------------------------------------------------------------- estimate (IR-free potential per post)
def estimate(rows, criterion=-0.85, over=-1.2, draws=4, seed=7):
    crit = criterion
    R = Rng(seed)
    n = len(rows)
    ens = [dict(p, _i=i) for i, p in enumerate(M["ensemble"])]
    rr = [rho_range(r) for r in rows]
    S = [[] for _ in rows]
    D = [[] for _ in rows]
    for p in ens:
        for _d in range(draws):
            jl = R.logu(M["JLIM"][0], M["JLIM"][1])
            j1 = None
            for i in range(n):
                r = rows[i]
                on = r["on"]
                rho = rr[i]["lo"] if rr[i]["lo"] == rr[i]["hi"] else R.logu(rr[i]["lo"], rr[i]["hi"])
                nat = r["native"] if fin(r.get("native")) else R.pick(M["natives"])
                nat = _js_round2(nat)
                c = coupon_params(p, jl, nat)
                E = e_coupon(on, rho, c)
                if fin(r.get("target_on")):
                    D[i].append(e_coupon(r["target_on"], rho, c) - E)
                if r.get("pipe"):
                    out = E
                    if rho >= M["RHO_DRY"]:
                        jd = R.logu(M["JLIM_DRY"][0], M["JLIM_DRY"][1])
                        out = e_coupon(on, rho, coupon_params(p, jd, nat))
                elif rho <= M["RHO_WET"]:
                    if j1 is None:
                        j1 = R.logu(M["PH_J1_RANGE"][0], M["PH_J1_RANGE"][1])
                    out = ph_read(E, c, j1)
                elif rho >= M["RHO_DRY"]:
                    jd = R.logu(M["JLIM_DRY"][0], M["JLIM_DRY"][1])
                    cd = coupon_params(p, jd, nat)
                    out = instant_off(e_coupon(on, rho, cd), cd)
                else:
                    out = instant_off(E, c)
                dp = M["DEPOL"]["oscilloscope" if r.get("method") == "oscilloscope" else "logger"]
                dep = R.unif(dp[0], dp[1])
                dep = min(dep, max(nat - out, 0))
                S[i].append(out + dep)
    res = []
    for i, r in enumerate(rows):
        s = S[i]
        dvm = fin(r.get("dvm_off"))
        if dvm:
            s = [max(r["dvm_off"] - R.unif(M["DVM_SHIFT"][0], M["DVM_SHIFT"][1]), r["on"]) for _ in s]
        sig = M["SIG_EXTRA_DVM"] if dvm else M["SIG_EXTRA_ON"]
        s = [v + R.norm() * sig for v in s]
        so = sorted(s)
        pu = sum(1 for v in s if v > crit) / len(s)
        po = sum(1 for v in s if v < over) / len(s)
        o = {"p10": quantile(so, 0.1), "p50": quantile(so, 0.5), "p90": quantile(so, 0.9), "pu": pu, "po": po,
             "rhoLabel": rr[i]["label"], "rhoLo": rr[i]["lo"], "rhoHi": rr[i]["hi"],
             "basis": "multimeter OFF, corrected" if dvm else (
                 "ON + soil (pipe reading)" if r.get("pipe") else "ON + soil (coupon physics)")}
        if fin(r.get("target_on")) and D[i]:
            anchor = r["off"] if fin(r.get("off")) else None
            A = sorted((anchor if anchor is not None else v) + D[i][k % len(D[i])] for k, v in enumerate(s))
            o["target"] = {"on": r["target_on"], "p50": quantile(A, 0.5), "p10": quantile(A, 0.1),
                           "p90": quantile(A, 0.9), "pu": sum(1 for v in A if v > crit) / len(A),
                           "anchored": anchor is not None}
        res.append(o)
    return res


# ---------------------------------------------------------------- required ON for an OFF target (v4 physics)
def _irfree_median(on, rho, nat, ens):
    return median([e_coupon(on, rho, coupon_params(p, 0.067, nat)) for p in ens])


def required_on(on, off_now, target, rho, nat):
    ens = [dict(p, _i=100 + i) for i, p in enumerate(M["ensemble"][:10])]
    e0 = _irfree_median(on, rho, nat, ens)
    need = target - off_now

    def f(t):
        return (_irfree_median(t, rho, nat, ens) - e0) - need

    a, b = on - 2.0, on + 1.5
    if not (f(a) <= 0 and f(b) >= 0):
        return NAN
    for _ in range(28):
        m = 0.5 * (a + b)
        if f(m) < 0:
            a = m
        else:
            b = m
    return 0.5 * (a + b)


# ---------------------------------------------------------------- screens: shielding and AC
def shielding(r, off):
    why = []
    c = (r.get("coating") or "").lower()
    t = (r.get("terrain") or "").lower()
    band = None
    if fin(off):
        band = "positive" if off > -0.85 else ("window" if off >= -1.15 else "negative")
    dc = (r.get("dcvg") or "").lower()
    dc_none = (not dc) or bool(re.search(r"^(none|no|n|0|no failure)$", dc))
    wl, gw = r.get("wl"), r.get("gw")
    if fin(wl) and wl >= 10 and band == "window" and dc_none and (r.get("dcvg") or fin(r.get("dcvg_ir"))):
        why.append("metal loss despite compliant OFF and no DCVG defect: shielded CP likely (Aramco QA)")
    if fin(wl) and wl >= 3 and fin(gw) and abs(gw) <= 0.5 and band != "positive":
        why.append("metal loss at a girth weld with OFF not failing: disbonded field-joint coating (PDO)")
    overc = bool(re.search(r"tape|coal ?tar|asphalt|bitumen", c))
    if overc and re.search(r"sab?kha|subkha", t):
        why.append(f"{r.get('coating')} in sabkha: wet/dry cycling disbonds tape and shields CP "
                   f"(Saudi Aramco seawater lines, Bird 2001)")
    elif re.search(r"tape|coal ?tar|extruded pe|asphalt|bitumen", c):
        why.append(f"{r.get('coating')}: disbondment-prone coating")
    if re.search(r"heat.?shrink|hss|sleeve", c):
        why.append(f"{r.get('coating')}: heat-shrink sleeves disbond at girth welds (Total field cases)")
    ot, cy = r.get("op_temp"), r.get("coating_year")
    if fin(ot) and ot >= 50 and re.search(r"3lpe|pe|polyethylene|sleeve", c):
        why.append(f"operating {_num_str(ot)} C: 3LPE / sleeves lose adhesion at 50-60 C")
    elif re.search(r"fbe", c) and fin(cy) and cy < 1995:
        why.append(f"FBE applied {_num_str(cy)}: older FBE disbonds (Aramco 48in FBE 1981 line)")
    if re.search(r"rock|gravel|stone", t):
        why.append(f"{r.get('terrain')} terrain: geological shielding")
    return why


def _fx(x, d):
    return f"{x:.{d}f}"


def ac_assess(r):
    jac, basis = r.get("jac"), "measured coupon"
    vac, rho, jdc, peak = r.get("vac"), r.get("rho"), r.get("jdc"), r.get("jac_peak")
    if not fin(jac):
        if not (fin(vac) and fin(rho) and rho > 0):
            return None
        jac = 8 * vac / (rho * math.pi * 0.0113)
        basis = "estimated, 1 cm2 defect"
    why = []
    if fin(vac) and vac > 15:
        why.append(f"V_ac {_fx(vac, 1)} V > 15 V (ISO 18086)")
    elif fin(vac) and vac > 12:
        why.append(f"V_ac {_fx(vac, 1)} V > 12 V Aramco safety limit")
    if 20 < jac <= 30:
        why.append(f"j_ac {_fx(jac, 0)} A/m2 > 20 A/m2 Aramco threshold")
    if fin(peak) and peak > 100:
        why.append(f"peak j_ac {_fx(peak, 0)} A/m2 > 100 (pitting during episodes)")
    if jac > 100:
        why.append(f"j_ac {_fx(jac, 0)} A/m2 > 100 (NACE SP0169)")
    elif jac > 30:
        why.append(f"j_ac {_fx(jac, 0)} A/m2 > 30 (ISO 18086)")
    if fin(jdc):
        ratio = jac / jdc if jdc > 0 else math.inf
        ok_iso = jac < 30 or jdc < 1 or ratio < 5
        if not ok_iso:
            why.append(f"j_ac/j_dc {_fx(ratio, 1)} >= 5 with j_dc >= 1 (ISO 18086 fails)")
        if 10 <= jac < 30 and 1 <= jdc <= 3:
            why.append("PRCI moderate zone (j_ac 10-30, j_dc 1-3 A/m2)")
        likely = (not ok_iso) or jac > 100 or (fin(peak) and peak > 100)
    else:
        likely = jac > 100 or (fin(peak) and peak > 100)
        if 10 <= jac <= 30:
            why.append(f"j_ac {_fx(jac, 0)} A/m2: measure j_dc on a 1 cm2 coupon (PRCI dig cases at 10-30 A/m2)")
    if not likely and not why and basis.startswith("estimated") and 2 * jac > 30:
        why.append(f"estimate {_fx(jac, 0)} A/m2; a coupon may read up to {_fx(2 * jac, 0)} -> measure")
    return {"verdict": "LIKELY" if likely else ("possible" if why else "low"), "jac": jac, "basis": basis, "why": why}


# ---------------------------------------------------------------- classes and remediation per post and stretch
def analyse(rows, criterion=-0.85, over=-1.2, draws=4, seed=7):
    crit = criterion
    over_tgt = over + 0.05
    est = estimate(rows, criterion=crit, over=over, draws=draws, seed=seed)
    nat0 = median(M["natives"])
    posts = []
    for i, r in enumerate(rows):
        e = est[i]
        measured = fin(r.get("off"))
        off_now = r["off"] if measured else e["p50"]
        pu, po = e["pu"], e["po"]
        if measured:
            pu = 1 if r["off"] > crit else 0
            po = 1 if r["off"] < over else 0
        cls = ("under" if pu >= 0.5 else "possibly under" if pu >= 0.35 else "over" if po >= 0.5
               else "possibly over" if po >= 0.35 else "protected")
        sab = r.get("sabkha") if r.get("sabkha") is not None else (e["rhoHi"] <= 10)
        on_crit = -1.0 if sab else -1.1
        rec, flags = [], []
        sh = shielding(r, off_now)
        ac = ac_assess(r)
        if sh:
            flags.append({"kind": "shielding", "text": "; ".join(sh)})
        if ac and ac["verdict"] == "LIKELY":
            rec.append("AC corrosion likely: AC mitigation (earthing / zinc ribbon with DC decouplers), keep j_ac below "
                       "30 A/m2 (Aramco 20); monitor a 1 cm2 coupon (ISO 18086). Changing DC output does not fix it.")
        req, req_txt = NAN, ""
        rho = math.sqrt(e["rhoLo"] * e["rhoHi"])
        nat = r["native"] if fin(r.get("native")) else nat0
        on = r["on"]
        if "under" in cls:
            if not measured:
                rec.append("Confirm first: take a multimeter instant-off reading here.")
            if rho >= 100 and not r.get("pipe"):
                rec.append("Dry high-resistivity soil: the coupon may stay weakly polarized whatever the output. Check "
                           "the ISO 15589-1 soil criterion (-0.75 / -0.65 V), the 100 mV shift and coupon soil contact "
                           "before adding current.")
            req = required_on(on, off_now, -0.90, rho, nat)
            if fin(req) and req >= -2.5:
                req_txt = _fx(req, 2)
                rec.append(f"Raise the output of the station feeding this stretch until ON here is about {_fx(req, 2)} V "
                           f"(now {_fx(on, 2)} V); expected OFF about -0.90 V. Treat it as a minimum: on two Saudi steps "
                           f"the ON actually needed was 0.1-0.2 V more negative.")
            else:
                req_txt = f"{_fx(req, 2)} (beyond -2.5)" if fin(req) else "not reachable"
                rec.append("Output increase alone cannot reach -0.90 V OFF within the SAEP-333 ON limit (-2.5 V): add "
                           "local current (galvanic Mg anodes, or an extra station / deep anode bed) and repair coating "
                           "where DCVG finds defects.")
        elif "over" in cls:
            if not measured:
                rec.append("Confirm first: take a multimeter instant-off reading here (ON-only estimates miss "
                           "over-protection).")
            req = required_on(on, off_now, over_tgt, rho, nat)
            if fin(req):
                req_txt = _fx(req, 2)
                if req > on_crit:
                    rec.append(f"The ON that fixes the OFF ({_fx(req, 2)} V) is less negative than the SAEP-333 ON "
                               f"criterion ({_fx(on_crit, 1)} V): ON and IR-free criteria conflict here; with coupons "
                               f"or CIPS the OFF criterion describes the steel.")
                rec.append(f"Reduce the output of the nearest station until ON here is about {_fx(req, 2)} V (now "
                           f"{_fx(on, 2)} V); expected OFF about {_fx(over_tgt, 2)} V. Then re-check the weakest post "
                           f"fed by the same station.")
            else:
                rec.append("Reduce output or add a current-limiting resistor in the anode or bond circuit, then "
                           "re-survey.")
        else:
            if off_now > crit - 0.05:
                rec.append("Marginal: OFF within 50 mV of -0.85 V. Keep it in the monitoring plan.")
            elif off_now < over + 0.05:
                rec.append("Marginal: OFF within 50 mV of the over-protection limit. Do not raise output here.")
            else:
                rec.append("No action: routine monitoring.")
        posts.append({"id": r.get("id"), "km": r.get("km"), "on": on, "off": r["off"] if measured else None,
                      "offNow": off_now, "est": e, "cls": cls, "pu": e["pu"], "po": e["po"], "onCrit": on_crit,
                      "onOk": on <= on_crit and on >= -2.5, "req": req, "reqTxt": req_txt, "rec": rec,
                      "flags": flags, "ac": ac, "basis": "measured OFF" if measured else "estimated OFF"})
    sh = [p for p in posts if p["flags"]]
    reasons = []
    for p in sh:
        if p["flags"][0]["text"] not in reasons:
            reasons.append(p["flags"][0]["text"])
    line_wide = len(posts) >= 5 and len(sh) / len(posts) >= 0.8 and len(reasons) == 1
    if not line_wide:
        for p in sh:
            p["rec"].insert(0, "Shielding risk: potentials cannot confirm protection here. " + p["flags"][0]["text"]
                            + ". Use ILI or direct examination; raising CP output does not reach shielded steel.")
    return {"posts": posts, "stretches": stretches(posts, over), "lineNotes": [reasons[0]] if line_wide else [],
            "opt": {"crit": crit, "over": over}}


def _km_str(x):
    return _num_str(x)


def stretches(posts, over):
    p = sorted([x for x in posts if fin(x["km"])], key=lambda x: x["km"])
    if not p:
        return []

    def g(x):
        return x["cls"].replace("possibly ", "")

    runs = []
    s = 0
    for i in range(1, len(p) + 1):
        if i == len(p) or g(p[i]) != g(p[s]):
            if g(p[s]) != "protected":
                runs.append({"k0": p[s]["km"], "k1": p[i - 1]["km"], "n": i - s, "kind": g(p[s]), "posts": p[s:i]})
            s = i
    has_over = any(r["kind"] == "over" for r in runs)
    has_under = any(r["kind"] == "under" for r in runs)
    out = []
    for r in runs:
        where = f"at km {_km_str(r['k0'])}" if r["n"] == 1 else f"over {_fx(r['k1'] - r['k0'], 1)} km ({r['n']} posts)"
        if r["kind"] == "under":
            if r["n"] >= 3 or r["k1"] - r["k0"] >= 3:
                t = (f"Coverage gap {where}: run a rectifier interruption survey at the nearest station to size the "
                     f"fix. Options: raise output, add a CP station or deep anode bed near km "
                     f"{_fx(0.5 * (r['k0'] + r['k1']), 1)}, coating repair where DCVG finds defects (Aramco uses 4-9 "
                     f"km spans in corrosive soil).")
            else:
                reqs = [x["req"] for x in r["posts"] if fin(x["req"])]
                t = f"Local under-protection {where}: " + (
                    f"raise output (required ON at the worst post about {_fx(min(reqs), 2)} V)." if reqs
                    else "output alone is not enough; add galvanic anodes or repair coating here.")
            if has_over:
                t += (" The line also has over-protected stretches: this is a current-distribution problem. Lower "
                      "output at the over-protected end and add current at this end rather than raising one station.")
        else:
            t = f"Over-protection {where}: reduce the output of the nearest station (target OFF above {_fx(over + 0.05, 2)} V)."
            if has_under:
                t += " Check that the under-protected stretches do not get worse; prefer redistributing current."
        out.append({"k0": r["k0"], "k1": r["k1"], "n": r["n"], "kind": r["kind"], "text": t})
    return out


def summary(result):
    """Class counts and CP conformance (Dakwar et al. 2026, Table 7) as shown on the web page."""
    P = result["posts"]
    n = len(P)

    def key(c):
        return "under" if "under" in c else "over" if "over" in c else "prot"

    cnt = {k: sum(1 for p in P if key(p["cls"]) == k) for k in ("under", "prot", "over")}
    ok = 1 - sum(p["pu"] + p["po"] for p in P) / n
    conf = "High" if ok >= 0.95 else "Good" if ok >= 0.9 else "Moderate" if ok >= 0.8 else "Poor"
    return {"posts": n, "under": cnt["under"], "protected": cnt["prot"], "over": cnt["over"],
            "expected_inside_window": ok, "conformance": conf,
            "with_instant_off": sum(1 for p in P if p["off"] is not None)}


# ---------------------------------------------------------------- forgiving reader (CSV / XLSX)
ALIASES = {
    "id": [r"^(id|ts|tp|test ?(station|point|post)|station|post|location|loc|name|rmu|coupon|cts|tag|point|cp ?point|ts ?(no|#|number))\b"],
    "km": [r"^(km|kp|chainage|ch|distance|dist|station ?km|mp|milepost|location ?\(?km)"],
    "on": [r"\bon\b|on[- _]?pot|p\/s ?on|psp ?on|pipe[- ]to[- ]soil ?on|^on|on ?\(|^v ?on|on ?reading|on potential|on_mv|on_v"],
    "off": [r"instant|inst[- ]?off|\boff\b|ir[- ]?free|polari[sz]ed|^off|off_mv|off_v|io ?potential"],
    "dvm_off": [r"dvm|multimeter|second reading|mm ?off"],
    "native": [r"native|static|free[- ]?corr|natural|depolari[sz]ed|corrosion potential|ocp|^np\b"],
    "rho": [r"resistiv|rho|soil ?res|ohm"],
    "soil": [r"soil ?(class|type)|terrain|soil$|area ?type"],
    "sabkha": [r"^sabkha|sab?kha ?\(y|is ?sabkha"],
    "method": [r"method|instrument|read(ing)? ?(type|by)|device"],
    "reading": [r"^reading$|reading ?type|coupon ?or ?pipe|measured ?on"],
    "coating": [r"coating"],
    "coating_year": [r"coat(ing)? ?year|year ?coat|install(ed|ation)? ?year|year"],
    "wl": [r"wall ?loss|wl ?%|wl$|metal ?loss|ili"],
    "dcvg_ir": [r"%? ?ir\b|dcvg ?%|dcvg ?ir"],
    "dcvg": [r"dcvg"],
    "gw": [r"girth|gw ?dist|weld"],
    "vac": [r"v ?ac|ac ?volt|ac ?pot|vac"],
    "jac": [r"j ?ac|ac ?current ?dens|jac"],
    "jdc": [r"j ?dc|dc ?current ?dens|jdc"],
    "jac_peak": [r"peak|p95"],
    "op_temp": [r"temp"],
    "target_on": [r"target|what[- ]?if|planned ?on|new ?on"],
    "remarks": [r"remark|comment|note|description|observation"],
}
ORDER = ["remarks", "target_on", "dvm_off", "jac_peak", "jac", "jdc", "vac", "dcvg_ir", "dcvg", "native", "off", "on",
         "coating_year", "coating", "rho", "sabkha", "soil", "method", "reading", "wl", "gw", "op_temp", "km", "id"]
_ALIAS_RE = {k: [re.compile(p) for p in v] for k, v in ALIASES.items()}


def _norm(h):
    s = "" if h is None else str(h)
    s = s.lower()
    s = re.sub(r"[−–]", "-", s)
    s = re.sub(r"[_.]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


_NUM_RE = re.compile(r"^([^0-9\-+.,]*)([-+]?[0-9.,]+(?:e[-+]?\d+)?)\s*([a-zA-ZΩµ%·.\/ -]*)$", re.I)


def parse_num(v, decimal_comma=False):
    if v is None:
        return NAN
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)):
        return float(v)
    s = re.sub(r"\s", "", re.sub(r"[−–—]", "-", str(v).strip()))
    if not s or re.match(r"^(na|n\/a|nan|-|--|null|none|nil|\?)$", s, re.I):
        return NAN
    m = _NUM_RE.match(s)
    if not m:
        return NAN
    num = m.group(2)
    if decimal_comma or (re.match(r"^[-+]?\d+,\d+$", num) and "." not in num):
        num = num.replace(".", "").replace(",", ".", 1)
    else:
        num = num.replace(",", "")
    try:
        x = _js_parse_float(num)
    except ValueError:
        return NAN
    return x if math.isfinite(x) else NAN


def _js_parse_float(s):
    """JavaScript parseFloat: longest valid numeric prefix."""
    m = re.match(r"^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?", s, re.I)
    if not m:
        raise ValueError(s)
    return float(m.group(0))


def split_csv(text):
    text = text.lstrip("﻿")
    first_lines = re.split(r"\r?\n", text)[:15]
    best, best_score = ",", -1
    for d in [",", ";", "\t", "|"]:
        counts = [len(l.split(d)) - 1 for l in first_lines if l.strip()]
        score = (min(counts[:5]) + sum(1 for c in counts if c > 0) / 10) if counts else 0
        if score > best_score:
            best_score, best = score, d
    rows, row, cell, q = [], [], "", False
    i = 0
    while i < len(text):
        ch = text[i]
        if q:
            if ch == '"':
                if i + 1 < len(text) and text[i + 1] == '"':
                    cell += '"'
                    i += 1
                else:
                    q = False
            else:
                cell += ch
        elif ch == '"':
            q = True
        elif ch == best:
            row.append(cell)
            cell = ""
        elif ch in "\n\r":
            if ch == "\r" and i + 1 < len(text) and text[i + 1] == "\n":
                i += 1
            row.append(cell)
            rows.append(row)
            row, cell = [], ""
        else:
            cell += ch
        i += 1
    if cell or row:
        row.append(cell)
        rows.append(row)
    return [r for r in rows if any(str(c).strip() != "" for c in r)], best


def match_field(h):
    s = _norm(h)
    if not s:
        return None
    for f in ORDER:
        for rx in _ALIAS_RE[f]:
            if rx.search(s):
                return f
    return None


def _median_or_nan(v):
    return median(v) if v else NAN


def read_table(grid, delimiter=","):
    log = []
    decimal_comma = delimiter == ";"
    hi, best_hits = -1, 0
    for i in range(min(25, len(grid))):
        hits = sum(1 for c in grid[i] if match_field(c) and not fin(parse_num(c)))
        if hits > best_hits:
            best_hits, hi = hits, i
    if hi >= 0 and best_hits >= 1:
        header = [str(c) for c in grid[hi]]
        body = grid[hi + 1:]
        if hi > 0:
            log.append(f"Skipped {hi} line(s) above the header row.")
    else:
        header = [f"column {j + 1}" for j in range(len(grid[0]))]
        body = grid
        log.append("No header row recognised: columns guessed from their values.")
    ncol = max(len(r) for r in grid)
    mp, used = {}, set()
    for j, h in enumerate(header):
        f = match_field(h)
        if f and f not in used:
            if f == "on" and re.search(r"off", _norm(h)):
                continue
            mp[f] = j
            used.add(f)

    def cell(r, j):
        return r[j] if j is not None and j < len(r) else None

    def col_vals(j):
        out = []
        for r in body:
            x = parse_num(cell(r, j), decimal_comma)
            if math.isfinite(x):
                out.append(x)
        return out

    def pot_like(j):
        v = col_vals(j)
        if len(v) < max(2, len(body) * 0.5):
            return False
        med = median([abs(x) for x in v])
        return (0.3 < med < 3.5) or (300 < med < 3500)

    taken = set(mp.values())
    if "on" not in mp:
        for j in range(ncol):
            if j not in taken and pot_like(j):
                mp["on"] = j
                taken.add(j)
                log.append(f'ON potential taken from column "{header[j] if j < len(header) else ""}" '
                           f"(values look like pipe-to-soil potentials).")
                break
    if "off" not in mp and "dvm_off" not in mp:
        for j in range(ncol):
            if j not in taken and pot_like(j):
                on_v, of_v = col_vals(mp.get("on")), col_vals(j)
                if _median_or_nan([abs(x) for x in of_v]) < _median_or_nan([abs(x) for x in on_v]):
                    mp["off"] = j
                    taken.add(j)
                    log.append(f'OFF potential taken from column "{header[j] if j < len(header) else ""}" '
                               f"(less negative than ON on most rows).")
                break
    if "on" not in mp:
        raise ValueError("Could not find an ON potential column. Name it 'ON' (or 'P/S ON', 'ON potential', 'ON (mV)').")
    log.append("Columns used: " + ", ".join(f'{f} ← "{header[j]}"' for f, j in mp.items()) + ".")
    ignored = [h for j, h in enumerate(header) if j not in taken and j not in mp.values() and str(h).strip()]
    if ignored:
        log.append("Ignored columns: " + ", ".join(f'"{h}"' for h in ignored) + ".")

    def unit_of(f):
        j = mp.get(f)
        if j is None:
            return None
        h = _norm(header[j])
        if re.search(r"mv|millivolt", h):
            return "mV"
        if re.search(r"\(v\)|\bv\b|volt", h) and not re.search(r"mv", h):
            return "V"
        v = [abs(x) for x in col_vals(j)]
        return "mV" if _median_or_nan(v) > 10 else "V"

    pot_cols = ["on", "off", "dvm_off", "native", "target_on"]
    units = {f: unit_of(f) for f in pot_cols}
    rho_scale = 1
    if "rho" in mp:
        h = _norm(header[mp["rho"]])
        v = col_vals(mp["rho"])
        if re.search(r"k ?ohm|kΩ", h):
            rho_scale = 10 if "cm" in h else 1000
            note = f"resistivity in {'kohm cm' if 'cm' in h else 'kohm m'}, converted to ohm m"
        elif "cm" in h:
            rho_scale = 0.01
            note = "resistivity in ohm cm, converted to ohm m (÷100)"
        elif re.search(r"ohm ?m|Ω ?m|ohm-m|ohm\.m", h):
            note = "resistivity in ohm m"
        elif _median_or_nan(v) > 1500:
            rho_scale = 0.01
            note = "resistivity values look like ohm cm (median > 1500), converted to ohm m — check"
        else:
            note = "resistivity assumed in ohm m"
        log.append(note[0].upper() + note[1:] + ".")
    for f in pot_cols:
        if units[f]:
            name = "ON" if f == "on" else "OFF" if f == "off" else f.replace("_", " ", 1)
            log.append(f"{name}: mostly {units[f]} vs CSE (each value checked: above 10 read as mV, below as V); "
                       f"signs made negative.")
    km_scale = 1
    if "km" in mp:
        h = _norm(header[mp["km"]])
        raw = ["" if cell(r, mp["km"]) is None else str(cell(r, mp["km"])) for r in body]
        plus = any(re.match(r"^\s*\d+\s*\+\s*\d+", s) for s in raw)
        vals = [] if plus else [x for x in (parse_num(s, decimal_comma) for s in raw) if math.isfinite(x)]
        if not plus and ((re.search(r"\(m\)|\bm\b|metre|meter", h) and "km" not in h) or (vals and median(vals) > 5000)):
            km_scale = 0.001
            log.append("Chainage read in metres, converted to km.")
        if plus:
            log.append("Chainage in station format (e.g. 12+345) converted to km.")
    posts, dropped, n = [], 0, 0
    for r in body:
        n += 1

        def get(f, r=r):
            return cell(r, mp.get(f)) if f in mp else None

        def pot(f):
            raw = "" if get(f) is None else str(get(f))
            x = parse_num(raw, decimal_comma)
            if not math.isfinite(x):
                return NAN
            a = abs(x)
            if re.search(r"m\s*v", raw, re.I):
                mv = True
            elif re.search(r"\dv$|\d\s+v$", raw.strip(), re.I):
                mv = False
            else:
                mv = a > 10
            return -(a / 1000 if mv else a)

        on = pot("on")
        if not math.isfinite(on) or on == 0:
            dropped += 1
            continue
        if on > -0.2 or on < -6:
            dropped += 1
            continue
        km = NAN
        km_raw = get("km")
        if km_raw is not None:
            s = str(km_raw).strip()
            m = re.match(r"^(\d+)\s*\+\s*(\d+(?:\.\d+)?)", s)
            km = (float(m.group(1)) + float(m.group(2)) / 1000) if m else parse_num(s, decimal_comma) * km_scale

        def txt(f):
            v = get(f)
            return "" if v is None else str(v).strip()

        def num(f):
            return parse_num(get(f), decimal_comma)

        meth, rd = txt("method").lower(), txt("reading").lower()
        soil = txt("soil")
        sab_txt = txt("sabkha").lower()
        all_text = " ".join(str(c) for c in r).lower()
        sabkha = None
        if re.match(r"^(y|yes|true|1)$", sab_txt):
            sabkha = True
        elif re.match(r"^(n|no|false|0)$", sab_txt):
            sabkha = False
        elif re.search(r"sab?kha|subkha|sebkha", soil.lower()) and not re.search(r"non", soil.lower()):
            sabkha = True
        elif re.search(r"\b(sab?kha|subkha|sebkha)\b", all_text) and not re.search(r"non[- ]?sab", all_text):
            sabkha = True
        rho = num("rho") * rho_scale
        post = {
            "id": txt("id") or f"row {n}", "km": km if math.isfinite(km) else None, "on": on, "off": pot("off"),
            "dvm_off": pot("dvm_off"), "native": pot("native"), "target_on": pot("target_on"),
            "rho": rho if (math.isfinite(rho) and rho > 0) else NAN,
            "soil": soil or ("sabkha" if sabkha else ""), "sabkha": sabkha,
            "method": "oscilloscope" if "osc" in meth else ("dvm" if re.search(r"dvm|multi|mm", meth) else "logger"),
            "pipe": bool(re.search(r"pipe|cips|cis", rd)), "readingGiven": bool(rd), "methodGiven": bool(meth),
            "coating": txt("coating"), "coating_year": num("coating_year"),
            "terrain": " ".join(x for x in [soil, txt("remarks")] if x), "wl": num("wl"), "dcvg": txt("dcvg"),
            "dcvg_ir": num("dcvg_ir"), "gw": num("gw"), "vac": abs(num("vac")), "jac": abs(num("jac")),
            "jdc": abs(num("jdc")), "jac_peak": abs(num("jac_peak")), "op_temp": num("op_temp"),
        }
        if post["method"] == "dvm" and math.isfinite(post["off"]) and not math.isfinite(post["dvm_off"]):
            post["dvm_off"], post["off"] = post["off"], NAN
        if math.isfinite(post["off"]) and post["off"] < on - 0.005:
            log.append(f"{post['id']}: OFF more negative than ON - OFF ignored (check the columns).")
            post["off"] = NAN
        posts.append(post)
    if dropped:
        log.append(f"{dropped} row(s) without a usable ON potential were skipped.")
    seen = {}
    for p in posts:
        k = p["id"]
        if k in seen:
            seen[k] += 1
            p["id"] = f"{k} ({seen[k]})"
        else:
            seen[k] = 1
    if not posts:
        raise ValueError("No rows with a usable ON potential were found.")
    w_off = sum(1 for p in posts if math.isfinite(p["off"]))
    w_dvm = sum(1 for p in posts if math.isfinite(p["dvm_off"]))
    w_rho = sum(1 for p in posts if math.isfinite(p["rho"]))
    log.append(f"{len(posts)} test posts read: {w_off} with instant-OFF, {w_dvm} with multimeter OFF, "
               f"{w_rho} with resistivity.")
    if not w_rho:
        log.append("No resistivity: soil class (sabkha / non-sabkha) or a wide 5-470 ohm m range is used, which "
                   "widens the bands.")
    return {"posts": posts, "log": log}


def read_csv_text(text):
    rows, delim = split_csv(text)
    return read_table(rows, delim)


def read_file(path):
    """Read a CSV or Excel survey file as the web page does (Excel: the sheet named input/data/survey, else the first)."""
    if re.search(r"\.xlsx?$", path, re.I):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        name = next((s for s in wb.sheetnames if re.search(r"input|data|survey", s, re.I)), wb.sheetnames[0])
        grid = []
        for row in wb[name].iter_rows(values_only=True):
            cells = ["" if v is None else (_num_str(v) if isinstance(v, float) else str(v)) for v in row]
            if any(c.strip() != "" for c in cells):
                grid.append(cells)
        return read_table(grid, ",")
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        return read_csv_text(f.read())


def apply_defaults(parsed, reading="coupon", method="logger"):
    """Settings for rows that do not say (same as the web page's settings panel)."""
    for p in parsed["posts"]:
        if not p["readingGiven"]:
            p["pipe"] = reading == "pipe"
        if not p["methodGiven"] and method != "logger":
            if method == "dvm" and math.isfinite(p["off"]) and not math.isfinite(p["dvm_off"]):
                p["dvm_off"], p["off"] = p["off"], NAN
            elif method == "oscilloscope":
                p["method"] = "oscilloscope"
    if method == "dvm":
        parsed["log"].append("Instant-OFF values treated as multimeter second readings (setting).")
    return parsed


def run_file(path, criterion=-0.85, over=-1.15, reading="coupon", method="logger", draws=8, seed=7):
    if M is None:
        load_model()
    parsed = apply_defaults(read_file(path), reading, method)
    res = analyse(parsed["posts"], criterion=criterion, over=over, draws=draws, seed=seed)
    res["log"] = parsed["log"]
    res["summary"] = summary(res)
    return res


# ---------------------------------------------------------------- Excel report
CLS_NAME = {"under": "UNDER-PROTECTED", "possibly under": "possibly under-protected", "over": "OVER-PROTECTED",
            "possibly over": "possibly over-protected", "protected": "protected"}


def write_report(res, path, source=""):
    import openpyxl
    from openpyxl.styles import Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Summary"
    s = res["summary"]
    rows = [("CP survey results", "cpsim.converter (Python port of the web analyser engine)"), ("input", source),
            ("protection criterion, IR-free (V CSE)", res["opt"]["crit"]),
            ("over-protection limit, IR-free (V CSE)", res["opt"]["over"]),
            ("ON criterion", "SAEP-333: -1.0 V sabkha, -1.1 V elsewhere, to -2.5 V"), ("", ""),
            ("test posts", s["posts"]), ("with instant-OFF", s["with_instant_off"]),
            ("under-protected", s["under"]), ("protected", s["protected"]), ("over-protected", s["over"]),
            ("expected share inside window", round(s["expected_inside_window"], 3)),
            ("CP conformance (Dakwar et al. 2026, Tab. 7)", s["conformance"])]
    for r in rows:
        ws.append(list(r))
    ws["A1"].font = Font(bold=True, size=13)
    for note in res.get("lineNotes", []):
        ws.append(["line-wide shielding risk", note])
    ws.column_dimensions["A"].width = 44
    ws.column_dimensions["B"].width = 70
    wp = wb.create_sheet("Posts")
    head = ["id", "km", "ON (V)", "SAEP-333 ON criterion (V)", "ON meets criterion", "OFF measured (V)",
            "OFF used (V)", "OFF basis", "estimate p50 (V)", "band p10 (V)", "band p90 (V)", "P(under)", "P(over)",
            "class", "resistivity used", "required ON (V)", "flags", "AC check", "recommendation"]
    wp.append(head)
    for c in wp[1]:
        c.font = Font(bold=True)
    for p in res["posts"]:
        e = p["est"]
        wp.append([p["id"], p["km"], round(p["on"], 3), p["onCrit"], "yes" if p["onOk"] else "no",
                   None if p["off"] is None else round(p["off"], 3), round(p["offNow"], 3),
                   p["basis"] if p["off"] is not None else e["basis"], round(e["p50"], 3), round(e["p10"], 3),
                   round(e["p90"], 3), round(p["pu"], 3), round(p["po"], 3), CLS_NAME[p["cls"]], e["rhoLabel"],
                   p["reqTxt"], "; ".join(f["text"] for f in p["flags"]),
                   "" if not p["ac"] else f"{p['ac']['verdict']} ({p['ac']['jac']:.0f} A/m2, {p['ac']['basis']})"
                   + ("" if not p["ac"]["why"] else ": " + "; ".join(p["ac"]["why"])),
                   " ".join(p["rec"])])
    ws2 = wb.create_sheet("Stretches")
    ws2.append(["from km", "to km", "posts", "problem", "recommendation"])
    for st in res["stretches"]:
        ws2.append([st["k0"], st["k1"], st["n"], st["kind"], st["text"]])
    tg = [p for p in res["posts"] if "target" in p["est"]]
    if tg:
        ws3 = wb.create_sheet("What-if")
        ws3.append(["id", "ON now (V)", "target ON (V)", "OFF expected p50 (V)", "p10 (V)", "p90 (V)",
                    "P(under) at target", "anchored on measured OFF"])
        for p in tg:
            t = p["est"]["target"]
            ws3.append([p["id"], round(p["on"], 3), round(t["on"], 3), round(t["p50"], 3), round(t["p10"], 3),
                        round(t["p90"], 3), round(t["pu"], 3), "yes" if t["anchored"] else "no"])
    wl = wb.create_sheet("Read log")
    for line in res.get("log", []):
        wl.append([line])
    wl.column_dimensions["A"].width = 120
    wb.save(path)
    return path


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m cpsim.converter", description=__doc__.split("\n")[0])
    ap.add_argument("input")
    ap.add_argument("-o", "--output")
    ap.add_argument("--criterion", type=float, default=-0.85)
    ap.add_argument("--over", type=float, default=-1.15)
    ap.add_argument("--reading", choices=["coupon", "pipe"], default="coupon")
    ap.add_argument("--method", choices=["logger", "oscilloscope", "dvm"], default="logger")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    load_model()
    res = run_file(a.input, a.criterion, a.over, a.reading, a.method, a.draws, a.seed)
    out = a.output or os.path.splitext(a.input)[0] + "_report.xlsx"
    write_report(res, out, os.path.basename(a.input))
    s = res["summary"]
    print(f"{s['posts']} posts: {s['under']} under, {s['protected']} protected, {s['over']} over; "
          f"conformance {s['conformance']} -> {out}")


if __name__ == "__main__":
    main()
