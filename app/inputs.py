"""
The line case: one object that feeds every page (docs/app_design.md sec. 4).

The input sheet of cpsim/segment_report.py stays the single format. This module reads it through segment_report.read_sheet,
so an old sheet gives exactly the same line and soils, and adds the optional columns and rows of design sec. 4.3.
"""
from __future__ import annotations

import csv, io, math, os, re, tempfile
from dataclasses import dataclass, field
from typing import Optional

from cpsim import coating as co, segment_report as sr
from cpsim.soil import ARCHIE_M, Soil

SEGMENT_EXTRA = ("sabkha", "soil_type")
LINE_EXTRA = ("bed_length_m", "bed_diam_m", "back_emf_V", "end_0", "end_L")
STATION_EXTRA = ("station_km", "station_A", "station_on")
BASE_COLUMNS = ("kind", "start_km", "name", "texture", *sr.SOIL_FLOAT, *sr.ION_KEYS, "srb", "coating", "joint", "age_y",
                "band", "L_km", "D_m", "wall_mm", "drain_km", "I_set_A", "horizon_y")
COLUMNS = (*BASE_COLUMNS, *SEGMENT_EXTRA, *LINE_EXTRA, *STATION_EXTRA)
NUMERIC = (*sr.SOIL_FLOAT, *sr.ION_KEYS, "start_km", "age_y", "L_km", "D_m", "wall_mm", "drain_km", "I_set_A", "horizon_y",
           "bed_length_m", "bed_diam_m", "back_emf_V", "station_km", "station_A")

BED_DEFAULT = dict(length_m=30.0, diam_m=0.25, back_emf_V=2.0)     # as cpsim/soil_effect.py
SABKHA_CHOICES = ("auto", "yes", "no")
END_CHOICES = ("real", "symmetry")
BANDS = ("central", "low")
SABKHA_RHO = 20.0                                                  # ohm m, Dakwar et al. 2026 Tables 4-6

# ranges the studies cover; outside them results are labelled "Outside checked range"
CHECKED_D_M = (0.273, 1.422)       # 10.75" project line to the 56" corridor line
CHECKED_L_KM = (1.0, 202.0)        # up to Aramco Pipeline 2
CHECKED_AGE_Y = 30.0               # ageing studies run 0-30 y
CHECKED_POROSITY = (0.20, 0.57)    # Al-Saeedi 2022, as cited in cpsim/soil.py
WINDOW_CAP_A = 100.0               # cpsim/window.py search cap


class InputError(ValueError):
    """The sheet cannot be read; the message says where."""


@dataclass
class Station:
    km: float
    current_A: Optional[float] = None
    on: bool = True


@dataclass
class SabkhaDecision:
    is_sabkha: bool
    basis: str            # chosen | named | resistivity | unknown
    assumption: bool
    reason: str


@dataclass
class Issue:
    message: str
    outside_checked: bool = False


@dataclass
class LineCase:
    line: dict
    segs: list
    stations: list
    sabkha: list
    soil_type: list
    bed: dict = field(default_factory=lambda: dict(BED_DEFAULT))
    end_0: Optional[str] = None
    end_L: Optional[str] = None
    raw_moisture: list = field(default_factory=list)     # saturation and TDS cells as entered: the Soil object overwrites both when it derives them

    def active(self):
        return [s for s in self.stations if s.on]

    def shares(self):
        """(km, share of the total) of the stations that are on. Blank currents share equally."""
        on = self.active()
        if not on:
            return []
        total = sum(s.current_A or 0.0 for s in on)
        if all(s.current_A is not None for s in on) and total > 0:
            return [(s.km, s.current_A / total) for s in on]
        return [(s.km, 1.0 / len(on)) for s in on]

    def setting_A(self):
        """Total current of the stations that are on, or None when not given."""
        on = self.active()
        if not on or any(s.current_A is None for s in on):
            return None
        return float(sum(s.current_A for s in on))

    def seg_edges_m(self):
        return [x for x, _, _ in self.segs] + [self.line["L"]]

    def sabkha_decisions(self):
        return [classify_sabkha(c, t, s.name, s.resistivity())
                for c, t, (_, s, _) in zip(self.sabkha, self.soil_type, self.segs)]


def station_share_note(lc):
    """The assumption made when several stations are on and none has a current entered, or None when it does not apply."""
    on = lc.active()
    if len(on) < 2 or any(s.current_A is not None for s in on):
        return None
    return (f"Assumption: no current is entered for the {len(on)} stations that are on, so they share the total current equally "
            f"({100 / len(on):.0f} % each). Enter the station currents if the real split is known.")


# ---- sabkha rule (Ade, 18 Nov 2026; design sec. 4.1) -----------------------------------------------------------------
_NEGATED = re.compile(r"\b(?:non|not|no)[\s_-]*(?:a\s+)?s[aeu]bkh\w*")
_SABKHA = re.compile(r"s[aeu]bkh")


def says_sabkha(text):
    """True if the text names sabkha (sabkha, sebkha, subkha); 'non-sabkha' does not count."""
    return bool(_SABKHA.search(_NEGATED.sub(" ", (text or "").lower())))


def classify_sabkha(choice, soil_type, name, rho):
    choice = (choice or "auto").strip().lower()
    if choice == "yes":
        return SabkhaDecision(True, "chosen", False, "set to sabkha on the input sheet")
    if choice == "no":
        return SabkhaDecision(False, "chosen", False, "set to non-sabkha on the input sheet")
    if says_sabkha(soil_type):
        return SabkhaDecision(True, "named", False, f"the soil type says sabkha ({soil_type.strip()})")
    if says_sabkha(name):
        return SabkhaDecision(True, "named", False, f"the segment name says sabkha ({name.strip()})")
    if rho is None or not math.isfinite(rho):
        return SabkhaDecision(False, "unknown", True, "assumed non-sabkha: no resistivity available")
    if rho < SABKHA_RHO:
        return SabkhaDecision(True, "resistivity", True, f"assumed sabkha: ρ = {rho:.3g} Ω·m is below {SABKHA_RHO:g} Ω·m")
    return SabkhaDecision(False, "resistivity", True, f"assumed non-sabkha: ρ = {rho:.3g} Ω·m is not below {SABKHA_RHO:g} Ω·m")


# ---- reading ---------------------------------------------------------------------------------------------------------
def _rows(text):
    return list(csv.DictReader(r for r in io.StringIO(text) if not r.lstrip().startswith("#")))


def _clean(v):
    return (v or "").strip()


def _num(v):
    v = _clean(v)
    return None if v == "" else float(v)


def _check_numbers(rows):
    for i, row in enumerate(rows, start=1):
        for k in NUMERIC:
            v = _clean(row.get(k))
            if v == "":
                continue
            try:
                ok = math.isfinite(float(v))
            except ValueError:
                ok = False
            if not ok:
                who = _clean(row.get("name")) or _clean(row.get("kind")) or f"row {i}"
                raise InputError(f"{who}: '{v}' in column {k} is not a number")


def _on(v):
    v = _clean(v).lower()
    return v not in ("0", "false", "no", "off", "n")


def from_sheet_text(text):
    """Read a sheet (old or extended) into a LineCase."""
    rows = _rows(text)
    _check_numbers(rows)
    fd, path = tempfile.mkstemp(suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            fh.write(text)
        try:
            line, segs = sr.read_sheet(path)
        except (KeyError, TypeError, AttributeError) as e:
            raise InputError(f"The sheet is missing a required value: {e}") from e
    finally:
        os.remove(path)
    seg_rows = sorted((r for r in rows if _clean(r.get("kind")).lower() == "segment"), key=lambda r: float(r["start_km"]))
    line_row = next(r for r in rows if _clean(r.get("kind")).lower() == "line")
    stations = [Station(float(r["station_km"]), _num(r.get("station_A")), _on(r.get("station_on")))
                for r in rows if _clean(r.get("kind")).lower() == "station" and _clean(r.get("station_km"))]
    if not stations:
        stations = [Station(line["drain"] / 1e3, line["I_set"], True)]
    else:
        stations.sort(key=lambda s: s.km)
        first = next((s for s in stations if s.on), stations[0])
        line["drain"] = first.km * 1e3
        total = sum(s.current_A or 0.0 for s in stations if s.on)
        line["I_set"] = total if total > 0 and all(s.current_A is not None for s in stations if s.on) else None
    bed = dict(length_m=_num(line_row.get("bed_length_m")) or BED_DEFAULT["length_m"],
               diam_m=_num(line_row.get("bed_diam_m")) or BED_DEFAULT["diam_m"],
               back_emf_V=(BED_DEFAULT["back_emf_V"] if _num(line_row.get("back_emf_V")) is None
                           else _num(line_row.get("back_emf_V"))))
    return LineCase(line=line, segs=segs, stations=stations,
                    sabkha=[(_clean(r.get("sabkha")).lower() or "auto") for r in seg_rows],
                    soil_type=[_clean(r.get("soil_type")) for r in seg_rows], bed=bed,
                    end_0=_clean(line_row.get("end_0")).lower() or None, end_L=_clean(line_row.get("end_L")).lower() or None,
                    raw_moisture=[dict(saturation=_clean(r.get("saturation")), tds=_clean(r.get("tds"))) for r in seg_rows])


def read_sheet(path):
    with open(path, newline="") as fh:
        return from_sheet_text(fh.read())


# ---- saturation and water content on one soil row (design sec. 15.1) ----------------------------------------------------
def saturation_used(lc):
    """For each segment: the saturation the model uses, and where it comes from. cpsim.soil.Soil lets a water content override a typed saturation."""
    raws = list(lc.raw_moisture) + [{}] * (len(lc.segs) - len(lc.raw_moisture))
    out = []
    for (_, s, _), raw in zip(lc.segs, raws):
        typed = bool(raw.get("saturation"))
        if s.water_wt is not None:
            source = "from water content" + (" (typed saturation ignored)" if typed else "")
        else:
            source = "typed" if typed else "default"
        out.append(dict(segment=s.name, saturation=float(s.saturation), source=source))
    return out


def _cell(row, key):
    v = row.get(key)
    v = "" if v is None else str(v).strip()
    return None if v == "" else float(v)


def _derived_tds(row):
    """Pore-water TDS (g/L) that the model derives from this row's 1:5 extract EC and moisture, or None."""
    kw = {k: _cell(row, k) for k in ("porosity", "saturation", "water_wt", "bulk_density", "extract_ec")}
    kw = {k: v for k, v in kw.items() if v is not None}
    if "extract_ec" not in kw or not kw.get("porosity"):
        return None
    return Soil("row", **kw).tds


def resolve_moisture(previous, rows):
    """(rows, messages). The moisture value typed last wins and the other is cleared. Rows are matched by name and start with the last accepted rows.
    When both values are present and neither was the last one typed, the row is left alone, and validate() reports it."""
    key = lambda r: (_clean(r.get("name")), _cell(r, "start_km"))        # two segments may share a name
    before = {key(r): r for r in previous}
    out, notes = [], []
    for row in rows:
        r = dict(row)
        p = before.get(key(r))
        if p is None:
            out.append(r)
            continue
        name = _clean(r.get("name"))
        sat, water = _cell(r, "saturation"), _cell(r, "water_wt")
        new_sat, new_water = sat != _cell(p, "saturation"), water != _cell(p, "water_wt")
        if sat is not None and water is not None and new_sat != new_water:
            if new_sat:
                r["water_wt"] = ""
                notes.append(f"{name}: the saturation {sat:g} you typed is now used, and the water content {water:g} kg/kg was cleared, because the model cannot use both.")
            else:
                r["saturation"] = ""
                notes.append(f"{name}: the water content {water:g} kg/kg you typed is now used, and the saturation {sat:g} was cleared, because the model cannot use both.")
        tds = _cell(r, "tds")
        if (new_sat or new_water) and tds is not None and _cell(r, "extract_ec") is not None and tds == _cell(p, "tds"):
            old = _derived_tds(p)
            if old and abs(tds / old - 1.0) < 0.01:
                r["tds"] = ""
                notes.append(f"{name}: the pore-water TDS came from the old moisture, so it is worked out again from the extract EC.")
        out.append(r)
    return out, notes


# ---- writing ---------------------------------------------------------------------------------------------------------
def _default_station(lc):
    return (len(lc.stations) == 1 and lc.stations[0].on and lc.stations[0].km * 1e3 == lc.line["drain"]
            and lc.stations[0].current_A == lc.line["I_set"])


def to_tables(lc):
    """(line row, segment rows, station rows) as dictionaries of text, the form the pages edit."""
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.close(fd)
    try:
        sr.write_sheet(path, lc.line, lc.segs)
        with open(path, newline="") as fh:
            rows = _rows(fh.read())
    finally:
        os.remove(path)
    line_row = next(r for r in rows if r["kind"] == "line")
    line_row.update(bed_length_m=lc.bed["length_m"], bed_diam_m=lc.bed["diam_m"], back_emf_V=lc.bed["back_emf_V"],
                    end_0=lc.end_0 or "", end_L=lc.end_L or "")
    seg_rows = [r for r in rows if r["kind"] == "segment"]
    for r, c, t in zip(seg_rows, lc.sabkha, lc.soil_type):
        r.update(sabkha=c, soil_type=t)
    for r, raw in zip(seg_rows, lc.raw_moisture):
        r.update(raw)
    station_rows = [] if _default_station(lc) else [
        dict(kind="station", station_km=s.km, station_A="" if s.current_A is None else s.current_A,
             station_on="yes" if s.on else "no") for s in lc.stations]
    return line_row, seg_rows, station_rows


def sheet_text(line_row, seg_rows, station_rows=()):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerow(line_row)
    w.writerows(seg_rows)
    w.writerows(station_rows)
    return out.getvalue()


def to_sheet_text(lc):
    return sheet_text(*to_tables(lc))


# ---- checks before any run (design sec. 4) ----------------------------------------------------------------------------
def validate(lc):
    """(errors, warnings). Errors stop the run. Warnings let it run; those marked outside_checked change the evidence label."""
    err, warn = [], []
    ln = lc.line
    L_km = ln["L"] / 1e3
    for name, v in (("Length", ln["L"]), ("Diameter", ln["D"]), ("Wall thickness", ln["t"])):
        if v is None or v <= 0:
            err.append(Issue(f"{name} must be above zero."))
    if err:
        return err, warn
    if ln["t"] >= ln["D"] / 2:
        err.append(Issue("Wall thickness must be less than half the diameter."))
    if ln["age"] < 0:
        err.append(Issue("Coating age cannot be negative."))
    if ln["band"] not in BANDS:
        err.append(Issue(f"Coating band must be one of {', '.join(BANDS)}."))
    if ln["horizon"] <= 0:
        err.append(Issue("The forecast horizon must be above zero."))
    if lc.bed["length_m"] <= 0 or lc.bed["diam_m"] <= 0 or lc.bed["back_emf_V"] < 0:
        err.append(Issue("Anode bed length and diameter must be above zero, and back-EMF cannot be negative."))
    for label, v in (("km 0", lc.end_0), ("far", lc.end_L)):
        if v is not None and v not in END_CHOICES:
            err.append(Issue(f"The {label} line end must be 'real' or 'symmetry'."))

    # segments
    starts = [x for x, _, _ in lc.segs]
    if abs(starts[0]) > 1e-9:
        err.append(Issue("The first segment must start at km 0."))
    if len(set(starts)) != len(starts):
        err.append(Issue("Two segments start at the same km."))
    if starts[-1] >= ln["L"]:
        err.append(Issue("Every segment must start before the end of the line."))
    for (x0, s, over), choice in zip(lc.segs, lc.sabkha):
        n = s.name
        if s.texture not in ARCHIE_M:
            err.append(Issue(f"{n}: texture must be one of {', '.join(ARCHIE_M)}. Use the soil type column for other names."))
        if not 0 < s.porosity <= 1:
            err.append(Issue(f"{n}: porosity must be above 0 and not above 1."))
        elif not CHECKED_POROSITY[0] <= s.porosity <= CHECKED_POROSITY[1]:
            warn.append(Issue(f"{n}: porosity {s.porosity:g} is outside the {CHECKED_POROSITY[0]}-{CHECKED_POROSITY[1]} evidence range.", True))
        if not 0 <= s.saturation <= 1:
            err.append(Issue(f"{n}: saturation must be between 0 and 1."))
        if s.rho_measured is not None and s.rho_measured <= 0:
            err.append(Issue(f"{n}: measured resistivity must be above zero."))
        if s.rho_measured is None and not s.has_chemistry():
            err.append(Issue(f"{n}: give a measured resistivity, or pore-water ions or TDS."))
        if choice not in SABKHA_CHOICES:
            err.append(Issue(f"{n}: sabkha must be one of {', '.join(SABKHA_CHOICES)}."))
        ctype, joint = over.get("coating", ln["coating"]), over.get("joint", ln["joint"])
        if ctype not in co.TYPES:
            err.append(Issue(f"{n}: coating '{ctype}' is not in the catalogue ({', '.join(co.TYPES)})."))
        else:
            limits = [v for v in (co.TYPES[ctype].T_dry, co.TYPES[ctype].T_wet) if v is not None]
            if limits and ln["T"] > max(limits):
                warn.append(Issue(f"{n}: line temperature {ln['T']:g} °C is above the {ctype} service limit.", True))
        if joint not in co.JOINTS:
            err.append(Issue(f"{n}: joint '{joint}' is not in the catalogue ({', '.join(co.JOINTS)})."))
        elif co.JOINTS[joint].T_limit is not None and ln["T"] > co.JOINTS[joint].T_limit:
            warn.append(Issue(f"{n}: line temperature {ln['T']:g} °C is above the {joint} joint limit.", True))
        if s.rho_measured is None and s.has_chemistry():
            warn.append(Issue(f"{n}: resistivity is derived from the soil properties, not measured."))
    for (_, s, _), used in zip(lc.segs, saturation_used(lc)):
        if "ignored" in used["source"]:
            warn.append(Issue(f"{s.name}: both a saturation and a water content are given. The water content decides, so the model uses saturation {used['saturation']:.3g}. "
                              "Clear one of the two, or retype the one you want."))

    # stations
    kms = [s.km for s in lc.stations]
    if len(set(kms)) != len(kms):
        err.append(Issue("Two stations are at the same km."))
    for s in lc.stations:
        if not 0 <= s.km <= L_km:
            err.append(Issue(f"The station at km {s.km:g} is beyond the line, which runs from km 0 to km {L_km:g}."))
        if s.current_A is not None and s.current_A < 0:
            err.append(Issue(f"The station at km {s.km:g} has a negative current."))
    given = [s.current_A is not None for s in lc.stations]
    if any(given) and not all(given):
        err.append(Issue("Give a current for every station, or leave all station currents blank."))
    if not lc.active():
        warn.append(Issue("All stations are switched off, so only the unprotected state can be calculated."))
    if (lc.setting_A() or 0.0) > WINDOW_CAP_A:
        warn.append(Issue(f"The total current is above the {WINDOW_CAP_A:g} A limit of the window search.", True))

    # checked ranges
    if not CHECKED_D_M[0] <= ln["D"] <= CHECKED_D_M[1]:
        warn.append(Issue(f"Diameter {ln['D']:g} m is outside the studied range {CHECKED_D_M[0]}-{CHECKED_D_M[1]} m.", True))
    if not CHECKED_L_KM[0] <= L_km <= CHECKED_L_KM[1]:
        warn.append(Issue(f"Length {L_km:g} km is outside the studied range {CHECKED_L_KM[0]:g}-{CHECKED_L_KM[1]:g} km.", True))
    if ln["age"] > CHECKED_AGE_Y:
        warn.append(Issue(f"Coating age {ln['age']:g} y is beyond the {CHECKED_AGE_Y:g} y covered by the ageing studies.", True))
    return err, warn
