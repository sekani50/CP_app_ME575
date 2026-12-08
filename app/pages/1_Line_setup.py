"""Line setup: the inputs every page uses (docs/app_design.md sec. 4)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import altair as alt
import pandas as pd
import streamlit as st

from app import inputs as ip, labels as lb, state, ui
from cpsim import coating as co
from cpsim.soil import ARCHIE_M

ui.setup("Line setup")

# ---- load ------------------------------------------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    ex = ui.examples()
    name = st.selectbox("Load an example route", list(ex), index=None, placeholder="Choose an example")
    if st.button("Load example", disabled=name is None):
        with open(ex[name], newline="") as fh:
            ui.load_sheet(fh.read(), name)
        st.rerun()
with right:
    up = st.file_uploader("Or load an input sheet (CSV)", type="csv")
    if up is not None and st.button("Load this sheet"):
        text = up.getvalue().decode("utf-8-sig")
        try:
            ip.from_sheet_text(text)
        except (ip.InputError, ValueError) as e:
            st.error(f"That sheet cannot be read: {e}")
        else:
            ui.load_sheet(text, os.path.splitext(up.name)[0])
            st.rerun()

try:
    ui.line_case()
    version, base_sheet = ui.form_start()
    lc = ip.from_sheet_text(base_sheet)
except (ip.InputError, ValueError) as e:
    st.error(f"The input sheet cannot be read: {e}")
    st.stop()
line_row, seg_rows, station_rows = ip.to_tables(lc)
ln = lc.line
tag = f"_{version}"
if state.enabled():
    st.caption("Each change that passes the input check is saved on this computer, so the line is still here after a reload.")
else:
    st.caption("Each change that passes the input check is kept for this browser session and used by the other pages. "
               "A reload starts again from the example route, so download the input sheet (below) to keep your line.")

# ---- form ------------------------------------------------------------------------------------------------------------
st.subheader("Pipe")
c = st.columns(3)
L_km = c[0].number_input("Length (km)", min_value=0.1, value=ln["L"] / 1e3, format="%g", key="L" + tag)
D = c[1].number_input("Outside diameter (m)", min_value=0.01, value=ln["D"], format="%g", key="D" + tag)
wall = c[2].number_input("Wall thickness (mm)", min_value=0.1, value=ln["t"] * 1e3, format="%g", key="t" + tag)

st.subheader("Coating")
c = st.columns(5)
types, joints = list(co.TYPES), list(co.JOINTS)
ctype = c[0].selectbox("Coating", types, index=types.index(ln["coating"]) if ln["coating"] in types else 0, key="ct" + tag)
joint = c[1].selectbox("Joint coating", joints, index=joints.index(ln["joint"]) if ln["joint"] in joints else 0, key="jt" + tag)
age = c[2].number_input("Age (years)", min_value=0.0, value=float(ln["age"]), format="%g", key="age" + tag)
T = c[3].number_input("Line temperature (°C)", value=float(ln["T"]), format="%g", key="T" + tag)
band = c[4].selectbox("Coating band", ip.BANDS, index=ip.BANDS.index(ln["band"]) if ln["band"] in ip.BANDS else 0,
                      format_func=lambda b: "Central" if b == "central" else lb.CAUTIOUS, key="band" + tag)

st.subheader("Soil along the route")
st.caption("One row per segment. Leave a cell blank if it was not measured: the model then takes the conservative path and "
           "the report flags it. Sabkha 'auto' uses the soil type or name, then ρ < 20 Ω·m as a labelled assumption.")
SEG_COLS = ["start_km", "name", "soil_type", "sabkha", "texture", "rho_measured", "porosity", "saturation", "tds", "T_C", "depth",
            "flow_m_day", "pH", "eh_mV", "srb", "Ca", "Mg", "Na", "K", "Cl", "SO4", "HCO3", "extract_ec", "water_wt", "bulk_density",
            "coating", "joint", "age_y"]
NUM = [k for k in SEG_COLS if k in ip.NUMERIC]
df = pd.DataFrame(seg_rows).reindex(columns=SEG_COLS).astype(object).where(lambda d: d.notna(), "")
for k in NUM:
    df[k] = pd.to_numeric(df[k], errors="coerce")
seg_edit = st.data_editor(df, num_rows="dynamic", width="stretch", hide_index=True, key="seg" + tag, column_config={
    "start_km": st.column_config.NumberColumn("Start (km)", required=True, format="%g"),
    "name": st.column_config.TextColumn("Name", required=True),
    "soil_type": st.column_config.TextColumn("Soil type"),
    "sabkha": st.column_config.SelectboxColumn("Sabkha", options=list(ip.SABKHA_CHOICES), required=True),
    "texture": st.column_config.SelectboxColumn("Texture", options=list(ARCHIE_M), required=True),
    "rho_measured": st.column_config.NumberColumn("Measured ρ (Ω·m)", format="%g"),
    "porosity": st.column_config.NumberColumn("Porosity", format="%g"),
    "saturation": st.column_config.NumberColumn("Saturation", format="%g"),
    "tds": st.column_config.NumberColumn("TDS (g/L)", format="%g"),
    "T_C": st.column_config.NumberColumn("Soil T (°C)", format="%g"),
    "depth": st.column_config.NumberColumn("Depth (m)", format="%g"),
    "flow_m_day": st.column_config.NumberColumn("Water flow (m/day)", format="%g"),
    "eh_mV": st.column_config.NumberColumn("Eh (mV)", format="%g"),
    "srb": st.column_config.TextColumn("SRB (yes/no)"),
    "extract_ec": st.column_config.NumberColumn("1:5 extract EC (dS/m)", format="%g"),
    "water_wt": st.column_config.NumberColumn("Water content (kg/kg)", format="%g"),
    "bulk_density": st.column_config.NumberColumn("Bulk density (g/cm³)", format="%g"),
    "coating": st.column_config.SelectboxColumn("Coating (if different)", options=[""] + types),
    "joint": st.column_config.SelectboxColumn("Joint (if different)", options=[""] + joints),
    "age_y": st.column_config.NumberColumn("Age (if different, y)", format="%g"),
})

st.subheader("CP system")
st.caption("Give a current for every station, or leave all of them blank to let the app search for the current. "
           "**When the currents are blank, the stations that are on share the total current equally.** "
           "Switch a station off to see an outage.")
stations = pd.DataFrame([dict(km=s.km, current_A=s.current_A, on=s.on) for s in lc.stations], columns=["km", "current_A", "on"])
stations["current_A"] = pd.to_numeric(stations["current_A"], errors="coerce")
st_edit = st.data_editor(stations, num_rows="dynamic", hide_index=True, key="st" + tag, column_config={
    "km": st.column_config.NumberColumn("Station position (km)", required=True, format="%g"),
    "current_A": st.column_config.NumberColumn("Current (A)", format="%g"),
    "on": st.column_config.CheckboxColumn("On", default=True),
})
c = st.columns(3)
bed_L = c[0].number_input("Anode bed length (m)", min_value=0.1, value=float(lc.bed["length_m"]), format="%g", key="bl" + tag)
bed_D = c[1].number_input("Anode bed diameter (m)", min_value=0.01, value=float(lc.bed["diam_m"]), format="%g", key="bd" + tag)
emf = c[2].number_input("Back-EMF (V)", min_value=0.0, value=float(lc.bed["back_emf_V"]), format="%g", key="be" + tag)

with st.expander("Line ends (needed only for a linear anode)"):
    st.caption("Real end: the pipe and anode stop here. Symmetry plane: the real line continues, for example at a centre-fed station "
               "or midway between stations. A station on a symmetry plane carries only the current that feeds the modelled side.")
    OPT = ["not answered", *ip.END_CHOICES]
    c = st.columns(2)
    e0 = c[0].selectbox("End at km 0", OPT, index=OPT.index(lc.end_0 or "not answered"), key="e0" + tag)
    eL = c[1].selectbox("Far end", OPT, index=OPT.index(lc.end_L or "not answered"), key="eL" + tag)


def _text(v):
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else (f"{v:g}" if isinstance(v, float) and v == int(v) and abs(v) < 1e15 else str(v))


def build_sheet():
    row = dict(line_row, L_km=repr(float(L_km)), D_m=repr(float(D)), wall_mm=repr(float(wall)), coating=ctype, joint=joint, age_y=repr(float(age)),
               T_C=repr(float(T)), band=band, bed_length_m=repr(float(bed_L)), bed_diam_m=repr(float(bed_D)), back_emf_V=repr(float(emf)),
               end_0="" if e0 == "not answered" else e0, end_L="" if eL == "not answered" else eL)
    segs = []
    for r in seg_edit.to_dict("records"):
        out = {k: (repr(float(v)) if k in NUM and not pd.isna(v) else _text(v)) for k, v in r.items()}
        out["kind"] = "segment"
        segs.append(out)
    sts = st_edit.dropna(subset=["km"])
    row["drain_km"] = repr(float(sts["km"].iloc[0])) if len(sts) else row.get("drain_km", "0")
    rows = [dict(kind="station", station_km=repr(float(s["km"])), station_A="" if pd.isna(s["current_A"]) else repr(float(s["current_A"])),
                 station_on="yes" if s["on"] is not False else "no") for s in sts.to_dict("records")]
    if len(sts) == 1 and bool(sts["on"].iloc[0]):
        row["I_set_A"] = "" if pd.isna(sts["current_A"].iloc[0]) else repr(float(sts["current_A"].iloc[0]))
        rows = []
    accepted = [r for r in ip._rows(st.session_state.sheet) if ip._clean(r.get("kind")).lower() == "segment"]
    segs, moved = ip.resolve_moisture(accepted, segs)
    return ip.sheet_text(row, sorted(segs, key=lambda r: float(r["start_km"] or 0)), rows), moved


# ---- check and keep ----------------------------------------------------------------------------------------------------
try:
    text, moisture_notes = build_sheet()
    new = ip.from_sheet_text(text)
    errors, warnings = ip.validate(new)
except (ip.InputError, ValueError, KeyError, IndexError) as e:
    text, new, errors, warnings, moisture_notes = None, None, [ip.Issue(f"The inputs cannot be read: {e}")], [], []
if moisture_notes and not errors:          # the table must show the cleared cell, so the form starts again from the corrected line
    ui.load_sheet(text, st.session_state.sheet_name)
    st.session_state.moisture_notes = moisture_notes
    st.rerun()

st.subheader("Input check")
for m in st.session_state.pop("moisture_notes", []):
    st.warning(m)
for e in errors:
    st.error(e.message)
for w in warnings:
    if w.outside_checked:
        st.warning(w.message)
notes = [w.message for w in warnings if not w.outside_checked]
if new is not None and ip.station_share_note(new):
    notes.insert(0, ip.station_share_note(new))
if notes:
    st.info("\n".join(f"- {m}" for m in notes))
if not errors:
    st.success("The inputs can be run." + (" Some are outside the checked range, and results will be labelled." if any(w.outside_checked for w in warnings) else ""))
    if text != st.session_state.sheet:
        ui.set_sheet(text, st.session_state.sheet_name)
    rows = [{"Segment": s.name, "From (km)": x / 1e3, "To (km)": e_ / 1e3, "Saturation used": round(u["saturation"], 3), "Saturation source": u["source"],
             "Resistivity (Ω·m)": round(s.resistivity(), 3), "Sabkha": "yes" if d.is_sabkha else "no", "Why": d.reason}
            for (x, s, _), e_, d, u in zip(new.segs, new.seg_edges_m()[1:], new.sabkha_decisions(), ip.saturation_used(new))]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.subheader("Route sketch")
    strip = pd.DataFrame([dict(start=r["From (km)"], end=r["To (km)"], soil=r["Segment"], y=0) for r in rows])
    marks = pd.DataFrame([dict(km=s.km, state="on" if s.on else "off", y=0) for s in new.stations])
    soil = alt.Chart(strip).mark_bar(height=34).encode(x=alt.X("start:Q", title="Distance along the line (km)", scale=alt.Scale(domain=[0, new.line["L"] / 1e3], nice=False)), x2="end:Q", y=alt.Y("y:O", axis=None),
                                                       color=alt.Color("soil:N", title="Soil", sort=None), tooltip=["soil:N", "start:Q", "end:Q"])
    station = alt.Chart(marks).mark_point(shape="triangle-down", size=190, filled=True, stroke="white", yOffset=-26).encode(x="km:Q", y=alt.Y("y:O", axis=None), fill=alt.Fill("state:N", title="Station", scale=alt.Scale(domain=["on", "off"], range=["#1f2937", "#c0392b"])),
                                                                                                                           tooltip=["km:Q", "state:N"])
    st.altair_chart(alt.layer(soil, station).resolve_scale(color="independent").properties(height=110), width="stretch")
    st.download_button("Download this input sheet (CSV)", text, file_name=f"{st.session_state.sheet_name}.csv", mime="text/csv")
