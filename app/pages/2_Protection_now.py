"""Protection now: the line at a setting (docs/app_design.md sec. 5, questions I1, O3, O6)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from app import ui

ui.setup("Protection now")
lc = ui.ready_case()

c = st.columns([2, 1])
with c[0]:
    cr = ui.criterion_picker()
with c[1]:
    given = lc.setting_A()
    I = st.number_input("Total current (A)", min_value=0.0, value=given, format="%g", placeholder="Blank: use the operating window",
                        disabled=not lc.active(), help="Station shares stay as on the Line setup page.")
if st.button("Calculate", type="primary"):
    params = dict(criterion=cr)
    if I is not None and lc.active():
        params["I_total_A"] = float(I)
    ui.remember("protection", ui.run("protection", lc, params))

res = ui.recall("protection")
if res is None:
    st.info("Choose the criterion and current, then press Calculate.")
    st.stop()
if ui.answer(res):
    d = res["data"]
    a = d["assess"]
    st.caption(f"Current used: {d['I_total_A']:.4g} A ({d['I_source']}).")
    if d.get("free_corrosion"):
        st.caption(f"Largest current flowing along the steel between soils: {d['current_between_soils_A']:.2g} A.")
    m = st.columns(4)
    m[0].metric("Under-protected", f"{a['under_km']:.2f} km")
    m[1].metric("In window", f"{a['in_window_km']:.2f} km")
    m[2].metric("Over-protected", f"{a['over_km']:.2f} km")
    m[3].metric("Largest IR drop", f"{abs(a['ir_drop_max_V']) * 1000:.0f} mV")
    st.altair_chart(ui.profile_chart(res["tables"]["profile"]), width="stretch")
    ui.line_key()
    if "on_short_km" in a:
        st.write(f"**ON check:** {a['on_short_km']:.2f} km is short of the ON minimum, and {a['on_beyond_upper_km']:.2f} km is beyond the −3.0 V ON upper limit.")
    st.subheader("Stations")
    st.dataframe(ui.frame(res["tables"]["stations"]), hide_index=True)
    if "coupon_check" in res["tables"]:
        st.subheader("FBE in sabkha: SAEP-333 coupon OFF limit")
        st.dataframe(ui.frame(res["tables"]["coupon_check"]), hide_index=True)
ui.details(res)
