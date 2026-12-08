"""Future: ageing, setting life and run-out (docs/app_design.md sec. 5, questions O5, C1, C3, C9)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import altair as alt
import streamlit as st

from app import labels as lb, ui

ui.setup("Future")
lc = ui.ready_case()
cr = ui.criterion_picker()
c = st.columns(3)
horizon = c[0].number_input("Years ahead", min_value=1, max_value=60, value=int(lc.line["horizon"]))
step = c[1].selectbox("Required current every", [1, 2, 5, 10], index=2, format_func=lambda v: f"{v} years")
rating = c[2].number_input("Rectifier rating (A, optional)", min_value=0.0, value=None, format="%g", placeholder="Not given")
st.caption(f"The setting followed is {lc.setting_A():.3g} A from the Line setup page." if lc.setting_A() else
           "No setting is given on the Line setup page, so the app follows the middle of today's window under the selected criterion.")
if st.button("Calculate", type="primary", disabled=not lc.active()):
    params = dict(criterion=cr, horizon_y=float(horizon), step_y=float(step))
    if rating:
        params["rating_A"] = float(rating)
    ui.remember("future", ui.run("future", lc, params, "Ageing the coating"))

res = ui.recall("future")
if res is None:
    st.info("Press Calculate to follow the line through the coming years.")
    st.stop()
if ui.answer(res):
    d = res["data"]
    st.caption(f"Setting followed: {d['I_set_A']:.4g} A ({d['I_source']}).")
    rows = ui.frame(res["tables"]["ageing"])
    long = rows.melt(id_vars=["years_from_now"], value_vars=["required_central_A", "required_design_value_A"], var_name="series", value_name="A").dropna()
    names = dict(required_central_A="Required, central coating", required_design_value_A="Required, " + lb.CAUTIOUS_LC)
    long["series"] = long["series"].map(names)
    chart = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("years_from_now:Q", title="Years from now"), y=alt.Y("A:Q", title="Current for −0.85 V IR-free (A)"),
        color=alt.Color("series:N", title=None, scale=alt.Scale(range=["#1f6fb2", "#d68910"])),
        tooltip=["series:N", "years_from_now:Q", alt.Tooltip("A:Q", format=".3g")])
    layers = [chart, alt.Chart(rows.assign(A=d["I_set_A"])).mark_rule(color="#2e8b57", strokeDash=[6, 4]).encode(y="A:Q")]
    if d.get("rating_A"):
        layers.append(alt.Chart(rows.assign(A=d["rating_A"])).mark_rule(color="#c0392b").encode(y="A:Q"))
    st.altair_chart(alt.layer(*layers).properties(height=340), width="stretch")
    st.caption("Dashed green line: the setting followed." + (" Solid red line: the rectifier rating." if d.get("rating_A") else ""))
    on = d["life"].get("on_first")
    if on:
        st.write(f"**ON minimum:** the setting first falls short of it {'today' if on['years_from_now'] == 0 else 'in ' + str(on['years_from_now']) + ' years'}, at km {on['km']:.2f}.")
    elif "on_first" in d["life"]:
        st.write("**ON minimum:** the setting stays within it over this period.")
    view = rows.rename(columns=dict(age_y="Coating age (y)", years_from_now="Years from now", required_central_A="Required, central (A)",
                                    required_design_value_A="Required, cautious coating (A)", window_lo_A="Window low (A)", window_hi_A="Window high (A)",
                                    window_exists="Common window"))
    st.dataframe(view, hide_index=True, width="stretch")
ui.details(res)
