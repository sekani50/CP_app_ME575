"""Remediation: re-tune, second station, recoat and linear anode, compared on protection (docs/app_design.md sec. 11.2; questions R1, C12)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import altair as alt
import pandas as pd
import streamlit as st

from app import remedy as rd, ui

ui.setup("Remediation")
lc = ui.ready_case()
st.write("Compares what could be done about this line over the coming years. Each option is solved again for every year as the coating ages.")
st.caption(rd.NO_COST)
cr = ui.criterion_picker()
tab_compare, tab_map = st.tabs(["Compare the options", "Today's map"])

NAMES = dict(option="Option", detail="Detail", years_with_window="Years with a window", years_gained="Years gained over re-tuning", first_year_without="First year without",
             km_years_under="km-years under", km_years_over="km-years over", current_start_A="Current at the start (A)", current_end_A="Current at the end (A)",
             km_in_window_end="km in window, end year", mA_per_m_max="Largest current per metre (mA/m)")

with tab_compare:
    c = st.columns(2)
    horizon = c[0].number_input("Years ahead", min_value=1, max_value=40, value=20)
    step_default = 1000 if lc.line["L"] <= 10000 else 2000
    st.markdown("**Re-tuning the existing stations is always included.** Add the options to compare:")
    c = st.columns(3)
    use_station = c[0].checkbox("Second station", value=True)
    use_recoat = c[1].checkbox("Recoat one block")
    use_linear = c[2].checkbox("Linear anode")
    params = dict(criterion=cr, horizon_y=int(horizon), options=[])
    if use_station:
        params["options"].append("station")
        params["x2_step_m"] = float(st.number_input("Second station: positions tested every (m)", min_value=250, max_value=10000, value=step_default, step=250))
    if use_recoat:
        params["options"].append("recoat")
        params["recoat"] = st.selectbox("Recoat with", list(rd.RECOAT_NAMES), format_func=rd.RECOAT_NAMES.get)
    ends_missing = False
    if use_linear:
        params["options"].append("linear")
        ends_missing = lc.end_0 is None or lc.end_0 == "" or lc.end_L is None or lc.end_L == ""
        if ends_missing:
            st.error("A linear anode needs an answer for each line end. On the Line setup page, open 'Line ends' and say whether km 0 and the far end are real ends or symmetry planes.")
        else:
            st.caption(f"Line ends from the Line setup page: {rd._ends_text(lc)}. The anode is mirrored only across a symmetry plane.")
        c = st.columns(4)
        params["lateral_m"] = float(c[0].number_input("Distance from the pipe (m)", min_value=0.5, max_value=50.0, value=2.0, format="%g"))
        params["depth_m"] = float(c[1].number_input("Anode depth (m)", min_value=0.3, max_value=10.0, value=1.5, format="%g"))
        params["feed_m"] = float(c[2].number_input("Feed spacing (m)", min_value=100.0, max_value=10000.0, value=1000.0, step=100.0, format="%g"))
        params["core"] = c[3].checkbox("Include core drop", help="#6 AWG copper core, 1.3 mΩ/m, as in the linear-anode study. Off means uniform current along the anode.")   # C12c
        if params["core"]:
            params["d_backfill_m"] = float(st.number_input("Backfill column diameter (m)", min_value=0.02, max_value=0.5, value=0.10, format="%g"))
    st.caption("A long line can take several minutes, most of all with a recoat or linear anode. The run continues and is saved if you leave this page.")
    if st.button("Compare the options", type="primary", disabled=ends_missing or not lc.active()):
        ui.remember("remediation", ui.run("remediation", lc, params, "Comparing the options"))
    res = ui.recall("remediation")
    if res is None:
        st.info("Choose the options, then press Compare the options.")
    else:
        if ui.answer(res):
            df = pd.DataFrame(res["tables"]["options"]).rename(columns=NAMES).dropna(axis=1, how="all")
            st.dataframe(df, hide_index=True, width="stretch")
            year = pd.DataFrame(res["tables"]["yearly"])
            if len(year):
                pick = alt.selection_point(fields=["option"], bind="legend")
                base = alt.Chart(year).encode(x=alt.X("year:Q", title="Years from now"), color=alt.Color("option:N", title=None),
                                              opacity=alt.condition(pick, alt.value(1), alt.value(0.2)),
                                              tooltip=["option:N", "year:Q", alt.Tooltip("km_in_window:Q", format=".2f"), alt.Tooltip("setting_A:Q", format=".3g"), "window:N"])
                c = st.columns(2)
                c[0].altair_chart(base.mark_line(point=True).encode(y=alt.Y("km_in_window:Q", title="km within limits at the best setting")).add_params(pick).properties(height=320), width="stretch")
                c[1].altair_chart(base.mark_line(point=True).encode(y=alt.Y("setting_A:Q", title="Total current at the best setting (A)", scale=alt.Scale(type="log"))).add_params(pick).properties(height=320), width="stretch")
        ui.details(res)

with tab_map:
    st.write("For today's coating: where a second station would widen the window most, and which pieces to recoat first.")
    c = st.columns(2)
    step = c[0].number_input("Second station: positions tested every (m) ", min_value=250, max_value=10000, value=500 if lc.line["L"] <= 10000 else 2000, step=250)
    seg = c[1].number_input("Recoat piece length (m)", min_value=250, max_value=5000, value=500 if lc.line["L"] <= 10000 else 1000, step=250)
    if st.button("Build today's map", type="primary", disabled=not lc.active()):
        ui.remember("remedy_map", ui.run("remedy_map", lc, dict(criterion=cr, x2_step_m=float(step), seg_m=float(seg)), "Building the map"))
    res = ui.recall("remedy_map")
    if res is None:
        st.info("Press Build today's map.")
    else:
        if ui.answer(res):
            df = pd.DataFrame(res["tables"]["station_map"])
            df["low_txt"] = [rd.limit_text(v, f) for v, f in zip(df["window_low_A"], df["low_beyond_cap"])]
            df["high_txt"] = [rd.limit_text(v, f) for v, f in zip(df["window_high_A"], df["high_at_cap"])]
            heat = alt.Chart(df).mark_rect().encode(x=alt.X("second_station_km:O", title="Second station position (km)"),
                                                    y=alt.Y("share_pct:O", title="Share of the current at the second station (%)", sort="descending"),
                                                    color=alt.Color("ratio:Q", title="Window ratio (high ÷ low)", scale=alt.Scale(scheme="blues")),
                                                    tooltip=[alt.Tooltip("second_station_km:O", title="Position (km)"), alt.Tooltip("share_pct:O", title="Share (%)"),
                                                             alt.Tooltip("low_txt:N", title="Window low (A)"), alt.Tooltip("high_txt:N", title="Window high (A)"),
                                                             alt.Tooltip("ratio:Q", title="Window ratio (high ÷ low)", format=".2f")])
            st.altair_chart(heat.properties(height=280), width="stretch")
            st.caption(rd.WINDOW_RATIO_NOTE)
            st.subheader("Recoat order")
            order = pd.DataFrame(res["tables"]["recoat_order"])
            order["low_txt"] = [rd.limit_text(v, f) for v, f in zip(order["window_low_A"], order["low_beyond_cap"])]
            order["high_txt"] = [rd.limit_text(v, f) for v, f in zip(order["window_high_A"], order["high_at_cap"])]
            order = order[["step", "recoated_piece", "km_recoated", "low_txt", "high_txt", "ratio", "window"]]
            st.dataframe(order.rename(columns=dict(step="Step", recoated_piece="Piece added", km_recoated="km recoated", low_txt="Window low (A)", high_txt="Window high (A)",
                                                   ratio="Window ratio (high ÷ low)", window="Common window")),
                         hide_index=True, width="stretch", column_config={"Window ratio (high ÷ low)": st.column_config.NumberColumn(format="%.2f")})
            st.caption(rd.WINDOW_RATIO_NOTE)
        ui.details(res)
