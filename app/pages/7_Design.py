"""Design: maximum length per soil, coating and joint comparison (docs/app_design.md sec. 11.3; questions D2, C6, C7)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import altair as alt
import pandas as pd
import streamlit as st

from app import remedy as rd, ui
from cpsim import coating as co

ui.setup("Design")
lc = ui.ready_case()
st.write("Compares design choices for the soils on this line. " + rd.DESIGN_NOTE)
soils = [s.name for s in rd.line_soils(lc)]
chosen = st.multiselect("Soils to compare", soils, default=soils[:3])
tab_len, tab_coat, tab_joint = st.tabs(["Maximum length", "Coating comparison", "Joint comparison"])


def show(result, table, names, config=None):
    if result is None:
        st.info("Press the button to calculate.")
        return
    if ui.answer(result):
        st.dataframe(pd.DataFrame(result["tables"][table]).drop(columns=["max_length_km"], errors="ignore").rename(columns=names), hide_index=True, width="stretch",
                     column_config=config)
    ui.details(result)


with tab_len:
    st.caption(f"Longest line that one station at km 0 can keep within −0.85 / −1.15 V IR-free. Coating: {lc.line['coating']} + {lc.line['joint']}.")
    ages = st.multiselect("Coating ages (years)", [0, 5, 10, 15, 20, 25, 30], default=[0, 20])
    if st.button("Find the maximum length", type="primary", disabled=not chosen or not ages):
        ui.remember("design_length", ui.run("design_length", lc, dict(soils=chosen, ages=[float(a) for a in sorted(ages)]), "Searching the length"))
    show(ui.recall("design_length"), "max_length", dict(soil="Soil", resistivity_ohm_m="Resistivity (Ω·m)", coating_band="Coating band", coating_age_y="Coating age (y)", max_length="Maximum length"))

with tab_coat:
    pairs = [("FBE", "visco_elastic"), ("FBE", "liquid_epoxy"), ("3LPE", "HSS"), ("FBE_HT", "FBE_HT"), ("3LPP", "PP_sleeve"), ("PE_tape", "tape"), ("coal_tar", "tape"), ("extruded_PE", "HSS")]
    label = lambda p: f"{co.TYPES[p[0]].name} + {co.JOINTS[p[1]].name}"
    picked = st.multiselect("Coating and joint", pairs, default=pairs[:3], format_func=label)
    c = st.columns(3)
    age_list = c[0].multiselect("Ages (years)", [0, 5, 10, 15, 20, 25, 30], default=[0, 10, 20, 30], key="coat_ages")
    band = c[1].selectbox("Coating band", ["central", "low"], format_func=dict(rd.BANDS).get)
    coat_L = c[2].number_input("Line length (km)", min_value=0.5, max_value=200.0, value=float(lc.line["L"]) / 1e3, step=0.5, format="%g", key="coat_L_km",
                               help="Used only for this comparison. The line in use is not changed.")
    st.caption("Takes about a minute per coating and soil, longer on a long line, because every year is checked. Coatings run side by side.")
    if st.button("Compare the coatings", type="primary", disabled=not chosen or not picked or not age_list):
        ui.remember("design_coating", ui.run("design_coating", lc, dict(soils=chosen, coatings=[list(p) for p in picked], ages=[float(a) for a in sorted(age_list)], bands=[band], L_km=float(coat_L)),
                                             "Comparing the coatings"))
    res = ui.recall("design_coating")
    show(res, "coatings", dict(coating="Coating", soil="Soil", band="Band", current_first_A="Current, first age (A)", current_last_A="Current, last age (A)",
                               setting_fails_at_age_y="Day-one setting needs re-tuning by (y)", retuning_stops_at_age_y="Re-tuning stops working at age (y)",
                               in_window_last_pct="In window at last age, after re-tuning (%)", window_ratio_last="Window ratio at last age (high ÷ low)",
                               max_length_20y="Maximum length at 20 y", body_shielding="Body shielding", joint_shielding="Joint shielding", disbondment="Disbondment",
                               over_temperature_limit="Over temperature limit"),
         {"Day-one setting needs re-tuning by (y)": st.column_config.Column(help=rd.DAY_ONE_HELP),
          "Re-tuning stops working at age (y)": st.column_config.Column(help="First year the −0.85 / −1.15 V IR-free window closes (low above high); checked every year."),
          "In window at last age, after re-tuning (%)": st.column_config.NumberColumn(format="%.0f"),
          "Window ratio at last age (high ÷ low)": st.column_config.NumberColumn(format="%.2f", help=rd.WINDOW_RATIO_NOTE)})
    if res and res.get("ok"):
        df = pd.DataFrame(res["tables"]["current_by_age"])
        st.altair_chart(alt.Chart(df).mark_line(point=True).encode(x=alt.X("age_y:Q", title="Coating age (years)"), y=alt.Y("required_A:Q", title="Current for −0.85 V IR-free (A)", scale=alt.Scale(type="log")),
                                                                   color=alt.Color("coating:N", title=None), strokeDash=alt.StrokeDash("soil:N", title=None),
                                                                   tooltip=["coating:N", "soil:N", "age_y:Q", alt.Tooltip("required_A:Q", format=".3g")]).properties(height=340), width="stretch")

with tab_joint:
    joints = st.multiselect("Joint coatings", list(co.JOINTS), default=[j for j in ("visco_elastic", "liquid_epoxy", "FBE", "HSS", "tape") if j in co.JOINTS], format_func=lambda j: co.JOINTS[j].name)
    c = st.columns(3)
    age = c[0].selectbox("Coating age (years)", [10, 20, 30], index=1)
    jband = c[1].selectbox("Coating band ", ["central", "low"], format_func=dict(rd.BANDS).get)
    joint_L = c[2].number_input("Line length (km)", min_value=0.5, max_value=200.0, value=float(lc.line["L"]) / 1e3, step=0.5, format="%g", key="joint_L_km",
                                help="Used only for this comparison. The line in use is not changed.")
    st.caption(f"Body coating: {lc.line['coating']}.")
    if st.button("Compare the joints", type="primary", disabled=not chosen or not joints):
        ui.remember("design_joint", ui.run("design_joint", lc, dict(soils=chosen, joints=joints, age_y=float(age), band=jband, L_km=float(joint_L)), "Comparing the joints"))
    show(ui.recall("design_joint"), "joints", dict(joint="Joint", soil="Soil", failed_joints_per_km="Failed joints per km", shielded_failed_joints_per_km="Shielded failed joints per km", joint_shielding="Joint shielding",
                                                   rate_under_shielding_mm_y="Rate under shielding (mm/y)", years_to_20pct_wall="Years to 20 % wall loss", over_temperature_limit="Over temperature limit"))
