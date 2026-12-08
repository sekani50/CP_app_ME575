"""Current and window (docs/app_design.md sec. 5, questions D1, D5, O1, O4)."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from app import inputs as ip, ui

ui.setup("Current and window")
lc = ui.ready_case()
cr = ui.criterion_picker()
other = st.selectbox("Compare with another sheet, for example the other season (optional)", ["none", *ui.examples()], index=0)
if st.button("Calculate", type="primary", disabled=not lc.active()):
    ui.remember("window", ui.run("current_window", lc, dict(criterion=cr), "Searching for the current and window"))
    if other != "none":
        ui.remember("window_other", (other, ui.run("current_window", ip.read_sheet(ui.examples()[other]), dict(criterion=cr), f"Calculating {other}")))
    else:
        ui.remember("window_other", None)
if not lc.active():
    st.warning("All stations are switched off. Switch one on, on the Line setup page.")


def show(res):
    if not ui.answer(res):
        return
    st.subheader("Current needed")
    df = ui.frame(res["tables"]["required_current"])
    df["required_A"] = df["required_A"].map(lambda v: "not reachable below 200 A" if v is None else f"{v:.4g}")
    st.dataframe(df.rename(columns=dict(rule="Rule", required_A="Required current (A)")), hide_index=True, width="stretch")
    st.subheader("Operating windows")
    rows = [{"Criterion": w["label"], "Lowest (A)": ui.fmt_A(w["lo_A"]), "Highest (A)": ui.fmt_A(w["hi_A"]) + (" (search limit)" if w["hi_is_cap"] else ""),
             "Common window": "yes" if w["exists"] else "no", "Suggested setting": ui.fmt_A(w["setpoint_A"]), "Why": w["reason"]}
            for w in res["tables"]["windows"]]
    st.table(ui.frame(rows).set_index("Criterion"))
    for key, title in (("rectifier_at_setting", "Rectifier at the suggested setting"), ("rectifier_at_required", "Rectifier at the current for −0.85 V")):
        if key in res["tables"]:
            st.subheader(title)
            st.dataframe(ui.frame(res["tables"][key]), hide_index=True, width="stretch")
    ui.details(res)


res = ui.recall("window")
if res is None:
    st.info("Choose the criterion, then press Calculate.")
    st.stop()
show(res)
pair = ui.recall("window_other")
if pair:
    st.divider()
    st.header(f"Comparison: {pair[0]}")
    show(pair[1])
