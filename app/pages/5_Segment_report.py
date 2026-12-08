"""Segment report: soil, coating and pipe per segment, each value with its reason (docs/app_design.md sec. 5, S4, I4, C4)."""
import json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from app import ui

ui.setup("Segment report")
lc = ui.ready_case()
if st.button("Build the report", type="primary", disabled=not lc.active()):
    ui.remember("report", ui.run("segment_report", lc, {}, "Building the report"))

res = ui.recall("report")
if res is None:
    st.info("Press Build the report. A long route can take up to about half a minute.")
    st.stop()
if ui.answer(res):
    md = res["data"]["markdown"]
    c = st.columns(3)
    c[0].download_button("Download report (Markdown)", md, "segment_report.md", "text/markdown")
    csv_text = ui.frame(res["tables"]["segments"]).to_csv(index=False)
    c[1].download_button("Download table (CSV)", csv_text, "segment_report.csv", "text/csv")
    c[2].download_button("Download all values (JSON)", json.dumps(res["data"]["report"], indent=1), "segment_report.json", "application/json")
    st.subheader("Sabkha decision per segment")
    st.dataframe(ui.frame(res["tables"]["sabkha"]), hide_index=True, width="stretch")
    st.markdown(md)
ui.details(res)
