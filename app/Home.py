"""Start page of the CP line app (ME 575 term project version).   Start it with:  start_mac.command, start_windows.bat, or
streamlit run app/Home.py   (from this folder)"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from app import APP_VERSION, inputs as ip, jobs, labels as lb, ui

ui.setup("Cathodic protection of buried pipelines in Saudi soils")
st.markdown(
    "**ME 575 Advanced Corrosion Engineering · Term project, KFUPM, Semester 261**  \n"
    "**Effect of Soil Conditions and Coating Degradation on Cathodic Protection of Buried Steel Pipelines**  \n"
    "Adeoye Idris Mohammed (202613160) · Instructor: Dr. Ihsan-ul-Haq Toor")
st.write("A physics-based model of a buried, coated steel pipeline under cathodic protection (CP). From the pipe, the coating, "
         "the soil along the route and the CP system, it calculates the potential at every point of the line, and shows where the line is "
         "under-protected, adequately protected or over-protected, now and as the coating ages.")

st.subheader("The questions it answers")
c = st.columns(4)
c[0].markdown("**What current to set**  \nsafe rectifier output range")
c[1].markdown("**How long it lasts**  \nthe year a setting stops working")
c[2].markdown("**Where it fails first**  \nthe weakest point along the route")
c[3].markdown("**How to fix it**  \nre-tune, second station or recoat")

try:
    lc = ui.line_case()
except (ip.InputError, ValueError) as e:
    st.error(f"The input sheet cannot be read: {e}")
    st.stop()
ui.line_banner(lc)
errors, warnings = ip.validate(lc)
if errors:
    st.error(f"The line in use has {len(errors)} input problem(s). Open Line setup to fix them.")

st.subheader("How to use it")
st.markdown(
    "1. **Guide to the slides**: step-by-step instructions to get each result of the presentation from these pages, with the number to expect.\n"
    "2. **Line setup**: the report's test pipe is loaded at the start; you can also load another example or enter your own pipe, coating, soils and CP system.\n"
    "3. Open the page for the question you want, and press its button.")

st.subheader("Pages")
st.table(ui.frame([
    dict(Page="Guide to the slides", Question="How to reproduce each result of the presentation", Time="–"),
    dict(Page="Line setup", Question="Enter or load the pipe, coating, soil and CP system", Time="–"),
    dict(Page="Protection now", Question="Where is the line under-protected, in the window or over-protected at this setting?", Time="a few seconds"),
    dict(Page="Current and window", Question="What current protects the line, and what range of settings keeps it within limits?", Time="about 30 s"),
    dict(Page="Future", Question="When does today's setting stop working, and where, as the coating ages?", Time="about 1 min"),
    dict(Page="Segment report", Question="What do the soil and coating do in each segment, and why?", Time="a few seconds"),
    dict(Page="Remediation", Question="What would keep this line protected: re-tuning, a second station or a recoat?", Time="30 s to several min"),
    dict(Page="Design", Question="How long can one station protect, and which coating and joint suit these soils?", Time="20 s to several min"),
    dict(Page="Glossary", Question="What the short codes in the project's records mean", Time="–"),
]))
st.caption("Times are on a laptop. The hosted version runs on a small shared server, so the longer pages can take several times longer; "
           "for the fastest runs, use the downloadable package on your own computer.")

st.subheader("Not covered by this version")
st.table(ui.frame([
    dict(Topic="Bonded neighbouring lines", Why="Not validated at profile level"),
    dict(Topic="Shielding, AC and stray-current physics", Why="These are flags only in the model"),
    dict(Topic="Cost comparison of repairs", Why="No Saudi unit prices are available"),
]))

st.subheader("How to read a result")
st.table(ui.frame([dict(Label=k, Meaning=v) for k, v in lb.MEANING.items()]))
st.caption(f"App version {APP_VERSION} · model code {jobs.model_fingerprint()}")
