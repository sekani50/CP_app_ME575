"""Glossary: the internal codes behind the plain wording of the other pages (docs/app_design.md sec. 23).
The only page where study, figure, kinetics and target codes appear; every other page uses plain words."""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st

from app import ui

ui.setup("Glossary")
st.write("The other pages use plain words. The project's records use short codes for the same studies and settings. "
         "This table links the two, so any result can be traced to the study and document behind it.")

DN, AD, PL, CS = "docs/coating_model_design.md", "docs/app_design.md", "docs/main_model_plan.md", "docs/criterion_switch_before_after.md"
ROWS = [
    # studies on the coating model
    ("C5", "Coating against soil: which matters more, and where", f"{DN} §18"),
    ("C6", "Coating choice study: which coating suits a route over 30 years", f"{DN} §15–17"),
    ("C7", "Joint choice study: which girth-weld coating", f"{DN} §18"),
    ("C9", "Mixed-route ageing study: where and when ageing first causes under-protection", f"{DN} §19.1"),
    ("C11, C11b", "Standard design current study: when the standard current runs out", f"{DN} §20"),
    ("C12, C12b, C12c", "Repair-options study: recoat against more current or another station; linear anode", f"{DN} §21"),
    # main studies
    ("F13–F16", "Operating-window and repair-options studies on three routes (window, re-tune, second station, recoat)", f"{CS} §1; {DN} §22"),
    ("F13c–F16c", "The same studies with the coating model", f"{DN} §22.5"),
    ("F17–F19", "Anode-bed distance and galvanic (Mg) anode studies", f"{CS} §2; {DN} §24.9"),
    ("F21c, F22c", "Ageing of the operating window, and the longest line one station protects, with the coating model", f"{DN} §11"),
    ("F38, F38c", "Pipeline outage test on a real line (field comparison), with the older coating description and with the coating model", f"{DN} §22.5"),
    # steel chemistry
    ("K1", "Earlier steel chemistry: calibrated to three measurements (T1–T3), 50 versions; the one the recorded studies used", f"{DN} §24, §24.9"),
    ("K2", "Current steel chemistry: calibrated to five laboratory and field measurements (T1–T5), 200 versions", f"{DN} §24, §24.9"),
    ("T1–T3", "Calibration targets: free-corrosion potential in Saudi soil solutions, bare-steel current at −0.85 V, and residual corrosion at −0.85 V within the ISO limit", "cpsim/calibrate.py; " + f"{DN} §24"),
    ("T4", "Calibration target: measured free-corrosion rate of steel in Saudi soil solutions (Noor et al. 2023)", f"{DN} §24; docs/soil_factors_evidence.md (30 Nov)"),
    ("T5", "Calibration target: measured hydrogen current at very negative potential (Brenna et al. 2017)", f"{DN} §24; docs/soil_factors_evidence.md (30 Nov)"),
    # settings and rules
    ("P10 / design value (coating)", "Cautious coating: the coating state that 9 in 10 coatings are better than", f"{DN} §14.3–14.4"),
    ("Decision 1", "Each version of the steel chemistry keeps the soil's oxygen supply (the default rule)", f"{AD} §15.2"),
    ("Studies' rule", "Earlier oxygen rule: each version replaces the soil's oxygen supply (as the recorded studies did)", f"{AD} §15.2"),
    ("V1–V6", "Solver verification tests: exact solution, mesh convergence, current conservation", "tests/test_verification.py"),
    ("R2", "Open question: which repair option is cheapest (no Saudi unit prices yet)", f"{PL} §2"),
]
st.table(ui.frame([{"Code": c, "Meaning": m, "Documented in": d} for c, m, d in ROWS]))
st.caption("The documents named here are part of the full project records, which are not in this package (available from the author on request); "
           "'§' means the section of that document.")
