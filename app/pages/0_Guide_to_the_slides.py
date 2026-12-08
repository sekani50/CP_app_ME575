"""Guide to the slides: how to reproduce each result of the ME 575 presentation in this app (text in GUIDE_to_the_slides.md)."""
import os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import streamlit as st

from app import ui

ui.setup("Guide to the slides")
with open(os.path.join(ROOT, "GUIDE_to_the_slides.md"), encoding="utf-8") as fh:
    text = fh.read()
st.markdown(text.split("\n", 1)[1])     # the page title replaces the file's own heading
