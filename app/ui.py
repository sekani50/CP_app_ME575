"""Shared page parts: the line in use, running a calculation, and showing a result the same way on every page (design sec. 6)."""
from __future__ import annotations

import glob, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import altair as alt
import pandas as pd
import streamlit as st

from app import engine as en, inputs as ip, jobs, kinsets, labels as lb, state

ROUTES = os.path.join(ROOT, "data", "routes")
EVIDENCE_STYLE = {lb.FIELD: "green", lb.CHECKED: "blue", lb.MODEL: "gray", lb.OUTSIDE: "orange"}
STATE_COLOURS = {"under": "#c0392b", "in window": "#2e8b57", "over": "#d68910"}
DEFAULT_SHEET = "test_pipe_mixed_route_dry_season"


def setup(title):
    st.set_page_config(page_title=f"{title} · CP line app", layout="wide")
    st.title(title)


def examples():
    return {os.path.splitext(os.path.basename(p))[0]: p for p in sorted(glob.glob(os.path.join(ROUTES, "*.csv")))}


def line_case():
    """The line in use, shared by every page. On a personal computer a new session continues with the saved line; online each visitor starts from the test pipe."""
    if "sheet" not in st.session_state:
        saved = state.load()
        if saved:
            st.session_state.sheet, st.session_state.sheet_name = saved
        else:
            with open(examples()[DEFAULT_SHEET], newline="") as fh:
                st.session_state.sheet = fh.read()
            st.session_state.sheet_name = DEFAULT_SHEET
    st.session_state.sheet_name = state.clean_name(st.session_state.get("sheet_name"))
    return ip.from_sheet_text(st.session_state.sheet)


def set_sheet(text, name):
    """Make this the line in use and save it, so that it survives a reload."""
    st.session_state.sheet = text
    st.session_state.sheet_name = state.clean_name(name)
    if not state.save(text, st.session_state.sheet_name):
        st.warning("The line could not be saved on this computer, so it will be lost if the page is reloaded.")


def load_sheet(text, name):
    """A different line was loaded: the Line setup form starts again from it."""
    set_sheet(text, name)
    st.session_state.form_version = st.session_state.get("form_version", 0) + 1


def form_start():
    """(version, sheet) for the Line setup form. The form starts from the line in use when the page is opened, then keeps the same
    widget keys and starting values, so that no edit is dropped when the line in use changes underneath it."""
    v = st.session_state.get("form_version", 0)
    if f"L_{v}" not in st.session_state:
        v += 1
        st.session_state.form_version = v
        st.session_state.form_base = st.session_state.sheet
    return v, st.session_state.form_base


def line_banner(lc):
    ln = lc.line
    on = len(lc.active())
    name = re.sub(r"([\\`*_\[\]~$:])", r"\\\1", st.session_state.sheet_name)
    st.caption(f"Line in use: {name} · {ln['L'] / 1e3:g} km × {ln['D']:g} m · {ln['coating']} + {ln['joint']}, "
               f"{ln['age']:g} y · {len(lc.segs)} soil segments · {on} of {len(lc.stations)} stations on. Change it on the Line setup page.")
    note = ip.station_share_note(lc)
    if note:
        st.info(note)


def ready_case():
    """The line in use, or stop the page with the reason when the inputs cannot run."""
    try:
        lc = line_case()
    except (ip.InputError, ValueError) as e:
        st.error(f"The input sheet cannot be read: {e}")
        st.stop()
    errors, _ = ip.validate(lc)
    if errors:
        st.error("The inputs have problems. Fix them on the Line setup page:\n\n" + "\n".join(f"- {e.message}" for e in errors))
        st.stop()
    line_banner(lc)
    return lc


def criterion_picker(key="criterion"):
    keys = list(en.CRITERIA)
    return st.selectbox("Criterion", keys, index=keys.index(en.DEFAULT_CRITERION), format_func=lambda k: en.CRITERIA[k].label, key=key)


def kinetics_rule_picker():
    return st.selectbox("How a kinetic set is applied", list(kinsets.RULES), format_func=kinsets.RULES.get, key="kinetics_rule")


def run(kind, lc, params=None, label="Calculating", fresh=False):
    bar = st.progress(0.0, label)
    try:
        return jobs.execute(kind, lc, params or {}, on_progress=lambda f, t: bar.progress(min(max(f, 0.0), 1.0), t or label), fresh=fresh)
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    finally:
        bar.empty()


def remember(slot, result, any_line=False):
    """Keep a result for this page. It belongs to the line it was calculated for, unless any_line is set."""
    st.session_state[f"result_{slot}"] = (None if any_line else st.session_state.sheet, result)


def recall(slot):
    """The kept result, or None once the line in use has changed, so that a page never shows the answer for another line."""
    kept = st.session_state.get(f"result_{slot}")
    if kept is None or (kept[0] is not None and kept[0] != st.session_state.get("sheet")):
        return None
    return kept[1]


def answer(result):
    """The answer first, then its evidence label and what it rests on."""
    if not result.get("ok"):
        st.error(result.get("answer") or "No result.")
        if result.get("traceback"):
            with st.expander("Technical details"):
                st.code(result["traceback"])
        return False
    st.success(result["answer"])
    ev = result.get("evidence")
    if ev:
        st.badge(ev, color=EVIDENCE_STYLE.get(ev, "gray"))
        st.caption(lb.MEANING.get(ev, ""))
    if (result.get("data") or {}).get("differs_from_studies"):
        st.badge(kinsets.DIFFERS, color="orange")
    kinetics_badge(result)
    return True


def kinetics_badge(result):
    """Which kinetics the result used (K1 or K2), on every result, so the two are never confused (sec. 24.9)."""
    name = result.get("kinetics")
    st.badge(kinsets.kinetics_label(name), color="violet" if name == "K2" else "gray")


def details(result):
    for t in result.get("limits") or []:
        st.warning(t)
    if result.get("assumptions"):
        with st.expander("Assumptions behind this result"):
            st.markdown("\n".join(f"- {a}" for a in result["assumptions"]))
    how = "Reused the saved result for identical inputs and code." if result.get("reused") else f"Calculated in {result.get('seconds', 0):.1f} s."
    folder = result.get("run_folder")
    st.caption(how + (f" Run record: `results/app_runs/{os.path.basename(folder)}`" if folder else ""))


NICE = dict(km="Position (km)", state="State", current_A="Current (A)", station_km="Station (km)", soil="Soil at the bed",
            bed_resistance_ohm="Bed resistance (Ω)", rectifier_V="Rectifier voltage (V)", segment="Segment",
            least_negative_ir_free_V="Least negative IR-free (V)", coupon_off_limit_V="Coupon OFF limit (V)",
            model_meets_it="Model meets it", sabkha="Sabkha", basis="Why", assumption="Assumption",
            saep333_on_minimum_V="SAEP-333 ON minimum (V)")


def frame(rows):
    return pd.DataFrame(rows).rename(columns=NICE)


def profile_chart(rows, show_on=True):
    df = pd.DataFrame(rows)
    cols = {"ir_free_V": "IR-free potential"}
    if show_on:
        cols["on_V"] = "ON potential"
    long = df.melt(id_vars=["km"], value_vars=list(cols), var_name="series", value_name="V")
    long["series"] = long["series"].map(cols)
    base = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("km:Q", title="Distance along the line (km)"),
        y=alt.Y("V:Q", title="Potential (V CSE)", scale=alt.Scale(zero=False, reverse=True)),
        color=alt.Color("series:N", title=None, scale=alt.Scale(domain=list(cols.values()), range=["#1f6fb2", "#8e8e8e"][:len(cols)])),
        tooltip=[alt.Tooltip("km:Q", format=".2f"), "series:N", alt.Tooltip("V:Q", format=".3f")])
    limits = pd.DataFrame({"V": [-1.15], "label": ["−1.15 V over-protection limit"]})
    over = alt.Chart(limits).mark_rule(color=STATE_COLOURS["over"], strokeDash=[6, 4], strokeWidth=2).encode(y="V:Q", tooltip=["label:N"])
    prot = alt.Chart(df).mark_line(color=STATE_COLOURS["under"], strokeDash=[6, 4], interpolate="step-after").encode(
        x="km:Q", y="protection_limit_V:Q", tooltip=[alt.Tooltip("protection_limit_V:Q", title="Protection limit (V)", format=".2f")])
    layers = [base, over, prot]
    if show_on and "on_minimum_V" in df:
        layers.append(alt.Chart(df).mark_line(color="#8e8e8e", strokeDash=[2, 3], interpolate="step-after").encode(
            x="km:Q", y="on_minimum_V:Q", tooltip=[alt.Tooltip("on_minimum_V:Q", title="ON minimum (V)", format=".2f")]))
    return alt.layer(*layers).properties(height=380).interactive()


def line_key():
    st.caption("Dashed red line: protection limit. Dashed orange line: −1.15 V over-protection limit. Dotted grey line: ON minimum. "
               "The potential axis runs from less negative at the bottom to more negative at the top.")


def fmt_A(v):
    return "–" if v is None else f"{v:.3g} A"
