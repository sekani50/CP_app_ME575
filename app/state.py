"""
The line in use, kept on this computer so that a reload or a new browser session finds it again (docs/app_design.md sec. 11.1).
One file, results/app_state/line_in_use.json; CPSIM_APP_STATE gives another path. Nothing leaves this computer.

Only when CPSIM_KEEP_LINE=1 (set by the start files for a personal computer). Without it (the hosted app), each visitor's
line lives only in their own browser session, so two visitors never overwrite each other's line.
"""
from __future__ import annotations

import json, os
from datetime import datetime

from . import inputs as ip

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNNAMED = "unnamed line"


def path():
    return os.environ.get("CPSIM_APP_STATE", os.path.join(ROOT, "results", "app_state", "line_in_use.json"))


def clean_name(name):
    """The name shown for a line. It is never blank."""
    return str(name).strip() if name is not None and str(name).strip() else UNNAMED


def enabled():
    return os.environ.get("CPSIM_KEEP_LINE") == "1"


def save(sheet, name):
    """Save the line in use. Returns False if it could not be written, so the page can say so."""
    if not enabled():
        return True
    target = path()
    tmp = target + ".tmp"
    try:
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(tmp, "w") as fh:
            json.dump(dict(name=clean_name(name), sheet=sheet, saved=datetime.now().isoformat(timespec="seconds")), fh)
        os.replace(tmp, target)
    except OSError:
        return False
    return True


def load():
    """(sheet, name) of the saved line, or None if there is none or it can no longer be read."""
    if not enabled():
        return None
    try:
        with open(path()) as fh:
            d = json.load(fh)
        ip.from_sheet_text(d["sheet"])
    except (OSError, ValueError, KeyError, TypeError, StopIteration):
        return None
    return d["sheet"], clean_name(d.get("name"))
