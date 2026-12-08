"""
Runs and run records (docs/app_design.md sec. 3.4). Every calculation started from the app saves a folder
results/app_runs/<date-time>_<id>/ with its exact inputs, results and versions, listed in results/app_runs/index.csv.
Identical inputs on identical code reuse the saved result, and the page says so.

Short calculations run in this process. Longer ones run in their own process, so the page stays alive and the result is
still saved if the page is left:   python -m app.jobs <run folder>
"""
from __future__ import annotations

import csv, hashlib, json, math, os, platform, subprocess, sys, time, traceback
from datetime import datetime
from importlib import metadata

import numpy as np

from . import APP_VERSION, inputs as ip

try:                      # file lock for the run index: POSIX (Mac, Linux, the hosted app); Windows runs without it
    import fcntl
except ImportError:
    fcntl = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.environ.get("CPSIM_APP_RUNS", os.path.join(ROOT, "results", "app_runs"))
INDEX_FIELDS = ("run_id", "key", "started", "kind", "status", "seconds", "folder", "answer")
FAST = ("protection",)
PACKAGES = ("numpy", "scipy", "pandas", "matplotlib", "streamlit", "altair")


def _hash_files(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(os.path.basename(p).encode())
        with open(p, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def _py(folder):
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".py")]


def model_fingerprint():
    return _hash_files(_py(os.path.join(ROOT, "cpsim")))[:16]


def app_fingerprint():
    return _hash_files(_py(os.path.join(ROOT, "app")))[:16]


def versions():
    out = dict(python=platform.python_version())
    for p in PACKAGES:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def kinetics():
    """The kinetics this process calculates with (K1 or K2, CPSIM_KINETICS; coating design note sec. 24.9)."""
    from cpsim.params import ACTIVE
    return ACTIVE


def run_key(kind, sheet, params):
    blob = json.dumps(dict(kind=kind, sheet=sheet, params=params, model=model_fingerprint(), app=app_fingerprint(), kinetics=kinetics()),
                      sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _clean(v):
    """Numbers that JSON cannot hold become None."""
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    return v


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(_clean(data), fh, indent=1)
    os.replace(tmp, path)


def _read_index():
    path = os.path.join(RUNS, "index.csv")
    if not os.path.exists(path):
        return []
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def _append_index(row):
    os.makedirs(RUNS, exist_ok=True)
    path = os.path.join(RUNS, "index.csv")
    with open(path, "a", newline="") as fh:
        if fcntl:
            fcntl.flock(fh, fcntl.LOCK_EX)
        new = fh.tell() == 0 and os.path.getsize(path) == 0
        w = csv.DictWriter(fh, fieldnames=INDEX_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
        fh.flush()
        if fcntl:
            fcntl.flock(fh, fcntl.LOCK_UN)


def find_saved(key):
    """Folder of an earlier finished run with this key, or None."""
    for row in reversed(_read_index()):
        if row["key"] == key and row["status"] in ("ok", "no_answer"):
            folder = os.path.join(RUNS, row["folder"])
            if os.path.exists(os.path.join(folder, "result.json")):
                return folder
    return None


def load_result(folder):
    with open(os.path.join(folder, "result.json")) as fh:
        out = json.load(fh)
    out["run_folder"] = folder
    return out


def _prepare(kind, sheet, params, key):
    started = datetime.now()
    run_id = f"{started:%Y%m%d-%H%M%S}_{key[:8]}"
    folder = os.path.join(RUNS, run_id)
    n = 1
    while os.path.exists(folder):
        n += 1
        folder = os.path.join(RUNS, f"{run_id}-{n}")
    os.makedirs(folder)
    with open(os.path.join(folder, "input_sheet.csv"), "w", newline="") as fh:
        fh.write(sheet)
    _write_json(os.path.join(folder, "inputs.json"), dict(kind=kind, params=params, key=key))
    _write_json(os.path.join(folder, "meta.json"), dict(app_version=APP_VERSION, kinetics=kinetics(), model_fingerprint=model_fingerprint(),
                                                        app_fingerprint=app_fingerprint(), packages=versions(),
                                                        machine=platform.platform(), started=started.isoformat(timespec="seconds")))
    return folder


def _save_tables(folder, tables):
    for name, rows in (tables or {}).items():
        if rows:
            fields = list(dict.fromkeys(k for r in rows for k in r))
            with open(os.path.join(folder, f"{name}.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)


def _work(folder):
    """Run the calculation described in a run folder and save everything it produced."""
    from . import engine
    t0 = time.time()
    with open(os.path.join(folder, "inputs.json")) as fh:
        spec = json.load(fh)
    with open(os.path.join(folder, "input_sheet.csv"), newline="") as fh:
        sheet = fh.read()

    def progress(fraction, text=""):
        _write_json(os.path.join(folder, "progress.json"), dict(fraction=float(fraction), text=text))

    status = "ok"
    try:
        result = _task(spec["kind"])(ip.from_sheet_text(sheet) if sheet else None, spec["params"], progress)
    except engine.NoAnswer as e:
        status = "no_answer"
        result = dict(ok=False, kind=spec["kind"], answer=str(e), evidence=None, assumptions=[], limits=[], data={}, tables={})
    except Exception as e:
        status = "failed"
        result = dict(ok=False, kind=spec["kind"], answer=f"The calculation failed: {e}", evidence=None, assumptions=[], limits=[],
                      data={}, tables={}, traceback=traceback.format_exc())
    secs = time.time() - t0
    result["seconds"] = secs
    result.setdefault("kinetics", kinetics())        # a task may state its own (the self-check runs with K1)
    _save_tables(folder, result.get("tables"))
    if result.get("data", {}).get("markdown"):
        with open(os.path.join(folder, "report.md"), "w") as fh:
            fh.write(result["data"]["markdown"])
    _write_json(os.path.join(folder, "result.json"), result)
    _append_index(dict(run_id=os.path.basename(folder), key=spec["key"], started=datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
                       kind=spec["kind"], status=status, seconds=f"{secs:.2f}", folder=os.path.basename(folder),
                       answer=(result.get("answer") or "")[:300]))
    return result


def _task(kind):
    from . import engine
    if kind in engine.TASKS:
        return engine.TASKS[kind]
    from . import remedy
    if kind in remedy.TASKS:
        return remedy.TASKS[kind]
    raise KeyError(f"Unknown calculation: {kind}")


def execute(kind, lc, params=None, on_progress=None, poll_s=0.25, fresh=False):
    """Run a calculation and return its result. on_progress(fraction, text) is called while waiting."""
    params = params or {}
    sheet = ip.to_sheet_text(lc) if lc is not None else ""
    key = run_key(kind, sheet, params)
    saved = None if fresh else find_saved(key)
    if saved:
        out = load_result(saved)
        out["reused"] = True
        return out
    folder = _prepare(kind, sheet, params, key)
    if kind in FAST:
        _work(folder)
    else:
        env = dict(os.environ, PYTHONPATH=ROOT)
        proc = subprocess.Popen([sys.executable, "-m", "app.jobs", folder], cwd=ROOT, env=env, start_new_session=(os.name != "nt"),
                                stdout=open(os.path.join(folder, "worker.log"), "w"), stderr=subprocess.STDOUT)
        result_path, prog_path = os.path.join(folder, "result.json"), os.path.join(folder, "progress.json")
        while not os.path.exists(result_path) and proc.poll() is None:
            if on_progress and os.path.exists(prog_path):
                try:
                    with open(prog_path) as fh:
                        p = json.load(fh)
                    on_progress(p["fraction"], p["text"])
                except (json.JSONDecodeError, OSError):
                    pass
            time.sleep(poll_s)
        proc.wait()
        if not os.path.exists(result_path):
            with open(os.path.join(folder, "worker.log")) as fh:
                log = fh.read()
            raise RuntimeError(f"The calculation stopped without a result. See {folder}/worker.log\n{log[-800:]}")
    out = load_result(folder)
    out["reused"] = False
    return out


if __name__ == "__main__":
    _work(sys.argv[1])
