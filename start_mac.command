#!/bin/zsh
# Start the CP app on a Mac: double-click this file (or run: zsh start_mac.command).
# First run: creates a Python environment in .venv and installs the packages (a few minutes, needs internet).
cd "${0:A:h}" || exit 1
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || { echo "Python 3.10 or newer is needed (python.org)."; read; exit 1; }
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -r requirements.txt || { echo "Install failed."; read; exit 1; }
fi
export CPSIM_KINETICS=K2      # the steel chemistry used for every result in the report
export CPSIM_KEEP_LINE=1      # remember the line in use between sessions on this computer
exec .venv/bin/python -m streamlit run app/Home.py --server.address localhost --server.port 8501
