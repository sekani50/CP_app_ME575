# CP of buried pipelines in Saudi soils: model and app

ME 575 Advanced Corrosion Engineering term project, KFUPM, Semester 261.
**Effect of Soil Conditions and Coating Degradation on Cathodic Protection of Buried Steel Pipelines**
Adeoye Idris Mohammed (202613160) · Instructor: Dr. Ihsan-ul-Haq Toor

A physics-based model of a buried, coated steel pipeline under cathodic protection, with a web interface. From the pipe, the coating, the soil along the route and the CP system, it calculates the potential at every point of the line and shows where the line is under-protected, adequately protected or over-protected, now and as the coating ages. It answers: what current to set, how long it lasts, where protection fails first, and how to fix it.

## Run it

**Online:** open the link given with the submission. No installation needed. The free server is small and sleeps when unused, so the first visit takes about a minute to wake, and the long calculations are slower than on a laptop.

**On your own computer** (Python 3.10 or newer, from python.org; internet needed for the first start only):

- **Windows:** double-click `start_windows.bat`.
- **Mac:** double-click `start_mac.command` (if macOS blocks it: right-click → Open).
- **Any system, by hand:**
  ```
  python -m venv .venv
  .venv/bin/pip install -r requirements.txt          (Windows: .venv\Scripts\pip install -r requirements.txt)
  .venv/bin/streamlit run app/Home.py                (Windows: .venv\Scripts\streamlit run app\Home.py)
  ```

The first start installs the packages (a few minutes). The app then opens in the browser at http://localhost:8501. Close the terminal window to stop it.

## Reproducing the presentation

Open the page **Guide to the slides** in the app (also in `GUIDE_to_the_slides.md`). For each result slide it gives the page, the settings and the number to expect.

## What is in this folder

| Folder / file | Contents |
|---|---|
| `cpsim/` | The model: soil (`soil.py`: resistivity by Archie's law, oxygen supply, SRB, criterion), coating (`coating.py`, `ageing.py`: resistance, holidays, failed and shielding joints against age, soil and temperature), steel kinetics (`kinetics.py`, `calibrate.py`: 200 calibrated parameter sets), and the CP solver (`solver.py`: transmission-line equation along the steel with nonlinear electrochemistry at the coating defects). |
| `app/` | The interface (Streamlit): `Home.py` and the pages in `app/pages/`; `engine.py` and `remedy.py` turn each page's question into model runs. |
| `data/routes/` | Example input sheets (CSV). `test_pipe_mixed_route_dry_season.csv` is the 7.5 km test pipe of the report: corridor sand, dune, Al-Ahsa loam, dry wadi and sabkha. |
| `results/app_state/` | The saved calibrated steel-chemistry sets, so the first calculation does not have to calibrate them again. |
| `GUIDE_to_the_slides.md` | How to get each presentation result from the app. |
| `requirements.txt` | The Python packages and versions used. |

Every calculation saves a run record (its inputs, results and versions) in `results/app_runs/`.

## Notes

- All results use the current steel chemistry ("K2", 200 calibrated sets). Each result page shows which one it used.
- This package holds the code the app needs. The full project records (design notes, evidence for every input value, the study scripts behind the figures, the run log and the automated test suite of 371 tests) are kept separately and are available from the author on request.
- Not covered: bonded neighbouring lines, AC and stray-current physics, and the cost of repairs.
