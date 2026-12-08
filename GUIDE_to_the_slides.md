# Guide: getting each presentation result from the app

For the ME 575 presentation *Effect of Soil Conditions and Coating Degradation on Cathodic Protection of Buried Steel Pipelines* (Adeoye Idris Mohammed). Each section names the slide, the app page, what to set, and the number to expect. The numbers are those on the slides, from the model runs recorded in the project.

Times are on a laptop. On the hosted version the long runs can take several times longer.

## Before every result

1. **Line setup** → "Load an example route" → **test_pipe_mixed_route_dry_season** → **Load example**. (This line is also loaded when the app starts.)
2. Check, on the same page: **Coating = FBE**, **Joint coating = visco_elastic**, **Coating band = Central**, **Age = 0**.
3. In "CP system", the station at km 0 has **Current blank** and **On ticked**. A blank current lets the app search for the current.
4. Changes on Line setup are kept by themselves; the other pages use the line as it is on Line setup.

**How to keep one soil only** (needed for Results 1 and 7): in the "Soil along the route" table, tick the box at a row's left edge and press the bin icon (top right of the table) to delete it. Delete every row except the soil you want. Then click that row's **Start (km)** cell and type **0**. Change nothing else. When finished, go back to step 1 to reload the full route.

---

## Result 1 · Soil effect (slide 8)

Bar chart: current for −0.85 V IR-free, new and 20-year coating.

**Page:** Current and window, on a pipe in **one soil**.

1. Line setup: keep only **corridor sand pad**, start km 0, Age **0**.
2. Current and window: Criterion **SAEP-333**; "Compare with another sheet" = none; press **Calculate** (about half a minute).
3. Scroll past the sentence to the table **"Current needed"**, first row **"−0.85 V IR-free everywhere, central coating"**: **0.050 A** (the *new* bar).
4. Line setup: Age **20**. Current and window: **Calculate** again. Same row: **0.196 A** (the *20-year* bar).
5. Repeat for each soil:

| Soil row kept | Age 0 (A) | Age 20 (A) |
|---|---|---|
| corridor sand pad | 0.050 | 0.196 |
| dune | 0.099 | 0.385 |
| Al-Ahsa loam | 0.048 | 0.279 |
| dry wadi | 0.057 | 0.224 |
| sabkha pad | 0.047 | 1.45 |

6. Sabkha at 20 years (slide notes), same page: "Current needed", row "Each segment's own soil criterion": **2.41 A**. Table "Operating windows": SAEP-333 row, no common window (lowest **3.06 A**, highest **2.16 A**); IR-free only row **1.45–2.16 A**.

**Rest of the slide:** page **Segment report** (full route) → **Build the report**. Soil table: resistivity (dune 887, corridor sand 84 Ω·m), oxygen supply, SRB, criterion (−0.95 V sabkha, −0.75 V dune). Coating table, column **Ageing clock**: sabkha ×2.80, loam ×1.30, others ×1.00.

## Result 2 · How far one station protects (slide 9)

**Page:** Design, tab **Maximum length** (full route).

1. "Soils to compare": add all five (the default shows the first three).
2. Coating ages **0 and 20**. Press **Find the maximum length**.
3. Rows with band **Central** give the "new" and "20 years" bars; rows **Cautious coating (worse than 9 in 10)** at age 20 give the "20 years, cautious" bar. Example, corridor sand: **71.4 / 36.7 / 28.0 km**; sabkha **49 / 10 / 9 km**.

## Result 3 · Coating type and ageing (slide 10)

**Page:** Design, tab **Coating comparison** (full route).

1. "Soils to compare": **corridor sand pad, dune, sabkha pad**.
2. "Coating and joint": **FBE + visco-elastic + tape (APCS-113C)**, **3LPE + heat-shrink sleeve**, **PE tape + tape joint**, **coal tar / asphalt enamel + tape joint** (add **FBE + liquid epoxy joint** for Result 4's "same current" point).
3. Ages **0, 10, 20, 30**; band **Central**; line length **7.5**. Press **Compare the coatings**. This is the longest run: about 1 minute per coating per soil, so about 15 minutes on a laptop.
4. Table: "Current, first age" (age 0) and "Current, last age" (age 30). FBE: sand 0.050 → 0.376 A (×7.5), sabkha 0.047 → 2.87 A (×61). Column **"Day-one setting needs re-tuning by (y)"**: FBE **14 y** in sand, **3 y** in sabkha.
5. The chart under the table is the slide's chart (current against age, log scale).

## Result 4 · Weld-joint coating (slide 11)

**Page:** Design, tab **Joint comparison** (full route).

1. "Soils to compare": **corridor sand pad, sabkha pad**.
2. Joint coatings: the five defaults. Coating age **20**; band **Central**. Press **Compare the joints**.
3. Columns: failed joints per km, shielded failed joints per km, corrosion rate under shielding, years to 20 % wall loss. Liquid epoxy / FBE joints: 1.7 / 4.2 failed per km, none shielded. Visco-elastic, sleeve, tape: 1.65 / 4.1 failed per km, all shielded, 4–10 years to 20 % wall loss.

## Result 5 · Safe rectifier output range (slide 12)

**Page:** Current and window, **full route**.

1. Line setup: full route, Age **0**. Current and window: Criterion **SAEP-333** → **Calculate**.
2. Table **"Operating windows"**: IR-free only **0.098–0.139 A**; SAEP-333 **0.121–0.139 A**; SAES-X-400: no common window (needs 0.158 A, over-protects from 0.139 A).
3. Table **"Rectifier at the suggested setting"**: **2.3 V**.
4. Line setup: Age **20** → Calculate again: IR-free 0.83–1.36 A, SAEP-333 1.19–1.36 A, SAES-X-400 none (1.72 / 1.36 A); rectifier 5.3 V.
5. Not from the app: the line on the other steel chemistry and the conductive routes (project records).

## Result 6 · Mixed route: where and when protection fails first (slide 13)

**Page:** Future, **full route**, Age **0**.

1. Criterion **IR-free only (−0.85 / −1.15 V)**; Years ahead **30**; Required current every **5 years**. Press **Calculate**.
2. The answer sentence: the setting **0.117 A** becomes under-protected in **2 years**, first at **km 1.50 in dune**. (0.117 A is the middle of today's IR-free range, because no current is set on Line setup.)
3. Column **"Required, central (A)"**: 0.098 (now), 0.306 (10 y), 0.832 (20 y).
4. Not from the app: the two colour maps on the slide and the "same ageing in every soil" test were made with the project's study scripts.

## Result 7 · Which fix works (slides 14 and 15)

**Page:** Remediation, tab **Compare the options**, on a pipe in **sabkha only**.

1. Line setup: keep only **sabkha pad**, start km 0; Age **20**.
2. Remediation: Criterion **IR-free only**; Years ahead **20**; tick **Second station** (positions every **1000 m**) and **Recoat one block** (recoat with as-new FBE). Press **Compare the options** (several minutes).
3. "Years with a window": re-tune **13**, second station **20**, recoat **20**. "Current at the start / end (A)": 1.8 → 3.3, 1.9 → 3.4, 0.9 → 2.5. "Detail": "At km 5, carrying 70 % of the total current" and "4 km of as-new FBE, km 3.5 to 7.5".
4. Change the Criterion to **SAEP-333** and press again: re-tune **0**, second station **20**, recoat **14** (whole 7.5 km).
5. Not from the app: the potential-along-the-pipe charts on the slides (drawn from the same runs by the project's figure scripts).

## Result 8 · Standard design current (slide 16)

The run-out years on this slide come from the project's study runs, not from an app page. What the app shows beside it: **Future** page (step 6 setup), column "Required": the year the line's need passes **0.64 A** (0.10 mA/m² × 6,432 m² of pipe surface).

## Result 9 · Can the model be trusted (slide 17)

These checks compare the model with field data and run the project's test suite. They were run in the project, not from an app page; the results and logs are in the project records, available on request.

---

## If a number does not match

- The coating is not FBE + visco-elastic, or the band is Cautious.
- The line still has one soil or age 20 from an earlier step: reload **test_pipe_mixed_route_dry_season**.
- On Current and window, read the **"Current needed"** table, not the sentence at the top.
- On Design, a soil or coating was left out of the selection.
