# Project Handoff — BU RISE 2026 Data Science Practicum

*Purpose: context for a new assistant picking up this project. Read the "AI-use constraint" section first — it changes how you should help.*

---

## ⚠️ AI-use constraint (read first)

The student's program rule: **AI use must be disclosed, and AI may provide *assistance* only — not *solutions*.** The research decisions, analysis, interpretation, and writing must be the student's own work.

**Implication for how to help:** Favor explaining concepts, debugging the student's code, reacting to *their* choices, and asking guiding questions. Do **not** hand over finished methodology, analysis, or written poster/abstract text for them to adopt wholesale. Note that much of the methodology summarized below originated in an earlier chat as AI *proposals* — the student still needs to genuinely understand, re-derive, and be able to defend each choice as their own. Help them get there; don't re-generate more finished answers. When a request edges toward "produce the solution," redirect toward understanding.

---

## Project identity

- **Program:** Boston University RISE 2026, **Data Science Practicum** track (instructor-led, set syllabus — scope must be cleared with the instructor).
- **Deliverable:** research poster for the RISE Poster Symposium.
- **Key dates:** abstract due **July 30**, poster due **Aug 4**, symposium **Aug 7**. Student is roughly 1.5 weeks into the ~6-week program.

## The research project

**Question:** After a major event at TD Garden, how fast do subway crowds at North Station return to their normal baseline — and is that dispersal limited by crowd size or by train capacity?

**What we aim to show:** (1) events cause a measurable ridership surge that decays at a characteristic speed ("half-life" in minutes); (2) what predicts that speed; (3) the sharp hook — whether decay is **exponential** (people leave by choice → staffing helps) or **linear/plateaued** (fixed drain rate → only more trains help).

**Framing:** descriptive/observational; one station; subway entries only. Measures and predicts a pattern, does not prove causation.

## Key decisions already made (the "direction")

1. **Outcome = crowds (station entries), NOT train speeds / wait times.** Wait times would need separate service-frequency data — deferred to future work.
2. **Venue = North Station (under TD Garden); events = Celtics + Bruins home games.** ~41 + 41 per season; target ~4 recent seasons ≈ **300+ events**.
3. **Reversion modeled as transient decay** (an event = a shock/pulse), not classic finance mean-reversion. Fit exponential decay from the post-peak: `excess(t) = A·exp(−θ(t−t_peak))`; **half-life = ln(2)/θ**.
4. **Baseline = day-bucket-matched "normal" nights.** Current MBTA/event files support four baseline buckets: **Mon-Thu** (151 non-game days), **Friday** (40), **Saturday** (33), and **Sunday** (40). Excess entries = actual - matching baseline.
5. **Main disruption model pools Celtics + Bruins.** Current usable event sample is **161 games** (80 Celtics, 81 Bruins) with enough post-game MBTA bins. Fit the main decay model on all TD Garden home games together; use sport as a secondary comparison only, and avoid sport-by-day subgroups because some are too small (e.g., Bruins Friday = 2, Celtics Saturday = 6, Bruins Sunday = 5).
6. **CRITICAL — 30-minute data resolution forces pooling.** A single game has only ~3–4 points on its decay (too few to fit alone). Fix: **align all events to "minutes since game end" and stack them into a composite decay curve**; fit that. Per-game half-lives are noisy secondary estimates; per-bucket composites are the reliable comparison.
7. **Predictive/explanatory model = multiple linear regression** (which *is* machine learning). Benchmark against a mean baseline and a random forest; use a **temporal holdout** (train early seasons, test the latest); report predictions with **90% intervals** and check calibration. Coefficients double as the "what predicts speed" findings.
8. **Decay-shape test = the payoff.** Compare exponential vs. linear/constant-rate vs. double-exponential (AIC / residuals) → crowd-limited vs. throughput-limited conclusion.
9. **Attendance is a weak predictor** (games are near-constant sellouts ~19,000 → low variance). Real predictors: weekend, playoff, end time, weather. Announced attendance ≠ people who took the T; the entry surge is the truer measure.

## Verified data facts

- **Subway entries:** *MBTA Gated Station Entries* (MassDOT Open Data Portal, CSV). **30-minute bins**, by station + line, **2014–present**, ~1–2 month delay. Faregate taps only. North Station is gated (Green + Orange lines).
  - Caveat: **commuter rail is NOT gated** — CR-bound fans don't appear. We measure *subway* egress specifically.
  - Quirk: entries can be non-integer per line; sum across a station's lines.
  - Analysis window: use **October through April** as the primary MBTA study window, because that matches the main Celtics/Bruins game season and keeps game days comparable to non-game control days from the same seasonal period.
  - Robustness check: do **not** discard May through September entirely; use those months as a baseline/sensitivity check for broader year-round MBTA trends, so any October-April game-day effect is not mistaken for normal seasonal ridership variation.
- **Events + attendance:** Basketball-Reference (Celtics) and Hockey-Reference (Bruins) — date, start time, attendance, opponent, playoff status. Load via `pandas.read_html` or CSV export; throttle requests.
- **Weather:** NOAA or Meteostat (Boston Logan) — nightly temperature, precipitation.
- Note: student should still open the file and confirm 30-min bins + that North Station appears before building anything.

## Stated limitations (for the poster)

Subway entries only (not commuter rail); single station; correlational not causal; sellout attendance has little variance; 30-min resolution requires pooling rather than per-game fits.

## Data structure agreed

Two tables. **Table A** `entries_halfhour.csv`: service_date, time_bin, station, line, entries. **Table B** `events.csv` (one row per game): event_id, date, dow, is_weekend, sport, end_time, end_hour, is_playoff, attendance, temp_f, precip, + computed peak_excess, half_life_min, half_life_ci, fit_quality, notes.

## Planned figures (4–5)

A. Composite decay curve + fitted half-life (centerpiece). B. Day-of-week baseline profiles (justifies buckets). C. Group comparison (weekend vs. weekday / playoff vs. regular). D. Half-life vs. covariate scatter with error bars. E. Decay-shape test (exp vs. linear). Optional: predicted-vs-actual from the model.

## Deliverables produced so far (in earlier chat)

- `RISE_transit_reversion_research_plan.md` — full research plan.
- `RISE_project_playbook.md` — step-by-step through symposium + post-BU extensions.
- `RISE_data_plan.md` — consolidated data/analysis/figure/poster plan.
- `plot_expected_profiles.py` — day-of-week baseline plot (synthetic demo data; template).
- `predictive_model.py` — linear-regression pipeline with holdout, baseline, RF, intervals (synthetic demo data; template).

*(All scripts use synthetic placeholder data and are meant as learning references — per the AI rule, the student should rewrite/own any code they submit.)*

## Immediate next steps

1. **This week:** confirm scope + AI-disclosure specifics with instructor; download gated entries and **verify 30-min bins + North Station present**; pull game schedules/attendance and weather.
2. Build baseline profiles → choose day buckets.
3. Compute excess entries → build and fit the pooled composite decay → headline half-life with CI.
4. Then comparisons, decay-shape test, regression (only if time allows; the composite decay + baseline alone is a complete poster).

## Open questions / unknowns

- Student's Python / stats comfort level — **unknown** (asked, not yet answered); calibrate technical depth accordingly.
- Whether the instructor requires a shared class dataset or allows this individual topic.
- Instructor sign-off on scope and on the exact AI-disclosure wording.

## North star (one sentence)

*Post-event subway crowds at North Station return to normal at a measurable speed; we quantify that speed from open data, show what changes it, and test whether dispersal is limited by crowd size or train capacity — which points to different operational fixes.*
