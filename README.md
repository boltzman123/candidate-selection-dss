# Candidate Selection Decision Lab

An English-language Streamlit teaching application for SYS 660 Decision and Risk Analysis. Compare anonymous synthetic Data Scientist candidates through screening, utility elicitation, AHP, additive scoring, sensitivity and Monte Carlo analysis. This is educational decision support, not automated hiring or a validated prediction of employee performance.

## Run locally

From this `project/` directory (which is also the independent repository root):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
PYTHONPYCACHEPREFIX="$PWD/.pycache" .venv/bin/python -m pytest -q
PYTHONPYCACHEPREFIX="$PWD/.pycache" .venv/bin/python -m streamlit run app.py
```

On Windows (PowerShell), with Python 3.12 

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m streamlit run app.py
```

The existing environment is already installed. Open http://localhost:8501. Stop the server with Ctrl+C. All paths to bundled data are relative to `app.py`, not the current working directory. The bytecode prefix keeps interpreter caches inside the project, including on macOS installations that set a global cache path. No API keys or secrets are needed.

Portable installation after activating a virtual environment:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Pinned, locally tested application packages: Streamlit 1.50.0, NumPy 2.0.2, Pandas 2.3.3, Plotly 7.1.0; pytest 8.4.2 for tests. The updated 68-test suite passes locally on Python 3.9.6; the earlier 51-test suite was also verified on Python 3.12 on macOS ARM64. Select Python 3.12 on Cloud; hosted execution remains to be verified. Only direct dependencies are pinned; transitive versions may differ on Cloud.

## Workflow demonstration

1. **Decision & screening (1 minute):** inspect and edit the candidate table; choose No constraints or Set constraints. C006 is excluded by the default technical minimum of 60. Only excluded candidates and their reasons are shown below the editor; Pareto dominance is omitted from the interface. Default experience minimum is 2 years and maximum salary is USD 170,000/year.
2. **Utility functions (1 minute):** choose a feature and shape its graph with six utility sliders, including both endpoints at normalized x = 0, 0.2, 0.4, 0.6, 0.8, 1. The graph follows slider movement or direct point dragging continuously, including falling or flat segments. Inspect the six final curve previews and candidate utilities. The initial technical curve retains the previous illustrative CE shape, but the editor now uses direct ratings.
3. **AHP weights (1.5 minutes):** start with equal comparisons; review the criterion weights and formatted consistency results. Type a number or reciprocal fraction into either side of the judgment matrix; reverse comparisons and weights update automatically. Inspect row averages and consistency. Anchor changes produce a persistent review warning until judgments are confirmed.
4. **MAUT & ranking (1 minute):** trace raw values to utilities, weighted contributions, scores and ranks. Compare the leaders' contribution differences.
5. **Sensitivity (1 minute):** vary a criterion's weight, inspect the baseline marker, exact intersections and leader intervals. Crossings below the best score do not change the leader.
6. **Risk Analysis:** configure uniform or individual assessment standard deviations. Draw count and seed are in Advanced settings. Explore any saved draw, selected score distributions, all-candidate percentile intervals and first-place frequencies. Selected candidate distributions appear as colored frequency lines together on one plot, with baseline and mean scores in hover details; percentile intervals are ordered by mean with separated baseline markers. Pairwise comparison remains only in the executive summary. Zero uncertainty recovers deterministic scores.
7. **Conclusion:** inspect the baseline recommendation, validity, weighted contribution trade-offs, nearest analytical switch across all six criteria and uncertainty summary using the saved Risk Analysis configuration. No additional simulation controls appear here.

For CSV verification, download the example CSV, upload it, confirm it is synthetic and anonymous, click **Import CSV**, and choose a few rows using **Use selected rows**. Continue through all seven sections. Invalid imports retain the last valid source and shortlist. **Reset to demo** resets all settings and data.

## Supported CSV schema

Use UTF-8 with comma delimiters and the exact headers in `data/demo_candidates.csv`. The bundled seven records are newly invented synthetic examples, not redistributed Kaggle records.

| Field | Unit | Valid measurement bounds | Direction | Simulated uncertainty |
| --- | --- | --- | --- | --- |
| candidate_id | anonymous C followed by 1–8 digits, e.g. C001 | unique; optional column | identifier | no |
| technical_test_score | points out of 100 | 0–100 | benefit | yes |
| communication_score | points out of 100 | 0–100 | benefit | yes |
| aptitude_score | points out of 100 | 0–100 | benefit | yes |
| interview_score | points out of 100 | 0–100 | benefit | yes |
| experience_years | years | 0–50 | benefit | no |
| expected_salary | USD per year | 0–500,000 | cost | no |

All six numeric fields are required, finite and within inclusive bounds. Fractional values are allowed. Measurement bounds and salary units are explicit assumptions for this teaching schema, not verified properties of an external source. Fixed reference ranges map score values 0–100, experience 0–15 years, and salary 50,000–180,000 USD/year onto a normalized horizontal axis from 0 to 1. These ranges do not depend on the shortlist and are no longer editable in the UI. The initial salary utility decreases with normalized salary. All six utilities, including both endpoints, are editable within [0,1]. Salary initially has utility 1 at the lower-cost endpoint and 0 at the higher-cost endpoint; these defaults can be changed.

Missing ID columns generate C001, C002, etc. Existing ID values must be valid and unique; partial missing IDs are rejected. Duplicate headers, malformed row lengths and invalid numeric records are rejected with actionable messages. Unrelated columns are discarded, but must not be used to submit identifying/sensitive data. Uploads are capped at 2 MB; source tables at 100,000 rows. Analysis uses a selected shortlist of 1–30 candidates to bound compute and keep charts readable. First import selects up to eight rows automatically. An empty shortlist is rejected; zero feasible candidates produces an explanation and stops scoring.

Uploads and edits live only in session state. There is no database, upload persistence, data cache, logging of records, or external API. Refreshing or losing the session may discard work. The app cannot independently prove that a user-supplied record is synthetic: the public upload flow requires an explicit confirmation and constrained anonymous IDs. Do not submit real personal or sensitive data.

## Mathematical procedure

All functions in `analysis.py` are independent of Streamlit. Full precision is used internally; displayed rounding never feeds back into calculations.

- **Screening:** optional inclusive minimum/maximum constraints. A candidate dominates another if it is at least as good on all six raw criteria and strictly better on one, reversing direction for salary. Group labels are not additional scored criteria.
- **Utilities:** six utility ratings in [0,1] at fixed normalized x = 0, 0.2, 0.4, 0.6, 0.8, 1. Normalize raw values with `(raw-lower)/(upper-lower)` and connect adjacent points with straight lines: `u1 + (u2-u1)*(x-x1)/(x2-x1)`. The calculation core stores the same points in raw units, so scoring and simulation use identical interpolation. Rising, falling and flat segments are allowed. Both endpoint utilities are editable, and core validation accepts any endpoint value within [0,1]. All six utilities must lie within [0,1]. Outside the fixed reference range, use the nearest endpoint utility. The candidate utility table omits the clamped flag. The bundled `utility_editor/index.html` renders the live curve locally using SVG and requestAnimationFrame, without external libraries or network assets. Slider input and direct vertical point dragging update the curve, numeric utilities and candidate markers continuously before release. Horizontal positions are fixed and all six utility values remain in [0,1]. Only release/change events commit values to Python for validation, scoring, the overview and the results table. A Streamlit fragment limits that commit to the editor; the mounted live graph retains its state through acknowledgements. Edits persist across navigation. The older linear/CE helper remains available in the core, but its method selector and anchor editors have been removed from the interface.
- **AHP (exact required procedure):** positive reciprocal `A`, diagonal 1, judgments from 1–9 and reciprocals. `S=A.sum(axis=0)`, `N=A/S`, `w=N.mean(axis=1)`, `p=A@w`, `r=p/w`, `lambda_est=mean(r)`, `CI=(lambda_est-n)/(n-1)`, `CR=CI/RI`. For six criteria RI=1.24. There is no principal-eigenvector weighting. The UI focuses on percentage weights and a bar chart, followed by consistency metrics and LaTeX formulas with numbers; intermediate calculation tables are hidden. CR>0.10 warns throughout downstream analysis without changing judgments. CI/CR are inapplicable for n≤2 in the generic core.
- **Additive score:** `U_i=sum_j w_j*u_j(x_ij)`. Competition ranks (1,1,3) use absolute tolerance 1e-9 from each group's highest score. Grouping is deterministic, avoids chaining nearby unequal values, and uses no relative tolerance.
- **Sensitivity:** selected weight becomes t∈[0,1]; other weights become `w_j*(1-t)/(1-w_k)`. Each score is an exact affine line `a_i+b_i*t`. Pairwise intersections use `(a_j-a_i)/(b_i-b_j)`. Midpoints between intersections identify the upper envelope; adjacent intervals with identical optimal sets merge. Each baseline co-leader's exact optimal interval comes from simultaneous linear inequalities. Endpoints and singleton ties are retained; coincident lines, parallel lines, one feasible candidate and zero remaining weight are handled. A tolerance-only baseline co-leader that never reaches the exact envelope is explicitly identified.
  Checked against SYS660 Week 8 slides 10–17 and the supplied Sensitivity Analysis Example workbook. The app uses proportional redistribution; the lecture car example and workbook instead transfer weight between two criteria while holding the rest fixed. These are different sensitivity scenarios: the car fuel-economy crossover is 24.4444% under proportional redistribution versus 20% when transferring from cargo capacity. The workbook also demonstrates raw-attribute sensitivity, which this section does not implement. Source reconciliation normalizes the workbook’s rounded baseline weights (sum 1.0001); out-of-range polynomial utilities are preserved only in the source-reconciliation test, not adopted by the app. Regression tests cover source baselines, direct score recomputation, winner intervals, intersections and a near-tie interval edge case.
- **Monte Carlo:** each assessment is independently normal around its baseline, with `sigma_j=q_j*(upper-lower)` (uniform or criterion-specific), then clipped to measurement bounds. q ranges 0–0.20; draws range 100–10,000, default 2,000. Experience, salary, weights, curves and baseline eligibility stay fixed. Clipping creates endpoint mass and may shift means; it is not a truncated normal distribution. A local NumPy generator uses the supplied seed. Standard deviation uses ddof=0; percentiles use NumPy's default linear quantile interpolation. Scores within 1e-9 of a draw's maximum split one unit of first-place credit equally. Reproducibility assumes the pinned environment and unchanged candidate order. The distribution chart uses 50 fixed-width bins over [0,1]. Every draw retains sampled values, utilities and weighted contributions for inspection. Pairwise comparisons reuse shared draws with absolute tolerance 1e-9. A per-session cache includes candidate IDs, raw values, utility curves, weights, uncertainty, count and seed; upstream changes recompute results. The Conclusion uses the same simulation and all six analytical sensitivity sweeps.

Linear and direct-rating preferences are deterministic; CE is a hypothetical risk elicitation. Additivity assumes suitable preference/utility independence, and assessment criteria can overlap. AHP swing judgments do not establish validated utility trade-offs automatically. Results are called **aggregate preference scores** and **mean simulated scores**, not employee-success probabilities or validated expected utilities.

## Verification and remaining checks

Risk/Conclusion revision: 68 automated tests pass, including seven-section navigation, individual uncertainty, exact seeded draws, pairwise tolerance, draw exploration, ties, single-candidate behavior, saved configuration, upstream invalidation and draw-count changes. The local server starts successfully. Visual verification of these two revised pages remains outstanding: the Browser plugin could not initialize because its runtime dependency was missing, and the desktop fallback reported that Computer Use permissions were not granted. Earlier browser verification described below pertains to the utility editor, not these revised pages.

Local tests cover all-ones and consistent unequal AHP matrices; inconsistent judgments; constraints, dominance and empty feasibility; benefit/cost interpolation, exact knots, custom points, flat segments, invalid points and anchors; weighted rankings and ties; known sensitivity crossovers, below-envelope intersections, coincident lines and single candidates; simulation reproducibility, zero uncertainty, clipping and split credit; valid/invalid CSVs and generated IDs; and the complete analytical workflow.

Streamlit AppTest exercises all seven sections for demo and imported data, live nonmonotone curve edits, normalized-to-raw mapping, no-constraint screening, inconsistent-judgment warnings, empty feasible sets, reset, and persistence of risk settings. The CSV test supplies in-memory file bytes at the uploader boundary, then submits the real import form and traverses all sections; it also verifies invalid imports preserve the last valid data. It does not operate the browser's native file picker.

The actual local Streamlit server starts at `http://127.0.0.1:8501`, and `/_stcore/health` returns `ok`. Utility-editor rendering was verified in project-local headless Chromium after the supplied browser plugin failed. A real mouse-hold test verified changing rendered y-values at three positions during a slider drag with zero backend value submissions before release. Direct point dragging also updated before release. Each finished drag submitted one value, refreshed the saved overview, preserved endpoint utilities and survived navigation. No browser errors occurred. The live curve no longer waits for the previous server redraw delay. Native file-picker interaction remains unverified. Python 3.12 execution is verified by all 51 tests in a fresh environment. Public hosting, authentication, and hosted demo/CSV testing are not yet verified. No hosted URL is claimed.

## Sources and course alignment

- `plan_simplified.md` was read in full and supplies the original specification, including the stated RI constants and exact AHP method. The subsequent user-requested revision supersedes its first-two-section UI requirements: no hierarchy/metadata/Pareto tables, exception-only screening, an explicit No constraints option, and fixed normalized six-point utility editing without monotonicity restrictions.
- The locally provided final project proposal (November 18, 2026) matches these six intended attributes and identifies the synthetic Kaggle source. The prior midterm was checked for methodological alignment; its column-normalization/row-average AHP procedure agrees. Neither document is distributed in this repository. No separate course policy was available inside `project/`; the user explicitly confirmed AI-assisted implementation is permitted.
- [Proposed Kaggle dataset](https://www.kaggle.com/datasets/mobeenfatimah/resume-screening-and-ats-hiring-dataset100k-record): checked November 30, 2026, but the page exposed no readable schema/license and no local source CSV was available. Compatibility and redistribution rights remain unverified. No external dataset was downloaded or redistributed. Before adding source support, inspect actual headers, units, bounds, license and assessment fields; this implementation makes no Kaggle-compatibility claim.
- O*NET is referenced in the proposal but was not used to establish empirical criterion validity in this implementation.
- [Streamlit custom-component communication](https://docs.streamlit.io/develop/concepts/custom-components/components-v1/intro) informed the bundled editor’s bridge to the pinned Streamlit 1.50 runtime.
- [Official Community Cloud deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) were checked for deployment preparation.

## GitHub and Streamlit Community Cloud

The independent repository belongs in `project/.git`. Its `.gitignore` is an allowlist: only application code (including the bundled utility editor HTML), synthetic demo, tests, dependency manifests, README and safe Streamlit configuration are eligible. Existing course PDFs, the plan, virtual environments, bytecode, uploaded records and secrets are excluded. Do not force-add excluded files. Public publication was authorized on November 30, 2026. The deployment repository is https://github.com/boltzman123/candidate-selection-dss.

Deployment configuration:

1. Create a separate empty GitHub repository, e.g. `candidate-selection-dss`. Do not use the course repository or GitHub Pages.
2. Review `git status --short` and `git diff --cached --stat` from this directory. Commit the application files, then set that repository as `origin` and push `main`. Configure Git identity locally if needed; do not change course/global Git configuration.
3. Sign in at https://share.streamlit.io/ and authorize the selected GitHub repository. Choose **Create app**, **Yup, I have an app**, your repository, branch **main**, and entrypoint **app.py** (the project directory's contents are the repository root).
4. Under **Advanced settings**, select Python **3.12**, then deploy. No secrets are required. This runtime passes local tests; inspect dependency/build logs if installation fails on Cloud.
5. On the hosted app, perform the seven-minute demo, download/reimport the example CSV, choose a subset, and visit all seven sections. Try an invalid CSV and confirm prior data remains. Check reset, live utility changes, No constraints and q=0. Record a public URL only after these checks succeed.

The user has approved public publishing. Streamlit account access and hosted verification remain outstanding. Use local execution as the presentation fallback.
