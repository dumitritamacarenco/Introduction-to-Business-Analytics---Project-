# Handoff: Task 2 (Section 3.2) new features — what was added and what it showed

Written 29 Nov 2026 for the session that writes the report, updated the same day after the report text and charts were added. All numbers below are from runs with the pinned versions in `requirements.txt` (pandas 3.0.5, scikit-learn 1.9.0, Python 3.11). Anaconda (pandas 2.2.3, scikit-learn 1.6.1) gives slightly different numbers (about 0.1%) but the same conclusions.

## Where things are

| Where | What |
| --- | --- |
| `main` at `803f4ba` (on origin) | PR #2 merged: the "Boosting new features" forecast in Section 3.2, `experiments/task2_feature_experiments.ipynb` (the evidence), `station_hours.csv.gz` (data cache readable by pandas 2 and 3) and the first version of this file. The work branches `task2-new-features` and `experiment/task2-features` are deleted. |
| Branch `task2-report-text` (local, **not committed yet**) | Off `main`. The Section 3.2 report text updated for the new model, three new result charts, and this updated file. See "Report text and charts" below. |

Commit messages and PRs in this project must **not** contain a Claude co-author line or any Claude/Anthropic attribution (the user's rule).

## What was added to the main notebook

Section 3.2 cell positions (1-based, from the top of the notebook, as of branch `task2-report-text`):

- **Cell 85**: the Section 3.2 intro got one sentence: "Finally, 3.2.7 adds a boosting model with an extended feature set."
- **Cell 101, `build_features`**: computes extra columns at the end of the function. The older models do not use them.
- **Cell 110, subsection "3.2.7 New features: rolling baseline, site, network and station age"**: report-style explanation.
- **Cell 111**: internal decision notes.
- **Cell 112**: the new feature list `NEW_FEATURES`, hand checks, and the choice of the number of trees on the validation slice.
- **Cell 113**: the final model `new_features_model`, trained once on the whole training period and scored on the test set → `scored["Boosting new features"]`.
- **Cell 114, "3.2.8 Results"** (was 3.2.7; the reference in cell 92 was updated). Every results table and plot includes "Boosting new features": the main table (cell 115), before/after COVID (116), per station (118), new Sherman stations (120), first-week and per-month plots (121), per hour (123), city-wide tables and plots (126, 127, 129).
- **Cells 134–136**: feature importance (permutation) of the new model and its interpretation, after the tuned model's importance (131–133).
- **Cell 137, "What the results say"**: the summary, rewritten for the new model.
- **Cell 138**: internal decision notes with the test outcome.

### The new features (all use only days before the forecast day, i.e. known at midnight)

1. **`Rolling_Baseline_12w`** replaces the frozen `Baseline` *as a feature*: mean energy of the same station, weekday and clock hour over the 12 weeks before the forecast day, recomputed every day. The frozen baseline (training-period average) stays as the benchmark forecast in all tables.
2. **Site averages** (`Site_Hour_Mean_7d`, `Site_Day_Mean_1d`, `Site_Day_Mean_7d`): the same recent averages as the existing station features, over all stations of the same car park. Site = station name without its number (e.g. CAMBRIDGE #1–#5 → CAMBRIDGE). 8 sites before the test period.
3. **Network averages** (`Network_Hour_Mean_7d`, `Network_Day_Mean_1d`, `Network_Day_Mean_7d`): the same over all Palo Alto stations.
4. **`Days_Since_Opening`**: days since the station's first hour in the data.

Model: `HistGradientBoostingRegressor` with the settings chosen in 3.2.6 (squared error, 31 leaves, min 200 rows per leaf, learning rate 0.05). Only the number of trees was re-chosen on the 3.2.6 validation slice (fit up to 25 Jul 2018, validate 26 Jul 2018 – 22 Apr 2019): **717 trees** (tuned model: 198). Validation RMSE 1.8617 / MAE 1.1714 (tuned model: 1.8801 / 1.2017).

## How the features were chosen (experiment notebook, never on the test set)

All in `experiments/task2_feature_experiments.ipynb`. The test period is deleted before any feature is built.

- **Three expanding-window validation folds**, 271 days each, back to back, ending the day before the test period: fold 1 = 30 Jan – 27 Oct 2017, fold 2 = 28 Oct 2017 – 25 Jul 2018, fold 3 = 26 Jul 2018 – 22 Apr 2019 (= the 3.2.6 validation slice). Each fold trains on everything before its window. Variants are ranked by their mean % change against the 3.2 feature set, averaged over the folds.
- **Experiment 1, rolling vs frozen baseline**: rolling 12w beat frozen on all three folds; 12 weeks beat 8 weeks. A "recent vs normal" ratio (`Hour_Mean_7d / baseline`) added nothing (redundant for trees) → dropped.
- **Experiment 2, site / network / station age** on top of rolling 12w: each group helps, and they add up. Final set (rolling 12w + site + network + age): MAE change per fold **−1.6%, −8.2%, −2.5%** (mean −4.1%), RMSE mean −2.2%, wins on all 3 folds. Fold 2 likely exaggerates (the six 2018 stations opened inside its window, so the frozen baseline had no history for them — not measured separately).
- **Experiment 3, keeping both baselines**: worse — below every rolling-only variant, worse than the reference on fold 1 → dropped.
- **Tuning round**: random search, 20 candidates over learning rate (0.02–0.2), leaves (15–255), min rows per leaf (20–2000), L2 (0–10), max_features (0.5–1.0), on the final feature set and the three folds. Best candidate only −0.25% MAE on average and wins 2 of 3 folds; the only all-folds winner is −0.15% MAE / −0.19% RMSE. Large trees (255 leaves) consistently worse. Conclusion: **the 3.2.6 settings are already close to the best; features matter far more than tuning.** Settings kept.

## What it showed on the test set (Section 3.2.8)

Test set: 454,108 station-hours, 23 Apr 2019 – 1 Jan 2021, 33 stations with training history. MAE/RMSE in kWh per station-hour.

| Forecast | MAE | RMSE | MAE vs baseline | RMSE vs baseline |
| --- | --- | --- | --- | --- |
| Baseline | 1.4979 | 2.1501 | — | — |
| Linear | 1.1560 | 1.8311 | −22.8% | −14.8% |
| Boosting | 1.1238 | 1.8153 | −25.0% | −15.6% |
| Boosting tuned | 1.1166 | 1.8057 | −25.5% | −16.0% |
| **Boosting new features** | **1.0510** | **1.7726** | **−29.8%** | **−17.6%** |

New features vs tuned boosting: **MAE −5.9%, RMSE −1.8%.**

| Period / view | Tuned boosting | New features | Change |
| --- | --- | --- | --- |
| Before 13 Mar 2020, MAE / RMSE | 1.317 / 2.028 | 1.297 / 2.008 | −1.5% / −1.0% |
| From 13 Mar 2020, MAE / RMSE | 0.859 / 1.472 | 0.735 / 1.414 | −14.4% / −3.9% |
| Hours 8–19, MAE | 1.713 | 1.617 | −5.6% |
| Hours 20–7, MAE | 0.521 | 0.485 | −6.9% |
| City-wide total, MAE (kWh/hour) | 10.53 | 9.14 | −13.2% |
| City-wide, MAE as share of mean total | 31.0% | 26.9% | |
| City-wide before COVID, share of mean | 21.8% | 20.7% | |
| City-wide from COVID, share of mean | 68.2% | 51.9% | |
| New Sherman stations, MAE (always-zero 0.240) | 0.313 | 0.323 | slightly worse |

- Beats the baseline on MAE and RMSE at **all 33 stations** (same as the other models), and has a lower MAE than tuned boosting at **all 33 stations** too (−0.8% to −47%).
- Per hour of day: 18–45% below the baseline; better than tuned boosting in 22 of 24 hours, slightly worse only at 3 and 4 am.
- **Before COVID the gain (−1.5%) matches the validation windows** on a stable network (folds 1 and 3: −1.6%, −2.5%). Good evidence that the validation procedure was honest.
- **Most of the gain comes after the COVID drop**: the rolling baseline follows the fall in demand within weeks, the frozen one cannot. The validation windows contain no COVID, so they could not show this part.
- **Sherman stations** (opened after the cut-off, no training data): no improvement; predicting zero is still best. Same conclusion as before: too little use to forecast.
- **Feature importance (permutation, RMSE increase, same 100,000 sampled test rows)**: `Rolling_Baseline_12w` 0.154, `Site_Hour_Mean_7d` 0.043, `Hour_Of_Day` 0.037, `Network_Day_Mean_1d` 0.033, `Station` 0.032, `Weekday` 0.028, `Hour_Mean_7d` 0.023; `Days_Since_Opening` 0.002; `Site_Day_Mean_1d` and `Network_Day_Mean_7d` about 0. For comparison, the frozen `Baseline` in the tuned model: 0.302. The rolling baseline is the top feature but half as dominant; the model spreads its reliance over more features. Low-importance features were deliberately **not** dropped after seeing the test set.

## Report text and charts (branch `task2-report-text`)

### Charts (new code cells; the printed tables stay next to them)

All three charts use the same encoding: the new-features model in blue (`#257de0`), the other forecasts in grey (`#8c8c8c`), every bar labelled with its value, lower is better. Colours were checked with a palette validator; the grey is deliberately a neutral "context" colour, and the value labels carry the exact numbers.

| Cell | Chart | What it shows at a glance |
| --- | --- | --- |
| 117 | **Test error per forecast**: 2 × 3 panels, MAE (top) and RMSE (bottom) for the whole test period, before 13 Mar 2020 and from 13 Mar 2020 | The new model is lowest in every panel; the large gap is after COVID (MAE 0.735 vs 0.859 for tuned boosting), before COVID it is small (1.297 vs 1.317). |
| 119 | **Test MAE per station** (dumbbell): tuned boosting (light blue) and new features (dark blue) for each of the 33 stations, sorted by the tuned model's MAE | Every line points left: the new model has a lower MAE at all 33 stations. Gains range from −0.8% (Bryant #2, Rinconada Lib 2) to −47% (MPL #1 and #3, stations with very little use). |
| 128 | **All stations together: MAE as % of the mean total energy**, 4 panels: whole period, before COVID, from COVID, hours 8–19. Each panel has its own scale (the baseline's 231% after COVID would squash the rest). | City-wide the new model is 27% of the mean total (tuned 31%, baseline 67%); before COVID 21% (22%); from COVID 52% (68%); hours 8–19 23% (27%). |

Existing plots that now also show the new model: first test week (121), MAE by test month (121), MAE by hour of day (123), city-wide first week and MAE by month (129), and the new model's importance plot (135).

### Text updated

| Cell | Change |
| --- | --- |
| 109 | Tuning paragraph: one sentence added — a wider random search (20 settings, three validation windows) found no setting more than 0.25% better for the new features either. |
| 124 | Error by hour: the new model is 18–45% below the baseline and better than tuned boosting in 22 of 24 hours (by 4–10% in every hour from 7 am to midnight); only at 3 and 4 am, the quietest hours, is it slightly worse. |
| 130 | City-wide: a further 13% lower MAE than tuned boosting, 60% below the baseline (21.6% before COVID), 27% of the mean total instead of 31%. |
| 133 | Tuned model's importance: one sentence pointing to the new model's plot. |
| 136 (new) | New model's importance: rolling baseline top (+0.15 kWh RMSE) but half as dominant as the frozen baseline (+0.30); then site hour average, hour of day, network yesterday, station; low-importance features kept on purpose. |
| 137 | "What the results say", five bullets: (1) all four models beat the baseline at all 33 stations, the new model is best (MAE −29.8%, RMSE −17.6%) and beats tuned boosting at every station; (2) most of the gain comes from COVID, the rolling baseline follows the drop faster (−14.4% MAE after 13 March), before COVID −10.8% / −6.1% against the baseline; (3) better features help more than model type or tuning (+5.9% from features vs about half a point from tuning); (4) city-wide error 27% of the mean total (21% before COVID) vs 31% for tuned boosting; (5) new Sherman stations not forecast well, new features don't help there. |
| 138 | Decision note: the draft bullet that was there is now the third bullet of cell 137. |

Every number in the text was checked against the verified notebook run. The notebook was run end to end after these changes (pinned versions), without errors.

## Points worth making in the report

1. **Features matter more than tuning** — now with direct evidence: tuning 12 grid settings gained 0.5%, a 20-candidate random search gained ≤0.25% on validation, while the new features gained 4.1% on validation and 5.9% on test.
2. **The frozen baseline cannot follow regime changes**; a rolling baseline can. This is the main source of the post-COVID gain.
3. **Pooling across stations helps**: site and network averages are less noisy than a single station-hour.
4. **Method**: features were chosen on three time-ordered validation windows before the test period; the test set was used once for the final model. The pre-COVID test gain matching the validation gain supports this.
5. **Probable leak in the frozen baseline as a feature** (not proven): on training rows it is an average that includes the row's own energy, on test rows it is not, so a model may over-trust it. Sign: models with the frozen baseline as a feature stop improving after far fewer trees (87–128 vs 315–520 on the folds). The rolling baseline only uses earlier weeks. As a benchmark forecast the frozen baseline is fine.
6. **Limits**: single station-hours stay hard (MAE 94.5% of the mean energy, from 100.4%); new stations are not forecast well; the six 2018 stations (Cambridge #3–#5, Ted Thompson #2–#4) did 1–5% worse with the rolling baseline in every month of validation fold 3 — unexplained, but they are 6 of 33 stations.

## Not done / open

- The `task2-report-text` changes (notebook text, charts, this file) are **not committed**. Commit, push and open a PR — without any Claude attribution.
- Decision-notes blocks ("Decision notes (internal – remove before hand-in)") are in cells 111 and 138 and must be removed before hand-in. The experiment notebook has more of them; it is not part of the hand-in notebook.
- The text of 3.2.7 (cell 110) and the other report paragraphs are written in the notebook's existing style; the written report may need its own wording and length. Section numbers changed: Results is now 3.2.8.
- Paragraphs not touched that may deserve a sentence on the new model: the first-week plots (cells 121, 129) and the per-month plots have no interpretation text of their own.
- The main notebook was run end to end with the pinned versions only, not in Anaconda (the same feature code did run in Anaconda in the experiment notebook).
- Two commits already on origin (`main` `000e253`, `integration` `038e101`) still carry a Claude co-author line from before the rule; the user has not decided whether to rewrite them.
- Ideas not tried: exponentially weighted means instead of plain averages; a hurdle model for the many zero hours; weather data (the city-wide errors are correlated across stations, which points to city-wide drivers).
