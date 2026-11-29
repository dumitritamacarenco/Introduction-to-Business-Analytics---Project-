# Handoff: Task 2 (Section 3.2) new features — what was added and what it showed

Written 29 Nov 2026 for the session that writes the report. All numbers below are from runs with the pinned versions in `requirements.txt` (pandas 3.0.5, scikit-learn 1.9.0, Python 3.11). Anaconda (pandas 2.2.3, scikit-learn 1.6.1) gives slightly different numbers (about 0.1%) but the same conclusions.

## Where things are

| Branch | Commit(s) | Contents |
| --- | --- | --- |
| `main` | `000e253` | Hand-in notebook before this work (pushed to origin). |
| `experiment/task2-features` | `7be4448`, `cffc45b`, `215a00e` | `experiments/task2_feature_experiments.ipynb` (the evidence) and `station_hours.csv.gz` (data cache readable by pandas 2 and 3). Local only, not pushed. |
| `task2-new-features` | `0ff22d4` | The addition to `ev_charging_palo_alto.ipynb` Section 3.2. Branched off `main`. Local only, not pushed, not merged. |

The two branches are independent. Section 3.2.7 in the main notebook *refers* to `experiments/task2_feature_experiments.ipynb`, which only exists on `experiment/task2-features`. If only `task2-new-features` is merged into `main`, that reference points to a missing file: either merge both, or reword the reference.

## What was added to the main notebook (branch `task2-new-features`)

Section 3.2 cell positions (1-based, from the top of the notebook):

- **Cell 101, `build_features`**: computes extra columns at the end of the function. The existing models do not use them.
- **Cell 110, new subsection "3.2.7 New features: rolling baseline, site, network and station age"**: report-style explanation (draft text, can be edited).
- **Cell 111**: internal decision notes.
- **Cell 112**: the new feature list `NEW_FEATURES`, hand checks, and the choice of the number of trees on the validation slice.
- **Cell 113**: the final model `new_features_model`, trained once on the whole training period and scored on the test set → `scored["Boosting new features"]`.
- **Old "3.2.7 Results" is renumbered to "3.2.8 Results"** (cell 114 onwards). The reference in the 3.2.2 text ("scored separately in 3.2.8") was updated. Every results table and plot now includes "Boosting new features": the main table (cell 115), before/after COVID, per station, new Sherman stations, first-week plot, error per month, error per hour, city-wide tables and plots.
- **Cells 131–132**: feature importance (permutation) of the new model, after the tuned model's importance.
- **Cell 134**: internal decision notes with the test outcome and a **draft bullet** for the "What the results say" summary (cell 133 itself was *not* edited).

The intro of Section 3.2 (cell 85) got one sentence: "Finally, 3.2.7 adds a boosting model with an extended feature set."

### The new features (all use only days before the forecast day, i.e. known at midnight)

1. **`Rolling_Baseline_12w`** replaces the frozen `Baseline` *as a feature*: mean energy of the same station, weekday and clock hour over the 12 weeks before the forecast day, recomputed every day. The frozen baseline (training-period average) stays as the benchmark forecast in all tables.
2. **Site averages** (`Site_Hour_Mean_7d`, `Site_Day_Mean_1d`, `Site_Day_Mean_7d`): the same recent averages as the existing station features, over all stations of the same car park. Site = station name without its number (e.g. CAMBRIDGE #1–#5 → CAMBRIDGE). 8 sites before the test period.
3. **Network averages** (`Network_Hour_Mean_7d`, `Network_Day_Mean_1d`, `Network_Day_Mean_7d`): the same over all Palo Alto stations.
4. **`Days_Since_Opening`**: days since the station's first hour in the data.

Model: `HistGradientBoostingRegressor` with the settings chosen in 3.2.6 (squared error, 31 leaves, min 200 rows per leaf, learning rate 0.05). Only the number of trees was re-chosen on the 3.2.6 validation slice (fit up to 25 Jul 2018, validate 26 Jul 2018 – 22 Apr 2019): **717 trees** (tuned model: 198). Validation RMSE 1.8617 / MAE 1.1714 (tuned model: 1.8801 / 1.2017).

## How the features were chosen (experiment notebook, never on the test set)

All in `experiments/task2_feature_experiments.ipynb` on `experiment/task2-features`. The test period is deleted before any feature is built.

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

- Beats the baseline on MAE and RMSE at **all 33 stations** (same as the other models).
- **Before COVID the gain (−1.5%) matches the validation windows** on a stable network (folds 1 and 3: −1.6%, −2.5%). Good evidence that the validation procedure was honest.
- **Most of the gain comes after the COVID drop**: the rolling baseline follows the fall in demand within weeks, the frozen one cannot. The validation windows contain no COVID, so they could not show this part.
- **Sherman stations** (opened after the cut-off, no training data): no improvement; predicting zero is still best. Same conclusion as before: too little use to forecast.
- **Feature importance (permutation, RMSE increase, same 100,000 sampled test rows)**: `Rolling_Baseline_12w` 0.154, `Site_Hour_Mean_7d` 0.043, `Hour_Of_Day` 0.037, `Network_Day_Mean_1d` 0.033, `Station` 0.032, `Weekday` 0.028, `Hour_Mean_7d` 0.023; `Days_Since_Opening` 0.002; `Site_Day_Mean_1d` and `Network_Day_Mean_7d` about 0. For comparison, the frozen `Baseline` in the tuned model: 0.302. The rolling baseline is the top feature but half as dominant; the model spreads its reliance over more features. Low-importance features were deliberately **not** dropped after seeing the test set.

## Points worth making in the report

1. **Features matter more than tuning** — now with direct evidence: tuning 12 grid settings gained 0.5%, a 20-candidate random search gained ≤0.25% on validation, while the new features gained 4.1% on validation and 5.9% on test.
2. **The frozen baseline cannot follow regime changes**; a rolling baseline can. This is the main source of the post-COVID gain.
3. **Pooling across stations helps**: site and network averages are less noisy than a single station-hour.
4. **Method**: features were chosen on three time-ordered validation windows before the test period; the test set was used once for the final model. The pre-COVID test gain matching the validation gain supports this.
5. **Probable leak in the frozen baseline as a feature** (not proven): on training rows it is an average that includes the row's own energy, on test rows it is not, so a model may over-trust it. Sign: models with the frozen baseline as a feature stop improving after far fewer trees (87–128 vs 315–520 on the folds). The rolling baseline only uses earlier weeks. As a benchmark forecast the frozen baseline is fine.
6. **Limits**: single station-hours stay hard (MAE 94.5% of the mean energy, from 100.4%); new stations are not forecast well; the six 2018 stations (Cambridge #3–#5, Ted Thompson #2–#4) did 1–5% worse with the rolling baseline in every month of validation fold 3 — unexplained, but they are 6 of 33 stations.

## Not done / open

- The report text in Section 3.2 (summary bullets in cell 133, the interpretation paragraphs in cells 109, 122, 127, 130) still describes the tuned model only. The 3.2.7 text (cell 110) and the draft bullet (cell 134) are drafts.
- Decision-notes blocks ("Decision notes (internal – remove before hand-in)") are in cells 111 and 134 and must be removed before hand-in.
- The main notebook with the addition was run end to end with the pinned versions only, not in Anaconda (the same feature code did run in Anaconda in the experiment notebook).
- Neither branch is pushed or merged.
- Ideas not tried: exponentially weighted means instead of plain averages; a hurdle model for the many zero hours; weather data (the city-wide errors are correlated across stations, which points to city-wide drivers).
