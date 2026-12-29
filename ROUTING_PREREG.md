# Routing rule, tested out-of-sample: pre-registration

Written before any new API call for this study. Changes after the first new API call are listed at the bottom with a date and are labelled as deviations.

## Background

- 30 datasets: 19 text, 11 image (data.py: DATASETS 12 + DATASETS_BREADTH 18).
- A native TabPFN-4 raw-text arm (`native_v4_default`) exists for 6 text datasets, folds 0 and 1: book_price, fake_job, kickstarter, mercari, michelin, sentiment (results/runs_native.csv).
- The other 13 text datasets have no native run. They are the held-out set, in the order of data.py DATASETS_BREADTH:
  jigsaw (binary), data_sci_salary (multiclass), us_accidents (multiclass), wine (multiclass), women_clothing (multiclass), babies_prices (regression), book_readability (regression), montgomery (regression), scimago (regression), rotten_tomatoes (regression), vancouver (regression), video_games (regression), zomato (regression).
  Classification: 5 (jigsaw, data_sci_salary, us_accidents, wine, women_clothing). Regression: 8.
- Embedding arms for the held-out set already exist in results/runs_breadth.csv (drop, pca4, pca30col, pca32, probe, probe+pca4, placebo_probe), folds 0 and 1.

## Hypotheses

- H1 (primary): on the 13 held-out text datasets, native_v4 >= probe+pca4. Secondary: native_v4 >= pca30col.
- H2: a leave-one-dataset-out (LODO) learned one-feature stump does not beat the fixed modality rule R_mod in regret.

## Rules

- R_emb: always probe+pca4.
- R_mod: text -> native_v4, image -> probe+pca4.
- R_stump: LODO. One dataset-level feature is chosen among rich_len_median_mean, rich_unique_ratio_mean, rich_numeric_frac_max, probe_oof_score. Thresholds are the midpoints between observed adjacent values. Ties go to native. The feature, threshold and direction are chosen inside each LODO iteration using only the other text datasets (the left-out dataset is excluded from the choice).
- R_oracle: the better of native and probe+pca4 per dataset. Ceiling only, never a candidate.
- R_hyb (optional, only if the extension runs): always native + probe + pca4.
- 'drop' (no rich columns) is not a rule option, because an embedding arm costs a flat 12k tokens either way.

## Endpoints

- Per-dataset score = mean over folds 0 and 1.
- Kind-specific: classification = AUC (multiclass: the `auc` column of the existing CSVs); regression = R2. Not pooled across kinds, except one labelled normalised score: (arm - drop) / (oracle - drop).
- Regret = oracle score - chosen-arm score.
- Tie band = max(0.002, 2 x fold SE). A difference inside the band counts as a tie.

## Statistics

- Sign counts (native wins / ties / embedding wins) and an exact sign test (ties excluded).
- Bootstrap 95% CI over datasets of the mean difference: 5000 draws, seed 0.
- Wilcoxon signed-rank only if n >= 6.
- Holm correction over {H1, H2} x {classification, regression} (4 tests).
- With 5 classification held-out datasets, the smallest possible two-sided Wilcoxon p is 0.0625. No 'significant' claim is made for classification alone.

## Sensitivity

Report every result with and without scimago and rotten_tomatoes (rich columns that are largely numbers or dates).

## Exploratory

Everything not listed above is labelled 'exploratory'.

## Known limits

- The client truncates text at 2,500 characters (stated by the study design; not verifiable in this repository's code).
- Row caps (2000 train / 1000 test, data.py load_fold) make 'n rows' an uninformative feature; it is not used.
- Native cost must be measured by billed-token deltas, not by the estimator (est_tokens in the CSVs is an estimate).
- Folds: 2 per dataset (0 and 1), so the fold SE is based on 2 values.
- Existing native run covers only 6 datasets; stump training for the LODO on the 13 held-out datasets uses the 6 + other held-out text datasets, never the left-out one.

## Deviations

None.


---

## Analysis choices fixed after the runs (added 2026-12-28)

Everything above this line is the original pre-registration; its sha256 was `5a98e74a6beb29f8f7ef830c1d29210b9b7b635c64ad4f7636c7118b700d3e47` when this section was appended, and the text above was not edited.

`09_routing.py` was written after the native results existed. The prereg left the following analysis details open; they were fixed while writing the script, i.e. with the native results already known. They are not deviations from a stated rule, but they are choices that were not pre-registered.

1. **Stump objective.** The stump minimises mean normalised regret, with normalised regret = (oracle - arm) / max(oracle - drop, 0.02). The 0.02 floor stops datasets where the arms barely beat `drop` (montgomery: 0.005) from dominating.
2. **`probe_oof_score` in the stump.** It is AUC for classification and R2 for regression, so the stump uses it as a percentile within kind, computed inside each LODO iteration from the training datasets only.
3. **Holm family.** Holm over {H1, H2} x {classification, regression} is computed on the exact two-sided sign-test p. Holm on the Wilcoxon p would give about 0.156 for H1 regression (0.039 x 4); the conclusion is the same (not rejected at 0.05 after Holm).
4. **Native cost of the 6 previously run datasets.** `runs_native.csv` has only the estimator for them, so their native cost is imputed with the mean billed tokens of the 26 measured native calls (14,112). The held-out 13 use their own billed deltas.
5. **Stump tie-break.** With equal training regret: the rule that sends more training datasets to native, then feature order, then ascending threshold, then direction 'high' before 'low'.
6. **Hybrid arm.** The optional R_hyb arm (raw text + probe + PCA-4) was added after seeing the native results; every hybrid result is exploratory. Its Holm family is separate (3 comparisons x {classification, regression}, within each set).
