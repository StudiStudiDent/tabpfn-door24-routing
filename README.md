# Native text or embeddings? A routing rule for TabPFN-4, tested on datasets it never saw (Door 24 follow-up)

This is a follow-up to my Door 24 (Multimodal TabPFN) entry, which is in
[tabpfn-door24-multimodal](https://github.com/StudiStudiDent/tabpfn-door24-multimodal). That repo has the base recipe
(compress each text or image column into a few numbers) and the 30-dataset study. This repo asks one narrower
question: for text columns, do you need to compress at all, or can you hand TabPFN-4 the raw strings?

## Result in one paragraph

I tested the rule "for a text table, pass the raw strings (`native_v4`); use embeddings only where there is no native
path" on 13 text datasets that I had not run natively before (5 classification, 8 regression), folds 0 and 1, against my
own embedding recipe `probe + PCA-4`. Native text was ahead by +0.006 AUC on the 5 classification datasets (95 %
bootstrap CI -0.002 to +0.015; 2 wins, 3 ties, 0 losses) and by +0.038 R2 on the 8 regression datasets (CI +0.012 to
+0.064; 5 wins, 2 ties, 1 loss). Against the heavier PCA-30-per-column recipe it is about even (+0.007 AUC, +0.004 R2,
both CIs include zero). I do **not** read this as a proven result: the preregistered tests did not survive the Holm
correction (regression: unadjusted Wilcoxon p = 0.039, Holm-adjusted sign-test p = 0.875), and classification has
n = 5, where the smallest possible two-sided Wilcoxon p is 0.0625, so it is descriptive only. A learned one-feature
rule (a stump, trained leave-one-dataset-out) did not beat the plain "text goes native" rule; it learned almost exactly
that rule (native on 12 of the 13 held-out datasets). The one clear loss for native is video_games (-0.025 R2). Adding
my probe and PCA features on top of the raw text (hybrid, exploratory) beats embeddings alone on 17 of 19 text datasets
but sits within the tie band of plain native on most. On cost, neither route saves tokens: native calls were billed at a
mean of 14,112 tokens against a flat 12,000-token estimate for an embedding call.

## The question and why it matters

Door 24 asked how many numbers a column is worth: a table with several text columns, each expanded to 30 PCA
components, can end up with a few hundred extra features (up to 390 on rotten_tomatoes), and I was asking how small
that feature budget can be. I did not check whether TabPFN-4 subsamples features beyond some limit. So the practical
version of the question is: when do you need to compress text columns at all? In my first repo, 6 text datasets suggested that TabPFN-4 reads raw strings about as well as the best
embedding recipe, but I had already looked at those 6 while building the recipe. A rule that is only checked on the
data it was formed on tells me little. So I wrote the rule down, then ran it on datasets it had not seen.

## Design

- **Preregistration.** [`ROUTING_PREREG.md`](ROUTING_PREREG.md) was written before the 26 new native API calls (13
  datasets x 2 folds). It fixes the hypotheses, the rules, the endpoints and the tie band. A section appended
  afterwards (dated 2026-12-28) lists six analysis choices that the prereg left open and that I fixed while writing
  `09_routing.py`, with the native results already known: the stump objective, how `probe_oof_score` enters the stump,
  the Holm family, how native cost is imputed for the 6 older datasets, the stump tie-break, and the hybrid arm. They
  are not deviations from a stated rule, but they were not preregistered.
- **Data.** 19 text datasets from MulTaBench (9 classification, 10 regression). 6 had native runs before (book_price,
  fake_job, kickstarter, mercari, michelin, sentiment: "seen"). 13 did not (jigsaw, data_sci_salary, us_accidents,
  wine, women_clothing, babies_prices, book_readability, montgomery, scimago, rotten_tomatoes, vancouver, video_games,
  zomato: "held out"). Folds 0 and 1, the same rows and folds as the embedding arms. Rows are capped at 2,000 train and
  1,000 test per fold.
- **Hypotheses.** H1 (primary): on the 13 held-out datasets, native >= `probe + PCA-4`. H1 secondary: native >= PCA-30
  per column. H2: a leave-one-dataset-out stump does not beat the fixed rule "text goes native, image goes to
  embeddings" in regret.
- **Rules compared.** Always embeddings (`R_emb`); the modality rule (`R_mod`); a leave-one-dataset-out one-feature
  stump (`R_stump`: the feature, threshold and direction are chosen without the left-out dataset, from four dataset
  features: median text length, share of unique values, share of numeric-looking values, and the probe's out-of-fold
  score); and an oracle that picks the better arm per dataset, as a ceiling only. The oracle picks on the same 2 folds
  it is scored on, so it is an optimistic ceiling (selection on noise), not a rule anyone could apply.
- **Scoring.** AUC for classification, R2 for regression, never pooled in a test. A tie is a difference inside
  max(0.002, 2 x SE of the paired fold difference). Bootstrap CIs are over datasets (5,000 draws, seed 0).
  Holm correction over {H1, H2} x {classification, regression}.
- **Hybrid arm (exploratory).** Raw text plus my probe plus PCA-4, added after I had seen the native results. Every
  result for it is exploratory and has its own Holm family.

## Results

### Confirmatory H1: 13 held-out datasets

Native minus `probe + PCA-4` (95 % bootstrap CI over datasets; wins / ties / losses for native;
`results/routing_stats.csv`, rows `H1`, `H1_secondary`):

| kind | n | native minus probe+PCA-4 | 95 % CI | W / T / L | native minus PCA-30 per col | W / T / L |
|---|---|---|---|---|---|---|
| classification (AUC) | 5 | +0.006 | -0.002 to +0.015 | 2 / 3 / 0 | +0.007 (-0.002 to +0.020) | 2 / 2 / 1 |
| regression (R2) | 8 | +0.038 | +0.012 to +0.064 | 5 / 2 / 1 | +0.004 (-0.014 to +0.020) | 3 / 5 / 0 |

For regression the unadjusted Wilcoxon p is 0.039 and the Holm-adjusted sign-test p is 0.875, so **no result survives
the Holm correction**. Classification has n = 5 and is descriptive only. Without scimago and rotten_tomatoes (text
columns that are largely numbers or dates) the regression difference is +0.028 (CI -0.001 to +0.060, 3 / 2 / 1, n = 6);
classification is unchanged. Per dataset (rounded; exact values and fold SEs in `results/routing_table.csv`):

| dataset | kind | probe+PCA-4 | native | native minus probe+PCA-4 | outcome | hybrid minus native |
|---|---|---|---|---|---|---|
| zomato | R2 | 0.638 | 0.731 | +0.093 | native | -0.004 |
| rotten_tomatoes | R2 | 0.520 | 0.610 | +0.090 | native | +0.001 |
| babies_prices | R2 | 0.843 | 0.895 | +0.052 | native | -0.001 |
| scimago | R2 | 0.845 | 0.893 | +0.048 | native | -0.002 |
| vancouver | R2 | 0.678 | 0.719 | +0.041 | native | +0.004 |
| data_sci_salary | AUC | 0.814 | 0.835 | +0.021 | native | -0.000 |
| us_accidents | AUC | 0.967 | 0.978 | +0.011 | native | -0.001 |
| book_readability | R2 | 0.821 | 0.827 | +0.006 | tie | +0.003 |
| montgomery | R2 | 0.989 | 0.991 | +0.002 | tie | -0.000 |
| women_clothing | AUC | 0.905 | 0.907 | +0.002 | tie | +0.001 |
| jigsaw | AUC | 0.854 | 0.852 | -0.002 | tie | +0.023 |
| wine | AUC | 0.972 | 0.969 | -0.003 | tie | +0.006 |
| video_games | R2 | 0.300 | 0.275 | -0.025 | embeddings | +0.045 |

![native minus probe+PCA-4 per dataset](figures/routing_regret.png)

*Native minus `probe + PCA-4` per text dataset (positive = native better; AUC points for classification, R2 points for
regression). Solid bars with a star are the 13 held-out datasets, hatched bars the 6 I had seen. Whiskers are +-2 SE of
the fold difference, from 2 folds.*

Adding the 6 seen datasets back (all 19, exploratory) gives native minus `probe + PCA-4` of +0.013 AUC (CI +0.005 to
+0.022, 5 / 4 / 0, n = 9) and +0.047 R2 (CI +0.021 to +0.072, 7 / 2 / 1, n = 10). Those 6 are the ones that shaped my
first-repo recipe, so I give more weight to the held-out table above.

### H2: does a learned stump beat the fixed rule?

Held-out regret against the oracle (lower is better; AUC points for classification, R2 points for regression;
`results/routing_rules.csv`):

| kind | n | always embeddings | text goes native | stump (LODO) |
|---|---|---|---|---|
| classification | 5 | 0.0069 | 0.0011 | 0.0033 |
| regression | 8 | 0.0414 | 0.0032 | 0.0032 |

The stump chose native on 17 of the 19 text datasets and on 12 of the 13 held-out ones (the exceptions: kickstarter and,
held out, us_accidents; `results/routing_lodo_log.csv`). So H2 is nearly degenerate: stump and fixed rule are identical
on all 8 regression datasets and differ on classification only on us_accidents (stump regret higher; stump vs fixed rule
0 / 4 / 1, regret difference -0.002 AUC, CI -0.007 to 0.000). I take from this that, on these data, there was nothing
beyond "text goes native" for a simple rule to find. I cannot rule out that a larger collection of datasets would show
structure that 19 do not.

### Hybrid arm (exploratory): raw text plus my features

Hybrid minus the other arm, all 19 text datasets (`results/routing_stats.csv`, rows `HYB_vs_*`):

| kind | n | hybrid minus native | W / T / L | hybrid minus probe+PCA-4 | W / T / L |
|---|---|---|---|---|---|
| classification (AUC) | 9 | +0.004 (+0.001 to +0.009) | 3 / 6 / 0 | +0.017 (+0.011 to +0.025) | 8 / 1 / 0 |
| regression (R2) | 10 | +0.003 (-0.004 to +0.013) | 1 / 7 / 2 | +0.049 (+0.029 to +0.070) | 9 / 1 / 0 |

Adding my features to the raw text beats the embedding-only recipe on 17 of 19 datasets (2 ties). Against plain native
it is better on 4, inside the tie band on 13 and worse beyond the band on 2 (book_price, zomato). I read this as "the
hybrid is a hedge, not an upgrade". The largest gains over native are video_games (+0.045 R2) and jigsaw (+0.023 AUC),
two of the three held-out datasets where native was at or below the embedding arm (the third is wine, +0.006). A
"pick the best of three" oracle would add +0.0036 AUC / +0.0028 R2 over the two-arm oracle on all 19 datasets (rows
`E_oracle3_vs_oracle2`), and it is a ceiling again.

![hybrid minus native per dataset](figures/routing_hybrid.png)

*Hybrid (native text + probe + PCA-4) minus native per text dataset, same layout as above. Exploratory.*

## Cost, measured from billed tokens

The cost estimator returns a flat 12,000 tokens per TabPFN-4 call, whatever the number of columns, so it cannot show a
saving or a loss for native text. I therefore read the account counter before and after each call. Over the 26 native
calls on the 13 held-out datasets the billed tokens were a mean of 14,112 (range 12,561 to 17,812; zomato is highest,
about 17,800 per call); over the 38 hybrid calls (19 datasets) a mean of 14,287. An embedding arm costs a flat 12,000 by
the estimator. So native text costs about 2,100 tokens more per call than the embedding estimate, and **neither route
saves tokens**. For the 6 older datasets there is only an estimate, so their native cost is imputed with the 14,112 mean
(flagged in `results/routing_table.csv`). The only cost I could see being reduced by a small feature set is the feature
budget itself (tables with very many rich columns); I did not test that, and I measured no token difference.

## Background: the embedding recipe from the first repo

TabPFN-4 cannot read a photo or a description as such, but MulTaBench ships a frozen 384-number embedding for every text
or image column. The standard recipe hands TabPFN 30 PCA components per rich column. My recipe, identical on every
dataset: take an **out-of-fold linear probe** on the embedding (5 folds on the training rows, 1 feature for binary and
regression, C-1 for multiclass; test rows get the average of the 5 fold models) and add the **first 4 PCA components**.
On 30 core datasets (17 classification, 13 regression, text and image), that is a median of 5 extra columns (mean 6.9,
range 5 to 33) against a median of 60 for PCA-30 per column (mean 98), and it recovers a **median 86 %** of PCA-30's
gain over dropping the columns (27 datasets where PCA-30 gains more than 0.02; 93 % for classification, 84 % for
regression; `results/all_gap_recovered.csv`; the column counts follow from the number of rich columns and classes in
`results/all_table.csv` and `results/datasets_core.csv`). It does not beat PCA-30 per column: it trails by 0.006 AUC
(classification) and 0.032 R2 (regression), unadjusted Wilcoxon p = 0.013 and 0.021 (`results/all_stats.csv`).
Placebo checks with row-shuffled embeddings give zero gain, so the gain is real signal and not "more columns". The
30-dataset tables, the ablation and the image-only `tprobe` variant are in
[tabpfn-door24-multimodal](https://github.com/StudiStudiDent/tabpfn-door24-multimodal); this repo carries the result
CSVs (`results/all_*.csv`, `results/runs_*.csv`) that the routing analysis reads.

### What one number looks like

The probe turns 384 embedding values into one score per row. `figures/examples_sentiment.md` ranks the 2,000 (capped)
training tweets of product_sentiment by that single out-of-fold score: the lowest are neutral conference chatter
(`N12: Sheep to the slaughter {link} ... #sxsw`), the highest enthusiastic iPad 2 posts. `07_explainer.py` draws a
one-page version for three datasets (no tokens; test rows of fold 0; each figure has a `.md` twin with the ten items
and their scores):

![sentiment explainer](figures/explain_sentiment.png)

*sentiment: the 10 test tweets sorted by the score are only partly in order. The five lowest are all labelled No
Sentiment, the next four Positive, but the highest-scored tweet (0.84, an Apple store rumour) is labelled No Sentiment.
The score alone has a train out-of-fold AUC of 0.760 for Positive (`figures/explain_sentiment.md`); the 0.75 on the
1,000 test rows is read from panel 3 of the figure.*

![women_clothing explainer](figures/explain_women_clothing.png)

*women_clothing: the same view for review ratings; the score is P(Rating = 5), train out-of-fold AUC 0.903.*

![mango_mass explainer](figures/explain_mango_mass.png)

*mango_mass: mango photos sorted by the predicted mass. The score tracks true mass with a rank correlation of 0.89
(read from panel 3), with a few swaps (item 8: predicted 0.52, true 0.7).*

## Honest limits

- **19 text datasets, 2 folds, one seed.** Fold SEs rest on 2 values, and every bar in the figures is a mean of 2
  folds. A different draw of datasets could move the picture.
- **Classification is n = 5 (13 held-out) or n = 9 (all 19).** With 5, the smallest possible two-sided Wilcoxon p is
  0.0625, so the classification rows are descriptive only.
- **No result survives Holm.** The regression H1 effect has an unadjusted p of 0.039 and a Holm-adjusted p of 0.875.
  I read the direction (native ahead of `probe + PCA-4` on text) as likely, not shown.
- **The oracle is an optimistic ceiling.** It picks the better arm on the same 2 folds it is scored on.
- **Text cut at 2,500 characters by the client.** The study design states this; I could not check it in the code. In
  `results/dataset_features.csv` the share of values longer than that is about 43 % of zomato rows (the longest column)
  and 8 % of fake_job, 0 to 2 % elsewhere, so native may be handicapped on those two.
- **Some "text" columns are mostly numbers or dates** (scimago, rotten_tomatoes). I report every result with and
  without them; the regression difference shrinks from +0.038 to +0.028 and its CI then includes zero.
- **Tie band.** A tie is a difference inside max(0.002, 2 x fold SE). With 2 folds that band is itself noisy, and the
  win / tie / loss counts can shift if it is moved. I did not run that sensitivity check.
- **Billed tokens are counter differences.** If another job ran on the same account at the same time, a call's number
  could be too high. Two runs (one native, one hybrid) stalled on a server wait with no output; I stopped my own
  process and restarted, and the finished calls came from the per-run JSON cache. The first billed delta after each
  restart (12,575 for video_games fold 0 native, 13,222 for wine fold 0 hybrid) is in line with its neighbouring calls,
  so no partial call shows up in the billed numbers. In the worst case a killed call could be missing from the totals,
  not counted twice. `est_tokens` in `results/runs_native2.csv` is the flat 12,000 estimate per call (early rows stored
  the predictor's running total, which I replaced by the per-call value); the cost numbers above are billed tokens only.
- **Choices made after the runs.** The six items in the appended section of `ROUTING_PREREG.md` were fixed with the
  native results known. The hybrid arm and everything labelled exploratory were added after seeing them.
- **Frozen small encoders, capped rows.** The embedding arms use the e5-small text embeddings that MulTaBench caches,
  with rows capped at 2,000 train / 1,000 test per fold, so absolute scores are not comparable to the published
  leaderboard. A better encoder may move the embedding arms.
- **Not a statement about images.** There is no native path for images, so nothing here tests routing for them
  (`IMG_context` rows in `results/routing_stats.csv` are context only).

## Reproduce

Everything below that has no cost note is free and needs no token.

```bash
./00_setup.sh                 # uv venv (Python 3.12) + pinned requirements.txt
source .venv/bin/activate
python tests.py               # leakage and sanity tests with a local stand-in learner
python 09_routing.py          # rebuilds results/routing_*.csv and figures/routing_*.png from the committed CSVs
```

`09_routing.py` reads `results/runs_*.csv` and `results/dataset_features.csv`, so the routing tables, statistics and
figures regenerate without any API access. To check that `ROUTING_PREREG.md` still carries its original text, hash
everything above the first `---` line, with trailing blank lines reduced to one newline; it should give
`5a98e74a6beb29f8f7ef830c1d29210b9b7b635c64ad4f7636c7118b700d3e47`.

Other free scripts: `06_native_compare.py` (native vs embedding table for the 6 older datasets),
`04_examples.py --dataset sentiment`, `07_explainer.py --datasets sentiment women_clothing mango_mass --fold 0`,
`08_dataset_features.py`, `03_analyze.py --out all --runs results/runs_api.csv results/runs_breadth.csv`,
`01_cost_probe.py`. MulTaBench embeddings download from Hugging Face on first use (public, no token).

**Paid commands.** The scripts that call the TabPFN API need a token. Provide it through the environment variable
`TABPFN_TOKEN`, or as a line `TABPFN_TOKEN=...` in `api_keys.local` next to the scripts (gitignored; it is never
printed or committed). Run any paid command with `--dry-run` first: it lists the planned calls and an estimated cost
and sends nothing. The two commands that produced the routing data:

```bash
# native arm on the 13 held-out datasets (26 calls); add --dry-run first
python 05_native_text.py --tag native2 --datasets jigsaw data_sci_salary us_accidents wine women_clothing babies_prices book_readability montgomery scimago rotten_tomatoes vancouver video_games zomato --folds 0 1
# hybrid arm on all 19 text datasets (38 calls); add --dry-run first
python 05_native_text.py --tag native2 --datasets book_price fake_job kickstarter mercari michelin sentiment jigsaw data_sci_salary us_accidents wine women_clothing babies_prices book_readability montgomery scimago rotten_tomatoes vancouver video_games zomato --folds 0 1 --with-arm probe+pca4
```

Together they billed about 0.9 million tokens (64 calls at a mean of about 14,200). The embedding arms
(`02_run.py`) were run for the first repo and their results are committed in `results/runs_api.csv` and
`results/runs_breadth.csv`; see that repo for the commands.

## Files

- `README.md`, [`ROUTING_PREREG.md`](ROUTING_PREREG.md): this write-up and the preregistration (with the section of
  choices made after the runs).
- `09_routing.py`: routing rules, tests and figures; writes `results/routing_table.csv`, `routing_rules.csv`,
  `routing_stats.csv`, `routing_lodo_log.csv` and `figures/routing_regret.png`, `figures/routing_hybrid.png`.
- `05_native_text.py` (raw-string arm and hybrid arm, billed-token accounting), `06_native_compare.py`,
  `08_dataset_features.py` (dataset-level features for the stump).
- `data.py` (loader, row caps), `compress.py` (probe, PCA and the other compressors), `predictors.py` (TabPFN-4 API
  wrapper, metrics), `keys.py` (token lookup), `02_run.py`, `03_analyze.py`, `01_cost_probe.py`: the embedding-recipe code
  from the first repo.
- `04_examples.py`, `07_explainer.py`: the "what one number looks like" figures.
- `tests.py`: free leakage and sanity checks (a pure-noise target stays at AUC 0.5 for every arm; an in-sample probe
  reaches AUC 1.0 on train where the out-of-fold one does not), plus checks on a synthetic table that the
leave-one-dataset-out stump does not use the left-out dataset and that oracle regret is zero.
- `results/`: `runs_native.csv` (6 older native runs), `runs_native2.csv` (26 native + 38 hybrid calls with billed
  tokens), `runs_api.csv` and `runs_breadth.csv` (embedding arms), `dataset_features.csv`, `routing_*.csv`, `all_*.csv`,
  `native_vs_embeddings.csv`.
- `figures/`: `routing_regret.png`, `routing_hybrid.png`, `explain_*.png/.md`, `examples_sentiment.md`, and the
  first repo's budget curves and per-dataset plots.
- `00_setup.sh`, `requirements.txt`, `.gitignore`.
