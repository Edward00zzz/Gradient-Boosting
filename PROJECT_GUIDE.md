# Project guide: credit default prediction

This guide accompanies [Gradient_boosting.ipynb](notebooks/Gradient_boosting.ipynb). The notebook contains only the 27 substantive code cells, labeled `Cell 01` through `Cell 27`. Refer to those labels rather than Jupyter's execution counters, which reflect the original run and contain gaps. Explanations and conclusions are collected here so the notebook remains focused on code and results.

For a quick overview, see the [README](README.md). For saved tables and plots without Python, download the [HTML output report](reports/Gradient_Boosting_Output.html) and open it in a browser. Artifact provenance and verification limits are in [publication notes](reports/PUBLICATION_NOTES.md).

## Before running

Install the recorded direct dependencies using `requirements.txt`, obtain the two main application CSVs from Kaggle, and place them in `data/raw/`. Launch JupyterLab from `notebooks/` and run from a fresh kernel in order. The notebook expects its working directory to be `notebooks/`.

The positive class is the competition's payment-difficulty outcome. The original plots use “defaulted” and “repaid” as shorthand; a negative label should not be interpreted as a guarantee of full repayment. This is a model-development study, not a lending decision system.

## After Cell 01 — Imports and plotting settings

Loads the tabular, numerical, and plotting libraries and sets consistent chart styling. No data is fitted here. Installation is handled outside the analysis notebook; the environment-export utility is in `scripts/export_environment.py`.

## After Cell 02 — Load application data

Reads `application_train.csv` and inspects its shape, sample rows, and types. The table has 307,511 applicants and 122 columns. Two columns are the target and applicant ID, leaving 120 original predictors. Calling `.copy()` after reading consolidates the frame before later column additions.

## After Cell 03 — Target imbalance

The positive class makes up approximately 8.07% of applicants. A classifier predicting the negative class for everyone would have high ordinary accuracy but identify no positives. This motivates ROC-AUC and precision–recall evaluation rather than relying on accuracy.

The class-count chart describes the target distribution, not feature-distribution skewness. The approximately 8% positive rate also supplies the random-ranking reference level in precision–recall plots.

## After Cell 04 — Missing-value analysis

Counts missing values and ranks columns by missing percentage. Missingness is substantial in some features, so handling it is part of the modeling design. Missing values need not be uninformative: the fact that a value is unavailable can itself be predictive, which is tested later with indicators.

This exploratory table uses the full labeled data. Learned imputation values in the later CV pipelines are nevertheless fitted separately within each training fold.

## After Cell 05 — Categorical feature inspection

Identifies text columns and inspects examples and category counts. Categorical codes should not be treated as a meaningful economic ordering. Logistic regression and random forest later receive one-hot encodings; LightGBM is told which features are categorical.

## After Cell 06 — Correlation analysis

The heatmap summarizes pairwise linear associations for selected numeric variables. Correlation is not causation and does not capture every relationship a nonlinear model can use. The color limits are restricted, so the numeric annotations are more informative than color alone for large correlations.

This plot precedes employment-sentinel cleaning. The artificial `365243` value can affect correlations involving `DAYS_EMPLOYED`; do not interpret that raw employment correlation as a clean economic relationship.

## After Cell 07 — Feature distributions

Income and credit amount have right-skewed distributions. The age histogram alone does not establish a normal distribution. Negative birth-day offsets are divided by -365 to obtain approximate age in years.

The income plot restricts the visible x-axis; it does not remove or clip observations in the data used for training. Target-class imbalance and predictor skewness are different concepts. These plots do not establish that either a linear model or a tree model must perform better; that is tested empirically.

## After Cell 08 — Employment anomaly treatment

Creates `DAYS_EMPLOYED_ANOM` from the sentinel `365243`, then replaces the sentinel with `NaN` in `DAYS_EMPLOYED`. The flag preserves information about the anomalous entry while preventing a nonsensical duration from acting as an ordinary numeric value. The feature count becomes 121.

Order matters: create the flag before replacement. Rerunning only this cell after replacement would overwrite true flags with false values. Start from fresh data for a full run.

## After Cell 09 — Initial category encoding

Fills missing text with `Missing` and label-encodes categories for the initial exploratory models. These integer assignments are labels, not continuous measurements. One-hot encoding is subsequently used for the comparison models.

This initial encoding occurs before the split. It does not use target labels, but it does expose the full category vocabulary. Later CV experiments reload raw category labels and learn their mappings using only each training fold. The initial encoder is not the preprocessing object used for final test prediction.

## After Cell 10 — Stratified development split

Splits applicants into 246,008 training rows and 61,503 validation rows using seed 42. Stratification approximately preserves the positive rate. Applicant IDs and `TARGET` are excluded from the predictor matrix.

Indices are retained so the same applicants can later be selected from freshly loaded raw data. This validation subset is inspected repeatedly during the project, so it is a development set rather than a final untouched test set.

## After Cell 11 — LightGBM baseline with early stopping

Fits a binary gradient-boosted tree model with learning rate 0.05, up to 1,000 rounds, and 31 leaves per tree. Validation AUC controls early stopping with a patience of 50 rounds. In the saved run, the best iteration is 270 and validation AUC is approximately 0.7598.

Boosting adds trees sequentially to improve the current model. Early stopping chooses model complexity using validation feedback. Because those labels influence the stopping point, this score is a development result. The `eval_X` and `eval_y` arguments require the recorded LightGBM 4.7.0 API or a compatible version.

## After Cell 12 — ROC and precision–recall evaluation

ROC plots true-positive rate (recall) against false-positive rate as the threshold varies. ROC-AUC is the probability that a randomly drawn positive receives a higher score than a randomly drawn negative, with half credit for ties. AUC of 0.7598 is a ranking summary, not classification accuracy.

Precision–recall plots precision against recall. AP weights precision by increments in recall; it is not the precision achieved at one chosen threshold. The baseline AP is approximately 0.2497 versus a positive rate of 0.0807. Higher precision at a given recall means fewer nondefaults are mixed into that flagged set. Neither metric alone establishes probability calibration.

## After Cell 13 — Threshold trade-offs

Converts probabilities to flags at thresholds 0.50 and 0.10 and displays confusion matrices. Rows represent actual classes; columns represent predicted classes.

| Baseline threshold | True positives | False positives | Precision | Recall |
|---|---:|---:|---:|---:|
| 0.50 | 94 | 70 | 0.5732 | 0.0189 |
| 0.10 | 2,943 | 12,358 | 0.1923 | 0.5927 |

Lowering the threshold recovers far more positives but increases false alarms. Neither threshold is optimized for lending costs or operational capacity. This table adds a decision-point interpretation to the threshold-independent ranking metrics.

## After Cell 14 — Preprocessing for comparison models

Fits median imputation and standardization on training numeric features, and categorical imputation plus one-hot encoding on training categories. Validation data is transformed using those fitted objects. The resulting matrices have 251 columns.

Standardization changes feature units; it does not make distributions normal. One-hot encoding prevents category codes from implying a linear order. Scaling matters for regularized logistic regression and its numerical optimization; it is unnecessary for random forest, which reuses the shared representation here.

## After Cell 15 — Logistic regression baseline

Fits regularized logistic regression using `lbfgs`, `C=1.0`, and a maximum of 1,000 iterations. It models a linear combination of transformed features on the log-odds scale, then maps that score to a probability.

Validation ROC-AUC is 0.7491 and AP is 0.2308. The model converged in 84 iterations in the saved run. LightGBM scores higher, but logistic regression is a competitive simpler baseline. Results apply to these particular feature representations and settings.

## After Cell 16 — Random forest baseline

Fits 200 trees with maximum depth 16 and minimum leaf size 20. Random forest averages trees trained using bootstrap sampling and random feature subsets; unlike boosting, trees do not sequentially correct the previous ensemble.

Validation AUC is 0.7434 and AP is 0.2287, below both earlier models. This is a constrained forest configuration, not evidence that random forests universally underperform logistic regression. The model families did not receive equal exhaustive tuning budgets.

## After Cell 17 — Missingness-indicator experiment

Adds numeric missingness indicators to the logistic regression preprocessing while preserving the model settings. The transformed feature count rises from 251 to 313. Each added indicator records whether an input was missing before imputation; the numeric pipeline also scales these indicators.

Validation AUC increases to 0.7506 and AP to 0.2360. This motivates testing whether the improvement persists across folds. Existing categorical missing values and the employment-anomaly flag already convey some missingness information, so this is an experiment on the whole indicator recipe rather than proof that each added column is useful independently.

## After Cell 18 — Paired logistic regression cross-validation

Reloads raw data and selects only the original training applicants. Five shuffled stratified splits are shared by both logistic configurations and all subsequent model comparisons. Imputation, scaling, and one-hot encoding are learned separately inside each fold's pipeline.

| Logistic configuration | Mean AUC | Mean AP |
|---|---:|---:|
| Original | 0.7454 | 0.2205 |
| Missingness indicators | 0.7476 | 0.2253 |

Both metrics improve in all five folds. This supports the usefulness of explicit missingness information for this model. Fold standard deviations describe score variability; they are not confidence intervals, and overlapping training sets prevent treating the folds as independent experiments.

## After Cell 19 — Random forest cross-validation

Evaluates the same forest recipe using the shared folds and fold-fitted preprocessing. Mean AUC is 0.7397 and mean AP is 0.2215. AUC trails the original logistic model; AP is slightly higher on average but mixed across folds. The indicator-enhanced logistic model scores higher on both means.

Cross-validation runs sequentially while the forest parallelizes tree fitting internally. The printed completion and elapsed-time messages are progress information, not model warnings.

## After Cell 20 — LightGBM cross-validation

Fits a fresh 300-round model in each fold. The explicit loop constructs categorical vocabularies from training rows and applies them to validation rows; unseen categories become missing. `.iloc` uses the positional indices returned by the splitter.

No outer validation fold controls early stopping in this experiment. The explicit loop is for custom preprocessing and visibility, not a mathematical requirement of gradient boosting. Mean AUC is 0.7550 and AP is 0.2383, the best of the model-family recipes tested.

Fixed settings and feature choices were informed by development work, so these remain development CV estimates. A fully nested procedure would select settings inside each outer training fold, which was outside this project's shortened scope.

## After Cell 21 — Gain and split importance

Explains the original fitted baseline model, not the later full-data submission model. Gain sums training-objective improvement attributed to splits on a feature; split count records how often it was used. The three `EXT_SOURCE` features account for approximately 51.74% of total gain.

`ORGANIZATION_TYPE` is used frequently, but its total gain is below that of `EXT_SOURCE_2` or `EXT_SOURCE_3`. Gain share is not a share of AUC or defaults explained. Importance does not establish causal effects or the direction of a feature's relationship with risk, and correlated features can share or substitute information.

## After Cell 22 — SHAP explanations

Samples 1,000 validation applicants and obtains contributions directly from the original LightGBM booster. The last returned column is the baseline; the remaining columns are feature contributions. Baseline plus signed contributions reconstructs the raw score, with a saved maximum error of about 7.99e-15.

The raw score is in log-odds units; probability is `1 / (1 + exp(-score))`. A positive SHAP value raises the score relative to the baseline, and a negative value lowers it. Mean absolute SHAP ranks average contribution magnitude without cancellation.

In the beeswarm, horizontal position is contribution, while color describes the input value. Higher external-source values generally contribute toward lower predicted risk. Color on integer-encoded categories is not an ordered economic interpretation. Negative day counts also require care: values closer to zero represent shorter durations or younger ages. The final grouped row sums the signed contributions of the remaining features for each applicant.

## After Cell 23 — Financial-ratio experiment

Adds credit-to-income, annuity-to-income, and credit-to-goods-price, increasing the predictor count from 121 to 124. Nonpositive denominators and infinite outputs become missing. Each calculation uses only that row's inputs, so the ratios can be computed before fold splitting without learning cross-row statistics.

The same 300-round settings and folds isolate the effect of adding all three ratios together. Mean AUC improves from 0.7550 to 0.7566, with improvement in every fold. Mean AP rises from 0.2383 to 0.2392, but declines in two folds.

Ratios offer a representation that may be easier for trees to split on; they do not add new source information. The experiment does not determine which ratio drives the benefit. Annuity-to-income is a numerical ratio, not automatically a period-matched debt-service share.

## After Cell 24 — Small hyperparameter search

Reuses the ratio baseline and trains three alternatives on the same five folds: 15 leaves, 500 rounds, or L2 regularization of 5.0. This requires 15 additional fits. Mean AUC selects the winner; AP is secondary. The comparison uses unrounded scores, even though the display is rounded.

L2 regularization wins with mean AUC 0.7574 and AP 0.2407 and improves both metrics in every fold relative to the ratio baseline. Smaller trees help slightly; more rounds reduce average performance. These results support restraint in tree outputs and complexity under the tested settings. They do not establish that more rounds always hurt or that the selected settings are globally optimal.

`selected_lgb_template` stores an unfitted configuration. It is not the last fold's fitted model. The best CV score is subject to selection optimism because it helped choose that configuration.

## After Cell 25 — Development-validation evaluation

Refits the selected configuration on all 246,008 training-subset applicants. Validation features are reconstructed from raw labels to match the CV preprocessing, and categories are defined using training data. The earlier integer-encoded validation frame is not substituted for this raw-category representation.

| Model | Validation AUC | Validation AP |
|---|---:|---:|
| Original baseline | 0.7598 | 0.2497 |
| Selected model with ratios | 0.7615 | 0.2512 |

The curves nearly overlap because gains are modest. At threshold 0.50, the selected model identifies 121 positives with 81 false positives, giving 59.90% precision but only 2.44% recall. At 0.10, it identifies 2,940 positives with 12,322 false positives, giving 19.26% precision and 59.21% recall.

This is an overall workflow comparison: features, stopping strategy, category handling, and regularization differ from the initial baseline. Better AUC/AP does not imply better performance at every threshold. This previously inspected subset is explicitly development validation, not an untouched final test.

## After Cell 26 — Full-data fit and test predictions

Loads fresh main application files and applies the same feature formulas. It selects the 124 predictors in the saved order, excluding target and ID. Category levels are learned from all labeled applicants and applied to test data.

The selected model is fitted afresh on all 307,511 labeled rows and predicts positive-class probabilities for 48,744 test rows. The saved run finds no nonmissing test categories absent from training. Submission probabilities are continuous; the exploratory 0.10 and 0.50 thresholds are not applied.

Mean predicted probability is approximately 8.00%, with a median of 5.19% and range of roughly 0.39% to 71.93%. Similarity to training prevalence is a sanity check, not proof of calibration or the unknown test positive rate. Earlier validation metrics evaluate the earlier training-subset model; once those rows enter the final fit, they cannot independently evaluate this model.

## After Cell 27 — Validate and save artifacts

Checks column names, row counts, unique IDs, ID order against the loaded test file, finite probabilities, and the [0, 1] range. CSV output omits pandas' row index. The model bundle stores the estimator, feature order, category mappings, and preprocessing metadata; executable feature functions remain in Cells 23 and 26.

Saves individual fold results, tuning summaries, development metrics, threshold counts, model metadata, and submission predictions. A CSV read-back check verifies persistence, and a reloaded model is compared on 100 prepared test rows. The author’s saved run reports all checks passed.

Saving succeeds locally; it does not submit anything to Kaggle. No test labels or leaderboard score are available here. The saved files can be overwritten by a new run, so keep the committed version if comparing future experiments.

## Project conclusions

Among the tested recipes, LightGBM ranked applicants best. Explicit missingness indicators strengthened logistic regression, and financial ratios plus L2 regularization gave modest incremental gains for LightGBM. External-source features dominated the original baseline's gain and SHAP explanations.

The central contribution is the controlled sequence of comparisons and clear metric interpretation, rather than a claim of a state-of-the-art leaderboard model. Bureau histories, nested evaluation, probability calibration, temporal robustness, and cost-based decision design remain possible extensions. No additional experiments are required to reproduce the scope documented here.
