# Credit Default Prediction with Gradient Boosting

A machine learning study of credit-risk prediction using the **Home Credit Default Risk** application dataset. The project compares logistic regression, random forest, and LightGBM; tests missingness indicators and financial ratios; and interprets model predictions with SHAP.

The selected LightGBM configuration achieved **0.7574 mean five-fold development ROC-AUC** and **0.7615 ROC-AUC on a previously inspected validation subset**. A final model was refitted on all labeled applicants to generate 48,744 submission probabilities.

**Explore:** [Executed notebook](notebooks/Gradient_boosting.ipynb) · [Cell-by-cell project guide](PROJECT_GUIDE.md) · [HTML results export](reports/Gradient_Boosting_Output.html) · [Saved results and model](outputs/gradient_boosting)

The notebook contains 27 labeled, executable code cells and no annotation-only cells. Download the HTML export and open it in a browser to view all saved tables and plots without installing Python. No Kaggle leaderboard score has been recorded.

## Data and scope

Source: [Kaggle — Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data).

- **307,511 labeled applicants** and **48,744 unlabeled test applicants**.
- Approximately **8.07% positive-class prevalence**.
- The original training table contains **122 columns**, including the target and applicant ID: **120 original predictors**.
- An employment-anomaly indicator increases the feature count to 121; three financial ratios bring the selected LightGBM input to **124 features**.
- Only the main application tables are used. Separate bureau, previous-application, and repayment-history tables are not joined.

The positive target represents the competition's payment-difficulty outcome. “Default prediction” is used as shorthand; the target should not be interpreted as a verified measure of complete loan nonrepayment.

## Methodology

### Data preparation and exploratory analysis

Examined target imbalance, missing values, categorical variables, correlations, and feature distributions. Flagged the `DAYS_EMPLOYED = 365243` sentinel before replacing it with a missing value.

Logistic regression and random forest used numeric median imputation and categorical one-hot encoding. The shared preprocessing also standardized numeric inputs, which is useful for logistic regression but unnecessary for random forest. A separate logistic regression experiment added numeric missingness indicators.

For the cross-validation experiments, learned imputation, scaling, encoding, and LightGBM category mappings were fitted using each training fold. LightGBM handled numeric missing values directly and used native categorical features.

### Evaluation design

An initial stratified 80/20 split produced **246,008 training applicants** and **61,503 validation applicants**. Model comparisons and tuning used the same five stratified folds within the training subset.

**ROC-AUC** was the primary selection metric; **average precision (AP)** summarized precision–recall performance under class imbalance. Threshold analysis examined precision, recall, false positives, and the proportion of applicants flagged.

The initial LightGBM baseline used validation-based early stopping. Subsequent controlled CV experiments used a fixed 300 boosting rounds, with a 500-round configuration evaluated during tuning.

### Feature engineering and tuning

Three row-wise financial ratios were added:

| Feature | Definition |
|---|---|
| Credit-to-income | `AMT_CREDIT / AMT_INCOME_TOTAL` |
| Annuity-to-income | `AMT_ANNUITY / AMT_INCOME_TOTAL` |
| Credit-to-goods-price | `AMT_CREDIT / AMT_GOODS_PRICE` |

Nonpositive denominators and infinite ratios were treated as missing. These features provide alternative representations of existing inputs; they do not introduce new data. Annuity-to-income should not be interpreted as a period-specific repayment burden without confirming the underlying time units.

A small manual search compared the ratio baseline against smaller trees, additional boosting rounds, and L2 regularization. **XGBoost, CatBoost, Optuna, and nested CV were not used.**

## Results

### Five-fold development cross-validation

| Model / experiment | Mean ROC-AUC | Mean AP |
|---|---:|---:|
| Logistic regression | 0.7454 | 0.2205 |
| Logistic regression + missingness indicators | 0.7476 | 0.2253 |
| Random forest | 0.7397 | 0.2215 |
| LightGBM, original features, 300 rounds | 0.7550 | 0.2383 |
| LightGBM + financial ratios | 0.7566 | 0.2392 |
| **LightGBM + ratios + L2 regularization** | **0.7574** | **0.2407** |

Missingness indicators improved logistic regression AUC and AP in every fold. Financial ratios improved LightGBM AUC in every fold, although AP declined in two folds. Adding L2 regularization to the ratio model improved both metrics in all five folds.

### Small hyperparameter search

| Configuration | Mean ROC-AUC | Mean AP |
|---|---:|---:|
| **L2 regularization: `reg_lambda=5.0`** | **0.7574** | **0.2407** |
| Smaller trees: `num_leaves=15` | 0.7569 | 0.2399 |
| Ratio baseline | 0.7566 | 0.2392 |
| More trees: `n_estimators=500` | 0.7557 | 0.2389 |

Selected settings: **300 rounds, 31 leaves, learning rate 0.05, L2 regularization 5.0**, and random seed 42. These are the best settings among the tested configurations, not a claim of global optimality.

### Previously inspected development-validation subset

| Model | ROC-AUC | AP |
|---|---:|---:|
| Original LightGBM baseline | 0.7598 | 0.2497 |
| **Selected LightGBM + ratios** | **0.7615** | **0.2512** |

For the selected model:

| Threshold | True positives | False positives | Precision | Recall | Applicants flagged |
|---|---:|---:|---:|---:|---:|
| 0.50 | 121 | 81 | 59.90% | 2.44% | 0.33% |
| 0.10 | 2,940 | 12,322 | 19.26% | 59.21% | 24.82% |

The lower threshold identifies substantially more positive cases but also flags many more nondefaults. Neither threshold is presented as an optimal lending policy.

## Interpretation

Gain importance and SHAP were computed for the original fitted LightGBM baseline.

- The three `EXT_SOURCE` features accounted for approximately **51.74% of total split gain**.
- SHAP explanations for **1,000 validation applicants** showed that higher external-source scores generally contributed toward lower predicted risk.
- SHAP values were expressed in **log-odds units**, not probability points. The contributions reconstructed model raw scores to numerical precision.
- Encoded category values require their label mappings for interpretation; higher category codes do not imply an ordered economic relationship.

These findings explain model behavior, not causal effects.

## Final fit and generated artifacts

The selected configuration was refitted on all **307,511 labeled applicants**, producing probabilities for all **48,744 test applicants**. Checks confirmed ID alignment, finite probabilities in [0, 1], CSV round-trip consistency, and agreement between saved and reloaded model predictions.

The following artifacts are included under [`outputs/gradient_boosting/`](outputs/gradient_boosting/):

| Artifact | Contents |
|---|---|
| `submission.csv` | Test applicant IDs and positive-class probabilities |
| `model_bundle.joblib` | Fitted model, feature order, category mappings, and preprocessing metadata |
| `cv_fold_results.csv` | Individual fold scores |
| `tuning_summary.csv` | Hyperparameter-search summary |
| `development_validation.csv` | Baseline and selected validation metrics |
| `threshold_results.csv` | Selected-model threshold analysis |
| `metadata.json` | Model settings, package versions, and evaluation scope |

The model bundle does not contain executable feature-engineering functions; the notebook is also needed to prepare raw inputs.

## Reproduction

The recorded execution environment is **Python 3.14.7 on Windows**. Direct dependencies are pinned in [requirements.txt](requirements.txt). The [full environment snapshot](environment-freeze.txt) also includes unused packages and Windows-specific dependencies; it is an environment record, not the recommended cross-platform installation list.

From the repository root, create an environment and install the direct requirements:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then install dependencies and start JupyterLab from the notebook directory:

```bash
python -m pip install -r requirements.txt
cd notebooks
python -m jupyterlab
```

Obtain `application_train.csv` and `application_test.csv` from Kaggle and place them under `data/raw/` at the repository root. Open `Gradient_boosting.ipynb` using this environment's kernel, then restart the kernel and run all cells in order. Execution includes multiple CV fits and can take substantial time. Re-running the employment-anomaly transformation alone on already-cleaned data would overwrite its original flags; use a fresh sequential run.

The notebook reads `../data/raw/` and writes `../outputs/gradient_boosting/` relative to its working directory. Cell 27 overwrites the generated files. The saved model requires the feature-engineering functions in Cells 23 and 26, the saved feature order, and training category mappings. Only load model bundles from sources you trust.

To intentionally refresh dependency records from the active environment, run `python scripts/export_environment.py` from the repository root. This utility is separate from the analysis notebook and overwrites the two dependency files.

Published code was checked for syntax and unchanged executable logic relative to the uploaded notebook. The 27-cell presentation retains saved outputs and original execution counters, with local output paths generalized. Publication did not rerun training or validate installation on other platforms. Original artifact metadata dates are retained; see [publication notes](reports/PUBLICATION_NOTES.md) for provenance.

Raw competition data and virtual environments are not included.

## Limitations and further work

- Cross-validation scores informed feature and hyperparameter selection. They are **development estimates**, not nested-CV estimates of the full selection procedure.
- The original validation subset was inspected repeatedly and used for early stopping during development. It is **not an untouched final test set**.
- The reported validation metrics describe the training-subset model, not an independent evaluation of the model refitted on all labeled applicants.
- Initial exploratory category encoding preceded the split; later CV experiments learned category mappings within training folds.
- Consistent fold improvements are descriptive evidence, not formal significance tests; training folds overlap.
- Probability calibration, temporal robustness, subgroup performance, and cost-based decision thresholds were not evaluated.
- Adding bureau or previous-loan histories remains future work. No leaderboard result or production-readiness claim is made.

## Conclusion

LightGBM performed best among the model families tested. Missingness indicators strengthened the logistic regression baseline, while financial ratios and L2 regularization provided modest additional gains for LightGBM. The project emphasizes controlled comparisons, interpretable diagnostics, and clear separation between development metrics and final submission predictions.

