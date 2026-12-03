# Credit Default Prediction with Gradient Boosting

A machine learning project using **307,511 Home Credit applicant records** to compare logistic regression, random forest, and LightGBM under class imbalance. The analysis tests missingness indicators and financial ratios, tunes LightGBM, and interprets the original baseline with SHAP.

**[Key findings](INSIGHTS.md)** · **[Executed notebook](notebooks/Gradient_boosting.ipynb)** · **[Saved results](outputs/gradient_boosting/)** · **[HTML output report](reports/Gradient_Boosting_Output.html)**

## Data and scope

Source: [Kaggle Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data). Approximately **8.07%** of labeled applicants have the positive payment-difficulty outcome, referred to here as default risk.

Only the main application tables are used. The final model has **124 predictors**: 120 original predictors, an employment-anomaly flag, and three financial ratios. Bureau and previous-loan history tables are outside the project's scope.

## Methodology

- Examined missing values, target imbalance, correlations, and feature distributions; flagged and replaced the employment-duration sentinel.
- Compared logistic regression, random forest, and LightGBM using identical stratified five-fold splits within the 246,008-row training subset. Learned preprocessing was fitted inside each CV training fold.
- Tested numeric missingness indicators and credit-to-income, annuity-to-income, and credit-to-goods-price ratios.
- Compared four LightGBM settings in a small manual search, selecting by mean ROC-AUC and reporting average precision (AP).
- Evaluated ROC/precision–recall curves, threshold trade-offs, gain importance, and SHAP contributions.

## Results

| Model / experiment | Mean CV ROC-AUC | Mean CV AP |
|---|---:|---:|
| Logistic regression | 0.7454 | 0.2205 |
| Logistic regression + missingness indicators | 0.7476 | 0.2253 |
| Random forest | 0.7397 | 0.2215 |
| Original LightGBM | 0.7550 | 0.2383 |
| LightGBM + financial ratios | 0.7566 | 0.2392 |
| **LightGBM + ratios + L2 regularization** | **0.7574** | **0.2407** |

The selected model achieved **0.7615 ROC-AUC** and **0.2512 AP** on the 61,503-row development-validation subset. Final settings were 300 rounds, 31 leaves, learning rate 0.05, and `reg_lambda=5.0`.

The final model was refitted on all labeled applicants and generated **48,744 test probabilities**. The repository includes the trained model bundle, submission CSV, per-fold scores, tuning and validation tables, threshold results, and metadata. No Kaggle leaderboard score has been recorded.

## Reproduce the analysis

The recorded environment is **Python 3.14.7 on Windows**. From the repository root:

```bash
python -m venv .venv
```

Activate with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux. Then:

```bash
python -m pip install -r requirements.txt
cd notebooks
python -m jupyterlab
```

Download `application_train.csv` and `application_test.csv` from Kaggle into `data/raw/`. Open `Gradient_boosting.ipynb` with this environment's kernel and run all 27 labeled code cells from a fresh kernel. The notebook has no annotation-only cells. A full run includes multiple CV fits and can take substantial time.

Outputs are written to `outputs/gradient_boosting/`; the final cell overwrites existing generated files. The model bundle needs the feature-engineering functions from Cells 23 and 26 and its saved category mappings to process raw inputs. Only load trusted model bundles.

`requirements.txt` lists direct dependencies. `environment-freeze.txt` records the wider Windows environment, including unused packages; it is not a cross-platform lockfile. `scripts/export_environment.py` can refresh these records. Raw data and virtual environments are excluded. Download the HTML report and open it locally to view saved tables and plots without Python.

## Limitations

CV scores were used for selection, and the validation subset was inspected repeatedly, including for initial early stopping. Results are **development estimates**, not an untouched test or nested-CV evaluation. Initial exploratory category encoding preceded the split; later CV experiments learned mappings within folds. No probability calibration or cost-based lending policy was established.

The published outputs were preserved from the author's run; repository preparation did not retrain models or test installation on other platforms. See [publication notes](reports/PUBLICATION_NOTES.md) for artifact provenance and [key findings](INSIGHTS.md) for interpretation.
