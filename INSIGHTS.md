# Key findings

This project compares credit-risk models on the Home Credit application table and tests whether missingness information, financial ratios, and regularization improve predictive ranking.

## 1. LightGBM led the tested model configurations

The original LightGBM configuration achieved mean five-fold ROC-AUC of **0.7550**, compared with **0.7454** for logistic regression and **0.7397** for random forest. Logistic regression remained a competitive simpler baseline. Greater model complexity alone did not guarantee better performance: the constrained random forest trailed logistic regression in AUC.

These results compare specific preprocessing and model settings, not the best possible versions of each algorithm.

## 2. Missingness carried useful predictive information

Adding numeric missingness indicators increased logistic regression's mean AUC from **0.7454 to 0.7476** and average precision (AP) from **0.2205 to 0.2253**, improving both metrics in every fold. Median imputation alone discards whether a value was originally observed; indicators preserve that distinction.

This supports the usefulness of the indicator set as a whole. It does not establish why values were missing or whether every indicator helped independently.

## 3. Feature representation and regularization delivered modest gains

Three financial ratios increased LightGBM's mean AUC from **0.7550 to 0.7566**. Adding L2 regularization raised it to **0.7574**, with AP of **0.2407**. The regularized ratio model improved both metrics in every fold relative to the ratio baseline. Increasing boosting rounds from 300 to 500 instead reduced mean AUC.

The ratios introduce no new source data; they express relationships between existing amounts in a form trees can use directly. The experiment suggests that representation and restraint were more useful than additional boosting rounds under the settings tested.

## 4. External-source features dominated the original baseline

The three `EXT_SOURCE` variables accounted for **51.74% of total split gain**. SHAP analysis of 1,000 validation applicants showed that higher external-source values generally contributed toward lower predicted risk.

This measures the original baseline's use of those features, not their causal effects or their share of validation AUC. It also does not show how well the model would perform without them; that would require a separate experiment.

## 5. Better ranking did not remove the decision trade-off

The selected model achieved development-validation AUC of **0.7615** and AP of **0.2512**. At a 0.50 threshold, precision was **59.90%**, but recall was only **2.44%**. At 0.10, recall increased to **59.21%**, while precision fell to **19.26%** and roughly one quarter of applicants were flagged.

Ranking metrics do not determine an appropriate lending threshold. That choice requires error costs and operational constraints; neither threshold was optimized for a business objective.

## Limits of the evidence

CV scores informed model selection, and the validation subset was previously inspected. These are development estimates, not an independent final test. Fold consistency is descriptive rather than a formal significance test. Calibration, temporal robustness, and bureau or previous-loan history features were not evaluated. The final model generated test predictions, but no Kaggle leaderboard score has been recorded.
