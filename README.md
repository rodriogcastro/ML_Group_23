# ML_Group_23

**Everything & Then Some: Predicting Customer Repeat Purchases with ML**

This repository hosts the Machine Learning course project of Group 23
Mariana Silva (20260582), Afonso Domingos (20260679),
Inês Lima (20260520) and Rodrigo Castro (20260519).

We predict `repeat_purchase_90d`, which says whether a customer buys again
within 90 days of a purchase. The work moves from exploratory analysis to
preprocessing, feature selection and the comparison of several algorithms.

## Repository 

| Folder | Content |
|---|---|
| [notebooks/](notebooks/) | Project notebooks|
| [notebooks/functions/](notebooks/functions/) | Shared Python Functions used in the notebooks |
| [notebooks/images/](notebooks/images/) | Header |
| [data/](data/) | Original datasets and the files created by the notebooks |
| [results/](results/) | Model comparison table and the fitted final model |
| [submissions/](submissions/) | Prediction files for the test set |

### Notebooks

| Notebook | Content |
|---|---|
| `00_Project_Overview.ipynb` |  |
| `01_Data_Exploration.ipynb` | Dataset overview, descriptive statistics, data quality checks and the cleaning log |
| `02_Data_Preprocessing.ipynb` | Applies the cleaning decisions, joins the clients table, splits the data in time, compares preprocessing options and engineered features, and exports clean data |
| `03_Feature_Selection .ipynb` | Filters, L1 and other selectors compared in time-based folds, and the final feature set |
| `04_Modelling.ipynb` | Eleven algorithms against a baseline, nested cross-validation, threshold choice, final model and submission |
| `05_Open_Ended.ipynb` | |

### Shared Functions

| Module | Task |
|---|---|
| `palette.py` | Plot colours and style used across Notebooks 01–04 |
| `recipe.py` | Preprocessing recipe (imputation, encoding, scaling) built as a scikit-learn step |
| `preprocessing.py` | Loads a logged recipe and fits it inside each training fold |
| `validation.py` | Time-based folds (`TemporalFolds`) and purchase dates for cross-validation |
| `selection.py` | Feature selection steps of Notebook 3, reused by Notebook 4 |

### Data

| Path | Content |
|---|---|
| `data/train.csv`, `data/test.csv` | Original training and test sets |
| `data/clientes.csv` | Clients table joined in Notebook 2 |
| `data/sample_submission.csv` | Submission format |
| `data/clean/` | Clean train, validation and test sets exported by Notebook 2 (not yet imputed, encoded or scaled) |
| `data/feature_selected/` | Comparison tables and the chosen selection from Notebook 3 |
| `data/processed/` | Encoded and scaled versions of the sets |


## Results

[results/results.csv](results/results.csv) records, for each algorithm, the
best hyperparameters, the nested ROC-AUC and F1 (mean, standard deviation and
per fold), the fitting time and a short conclusion. The final model, a
Multilayer Perceptron, is saved with its decision threshold in
[results/mlp_model.joblib](results/mlp_model.joblib), and its predictions for
the test set are in
[submissions/submission_final.csv](submissions/submission_final.csv).