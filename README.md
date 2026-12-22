# ML_Group_23

**Everything & Then Some: Predicting Customer Repeat Purchases with ML**

This repository hosts the Machine Learning course project of Group 23:
Mariana Silva (20260582), Afonso Domingos (20260679),
Inês Lima (20260520) and Rodrigo Castro (20260519).

**GitHub:** https://github.com/rodriogcastro/ML_Group_23

We predict `repeat_purchase_90d`, which says whether a customer buys again
within 90 days of a purchase. The work moves from exploratory analysis to
preprocessing, feature selection, the comparison of eleven algorithms, the
final model and an open-ended analysis of how the company could use it.

## Repository

| Folder | Content |
|---|---|
| [notebooks/](notebooks/) | Project notebooks |
| [notebooks/functions/](notebooks/functions/) | Shared Python functions used in the notebooks |
| [notebooks/images/](notebooks/images/) | Header image |
| [data/](data/) | Original datasets and the files created by the notebooks |
| [logs/](logs/) | Cleaning decisions of Notebook 1, applied in Notebook 2 |
| [results/](results/) | Model comparison table and the saved models |
| [submissions/](submissions/) | Prediction files for the test set |

## Notebooks

Run them in order, from 1 to 6: each one reads files written by the previous ones.

| Notebook | Content |
|---|---|
| [00_Project_Overview.ipynb](notebooks/00_Project_Overview.ipynb) | Group contributions, abstract, business needs, overall process and model assessment approach |
| [01_Data_Exploration.ipynb](notebooks/01_Data_Exploration.ipynb) | Dataset overview, descriptive statistics, data quality checks, relation of the features with the target and the cleaning log |
| [02_Data_Preprocessing.ipynb](notebooks/02_Data_Preprocessing.ipynb) | Applies the cleaning decisions, joins the clients table, splits the data in time, compares preprocessing options and engineered features, and exports the clean data |
| [03_Feature_Selection.ipynb](notebooks/03_Feature_Selection.ipynb) | Filters, L1 and other selectors compared in time-based folds, and the final selection pipeline |
| [04_Modelling.ipynb](notebooks/04_Modelling.ipynb) | Eleven algorithms against a baseline, tuned and compared with nested cross-validation |
| [05_Model_Selection_and_Deployment.ipynb](notebooks/05_Model_Selection_and_Deployment.ipynb) | Choice of the final model and its cut-off, assessment on the validation set and predictions for the test set |
| [06_Open_Ended.ipynb](notebooks/06_Open_Ended.ipynb) | Calibration of the probabilities, decision rule and error analysis of the chosen model |

## Shared Functions

| Module | Task |
|---|---|
| [project_helpers.py](notebooks/functions/project_helpers.py) | Plot colours and style, short plot labels, and the cleaning log (`CleaningLog`, `apply_log`) |
| [recipe.py](notebooks/functions/recipe.py) | Preprocessing recipe (imputation, encoding, scaling) and the chosen engineered features |
| [preprocessing.py](notebooks/functions/preprocessing.py) | Fits the preprocessing inside each training fold and caches it during the searches |
| [validation.py](notebooks/functions/validation.py) | Time-based folds (`TemporalFolds`) and purchase dates for cross-validation |
| [selection.py](notebooks/functions/selection.py) | Feature selection pipeline chosen in Notebook 3, reused by Notebooks 4, 5 and 6 |