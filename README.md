# Heart Disease Prediction Using Machine Learning

**Live app:** [kushsharawat.github.io/heart-disease-prediction](https://kushsharawat.github.io/heart-disease-prediction/) – enter 13 clinical measurements and see the model's predicted risk and what drives it.

An end-to-end classification project that predicts whether a patient has heart disease from 13 clinical measurements. It uses the **UCI Heart Disease (Cleveland)** dataset: data checks, exploratory data analysis, a scikit-learn preprocessing pipeline, and a comparison of five models.

![ROC curves](images/roc_curves.png)

## Results (held-out test set, 20%)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.885** | 0.839 | **0.929** | **0.881** | **0.966** |
| Support Vector Machine | 0.885 | 0.839 | 0.929 | 0.881 | 0.964 |
| K-Nearest Neighbours | 0.885 | 0.862 | 0.893 | 0.877 | 0.953 |
| Random Forest | 0.869 | 0.812 | 0.929 | 0.867 | 0.944 |
| Decision Tree | 0.787 | 0.742 | 0.821 | 0.780 | 0.860 |

**Logistic Regression** gave the best ROC-AUC (0.97) and caught **93% of patients with heart disease** (recall). In a medical screening setting, missing a sick patient is the costliest mistake, so recall matters most.

## Workflow

1. **Data understanding:** 303 patients, 13 features, with the target converted to binary (0 = no disease, 1 = disease; about 46% positive)
2. **Data quality checks:** missing values (`ca`, `thal`), duplicates, unique values and data types
3. **Exploratory analysis:** distributions, box plots, disease rates by category, and a correlation matrix
4. **Preprocessing pipeline:** `ColumnTransformer` with median imputation and scaling for numeric features, and most-frequent imputation and one-hot encoding for categorical codes
5. **Modelling:** a stratified 80/20 split, then training Logistic Regression, Decision Tree, Random Forest, KNN and SVM
6. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices and ROC curves

<p>
  <img src="images/correlation_matrix.png" width="49%">
  <img src="images/confusion_matrix_logistic_regression.png" width="40%">
</p>

## Tech stack

Python · pandas · NumPy · Matplotlib · scikit-learn · Jupyter

## How to run

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_prediction.ipynb
```

The dataset is included in `data/`, so the notebook runs offline and gives reproducible results (`random_state=42`).

## Dataset

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X, licensed under CC BY 4.0.

## Live app

`docs/index.html` is a browser version of the final Logistic Regression model. The fitted scaler, imputer values, one-hot categories and coefficients are embedded in the page, so predictions run locally; they match scikit-learn's on all 61 test patients. It is served with GitHub Pages from the `docs/` folder.

## Limitations and next steps

- The dataset is small (303 patients), so the test-set scores have high variance. Repeated cross-validation would give more stable estimates.
- Hyperparameter tuning (`GridSearchCV`) and probability calibration
- Feature importance and SHAP explanations for clinical interpretability

*This is an educational project and not a medical diagnostic tool.*
