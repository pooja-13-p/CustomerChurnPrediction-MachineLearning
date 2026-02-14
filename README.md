#  Telco Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?style=flat&logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen?style=flat)
![Notebooks](https://img.shields.io/badge/Notebooks-2-yellow?style=flat&logo=jupyter)

An end-to-end machine learning project to predict customer churn for a telecom company — covering exploratory data analysis, class imbalance handling, model training, and evaluation.

---

##  Problem Statement

Customer churn is one of the biggest challenges in the telecom industry. Acquiring a new customer costs **5–25× more** than retaining an existing one. This project builds a classification model that identifies customers likely to churn so the business can take proactive retention action.

---


##  Dataset

- **Source:** Kaggle - Telco Customer Churn Dataset
- **Records:** 7,043 customers
- **Features:** 21 (demographics, services subscribed, account info)
- **Target:** `Churn` — whether the customer left within the last month

---

##  Notebook 1 — Exploratory Data Analysis

**File:** `Churn_EDA_Portfolio.ipynb`

Key steps covered:
- Data loading, schema inspection and descriptive statistics
- Data cleaning — fixing `TotalCharges` dtype, handling 11 missing values
- Feature engineering — binning `tenure` into 12-month groups
- Univariate & bivariate analysis across all features
- Correlation analysis with heatmap

**Key Findings:**
| Factor | Impact on Churn |
|--------|----------------|
| Month-to-month contract | ⬆️ Highest churn risk |
| Electronic check payment | ⬆️ High churn |
| No Online Security / Tech Support | ⬆️ High churn |
| Fiber Optic internet | ⬆️ Higher than DSL |
| 2-year contract | ⬇️ Strong retention |
| Tenure > 5 years | ⬇️ Very loyal |
| Gender / Phone lines | ➡️ Negligible impact |

---

##  Notebook 2 — Model Building

**File:** `Churn_Model_Building_Portfolio.ipynb`

Key steps covered:
- Train/test split (80/20, stratified)
- Baseline Decision Tree on imbalanced data
- **SMOTEENN** resampling to fix class imbalance (73:27 → balanced)
- Decision Tree vs Random Forest comparison
- PCA dimensionality reduction experiment
- Model serialization with `pickle`

**Model Comparison:**
| Model | Accuracy | Recall (Churn) | F1 (Churn) |
|-------|----------|----------------|------------|
| Decision Tree (Baseline) | ~79% | Low | Low |
| Decision Tree + SMOTEENN | ~92% | Good | Good |
| **Random Forest + SMOTEENN** | **~93%** | **Best** | **Best** |
| RF + SMOTEENN + PCA | ~91% | Similar | Slightly lower |

✅ **Final Model: Random Forest + SMOTEENN**

---

## 🛠️ Tech Stack

| Library | Usage |
|---------|-------|
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualization |
| `scikit-learn` | ML models, PCA, evaluation |
| `imbalanced-learn` | SMOTEENN resampling |


---

##  Results

The final Random Forest model with SMOTEENN resampling achieved:
- **~93% Accuracy** on the balanced test set
- **High Recall** for churned customers — correctly identifying at-risk users
- Saved as `model.sav` for reuse without retraining

---
