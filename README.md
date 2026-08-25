# Predictive Modeling: Hyperparameter Tuning & Feature Engineering

This repository contains an end-to-end Machine Learning pipeline focused on optimizing predictive performance using hyperparameter tuning and feature engineering techniques.

---

## 📊 Experimental Results

### Hyperparameter Tuning Summary (`src/tune.py`)

Using `RandomizedSearchCV` with 5-fold cross-validation on a `GradientBoostingRegressor`, hyperparameter optimization yielded significant improvements across all key evaluation metrics compared to the default baseline model:

| Model Version | R² Score | MSE | RMSE | MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (Default)** | 0.7756 | 0.2940 | 0.5422 | 0.3717 |
| **Tuned (RandomSearchCV)** | **0.8381** | **0.2121** | **0.4606** | **0.3007** |
| **Improvement (%)** | **+8.06%** | **+27.86%** | **+15.05%** | **+19.10%** |

#### Key Takeaways:
* **Explanatory Power ($R^2$):** Increased by **+8.06%**, bringing variance explained up to **83.81%**.
* **Error Reduction:** Mean Squared Error (MSE) decreased significantly by **27.86%**, reducing large penalty errors.
* **Absolute Error (MAE):** Average prediction error dropped from **0.3717** down to **0.3007** (a **19.10%** overall improvement).

---

## 🛠 Project Structure

```text
.
├── data/
│   └── housing_data.csv          # Preprocessed dataset
├── src/
│   ├── download_data.py          # Data ingestion script
│   ├── feature_engineering.py    # Feature creation (ratios, interaction, binning)
│   └── tune.py                   # Hyperparameter search & evaluation pipeline
├── README.md                     # Project documentation & results
└── requirements.txt              # Environment dependencies