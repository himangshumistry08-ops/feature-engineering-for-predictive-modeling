"""
Feature Engineering and Evaluation Pipeline
Author: Student Internship Program
Week 6 - Module 2 Assignment
"""

import os
import sys
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer, PolynomialFeatures, StandardScaler

DATA_PATH = os.path.join("data", "housing_data.csv")
TARGET_COL = "MedHouseVal"


def load_dataset(file_path: str) -> pd.DataFrame:
    """Loads CSV dataset from disk."""
    if not os.path.exists(file_path):
        print(f"Error: Dataset not found at {file_path}")
        print("Please run `python download_data.py` first.")
        sys.exit(1)
    return pd.read_csv(file_path)


def create_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies feature engineering techniques:
    1. Domain-specific ratios & interaction terms
    2. Binning continuous variables
    3. Polynomial features on key predictors
    """
    df_fe = df.copy()

    # 1. Interaction Terms & Domain-Specific Ratios
    df_fe["Rooms_Per_Household"] = df_fe["AveRooms"] / (df_fe["AveOccup"] + 1e-5)
    df_fe["Bedrooms_Per_Room"] = df_fe["AveBedrms"] / (df_fe["AveRooms"] + 1e-5)
    df_fe["Population_Per_Household"] = df_fe["Population"] / (df_fe["AveOccup"] + 1e-5)
    df_fe["Location_Interaction"] = df_fe["Latitude"] * df_fe["Longitude"]

    # 2. Binning Continuous Features (House Age & Income Bins)
    kbins_age = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
    df_fe["HouseAge_Binned"] = kbins_age.fit_transform(df_fe[["HouseAge"]])

    kbins_inc = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
    df_fe["MedInc_Binned"] = kbins_inc.fit_transform(df_fe[["MedInc"]])

    # 3. Polynomial Features on Selected Key Numeric Predictors
    poly_cols = ["MedInc", "AveRooms"]
    poly = PolynomialFeatures(degree=2, include_bias=False)
    poly_feats = poly.fit_transform(df_fe[poly_cols])
    poly_feature_names = poly.get_feature_names_out(poly_cols)

    poly_df = pd.DataFrame(
        poly_feats, columns=poly_feature_names, index=df_fe.index
    )
    
    # Drop original poly_cols to prevent duplication before merging
    poly_df = poly_df.drop(columns=poly_cols)
    df_fe = pd.concat([df_fe, poly_df], axis=1)

    return df_fe


def preprocess_and_split(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Splits dataset into train/test sets and standardizes features."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_model(
    model_obj: object,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, float]:
    """Fits model and returns evaluation metrics."""
    model_obj.fit(X_train, y_train)
    preds = model_obj.predict(X_test)
    mse = mean_squared_error(y_test, preds)

    return {
        "R2 Score": round(r2_score(y_test, preds), 4),
        "MSE": round(mse, 4),
        "RMSE": round(np.sqrt(mse), 4),
        "MAE": round(mean_absolute_error(y_test, preds), 4),
    }


def compare_feature_engineering_impact(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Evaluates Baseline vs Engineered dataset performance across multiple algorithms."""
    df_engineered = create_engineered_features(df_raw)

    X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = preprocess_and_split(df_raw)
    X_tr_fe, X_te_fe, y_tr_fe, y_te_fe = preprocess_and_split(df_engineered)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42
        ),
    }

    comparison_results = []

    for name, model in models.items():
        res_raw = evaluate_model(model, X_tr_raw, X_te_raw, y_tr_raw, y_te_raw)
        res_fe = evaluate_model(model, X_tr_fe, X_te_fe, y_tr_fe, y_te_fe)

        r2_diff = ((res_fe["R2 Score"] - res_raw["R2 Score"]) / res_raw["R2 Score"]) * 100
        rmse_diff = ((res_raw["RMSE"] - res_fe["RMSE"]) / res_raw["RMSE"]) * 100

        comparison_results.append(
            {
                "Model": name,
                "Raw R2": res_raw["R2 Score"],
                "Engineered R2": res_fe["R2 Score"],
                "R2 Diff (%)": f"{r2_diff:+.2f}%",
                "Raw RMSE": res_raw["RMSE"],
                "Engineered RMSE": res_fe["RMSE"],
                "RMSE Impr. (%)": f"{rmse_diff:+.2f}%",
            }
        )

    return pd.DataFrame(comparison_results)


if __name__ == "__main__":
    print("[INFO] Loading dataset...")
    df_raw = load_dataset(DATA_PATH)
    
    print("[INFO] Applying feature engineering & evaluating impact...")
    summary_df = compare_feature_engineering_impact(df_raw)

    print("\n==========================================================================")
    print("         IMPACT OF FEATURE ENGINEERING ON MODEL PERFORMANCE               ")
    print("==========================================================================")
    print(summary_df.to_string(index=False))
    print("==========================================================================")