import os
import sys
import time
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join("data", "housing_data.csv")
TARGET_COL = "MedHouseVal"


def load_and_preprocess_csv(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Loads CSV dataset, performs train-test split, and applies standardization."""
    if not os.path.exists(file_path):
        print(f"Error: Dataset not found at path '{file_path}'.")
        print("Please run `python download_data.py` first.")
        sys.exit(1)

    df = pd.read_csv(file_path)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculates evaluation metrics for predictions."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2 Score": round(r2_score(y_true, y_pred), 4),
        "MSE": round(mse, 4),
        "RMSE": round(np.sqrt(mse), 4),
        "MAE": round(mean_absolute_error(y_true, y_pred), 4),
    }


def run_hyperparameter_tuning(
    X_train: np.ndarray, y_train: np.ndarray
) -> Tuple[object, Dict, float]:
    """Performs randomized hyperparameter search safely without process deadlocks."""
    base_model = GradientBoostingRegressor(random_state=42)

    param_distributions = {
        "n_estimators": [100, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [4, 6, 8],
        "subsample": [0.8, 1.0],
        "min_samples_split": [2, 5],
    }

    start_time = time.time()

    print("[INFO] Running RandomizedSearchCV (15 iterations, 5-Fold CV)...")
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_distributions,
        n_iter=15,
        cv=5,
        scoring="r2",
        random_state=42,
        n_jobs=1,  # Set to 1 to avoid Windows process freezing
        verbose=1,
    )

    search.fit(X_train, y_train)
    elapsed_time = round(time.time() - start_time, 2)

    return search.best_estimator_, search.best_params_, elapsed_time


def compare_performance(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    best_tuned_model: object,
) -> pd.DataFrame:
    """Evaluates baseline model versus tuned model side-by-side."""
    # Baseline Model (Default Parameters)
    baseline_model = GradientBoostingRegressor(random_state=42)
    baseline_model.fit(X_train, y_train)
    baseline_preds = baseline_model.predict(X_test)
    baseline_metrics = evaluate_predictions(y_test, baseline_preds)

    # Tuned Model
    tuned_preds = best_tuned_model.predict(X_test)
    tuned_metrics = evaluate_predictions(y_test, tuned_preds)

    # Percentage Improvement
    improvement = {}
    for metric in baseline_metrics:
        b_val = baseline_metrics[metric]
        t_val = tuned_metrics[metric]
        if metric == "R2 Score":
            diff = ((t_val - b_val) / b_val) * 100
        else:
            diff = ((b_val - t_val) / b_val) * 100
        improvement[metric] = f"{diff:+.2f}%"

    comparison_df = pd.DataFrame(
        [
            {"Model Version": "Baseline (Default)", **baseline_metrics},
            {"Model Version": "Tuned (RandomSearchCV)", **tuned_metrics},
            {"Model Version": "Improvement (%)", **improvement},
        ]
    )

    return comparison_df


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_preprocess_csv(DATA_PATH)

    print("\n--- STAGE 1: HYPERPARAMETER SEARCH ---")
    best_model, best_params, execution_time = run_hyperparameter_tuning(
        X_train, y_train
    )

    print(f"\n[SEARCH COMPLETED] Time Elapsed: {execution_time}s")
    print("\nBest Hyperparameters Found:")
    for param, val in best_params.items():
        print(f" - {param}: {val}")

    print("\n--- STAGE 2: PERFORMANCE EVALUATION & COMPARISON ---")
    results_df = compare_performance(X_train, X_test, y_train, y_test, best_model)

    print("\n==========================================================")
    print("      BASELINE VS TUNED MODEL EVALUATION SUMMARY         ")
    print("==========================================================")
    print(results_df.to_string(index=False))
    print("==========================================================")