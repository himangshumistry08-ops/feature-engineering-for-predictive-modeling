import os
import sys
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = os.path.join("data", "housing_data.csv")
TARGET_COL = "MedHouseVal"


def load_and_preprocess_csv(
    file_path: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """Loads CSV dataset, separates target variable, performs 80/20 train-test split,

    and applies standard scaling.
    """
    if not os.path.exists(file_path):
        print(f"Error: Dataset not found at path '{file_path}'.")
        print("Please run `python download_data.py` first to generate the CSV.")
        sys.exit(1)

    df = pd.read_csv(file_path)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in CSV dataset.")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names


def get_models() -> Dict[str, object]:
    """Returns candidate regression models for baseline evaluation."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=12, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100, random_state=42
        ),
    }


def evaluate_models(
    models: Dict[str, object],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Fits models and records R2, MSE, RMSE, and MAE performance metrics."""
    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, predictions)

        results.append(
            {
                "Model": name,
                "R2 Score": round(r2, 4),
                "MSE": round(mse, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
            }
        )

    return pd.DataFrame(results).sort_values(by="R2 Score", ascending=False).reset_index(drop=True)


def print_summary(df_results: pd.DataFrame) -> None:
    """Prints evaluation summary and selection decision."""
    print("==================================================")
    print("      HOUSING DATA MODEL EVALUATION RESULTS       ")
    print("==================================================")
    print(df_results.to_string(index=False))
    print("==================================================")

    best_model = df_results.iloc[0]
    print("\n[BEST PERFORMING BASELINE MODEL]")
    print(f"Model Name : {best_model['Model']}")
    print(f"R2 Score   : {best_model['R2 Score']}")
    print(f"RMSE       : {best_model['RMSE']}")
    print(f"MAE        : {best_model['MAE']}")


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, features = load_and_preprocess_csv(DATA_PATH)
    candidate_models = get_models()
    evaluation_df = evaluate_models(candidate_models, X_train, X_test, y_train, y_test)
    print_summary(evaluation_df)