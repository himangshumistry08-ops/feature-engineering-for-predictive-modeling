import os
from sklearn.datasets import fetch_california_housing


def save_dataset() -> None:
    """Fetches the California Housing dataset and saves it as a CSV file."""
    print("[INFO] Fetching California housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame

    # Ensure output directory exists
    os.makedirs("data", exist_ok=True)

    file_path = os.path.join("data", "housing_data.csv")
    df.to_csv(file_path, index=False)
    print(
        f"[SUCCESS] Dataset saved to '{file_path}' ({df.shape[0]} rows, {df.shape[1]} columns)."
    )


if __name__ == "__main__":
    save_dataset()