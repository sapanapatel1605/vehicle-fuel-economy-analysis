"""
Vehicle Fuel‑Economy Analysis & Prediction
-----------------------------------------

This script loads a CSV dataset of vehicle specifications and fuel‑economy
measurements, performs simple exploratory data analysis and trains a Random
Forest regression model to predict miles‑per‑gallon (MPG).  It prints
summary statistics, plots selected relationships and reports model
performance metrics and feature importances.

Usage:

    python analysis_model.py --data path/to/your_dataset.csv

The input CSV should include a column called ``mpg`` (target variable) and
additional numerical and categorical features such as ``year``, ``cylinders``,
``displacement``, ``drive``, ``fuel_type`` and ``vehicle_class``.
"""

import argparse
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score


def load_data(path: str) -> pd.DataFrame:
    """Load the dataset from a CSV file."""
    df = pd.read_csv(path)
    # Drop rows with missing target values
    df = df.dropna(subset=["mpg"])
    return df


def explore_data(df: pd.DataFrame) -> None:
    """Perform basic exploratory data analysis."""
    print("\n=== Summary Statistics ===")
    print(df.describe(include="all"))
    # Plot distribution of MPG
    plt.figure(figsize=(6, 4))
    df["mpg"].hist(bins=30)
    plt.xlabel("MPG")
    plt.ylabel("Frequency")
    plt.title("Distribution of Fuel Economy (MPG)")
    plt.tight_layout()
    plt.show()
    # Scatter plot of displacement vs MPG
    if "displacement" in df.columns:
        plt.figure(figsize=(6, 4))
        plt.scatter(df["displacement"], df["mpg"], alpha=0.3)
        plt.xlabel("Engine Displacement (L)")
        plt.ylabel("MPG")
        plt.title("Engine Displacement vs Fuel Economy")
        plt.tight_layout()
        plt.show()


def train_model(df: pd.DataFrame):
    """Train a Random Forest regression model and report performance."""
    # Separate target and features
    y = df["mpg"]
    X = df.drop(columns=["mpg"])
    # Identify categorical and numeric columns
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns
    numeric_cols = X.select_dtypes(exclude=["object", "category"]).columns
    # Preprocess: One‑hot encode categorical variables, pass numeric as is
    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("numeric", "passthrough", numeric_cols),
    ])
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    score = r2_score(y_test, y_pred)
    print(f"R^2 score on test set: {score:.3f}")
    # Retrieve feature importances (requires aligning encoded columns)
    model = pipeline.named_steps["model"]
    # Build list of feature names after one‑hot encoding
    encoded_categories = pipeline.named_steps["preprocessor"].transformers_[0][2]
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["categorical"]
    one_hot_names = encoder.get_feature_names_out(categorical_cols)
    feature_names = list(one_hot_names) + list(numeric_cols)
    importances = model.feature_importances_
    # Show top features
    importance_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    top_features = importance_df.sort_values("importance", ascending=False).head(10)
    print("\nTop 10 Feature Importances:")
    for _, row in top_features.iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Analyze and model vehicle fuel economy.")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    args = parser.parse_args()
    df = load_data(args.data)
    explore_data(df)
    train_model(df)


if __name__ == "__main__":
    main()