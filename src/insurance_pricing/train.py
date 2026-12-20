from pathlib import Path
import json
import pandas as pd

from sklearn.model_selection import train_test_split, cross_validate
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from src.insurance_pricing.pipeline import build_pipeline

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "processed" / "insurance_cleaned.csv"

MODEL_DIR = BASE_DIR.mkdir(parents=True, exist_ok=True)


def train():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=["charges"])
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    candidates = {
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=2
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=2,
            random_state=42
        )
    }

    results = []

    for name, estimator in candidates.items():

        pipeline = build_pipeline(estimator)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=5,
            scoring="neg_root_mean_squared_error",
            n_jobs=2
        )

        results.append({
            "name": name,
            "rmse": -scores["test_score"].mean(),
            "pipeline": pipeline
        })

        results.sort(key=lambda item: item["rmse"])

        best = results[0]

        best_model = best["pipeline"]

        best_model.fit(X_train, y_train)

        joblib.dump(
            best_model,
            MODEL_DIR / "best_model.joblib"
        )

        metadata = {
            "model_name": best["name"],
            "cv_rmse": float(best["rmse"]),
            "target": "charges",
            "features": list(X.columns)
        }

        with open(MODEL_DIR / "model_metadata.json", "w") as file:
            json.dump(metadata, file, indent=4)

        print("Training completed.")
        print("Best model:", best["name"])
        print("CV RMSE:", best["rmse"])

        if __name__ == "_main_":
            train()
            