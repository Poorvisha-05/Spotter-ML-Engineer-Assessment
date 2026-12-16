"""Freight rate assessment: validation, training, and prediction generation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent
TRAIN_FILE = ROOT / "train-test.csv"
VALIDATION_FILE = ROOT / "validation.csv"
PREDICTION_FILE = ROOT / "validation_predictions.csv"
DECEMBER_FILE = ROOT / "december-chart-inputs.csv"
CHART_FILE = ROOT / "december_rate_forecast.png"

CATEGORICAL = ["pickup", "delivery", "equipment"]
NUMERIC = [
    "distance", "log_distance", "weight", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "day_of_year", "month_sin", "month_cos", "weekday", "day_of_month",
]
FEATURES = CATEGORICAL + NUMERIC


def prepare_features(frame: pd.DataFrame, city_coordinates: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
    """Build consistent features; missing/nonpositive weights are treated as unknown."""
    x = frame.copy()
    dates = pd.to_datetime(x["date"], errors="coerce")
    x["distance"] = pd.to_numeric(x["distance"], errors="coerce")
    x["log_distance"] = np.log1p(x["distance"].clip(lower=0))
    x["weight"] = pd.to_numeric(x["weight"], errors="coerce")
    x.loc[x["weight"] <= 0, "weight"] = np.nan
    for col in ["market_index", "quote_signal", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        if col not in x:
            x[col] = np.nan
        x[col] = pd.to_numeric(x[col], errors="coerce")
    if city_coordinates:
        for prefix, city_col in [("pickup", "pickup"), ("delivery", "delivery")]:
            coords = x[city_col].map(city_coordinates)
            x[prefix + "_lat"] = x[prefix + "_lat"].fillna(coords.map(lambda v: v[0] if isinstance(v, tuple) else np.nan))
            x[prefix + "_lon"] = x[prefix + "_lon"].fillna(coords.map(lambda v: v[1] if isinstance(v, tuple) else np.nan))
    x["day_of_year"] = dates.dt.dayofyear.astype(float)
    x["month_sin"] = np.sin(2 * np.pi * dates.dt.month / 12)
    x["month_cos"] = np.cos(2 * np.pi * dates.dt.month / 12)
    x["weekday"] = dates.dt.dayofweek.astype(float)
    x["day_of_month"] = dates.dt.day.astype(float)
    for col in CATEGORICAL:
        x[col] = x[col].fillna("Unknown").astype(str)
    return x[FEATURES]


def make_model(kind: str = "extra_trees") -> Pipeline:
    """Create a pipeline with train-fold-only preprocessing."""
    prep = ColumnTransformer(
        [
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), NUMERIC),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    if kind == "extra_trees":
        regressor = ExtraTreesRegressor(
            n_estimators=350, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=42,
        )
    elif kind == "hist_gradient_boosting":
        regressor = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=2.0, early_stopping=True, loss="absolute_error",
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model: {kind}")
    return Pipeline([("preprocess", prep), ("model", regressor)])


def metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(mean_squared_error(y_true, predictions) ** 0.5),
        "mape_pct": float(np.mean(np.abs((y_true - predictions) / y_true)) * 100),
        "r2": float(r2_score(y_true, predictions)),
    }


def build_city_coordinates(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Use the modal coordinate pair per city to fill December's omitted coordinates."""
    result: dict[str, tuple[float, float]] = {}
    for city_col, lat_col, lon_col in [
        ("pickup", "pickup_lat", "pickup_lon"),
        ("delivery", "delivery_lat", "delivery_lon"),
    ]:
        for city, group in train.groupby(city_col):
            counts = group.groupby([lat_col, lon_col], dropna=True).size()
            if len(counts):
                lat, lon = counts.idxmax()
                result.setdefault(str(city), (float(lat), float(lon)))
    return result


def save_chart(frame: pd.DataFrame, predictions: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    chart = frame[["date"]].copy()
    chart["predicted_rate"] = predictions
    chart["date"] = pd.to_datetime(chart["date"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(chart["date"], chart["predicted_rate"], color="#1769aa", marker="o", linewidth=2)
    ax.set_title("Predicted December 2025 freight rate — Lexington to Fort Wayne")
    ax.set_xlabel("Pickup date")
    ax.set_ylabel("Predicted rate ($)")
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(CHART_FILE, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_FILE)
    parser.add_argument("--validation", type=Path, default=VALIDATION_FILE)
    parser.add_argument("--model", choices=["extra_trees", "hist_gradient_boosting"], default="hist_gradient_boosting")
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    validation = pd.read_csv(args.validation)
    city_coordinates = build_city_coordinates(train)
    X_train = prepare_features(train, city_coordinates)
    X_validation = prepare_features(validation, city_coordinates)
    model = make_model(args.model)
    model.fit(X_train, train["posted_rate"])
    predictions = np.maximum(model.predict(X_validation), 0)
    template_path = ROOT / "validation-predictions-template.csv"
    if template_path.exists():
        template = pd.read_csv(template_path)
        if template["load_id"].duplicated().any() or set(template["load_id"]) != set(validation["load_id"]):
            raise ValueError("Prediction template IDs do not match validation IDs exactly")
        prediction_map = pd.Series(predictions, index=validation["load_id"]).to_dict()
        output = template[["load_id"]].copy()
        output["predicted_rate"] = output["load_id"].map(prediction_map)
    else:
        output = pd.DataFrame({"load_id": validation["load_id"], "predicted_rate": predictions})
    if output["predicted_rate"].isna().any() or not np.isfinite(output["predicted_rate"]).all():
        raise ValueError("Model produced missing or nonfinite predictions")
    output.to_csv(PREDICTION_FILE, index=False, float_format="%.2f")

    december = pd.read_csv(DECEMBER_FILE)
    X_december = prepare_features(december, city_coordinates)
    december_predictions = np.maximum(model.predict(X_december), 0)
    save_chart(december, december_predictions)
    print(f"Wrote {len(output):,} predictions to {PREDICTION_FILE.name}")
    print(f"Wrote December chart to {CHART_FILE.name}")
    print(f"Model: {args.model}")


if __name__ == "__main__":
    main()
