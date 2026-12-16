"""Reproduce expanding-window model comparison for the assessment report."""

import pandas as pd

from solution import build_city_coordinates, make_model, metrics, prepare_features


def main() -> None:
    data = pd.read_csv("train-test.csv")
    data["date"] = pd.to_datetime(data["date"])
    features = prepare_features(data, build_city_coordinates(data))
    folds = [
        ("August", "2025-08-01", "2025-09-01"),
        ("September", "2025-09-01", "2025-10-01"),
        ("October", "2025-10-01", "2025-11-01"),
    ]
    rows = []
    for fold, start, end in folds:
        train_mask = data["date"] < pd.Timestamp(start)
        valid_mask = (data["date"] >= pd.Timestamp(start)) & (data["date"] < pd.Timestamp(end))
        for model_name in ["extra_trees", "hist_gradient_boosting"]:
            model = make_model(model_name)
            model.fit(features.loc[train_mask], data.loc[train_mask, "posted_rate"])
            pred = model.predict(features.loc[valid_mask])
            row = {"fold": fold, "model": model_name, "train_rows": int(train_mask.sum()), "valid_rows": int(valid_mask.sum())}
            row.update(metrics(data.loc[valid_mask, "posted_rate"], pred))
            rows.append(row)
            print(row, flush=True)
    result = pd.DataFrame(rows)
    result.to_csv("temporal_validation_results.csv", index=False)
    print("\nFold-average metrics:")
    print(result.groupby("model")[["mae", "rmse", "mape_pct", "r2"]].mean().round(3).to_string())
    print("Wrote temporal_validation_results.csv")


if __name__ == "__main__":
    main()
