"""Forecast next-hour power from real chronological household measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


LAGS = (1, 2, 3, 24, 168)
ROLLING_WINDOWS = (3, 6, 24)
EXPECTED_COLUMNS = {
    "Date",
    "Time",
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
}
EXPECTED_ROWS = 2_075_259


def verify_real_data(source: Path) -> dict[str, object]:
    """Verify the complete named UCI/Kaggle file before taking a window."""
    if not source.is_file():
        raise FileNotFoundError(
            f"Real power data not found at {source}. "
            "Download the named Kaggle dataset described in README.md."
        )
    first = pd.read_csv(source, sep=";", nrows=1, low_memory=False)
    missing = EXPECTED_COLUMNS - set(first.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")

    last_line = ""
    with source.open("r", encoding="utf-8", errors="replace") as handle:
        rows = -1
        for line in handle:
            rows += 1
            if line.strip():
                last_line = line.strip()
    if rows != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS:,} minute rows but found {rows:,}. "
            "Check that the complete named file was extracted."
        )

    first_timestamp = pd.to_datetime(
        f"{first.iloc[0]['Date']} {first.iloc[0]['Time']}",
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )
    last_values = last_line.split(";")
    if len(last_values) != len(first.columns):
        raise ValueError("The last data row does not match the expected column count.")
    last_record = dict(zip(first.columns, last_values))
    last_timestamp = pd.to_datetime(
        f"{last_record['Date']} {last_record['Time']}",
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )
    return {
        "rows": rows,
        "columns": list(first.columns),
        "start": str(first_timestamp),
        "end": str(last_timestamp),
    }


def prepare_real_data(source: Path, output: Path, source_rows: int) -> pd.DataFrame:
    """Prepare an hourly classroom window from real minute measurements."""
    if not source.is_file():
        raise FileNotFoundError(
            f"Real power data not found at {source}. "
            "Download the named Kaggle dataset described in README.md."
        )
    raw = pd.read_csv(
        source,
        sep=";",
        nrows=source_rows,
        na_values=["?"],
        low_memory=False,
    )
    missing = EXPECTED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    timestamp = pd.to_datetime(
        raw["Date"] + " " + raw["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    power = pd.to_numeric(raw["Global_active_power"], errors="coerce")
    minute = pd.DataFrame({"timestamp": timestamp, "global_active_power": power})
    minute = minute.dropna().sort_values("timestamp").set_index("timestamp")
    hourly = minute.resample("h").mean().dropna().reset_index()
    output.parent.mkdir(parents=True, exist_ok=True)
    hourly.to_csv(output, index=False)
    return hourly


def make_lagged(frame: pd.DataFrame) -> pd.DataFrame:
    """Build features known at hour t and the target observed at hour t+1."""
    required = {"timestamp", "global_active_power"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = frame[["timestamp", "global_active_power"]].copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    result = result.sort_values("timestamp").reset_index(drop=True)
    result["current_power"] = result["global_active_power"]
    for lag in LAGS:
        result[f"lag_{lag}"] = result["global_active_power"].shift(lag)
    for window in ROLLING_WINDOWS:
        rolling = result["global_active_power"].rolling(window, min_periods=window)
        result[f"rolling_mean_{window}"] = rolling.mean()
        result[f"rolling_std_{window}"] = rolling.std()
    result["change_1"] = result["current_power"] - result["lag_1"]
    hour = result["timestamp"].dt.hour
    day_of_week = result["timestamp"].dt.dayofweek
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    result["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    result["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7)
    result["target_timestamp"] = result["timestamp"] + pd.Timedelta(hours=1)
    result["target_next"] = result["global_active_power"].shift(-1)
    return result.dropna().reset_index(drop=True)


def chronological_split(
    frame: pd.DataFrame, test_fraction: float = 0.20
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compatibility helper for a chronological train/test split."""
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between zero and one")
    split_at = int(len(frame) * (1 - test_fraction))
    if split_at <= 0 or split_at >= len(frame):
        raise ValueError("The split would create an empty partition")
    return frame.iloc[:split_at].copy(), frame.iloc[split_at:].copy()


def chronological_train_validation_test_split(
    frame: pd.DataFrame,
    validation_fraction: float = 0.20,
    test_fraction: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Keep the last contiguous block untouched as the final test period."""
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("validation_fraction and test_fraction must be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation and test fractions must sum to less than one")
    train_end = int(len(frame) * (1 - validation_fraction - test_fraction))
    validation_end = int(len(frame) * (1 - test_fraction))
    if train_end <= 0 or validation_end <= train_end or validation_end >= len(frame):
        raise ValueError("The split would create an empty partition")
    return (
        frame.iloc[:train_end].copy(),
        frame.iloc[train_end:validation_end].copy(),
        frame.iloc[validation_end:].copy(),
    )


def feature_columns() -> list[str]:
    columns = ["current_power"]
    columns.extend(f"lag_{lag}" for lag in LAGS)
    for window in ROLLING_WINDOWS:
        columns.extend((f"rolling_mean_{window}", f"rolling_std_{window}"))
    columns.extend(("change_1", "hour_sin", "hour_cos", "dow_sin", "dow_cos"))
    return columns


def build_candidate() -> RandomForestRegressor:
    """Return the fixed point-forecast model used for the fair comparison."""
    return RandomForestRegressor(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        max_features=0.8,
        random_state=2026,
        n_jobs=-1,
    )


def forecast_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae_kw": float(mean_absolute_error(actual, predicted)),
        "rmse_kw": float(mean_squared_error(actual, predicted) ** 0.5),
    }


def warning_counts(
    actual: pd.Series,
    predicted: np.ndarray,
    demand_threshold: float,
    alert_threshold: float | None = None,
) -> dict[str, int | float]:
    """Evaluate high-demand events separately from point-forecast error."""
    threshold = demand_threshold if alert_threshold is None else alert_threshold
    truth = actual.to_numpy() >= demand_threshold
    flags = np.asarray(predicted) >= threshold
    tp = int(np.sum(truth & flags))
    fp = int(np.sum(~truth & flags))
    fn = int(np.sum(truth & ~flags))
    tn = int(np.sum(~truth & ~flags))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f2 = 5 * precision * recall / (4 * precision + recall) if precision or recall else 0.0
    return {
        "demand_threshold_kw": demand_threshold,
        "alert_threshold_kw": float(threshold),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision_high_demand": precision,
        "recall_high_demand": recall,
        "f2_high_demand": f2,
    }


def select_alert_threshold(
    actual: pd.Series,
    predicted: np.ndarray,
    demand_threshold: float,
) -> dict[str, object]:
    """Choose an alert cutoff on validation data, weighting recall via F2."""
    candidates = np.unique(
        np.append(
            np.quantile(np.asarray(predicted), np.linspace(0.05, 0.95, 181)),
            demand_threshold,
        )
    )
    best: tuple[tuple[float, float, float, int, float], dict[str, object]] | None = None
    for threshold in candidates:
        metrics = warning_counts(actual, predicted, demand_threshold, float(threshold))
        key = (
            float(metrics["f2_high_demand"]),
            float(metrics["recall_high_demand"]),
            float(metrics["precision_high_demand"]),
            -int(metrics["false_positive"]),
            float(threshold),
        )
        if best is None or key > best[0]:
            best = (key, metrics)
    if best is None:
        raise ValueError("No validation threshold candidates were produced")
    return best[1]


def save_forecast_plot(predictions: pd.DataFrame, output: Path) -> None:
    count = min(168, len(predictions))
    view = predictions.iloc[:count]
    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(view["target_timestamp"], view["actual"], label="actual")
    axis.plot(view["target_timestamp"], view["persistence"], label="persistence")
    axis.plot(view["target_timestamp"], view["random_forest"], label="random forest")
    axis.set_ylabel("Global active power (kW)")
    axis.set_title("First held-out week: next-hour forecast")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def save_failure_plot(predictions: pd.DataFrame, output: Path) -> None:
    center = int(predictions["candidate_absolute_error"].to_numpy().argmax())
    start = max(0, center - 18)
    stop = min(len(predictions), center + 19)
    view = predictions.iloc[start:stop]
    failure_time = predictions.iloc[center]["target_timestamp"]
    figure, axis = plt.subplots(figsize=(11, 4))
    axis.plot(view["target_timestamp"], view["actual"], marker="o", label="actual")
    axis.plot(view["target_timestamp"], view["persistence"], label="persistence")
    axis.plot(view["target_timestamp"], view["random_forest"], label="random forest")
    axis.axvline(failure_time, color="#BE5D55", linestyle="--", label="largest RF error")
    axis.set_ylabel("Global active power (kW)")
    axis.set_title("Largest-error window in the untouched test period")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140)
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data", type=Path, default=Path("data/processed/hourly_power.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("evidence/metrics.json"))
    parser.add_argument("--evidence-dir", type=Path, default=Path("evidence"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/raw/household_power_consumption.txt"),
    )
    parser.add_argument("--source-rows", type=int, default=150000)
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()

    if args.check_data:
        result = verify_real_data(args.source)
        print("REAL DATA CHECK PASSED")
        print(f"rows: {result['rows']}")
        print(f"start: {result['start']}")
        print(f"end: {result['end']}")
        print(f"columns: {result['columns']}")
        return 0
    if args.prepare:
        hourly = prepare_real_data(args.source, args.data, args.source_rows)
        print("REAL DATA PREPARATION PASSED")
        print(f"source_rows_requested: {args.source_rows}")
        print(f"hourly_rows: {len(hourly)}")
        print(f"start: {hourly['timestamp'].min()}")
        print(f"end: {hourly['timestamp'].max()}")
        print(f"output: {args.data}")
        return 0
    if not args.data.is_file():
        raise FileNotFoundError(
            f"Prepared real data not found at {args.data}. "
            "Run python analyze.py --prepare first."
        )

    raw = pd.read_csv(args.data, parse_dates=["timestamp"]).sort_values("timestamp")
    lagged = make_lagged(raw)
    train, validation, test = chronological_train_validation_test_split(lagged)
    features = feature_columns()
    baseline_prediction = test["current_power"].to_numpy()
    demand_threshold = float(train["target_next"].quantile(0.90))

    model = build_candidate()
    model.fit(train[features], train["target_next"])
    validation_prediction = model.predict(validation[features])
    candidate_prediction = model.predict(test[features])
    validation_selection = select_alert_threshold(
        validation["target_next"], validation_prediction, demand_threshold
    )
    alert_threshold = float(validation_selection["alert_threshold_kw"])

    predictions = test[
        ["timestamp", "target_timestamp", "current_power", "target_next", *features[1:]]
    ].copy()
    predictions = predictions.rename(columns={"target_next": "actual"})
    predictions["persistence"] = baseline_prediction
    predictions["random_forest"] = candidate_prediction
    predictions["baseline_absolute_error"] = np.abs(
        predictions["actual"] - predictions["persistence"]
    )
    predictions["candidate_absolute_error"] = np.abs(
        predictions["actual"] - predictions["random_forest"]
    )
    predictions["actual_high_demand"] = predictions["actual"] >= demand_threshold
    predictions["rf_default_alert"] = predictions["random_forest"] >= demand_threshold
    predictions["rf_calibrated_alert"] = predictions["random_forest"] >= alert_threshold

    baseline_metrics = forecast_metrics(test["target_next"], baseline_prediction)
    candidate_metrics = forecast_metrics(test["target_next"], candidate_prediction)
    mae_improvement = (
        (baseline_metrics["mae_kw"] - candidate_metrics["mae_kw"])
        / baseline_metrics["mae_kw"]
        * 100
    )
    result: dict[str, object] = {
        "dataset": "Household Electric Power Consumption",
        "raw_hourly_rows": len(raw),
        "supervised_rows": len(lagged),
        "time_range": [str(raw.timestamp.min()), str(raw.timestamp.max())],
        "alignment": "features available at hour t predict target at hour t+1",
        "features": features,
        "split": {
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
            "train_end": str(train["target_timestamp"].max()),
            "validation_start": str(validation["target_timestamp"].min()),
            "validation_end": str(validation["target_timestamp"].max()),
            "test_start": str(test["target_timestamp"].min()),
            "test_end": str(test["target_timestamp"].max()),
        },
        "candidate_model": {
            "name": "RandomForestRegressor",
            "n_estimators": 300,
            "max_depth": 14,
            "min_samples_leaf": 2,
            "random_state": 2026,
        },
        "baseline": baseline_metrics,
        "baseline_warnings": warning_counts(
            test["target_next"], baseline_prediction, demand_threshold
        ),
        "candidate": candidate_metrics,
        "candidate_warnings_default": warning_counts(
            test["target_next"], candidate_prediction, demand_threshold
        ),
        "innovation_validation_calibrated_alert": {
            "selection_rule": "maximize validation F2; tie-break by recall, precision, fewer FP",
            "validation": validation_selection,
            "test": warning_counts(
                test["target_next"],
                candidate_prediction,
                demand_threshold,
                alert_threshold,
            ),
        },
        "candidate_mae_improvement_percent": mae_improvement,
    }

    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.evidence_dir / "predictions.csv", index=False)
    predictions.nlargest(12, "candidate_absolute_error").to_csv(
        args.evidence_dir / "largest_errors.csv", index=False
    )
    pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).to_csv(
        args.evidence_dir / "feature_importance.csv", index=False
    )
    save_forecast_plot(predictions, args.evidence_dir / "forecast.png")
    save_failure_plot(predictions, args.evidence_dir / "failure-window.png")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
