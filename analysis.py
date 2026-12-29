"""
Uber NCR ride-cancellation analysis -- clean, leakage-free rerun.

Run it in VS Code (macOS):
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python analysis.py

Put ncr_ride_bookings.csv in this same folder first
(download it from Kaggle -- see README.md).

KEY IDEA (say this in viva):
We predict, AT BOOKING TIME, whether a booking will not complete.
So the model may only use things known when the booking is made:
hour, day of week, month, weekend, vehicle type, pickup and drop.
Columns that only exist AFTER the outcome (cancellation reasons,
ratings, booking value, ride distance, payment method, VTAT/CTAT)
are excluded -- using them is target leakage and inflates scores.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts to files; no pop-up windows needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# ----------------------------------------------------------------------
# 1. Settings
# ----------------------------------------------------------------------
RANDOM_STATE = 42
NOT_COMPLETED = [
    "Cancelled by Driver",
    "Cancelled by Customer",
    "No Driver Found",
    "Incomplete",
]

# Features known at booking time -- the ONLY inputs the model sees.
NUMERIC_FEATURES = ["Hour", "DayOfWeek", "Month", "IsWeekend"]
CATEGORICAL_FEATURES = ["Vehicle Type", "Pickup Location", "Drop Location"]

# Columns deliberately EXCLUDED because they leak the outcome:
#   Booking Status            -> this IS the answer we predict
#   Cancelled Rides by ...    -> only filled in if cancelled
#   Reason for cancelling...  -> only filled in if cancelled
#   Incomplete Rides (+reason)-> only filled in if incomplete
#   Avg VTAT / Avg CTAT       -> measured after a driver is assigned
#   Booking Value, Ride Distance, Payment Method -> known after the ride
#   Driver Ratings, Customer Rating -> given after the ride


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the CSV. The file uses the word 'null' for missing values."""
    df = pd.read_csv(csv_path, na_values=["null", "NULL", ""])
    print(f"Loaded {len(df):,} rows x {df.shape[1]} columns")
    print("Columns:", list(df.columns))
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create the target and the booking-time features."""
    df = df.copy()
    # Target: 1 = booking did not complete, 0 = completed.
    df["Cancellation_Flag"] = df["Booking Status"].isin(NOT_COMPLETED).astype(int)

    # Time features from the booking timestamp.
    when = pd.to_datetime(df["Date"] + " " + df["Time"])
    df["Hour"] = when.dt.hour
    df["DayOfWeek"] = when.dt.dayofweek  # Monday=0 ... Sunday=6
    df["Month"] = when.dt.month
    df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
    return df


def cancellation_rate(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Bookings, not-completed count and rate (%) for each group."""
    table = df.groupby(column)["Cancellation_Flag"].agg(
        bookings="size", not_completed="sum", rate="mean"
    )
    table["rate_pct"] = (table["rate"] * 100).round(2)
    return table.drop(columns="rate")


def save_bar(series: pd.Series, title: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    series.plot(kind="bar", ax=ax, color="#4C78A8")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def make_charts(df: pd.DataFrame, charts_dir: Path, metrics: dict) -> None:
    charts_dir.mkdir(parents=True, exist_ok=True)

    # 1. How bookings ended.
    save_bar(
        df["Booking Status"].value_counts(),
        "Booking outcomes (150,000 bookings)",
        "Bookings",
        charts_dir / "01_booking_outcomes.png",
    )
    # 2-5. Not-completed rate by vehicle, hour, month, weekday.
    save_bar(
        cancellation_rate(df, "Vehicle Type")["rate_pct"],
        "Not-completed rate by vehicle type (%)",
        "% not completed",
        charts_dir / "02_rate_by_vehicle.png",
    )
    save_bar(
        cancellation_rate(df, "Hour")["rate_pct"],
        "Not-completed rate by booking hour (%)",
        "% not completed",
        charts_dir / "03_rate_by_hour.png",
    )
    save_bar(
        cancellation_rate(df, "Month")["rate_pct"],
        "Not-completed rate by month (%)",
        "% not completed",
        charts_dir / "04_rate_by_month.png",
    )
    weekday = cancellation_rate(df, "DayOfWeek")["rate_pct"]
    weekday.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    save_bar(
        weekday,
        "Not-completed rate by day of week (%)",
        "% not completed",
        charts_dir / "05_rate_by_weekday.png",
    )
    # 6. Model comparison (ROC-AUC; 0.5 = guessing).
    roc = pd.Series({name: m["roc_auc"] for name, m in metrics.items()})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    roc.plot(kind="bar", ax=ax, color="#F58518")
    ax.axhline(0.5, color="grey", linestyle="--", label="Guessing (0.5)")
    ax.set_ylim(0, 1)
    ax.set_ylabel("ROC-AUC on test set")
    ax.set_title("Leakage-free models: ROC-AUC")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=0)
    fig.tight_layout()
    fig.savefig(charts_dir / "06_model_roc_auc.png", dpi=150)
    plt.close(fig)
    print(f"Saved {charts_dir / '06_model_roc_auc.png'}")


def build_models() -> dict:
    """One preprocessing pipeline shared by all three models.

    Putting preprocessing INSIDE the pipeline means the scaler and
    one-hot encoder are fitted on training data only -- no leakage
    from the test set into training.
    """
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", preprocess),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", preprocess),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("prep", preprocess),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=6,
                        learning_rate=0.08,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        eval_metric="logloss",
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate(name, model, X_test, y_test) -> dict:
    """Score one trained model on the held-out test set."""
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    result = {
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, prob)), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    }
    print(f"\n{name}")
    for key, value in result.items():
        print(f"  {key}: {value}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="ncr_ride_bookings.csv")
    parser.add_argument("--outdir", default=".")
    args = parser.parse_args()
    outdir = Path(args.outdir)

    # 2. Load and prepare.
    df = add_features(load_data(Path(args.data)))

    # 3. EDA: what actually happened in the data.
    status = df["Booking Status"].value_counts()
    print("\nBooking status counts:\n", status)
    print("\nNot-completed share:", round(df["Cancellation_Flag"].mean() * 100, 2), "%")
    for column in ["Vehicle Type", "Hour", "Month", "DayOfWeek"]:
        print(f"\nNot-completed rate by {column}:\n", cancellation_rate(df, column))

    pickup = cancellation_rate(df, "Pickup Location")
    pickup = pickup[pickup["bookings"] >= 500].sort_values("rate_pct", ascending=False)
    print("\nHighest not-completed pickup locations (>=500 bookings):\n", pickup.head(10))
    print("\nLowest:\n", pickup.tail(10))

    # Post-outcome descriptives ONLY (never model inputs): among rides
    # that completed, how did people pay and what did rides cost?
    completed = df[df["Booking Status"] == "Completed"]
    payment_share = (
        completed["Payment Method"].value_counts(normalize=True).mul(100).round(2)
    )
    print("\nPayment share among completed rides (%):\n", payment_share)

    # 4. Train/test split. Stratified = both parts keep the same 62/38
    #    completed/not-completed mix. The test set is never used in training.
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["Cancellation_Flag"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain: {len(X_train):,} rows | Test: {len(X_test):,} rows")

    # Baseline: always predict the majority class (Completed).
    baseline_acc = round(float(max(y_test.mean(), 1 - y_test.mean())), 4)
    print(f"Baseline accuracy (always predict Completed): {baseline_acc}")

    # 5. Train and evaluate the three models.
    metrics = {}
    for name, model in build_models().items():
        model.fit(X_train, y_train)
        metrics[name] = evaluate(name, model, X_test, y_test)

    # 6. Charts + a results file you can quote from.
    make_charts(df, outdir / "charts", metrics)
    results = {
        "rows": int(len(df)),
        "columns": 21,  # columns in the original CSV, before added features
        "status_counts": {k: int(v) for k, v in status.items()},
        "not_completed_pct": round(float(df["Cancellation_Flag"].mean() * 100), 2),
        "baseline_accuracy_always_completed": baseline_acc,
        "test_rows": int(len(X_test)),
        "features_used": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "payment_share_completed_pct": {
            k: float(v) for k, v in payment_share.items()
        },
        "completed_booking_value_median": float(completed["Booking Value"].median()),
        "completed_ride_distance_median": float(completed["Ride Distance"].median()),
        "rate_by_vehicle_pct": {
            k: float(v)
            for k, v in cancellation_rate(df, "Vehicle Type")["rate_pct"].items()
        },
        "rate_by_hour_pct": {
            str(k): float(v)
            for k, v in cancellation_rate(df, "Hour")["rate_pct"].items()
        },
        "rate_by_month_pct": {
            str(k): float(v)
            for k, v in cancellation_rate(df, "Month")["rate_pct"].items()
        },
        "rate_by_weekday_pct": {
            str(k): float(v)
            for k, v in cancellation_rate(df, "DayOfWeek")["rate_pct"].items()
        },
        "pickup_highest_rate_pct": {
            k: float(v) for k, v in pickup.head(10)["rate_pct"].items()
        },
        "pickup_lowest_rate_pct": {
            k: float(v) for k, v in pickup.tail(10)["rate_pct"].items()
        },
        "models": metrics,
    }
    (outdir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\nWrote {outdir / 'results.json'}")


if __name__ == "__main__":
    main()
