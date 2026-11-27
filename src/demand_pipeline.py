"""Retail product daily-demand prediction pipeline.

This academic prototype uses past transaction quantities to estimate daily
product sales. Missing product-date observations are treated as zero recorded
sales for this prototype; this does NOT prove the item was in stock.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor


REQUIRED_COLUMNS = {
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "Country"
}


@dataclass
class DatasetAudit:
    rows_before: int
    rows_after: int
    missing_required: Dict[str, int]
    duplicate_rows: int
    cancelled_rows: int
    nonpositive_quantity_rows: int
    nonpositive_price_rows: int


def validate_columns(data: pd.DataFrame) -> None:
    """Raise a helpful error when required source columns are missing."""
    missing = REQUIRED_COLUMNS.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")


def clean_transactions(data: pd.DataFrame) -> Tuple[pd.DataFrame, DatasetAudit]:
    """Clean transaction rows and return a before/after audit."""
    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("Input dataset is empty or is not a pandas DataFrame.")
    validate_columns(data)

    rows_before = len(data)
    missing_required = data[list(REQUIRED_COLUMNS)].isna().sum().astype(int).to_dict()
    duplicate_rows = int(data.duplicated().sum())
    cancelled_mask = data["InvoiceNo"].astype(str).str.startswith("C", na=False)
    cancelled_rows = int(cancelled_mask.sum())
    qty = pd.to_numeric(data["Quantity"], errors="coerce")
    price = pd.to_numeric(data["UnitPrice"], errors="coerce")
    nonpositive_quantity_rows = int((qty <= 0).sum())
    nonpositive_price_rows = int((price <= 0).sum())

    out = data.copy()
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], errors="coerce")
    out["Quantity"] = pd.to_numeric(out["Quantity"], errors="coerce")
    out["UnitPrice"] = pd.to_numeric(out["UnitPrice"], errors="coerce")
    out["StockCode"] = out["StockCode"].astype("string").str.strip()

    out = out.dropna(subset=["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice"])
    out = out.loc[~out["InvoiceNo"].astype(str).str.startswith("C", na=False)]
    out = out.loc[(out["Quantity"] > 0) & (out["UnitPrice"] > 0)]
    out = out.drop_duplicates()
    out = out.loc[out["StockCode"].notna() & (out["StockCode"] != "")]
    out = out.sort_values("InvoiceDate").reset_index(drop=True)

    if out.empty:
        raise ValueError("No usable transaction rows remain after cleaning.")
    audit = DatasetAudit(
        rows_before=rows_before, rows_after=len(out),
        missing_required=missing_required, duplicate_rows=duplicate_rows,
        cancelled_rows=cancelled_rows,
        nonpositive_quantity_rows=nonpositive_quantity_rows,
        nonpositive_price_rows=nonpositive_price_rows
    )
    return out, audit


def make_daily_panel(clean: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Build a continuous daily panel for the top N products.

    Dates with no transaction are assigned zero recorded quantity. This is a
    modelling assumption, not evidence that stock was available.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")
    if clean is None or clean.empty:
        raise ValueError("Cleaned data is empty.")
    work = clean.copy()
    work["Date"] = pd.to_datetime(work["InvoiceDate"]).dt.floor("D")
    top_products = (
        work.groupby("StockCode")["Quantity"].sum()
        .nlargest(top_n).index.astype(str).tolist()
    )
    work = work.loc[work["StockCode"].astype(str).isin(top_products)]
    daily = (work.groupby(["StockCode", "Date"], as_index=False)["Quantity"]
             .sum().rename(columns={"Quantity": "target"}))
    if daily.empty:
        raise ValueError("No daily product records could be created.")

    all_dates = pd.date_range(daily["Date"].min(), daily["Date"].max(), freq="D")
    frames = []
    for product, part in daily.groupby("StockCode"):
        part = part.set_index("Date").reindex(all_dates)
        part.index.name = "Date"
        part["StockCode"] = str(product)
        part["target"] = part["target"].fillna(0.0)
        frames.append(part.reset_index())
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(["StockCode", "Date"]).reset_index(drop=True)
    panel["day_of_week"] = panel["Date"].dt.dayofweek
    panel["month"] = panel["Date"].dt.month
    panel["day_of_month"] = panel["Date"].dt.day
    panel["lag_1"] = panel.groupby("StockCode")["target"].shift(1)
    panel["lag_7"] = panel.groupby("StockCode")["target"].shift(7)
    panel["rolling_mean_7"] = (
        panel.groupby("StockCode")["target"]
        .transform(lambda s: s.shift(1).rolling(window=7, min_periods=1).mean())
    )
    panel = panel.dropna(subset=["lag_1", "lag_7", "rolling_mean_7"]).reset_index(drop=True)
    if panel.empty:
        raise ValueError("Not enough history to create lag features.")
    return panel


def time_split(panel: pd.DataFrame, test_fraction: float = 0.2):
    """Split by calendar date, keeping later dates in the test set."""
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be between 0 and 0.5.")
    dates = np.sort(panel["Date"].unique())
    if len(dates) < 10:
        raise ValueError("At least 10 distinct dates are required for time splitting.")
    split_pos = max(1, int(len(dates) * (1 - test_fraction)))
    split_date = dates[split_pos]
    train = panel.loc[panel["Date"] < split_date].copy()
    test = panel.loc[panel["Date"] >= split_date].copy()
    if train.empty or test.empty:
        raise ValueError("Time split produced an empty train or test set.")
    return train, test, pd.Timestamp(split_date)


def build_model(kind: str = "linear", n_estimators: int = 100) -> Pipeline:
    """Build preprocessing + regression model; product code is one-hot encoded."""
    numeric = ["day_of_week", "month", "day_of_month", "lag_1", "lag_7", "rolling_mean_7"]
    categorical = ["StockCode"]
    prep = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric),
        ("product", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])
    if kind == "linear":
        estimator = LinearRegression()
    elif kind == "rf100":
        estimator = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    elif kind == "rf200_depth12":
        estimator = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return Pipeline([("preprocess", prep), ("model", estimator)])


def evaluate(y_true, y_pred) -> Dict[str, float]:
    """Return standard regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")
    }


def run_experiments(train: pd.DataFrame, test: pd.DataFrame):
    """Run three documented experiments on the same chronological split."""
    features = ["StockCode", "day_of_week", "month", "day_of_month",
                "lag_1", "lag_7", "rolling_mean_7"]
    X_train, y_train = train[features], train["target"]
    X_test, y_test = test[features], test["target"]

    models = {
        "Experiment 1 - Linear Regression": build_model("linear"),
        "Experiment 2 - Random Forest 100": build_model("rf100", 100),
        "Experiment 3 - Random Forest 200 depth 12": build_model("rf200_depth12")
    }
    rows, predictions = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = np.maximum(0, model.predict(X_test))
        metrics = evaluate(y_test, pred)
        rows.append({"Experiment": name, **metrics})
        predictions[name] = pred
    return pd.DataFrame(rows), predictions, y_test.reset_index(drop=True)


def run_pipeline(raw: pd.DataFrame, output_dir: str | Path = "reports", top_n: int = 10):
    """Run cleaning, panel creation, time split, experiments and save outputs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    clean, audit = clean_transactions(raw)
    panel = make_daily_panel(clean, top_n=top_n)
    train, test, split_date = time_split(panel)
    results, predictions, y_test = run_experiments(train, test)
    clean.to_csv(output_dir / "cleaned_transactions.csv", index=False)
    panel.to_csv(output_dir / "daily_product_panel.csv", index=False)
    results.to_csv(output_dir / "experiment_results.csv", index=False)
    audit_frame = pd.DataFrame([{
        "rows_before": audit.rows_before, "rows_after": audit.rows_after,
        "duplicate_rows": audit.duplicate_rows, "cancelled_rows": audit.cancelled_rows,
        "nonpositive_quantity_rows": audit.nonpositive_quantity_rows,
        "nonpositive_price_rows": audit.nonpositive_price_rows,
        "split_date": split_date.date().isoformat()
    }])
    audit_frame.to_csv(output_dir / "dataset_audit_summary.csv", index=False)
    return clean, panel, results, predictions, y_test, audit, split_date
