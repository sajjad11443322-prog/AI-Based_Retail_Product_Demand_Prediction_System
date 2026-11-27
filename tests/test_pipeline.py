import pandas as pd
import pytest
from src.demand_pipeline import clean_transactions, validate_columns, make_daily_panel

def sample_data():
    return pd.DataFrame({
        "InvoiceNo":["100","101","102","103","104","105","106","107","108","109","110","111"],
        "StockCode":["A"]*12,
        "Description":["item"]*12,
        "Quantity":[1,2,1,3,2,1,4,2,1,2,1,3],
        "InvoiceDate":pd.date_range("2011-01-01", periods=12, freq="D"),
        "UnitPrice":[2.0]*12,
        "Country":["UK"]*12
    })

def test_cleaning_returns_rows_and_audit():
    clean, audit = clean_transactions(sample_data())
    assert len(clean) == 12
    assert audit.rows_before == 12

def test_missing_column_raises():
    with pytest.raises(ValueError):
        validate_columns(pd.DataFrame({"Quantity":[1]}))

def test_empty_data_raises():
    with pytest.raises(ValueError):
        clean_transactions(pd.DataFrame())

def test_invalid_top_n_raises():
    clean, _ = clean_transactions(sample_data())
    with pytest.raises(ValueError):
        make_daily_panel(clean, top_n=0)

def test_daily_panel_has_lag_features():
    clean, _ = clean_transactions(sample_data())
    panel = make_daily_panel(clean, top_n=1)
    assert {"lag_1","lag_7","rolling_mean_7","target"}.issubset(panel.columns)
