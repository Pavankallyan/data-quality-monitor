"""Unit tests for src/profile.py (column profiling + validity rules)."""

import json
import math

import pandas as pd
import pytest

from src.profile import profile_csv, profile_dataframe, validity_mask


# --- validity_mask: numeric ranges -------------------------------------

def test_range_bounds_inclusive():
    s = pd.Series([-40.0, 85.0, 20.0], name="temperature_c")
    assert validity_mask(s).tolist() == [True, True, True]


def test_range_out_of_bounds():
    s = pd.Series([-40.1, 85.1, 0.0, 100.0], name="temperature_c")
    assert validity_mask(s).tolist() == [False, False, True, False]


def test_humidity_range():
    s = pd.Series([0.0, 100.0, -1.0, 101.0], name="humidity_pct")
    assert validity_mask(s).tolist() == [True, True, False, False]


def test_range_nulls_are_invalid():
    s = pd.Series([20.0, None, 25.0], name="temperature_c")
    assert validity_mask(s).tolist() == [True, False, True]


def test_range_non_numeric_is_invalid():
    s = pd.Series(["20", "hot", 25.0], name="temperature_c")
    # "20" coerces to 20.0 (valid); "hot" coerces to NaN (invalid)
    assert validity_mask(s).tolist() == [True, False, True]


# --- validity_mask: firmware + status -----------------------------------

def test_firmware_regex():
    s = pd.Series(
        ["v1.2.3", "v10.0.1", "1.2.3", "v1.2", "v1.2.3.4", "vX.Y.Z"],
        name="firmware_version",
    )
    assert validity_mask(s).tolist() == [True, True, False, False, False, False]


@pytest.mark.parametrize("col", ["status", "device_status"])
def test_allowed_status_values(col):
    s = pd.Series(["online", "offline", "maintenance", "OK", "unknown"], name=col)
    assert validity_mask(s).tolist() == [True, True, True, False, False]


def test_unknown_column_all_non_null_valid():
    s = pd.Series(["a", "b", "c", None], name="device_id")
    assert validity_mask(s).tolist() == [True, True, True, False]


def test_all_null_series_all_invalid():
    s = pd.Series([None, None], name="temperature_c", dtype="float64")
    assert validity_mask(s).tolist() == [False, False]


# --- profile_dataframe ---------------------------------------------------

def test_completeness_validity_cardinality():
    df = pd.DataFrame({
        "temperature_c": [20.0, 25.0, 200.0, None, 30.0],
        "device_id": ["d1", "d1", "d2", "d3", "d4"],
    })
    report = profile_dataframe(df, "batch-a")
    assert report["batch"] == "batch-a"
    assert report["rows"] == 5
    temp = report["columns"]["temperature_c"]
    assert temp["count"] == 5
    assert temp["non_null"] == 4
    assert temp["nulls"] == 1
    assert temp["completeness"] == 0.8
    # validity is over non-null values: 3 of 4 in range (200.0 out)
    assert temp["validity"] == 0.75
    assert temp["cardinality"] == 4
    assert temp["uniqueness"] == 1.0
    dev = report["columns"]["device_id"]
    assert dev["cardinality"] == 4
    assert dev["uniqueness"] == 0.8  # 4 distinct / 5 non-null


def test_summary_means_and_duplicates():
    df = pd.DataFrame({
        "temperature_c": [20.0, 20.0, 25.0, None, 30.0],
        "status": ["online", "online", "offline", "online", "maintenance"],
    })
    report = profile_dataframe(df, "batch-b")
    summary = report["summary"]
    assert summary["n_columns"] == 2
    # completeness: temp 0.8, status 1.0 -> mean 0.9
    assert summary["mean_completeness"] == 0.9
    # validity: temp 1.0 (all non-null in range), status 1.0 -> mean 1.0
    assert summary["mean_validity"] == 1.0
    assert summary["duplicate_rows"] == 1
    assert summary["duplicate_pct"] == 20.0


def test_empty_frame_with_columns():
    df = pd.DataFrame({"temperature_c": pd.Series([], dtype="float64")})
    report = profile_dataframe(df, "empty")
    assert report["rows"] == 0
    col = report["columns"]["temperature_c"]
    assert col["completeness"] == 0.0
    assert col["validity"] == 0.0
    assert col["uniqueness"] == 0.0
    assert report["summary"]["mean_completeness"] == 0.0
    assert report["summary"]["duplicate_rows"] == 0


def test_all_null_column():
    df = pd.DataFrame({"battery_pct": [None, None, None]})
    col = profile_dataframe(df, "nulls")["columns"]["battery_pct"]
    assert col["non_null"] == 0
    assert col["completeness"] == 0.0
    assert col["validity"] == 0.0
    assert col["cardinality"] == 0


# --- profile_csv ----------------------------------------------------------

def test_profile_csv_writes_report(tmp_path):
    csv_path = tmp_path / "batch.csv"
    csv_path.write_text(
        "timestamp,temperature_c,status\n"
        "2026-01-01 00:00:00,21.5,online\n"
        "2026-01-01 00:01:00,22.0,offline\n"
        "2026-01-01 00:02:00,,online\n"
    )
    out_path = tmp_path / "out" / "profile.json"
    report = profile_csv(str(csv_path), "csv-batch", str(out_path))
    assert report["batch"] == "csv-batch"
    assert report["rows"] == 3
    assert report["columns"]["temperature_c"]["completeness"] == pytest.approx(2 / 3, abs=1e-4)
    assert out_path.exists()
    assert json.loads(out_path.read_text())["batch"] == "csv-batch"


def test_profile_csv_without_out_path(tmp_path):
    csv_path = tmp_path / "batch.csv"
    csv_path.write_text("timestamp,humidity_pct\n2026-01-01 00:00:00,55.0\n")
    report = profile_csv(str(csv_path), "no-out")
    assert report["columns"]["humidity_pct"]["validity"] == 1.0
