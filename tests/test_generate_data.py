"""Unit tests for src/generate_data.py (synthetic batch generator).

The generator's whole point is known ground truth: a clean baseline and a
new batch with six injected defects. These tests pin that ground truth so
the drift/profile/report tests (and the README results) stay honest.
"""

import pandas as pd
import pytest

from src.generate_data import (
    BASE_SEED,
    DEVICE_IDS,
    FIRMWARES,
    N_ROWS,
    NEW_SEED,
    STATUSES,
    main,
    make_baseline,
    make_new,
)

BASELINE_COLUMNS = [
    "device_id", "timestamp", "temperature_c", "humidity_pct",
    "battery_pct", "signal_dbm", "firmware_version", "status",
]


@pytest.fixture(scope="module")
def baseline():
    return make_baseline()


@pytest.fixture(scope="module")
def new():
    return make_new()


# --- constants -----------------------------------------------------------

def test_constants():
    assert N_ROWS == 5000
    assert (BASE_SEED, NEW_SEED) == (42, 7)
    assert len(DEVICE_IDS) == 200
    assert DEVICE_IDS[0] == "AH-00001" and DEVICE_IDS[-1] == "AH-00200"
    assert FIRMWARES == ["v1.4.2", "v1.5.0", "v2.0.1", "v2.1.0"]
    assert STATUSES == ["online", "offline", "maintenance"]


# --- baseline: the clean batch -------------------------------------------

def test_baseline_shape_and_schema(baseline):
    assert baseline.shape == (5000, 8)
    assert list(baseline.columns) == BASELINE_COLUMNS


def test_baseline_sorted_by_timestamp(baseline):
    assert baseline["timestamp"].is_monotonic_increasing
    assert baseline["timestamp"].min() >= pd.Timestamp("2026-06-01")


def test_baseline_values_in_range(baseline):
    assert baseline["humidity_pct"].dropna().between(5, 95).all()
    assert baseline["battery_pct"].between(0, 100).all()
    assert baseline["signal_dbm"].between(-100, -20).all()
    # temperature is unclipped normal(22, 3): mean near 22, no wild values
    assert baseline["temperature_c"].mean() == pytest.approx(22.0, abs=0.5)
    assert baseline["temperature_c"].between(5, 40).all()


def test_baseline_categories(baseline):
    assert set(baseline["device_id"]) <= set(DEVICE_IDS)
    assert set(baseline["firmware_version"]) == set(FIRMWARES)
    assert set(baseline["status"]) == set(STATUSES)
    # mostly online, per the 0.85/0.10/0.05 mix
    online = (baseline["status"] == "online").mean()
    assert 0.80 < online < 0.90


def test_baseline_only_tiny_humidity_missingness(baseline):
    nulls = baseline.isna().sum()
    assert nulls.drop("humidity_pct").sum() == 0
    assert 0 < nulls["humidity_pct"] < 50  # ~0.2% of 5000


def test_baseline_has_no_duplicates(baseline):
    assert baseline.duplicated().sum() == 0


def test_baseline_deterministic_and_seed_sensitive():
    pd.testing.assert_frame_equal(make_baseline(500), make_baseline(500))
    assert not make_baseline(500, seed=1)["temperature_c"].equals(
        make_baseline(500, seed=2)["temperature_c"]
    )


# --- new batch: the six injected defects ---------------------------------

def test_new_shape_and_schema_drift(new):
    # 5000 rows + 100 duplicates; status renamed, signal_quality added
    assert new.shape == (5100, 9)
    assert "status" not in new.columns
    assert "device_status" in new.columns
    assert "signal_quality" in new.columns
    assert set(new["signal_quality"]) == {"good", "fair", "poor"}
    assert set(new["device_status"]) == set(STATUSES)


def test_new_missing_value_spike(new):
    for col in ("temperature_c", "humidity_pct"):
        frac = new[col].isna().mean()
        assert 0.05 < frac < 0.11  # injected ~8%
    assert new.drop(columns=["temperature_c", "humidity_pct"]).isna().sum().sum() == 0


def test_new_out_of_range_values(new):
    assert (new["humidity_pct"] > 100).sum() >= 100  # 120 injected (+ dupes)
    assert new["humidity_pct"].max() <= 135
    assert (new["battery_pct"] < 0).sum() >= 80  # 90 injected (+ dupes)
    assert new["battery_pct"].min() >= -12


def test_new_exact_duplicate_rows(new):
    assert new.duplicated().sum() == 100  # 2% of 5000


def test_new_temperature_shift(baseline, new):
    shift = new["temperature_c"].mean() - baseline["temperature_c"].mean()
    assert shift == pytest.approx(6.0, abs=0.5)


def test_new_deterministic_and_custom_size():
    pd.testing.assert_frame_equal(make_new(1000), make_new(1000))
    assert make_new(1000).shape == (1020, 9)  # +2% duplicates


# --- main(): writes both CSVs --------------------------------------------

def test_main_writes_both_csvs(tmp_path, monkeypatch):
    import src.generate_data as gen

    base_path = tmp_path / "baseline.csv"
    new_path = tmp_path / "new.csv"
    monkeypatch.setattr(gen, "BASELINE_PATH", str(base_path))
    monkeypatch.setattr(gen, "NEW_PATH", str(new_path))
    main()
    assert pd.read_csv(base_path).shape == (5000, 8)
    assert pd.read_csv(new_path).shape == (5100, 9)
