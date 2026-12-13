"""Unit tests for src/report.py (quality score, failed checks, findings).

report.py imports its siblings as top-level modules (``from profile import
...``) because it is run as ``python src/report.py``, so the tests put src/
on sys.path and load it the same way run.py does.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))
_spec = importlib.util.spec_from_file_location("dq_report", SRC / "report.py")
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

ROOT = Path(__file__).resolve().parent.parent


def make_profile(columns=None, rows=100, duplicate_rows=0, duplicate_pct=0.0,
                 mean_completeness=1.0, mean_validity=1.0, batch="new"):
    return {
        "batch": batch,
        "rows": rows,
        "columns": columns or {},
        "summary": {
            "duplicate_rows": duplicate_rows,
            "duplicate_pct": duplicate_pct,
            "mean_completeness": mean_completeness,
            "mean_validity": mean_validity,
        },
    }


def col(completeness=1.0, validity=1.0, nulls=0, count=100, non_null=100):
    return {
        "completeness": completeness,
        "validity": validity,
        "nulls": nulls,
        "count": count,
        "non_null": non_null,
    }


# --- quality_score ---------------------------------------------------------

def test_weights_sum_to_one():
    assert report.W_COMP + report.W_VALID + report.W_DEDUP == pytest.approx(1.0)


def test_perfect_profile_scores_100():
    profile = make_profile(columns={"a": col()})
    assert report.quality_score(profile) == 100.0


def test_quality_score_weighted_formula():
    # 100 * (0.4*0.9 + 0.4*0.8 + 0.2*(1 - 10/100)) = 86.0
    profile = make_profile(
        columns={"a": col()}, rows=100, duplicate_rows=10,
        mean_completeness=0.9, mean_validity=0.8,
    )
    assert report.quality_score(profile) == 86.0


def test_quality_score_duplicate_rate_capped():
    profile = make_profile(
        columns={"a": col()}, rows=10, duplicate_rows=50,
        mean_completeness=0.0, mean_validity=0.0,
    )
    assert report.quality_score(profile) == 0.0


# --- failed_checks ---------------------------------------------------------

def test_failed_checks_clean_profile():
    profile = make_profile(columns={"a": col(), "b": col()})
    assert report.failed_checks(profile) == []


def test_failed_checks_completeness_and_validity():
    profile = make_profile(columns={
        "temperature_c": col(completeness=0.92, nulls=8),
        "humidity_pct": col(validity=0.97, non_null=100),
    })
    fails = report.failed_checks(profile)
    assert [(f["column"], f["check"]) for f in fails] == [
        ("temperature_c", "completeness"),
        ("humidity_pct", "validity"),
    ]
    assert fails[0]["threshold"] == report.FAILED_COMPLETENESS
    assert fails[0]["detail"] == "8 nulls of 100 rows"
    assert fails[1]["detail"] == "3 invalid non-null values"


def test_failed_checks_threshold_boundaries_not_flagged():
    profile = make_profile(
        columns={"a": col(completeness=0.95, validity=0.99)},
        duplicate_pct=1.0,
    )
    assert report.failed_checks(profile) == []


def test_failed_checks_duplicates():
    profile = make_profile(
        columns={"a": col()}, duplicate_rows=100, duplicate_pct=1.96,
    )
    fails = report.failed_checks(profile)
    assert len(fails) == 1
    assert fails[0]["column"] == "(dataset)"
    assert fails[0]["check"] == "duplicates"
    assert fails[0]["detail"] == "100 duplicate rows"


# --- drift_findings --------------------------------------------------------

def test_drift_findings_numeric_and_categorical():
    drift = {"columns": [
        {"column": "temperature_c", "type": "numeric", "psi": 2.69,
         "psi_band": "significant", "p_value": 0.0, "drifted": True},
        {"column": "status", "type": "categorical", "psi": 0.01,
         "psi_band": "no change", "p_value": 0.4, "drifted": False},
    ]}
    findings = report.drift_findings(drift)
    assert findings[0]["test"] == "ks" and findings[0]["drifted"] is True
    assert findings[1]["test"] == "chi2" and findings[1]["drifted"] is False


def test_drift_findings_significant_psi_counts_as_drifted():
    drift = {"columns": [
        {"column": "x", "type": "numeric", "psi": 0.3,
         "psi_band": "significant", "p_value": 0.2, "drifted": False},
    ]}
    assert report.drift_findings(drift)[0]["drifted"] is True


# --- plots -----------------------------------------------------------------

def test_plots_write_pngs(tmp_path):
    profile = make_profile(columns={"a": col(completeness=0.9), "b": col()})
    drift = {"columns": [
        {"column": "a", "type": "numeric", "psi": 0.3, "psi_band": "significant"},
        {"column": "b", "type": "numeric", "psi": 0.01, "psi_band": "no change"},
    ]}
    base = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    new = pd.DataFrame({"a": [5.0, 6.0, 7.0, 8.0]})
    for name, fn in [
        ("missingness.png", lambda p: report.plot_missingness(profile, p)),
        ("psi.png", lambda p: report.plot_psi(drift, p)),
        ("shift.png", lambda p: report.plot_shift(base, new, "a", p)),
    ]:
        path = tmp_path / name
        fn(path)
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# --- build_report: end to end on the committed demo data -------------------

def test_build_report_on_demo_data(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "PLOTS_DIR", tmp_path / "plots")
    out = tmp_path / "quality_report.json"
    result = report.build_report(
        str(ROOT / "data" / "baseline.csv"),
        str(ROOT / "data" / "new.csv"),
        str(out),
    )
    # the README's headline numbers, reproduced from the fixed-seed data
    assert result["scores"] == {"baseline": 99.99, "new": 98.7}
    assert result["checks_passed"] == {"baseline": "17/17", "new": "14/19"}
    assert len(result["failed_checks"]) == 5
    assert all(f["batch"] == "new" for f in result["failed_checks"])
    significant = [f["column"] for f in result["drift_findings"]
                   if f["psi_band"] == "significant"]
    assert significant == ["temperature_c"]
    assert result["schema_diff"]["added"] == ["signal_quality"]
    assert result["schema_diff"]["renamed"][0]["from"] == "status"
    assert json.loads(out.read_text())["scores"] == result["scores"]
    assert (tmp_path / "plots" / "missingness.png").exists()
    assert (tmp_path / "plots" / "psi.png").exists()
    assert (tmp_path / "plots" / "shift_temperature_c.png").exists()
