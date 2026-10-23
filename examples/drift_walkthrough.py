"""Walkthrough of the data-quality-monitor drift workflow.

Builds two small synthetic batches entirely in memory — a clean baseline
and a new batch with INJECTED defects (known ground truth) — then runs the
monitor's own building blocks over them:

  profile.profile_dataframe   -> per-column completeness / validity / uniqueness
  drift.column_drift          -> PSI + KS / chi-square per shared column
  drift.schema_diff           -> added / removed / renamed columns
  report.quality_score        -> single 0-100 score per batch
  report.failed_checks        -> thresholded check failures

Everything is printed and checked against the injected ground truth, so you
can see the monitor catch each defect. Runs in seconds, writes nothing to
disk. Run from the repo root:

    python examples/drift_walkthrough.py

All data is synthetic - no real devices or companies are involved.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from drift import column_drift, schema_diff
from profile import profile_dataframe
from report import failed_checks, quality_score

N = 2_000
BASE_SEED = 42
NEW_SEED = 7
DEVICE_IDS = [f"AH-{i:05d}" for i in range(1, 201)]
FIRMWARES = ["v1.4.2", "v1.5.0", "v2.0.1", "v2.1.0"]
STATUSES = ["online", "offline", "maintenance"]


def make_baseline(n: int = N, seed: int = BASE_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "device_id": rng.choice(DEVICE_IDS, size=n),
        "temperature_c": np.round(rng.normal(22.0, 3.0, n), 2),
        "humidity_pct": np.round(rng.normal(45.0, 8.0, n).clip(5, 95), 2),
        "battery_pct": np.round(rng.normal(78.0, 12.0, n).clip(0, 100), 1),
        "signal_dbm": np.round(rng.normal(-62.0, 8.0, n).clip(-100, -20), 1),
        "firmware_version": rng.choice(FIRMWARES, size=n, p=[0.1, 0.3, 0.4, 0.2]),
        "status": rng.choice(STATUSES, size=n, p=[0.85, 0.10, 0.05]),
    })


def make_degraded(n: int = N, seed: int = NEW_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "device_id": rng.choice(DEVICE_IDS, size=n),
        # defect 6: temperature mean shifted +6 deg C
        "temperature_c": np.round(rng.normal(28.0, 3.5, n), 2),
        "humidity_pct": np.round(rng.normal(45.0, 8.0, n).clip(5, 95), 2),
        "battery_pct": np.round(rng.normal(78.0, 12.0, n).clip(0, 100), 1),
        "signal_dbm": np.round(rng.normal(-62.0, 8.0, n).clip(-100, -20), 1),
        "firmware_version": rng.choice(FIRMWARES, size=n, p=[0.1, 0.3, 0.4, 0.2]),
        "status": rng.choice(STATUSES, size=n, p=[0.85, 0.10, 0.05]),
    })
    # defect 1: missing-value spike in temperature_c (~10%)
    df.loc[rng.random(n) < 0.10, "temperature_c"] = np.nan
    # defect 2: out-of-range humidity values (up to ~130%)
    bad = rng.random(n) < 0.05
    df.loc[bad, "humidity_pct"] = np.round(rng.uniform(101, 130, int(bad.sum())), 2)
    # defect 5: brand-new unexpected column
    df["signal_quality"] = rng.choice(["good", "fair", "poor"], size=n, p=[0.7, 0.2, 0.1])
    # defect 4: column renamed status -> device_status (same values)
    df = df.rename(columns={"status": "device_status"})
    # defect 3: ~2% exact duplicate rows
    dups = df.sample(frac=0.02, random_state=seed)
    return pd.concat([df, dups], ignore_index=True)


def main() -> None:
    baseline = make_baseline()
    new = make_degraded()
    print(f"baseline: {len(baseline)} rows x {baseline.shape[1]} cols")
    print(f"new:      {len(new)} rows x {new.shape[1]} cols\n")

    prof_base = profile_dataframe(baseline, "baseline")
    prof_new = profile_dataframe(new, "new")
    score_base, score_new = quality_score(prof_base), quality_score(prof_new)
    print(f"quality score: baseline {score_base}  ->  new {score_new}")

    print("\nfailed checks (new batch):")
    fails = [f for f in failed_checks(prof_new) if f["batch"] == "new"]
    for f in fails:
        print(f"  - {f['column']} {f['check']}: {f['value']} (threshold {f['threshold']})")

    print("\ndrift findings (shared columns):")
    shared = [c for c in baseline.columns if c in new.columns]
    results = [column_drift(baseline, new, c) for c in shared]
    for r in results:
        extra = ""
        p = r.get("p_value")
        if p is not None:
            p_str = f"{p:.3g}" if p >= 1e-4 else f"{p:.1e}"
            extra = f", {'KS' if r['type'] == 'numeric' else 'chi2'} p={p_str}"
        print(f"  - {r['column']}: PSI {r['psi']} ({r['psi_band']}){extra}")

    print("\nschema diff:")
    diff = schema_diff(baseline, new)
    print(f"  added:   {diff['added']}")
    print(f"  removed: {diff['removed']}")
    print(f"  renamed: {[(r['from'], r['to']) for r in diff['renamed']]}")

    print("\nground-truth verification:")
    temp = next(r for r in results if r["column"] == "temperature_c")
    checks = {
        "missing spike caught (temperature_c completeness < 95%)":
            any(f["column"] == "temperature_c" and f["check"] == "completeness" for f in fails),
        "out-of-range caught (humidity_pct validity < 99%)":
            any(f["column"] == "humidity_pct" and f["check"] == "validity" for f in fails),
        "duplicates caught (dataset duplicate_pct > 1)":
            any(f["check"] == "duplicates" for f in fails),
        "temperature shift flagged significant (PSI > 0.25)":
            temp["psi_band"] == "significant",
        "rename detected (status -> device_status)":
            any(r["from"] == "status" and r["to"] == "device_status" for r in diff["renamed"]),
        "new column listed (signal_quality)":
            "signal_quality" in diff["added"],
        "quality score dropped":
            score_new < score_base,
    }
    for label, ok in checks.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {label}")
    assert all(checks.values()), "a defect was missed - check the monitor"
    print("\nall injected defects detected.")


if __name__ == "__main__":
    main()
