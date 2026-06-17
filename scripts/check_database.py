"""
Sanity checks on the final database.csv.

Run after Stage 2b. Prints a per-check report and exits non-zero if any
hard-failure check fails.

Checks
------
1. Phase I plates (no version suffix) have all 6 expected light regimes.
2. Phase II plates (e.g. 30v1/30v2/30v3) have all 8 expected light regimes,
   and every Phase II plate group has all three replicates v1/v2/v3.
3. Each (plate, measurement, start_date) row's measurement_time_* intervals
   match the expected interval set for its labeled light_regime
   (catches mislabeled regimes).
4. WT Fv/Fm per (plate, measurement) is within tolerance of the expected
   reference value.

Usage
-----
    python scripts/check_database.py
    python scripts/check_database.py --db output/database_creation/database.csv
    python scripts/check_database.py --wt-target 0.6 --wt-tol 0.05
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from chlamy_impi.database_creation.constants import (
    get_time_regime_to_expected_intervals,
)

PHASE1_REGIMES = {
    "1min-1min", "20h_HL", "20h_ML", "2h-2h", "10min-10min", "30s-30s",
}
PHASE2_REGIMES = PHASE1_REGIMES | {"1min-5min", "5min-5min"}
PHASE2_REPLICATES = {"v1", "v2", "v3"}
WT_IDS = {"WT", "WT CLiP"}

# Fraction of a row's intervals that must fall in an expected band before
# the row is considered consistently labeled.
INTERVAL_MATCH_THRESHOLD = 0.9


def is_phase2_plate(plate: str) -> bool:
    return "v" in plate


def split_phase2_plate(plate: str) -> tuple[str, str]:
    """`30v1` -> (`30`, `v1`). Caller must check is_phase2_plate first."""
    base, version = plate.split("v", 1)
    return base, "v" + version


def check_phase1_regimes(df: pd.DataFrame) -> tuple[int, list[str]]:
    """Phase I plates should have all 6 regimes."""
    issues: list[str] = []
    phase1 = df[~df["plate"].apply(is_phase2_plate)]
    grouped = phase1.groupby("plate")["light_regime"].apply(lambda s: set(s.dropna()))
    for plate, regimes in grouped.items():
        missing = PHASE1_REGIMES - regimes
        extra = regimes - PHASE1_REGIMES
        if missing:
            issues.append(f"Plate {plate}: missing {sorted(missing)}")
        if extra:
            issues.append(f"Plate {plate}: extra/unexpected regimes {sorted(extra)}")
    return len(grouped), issues


def check_phase2_triplicates(df: pd.DataFrame) -> tuple[int, list[str]]:
    """Phase II plate groups must have v1/v2/v3, each with all 8 regimes."""
    issues: list[str] = []
    phase2 = df[df["plate"].apply(is_phase2_plate)]
    by_group: dict[str, dict[str, set[str]]] = defaultdict(dict)
    for plate, sub in phase2.groupby("plate"):
        base, version = split_phase2_plate(plate)
        by_group[base][version] = set(sub["light_regime"].dropna())
    for base, versions in sorted(by_group.items()):
        missing_reps = PHASE2_REPLICATES - set(versions.keys())
        if missing_reps:
            issues.append(f"Plate group {base}: missing replicate(s) {sorted(missing_reps)}")
        for ver in sorted(versions):
            regimes = versions[ver]
            missing = PHASE2_REGIMES - regimes
            extra = regimes - PHASE2_REGIMES
            if missing:
                issues.append(f"Plate {base}{ver}: missing {sorted(missing)}")
            if extra:
                issues.append(f"Plate {base}{ver}: extra/unexpected regimes {sorted(extra)}")
    return len(by_group), issues


def _intervals_seconds(row: pd.Series, mt_cols: list[str]) -> np.ndarray:
    """Pairwise intervals (s) from populated measurement_time_* in `row`."""
    raw = [row[c] for c in mt_cols]
    ts = pd.to_datetime([t for t in raw if pd.notna(t)], errors="coerce")
    ts = ts.dropna() if hasattr(ts, "dropna") else pd.DatetimeIndex(ts)
    if len(ts) < 2:
        return np.array([])
    return ts.to_series().diff().dropna().dt.total_seconds().to_numpy()


def _interval_in_bands(interval: float, bands: set[tuple]) -> bool:
    for lo, hi in bands:
        if lo <= interval <= hi:
            return True
    return False


def check_regime_labels(df: pd.DataFrame) -> tuple[int, list[str]]:
    """Check that each row's interval pattern matches its labeled regime.

    A row is "consistent" if at least INTERVAL_MATCH_THRESHOLD of its
    intervals fall within an expected band for the labeled regime AND
    no other regime has a strictly higher match fraction.
    """
    issues: list[str] = []
    expected = get_time_regime_to_expected_intervals()
    mt_cols = sorted(
        [c for c in df.columns if c.startswith("measurement_time_")],
        key=lambda c: int(c.rsplit("_", 1)[-1]),
    )

    keys = ["plate", "measurement", "start_date"]
    one_per_run = df.drop_duplicates(subset=keys)
    n_checked = 0
    for _, row in one_per_run.iterrows():
        regime = row.get("light_regime")
        if pd.isna(regime) or regime not in expected:
            continue
        intervals = _intervals_seconds(row, mt_cols)
        if intervals.size == 0:
            continue
        n_checked += 1

        fractions = {
            r: float(np.mean([_interval_in_bands(x, bands) for x in intervals]))
            for r, bands in expected.items()
        }
        labeled_frac = fractions[regime]
        best_regime, best_frac = max(fractions.items(), key=lambda kv: kv[1])

        if labeled_frac < INTERVAL_MATCH_THRESHOLD:
            label = f"{row['plate']}/{row['measurement']}/{row['start_date']}"
            if best_frac > labeled_frac + 1e-6 and best_regime != regime:
                issues.append(
                    f"{label}: labeled '{regime}' "
                    f"(match={labeled_frac:.0%}) but pattern best matches "
                    f"'{best_regime}' (match={best_frac:.0%})"
                )
            else:
                issues.append(
                    f"{label}: labeled '{regime}' but only "
                    f"{labeled_frac:.0%} of intervals fall in the expected bands"
                )
    return n_checked, issues


def check_wt_fv_fm(
    df: pd.DataFrame, target: float, tol: float
) -> tuple[int, list[str], pd.DataFrame]:
    """Per (plate, measurement), WT mean Fv/Fm should be within `tol` of `target`."""
    wt = df[df["mutant_ID"].isin(WT_IDS) & df["fv_fm"].notna()]
    if wt.empty:
        return 0, ["no WT rows found"], pd.DataFrame()
    agg = (
        wt.groupby(["plate", "measurement", "start_date", "light_regime"])["fv_fm"]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    agg["deviation"] = agg["mean"] - target
    agg["abs_deviation"] = agg["deviation"].abs()
    out_of_range = agg[agg["abs_deviation"] > tol].sort_values(
        "abs_deviation", ascending=False
    )
    issues = [
        f"{row.plate}/{row.measurement}/{row.start_date} ({row.light_regime}): "
        f"WT mean Fv/Fm = {row['mean']:.3f} "
        f"(n={int(row['count'])}, dev={row['deviation']:+.3f})"
        for _, row in out_of_range.iterrows()
    ]
    return len(agg), issues, agg


def _print_section(title: str, n_checked: int, issues: list[str], limit: int = 50) -> None:
    print(f"\n=== {title} ===")
    print(f"  checked: {n_checked}")
    if not issues:
        print("  PASS")
        return
    print(f"  FAIL: {len(issues)} issue(s)")
    for line in issues[:limit]:
        print(f"    - {line}")
    if len(issues) > limit:
        print(f"    ... and {len(issues) - limit} more")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        default=str(REPO_ROOT / "output" / "database_creation" / "database.csv"),
        help="Path to database.csv",
    )
    parser.add_argument("--wt-target", type=float, default=0.6,
                        help="Expected WT Fv/Fm (default: 0.6)")
    parser.add_argument("--wt-tol", type=float, default=0.05,
                        help="Allowed |dev| from target (default: 0.05)")
    parser.add_argument("--issue-limit", type=int, default=50,
                        help="Max issues to print per section (default: 50)")
    args = parser.parse_args()

    print(f"Loading {args.db} ...")
    df = pd.read_csv(args.db, low_memory=False)
    df["plate"] = df["plate"].astype(str)
    print(f"Loaded {len(df):,} rows × {len(df.columns)} cols")

    n1, issues1 = check_phase1_regimes(df)
    _print_section("Check 1 — Phase I plates have 6 regimes", n1, issues1, args.issue_limit)

    n2, issues2 = check_phase2_triplicates(df)
    _print_section(
        "Check 2 — Phase II plate groups have v1/v2/v3 each with 8 regimes",
        n2, issues2, args.issue_limit,
    )

    n3, issues3 = check_regime_labels(df)
    _print_section(
        "Check 3 — Light-regime label matches measurement_time intervals",
        n3, issues3, args.issue_limit,
    )

    n4, issues4, _ = check_wt_fv_fm(df, args.wt_target, args.wt_tol)
    _print_section(
        f"Check 4 — WT Fv/Fm within {args.wt_target:.3f} ± {args.wt_tol:.3f}",
        n4, issues4, args.issue_limit,
    )

    total_issues = sum(len(x) for x in (issues1, issues2, issues3, issues4))
    print(f"\nTotal issues across all checks: {total_issues}")
    return 0 if total_issues == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
