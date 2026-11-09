"""Data audit for C-MAPSS: summary numbers to read before any modelling.

Run from the repo root:  PYTHONPATH=src python -m loader.audit
Prints a markdown report (numbers only, no raw data).
"""

from pathlib import Path

import pandas as pd

from . import cmapss


def engine_lengths(df: pd.DataFrame) -> pd.Series:
    """Number of cycles recorded per engine (last cycle number), indexed by unit."""
    return df.groupby("unit")["cycle"].max()


def operating_conditions(df: pd.DataFrame) -> pd.Series:
    """Row counts per distinct operating-condition combination.

    Settings carry small noise, so they are rounded first (setting_1 and
    setting_3 to whole numbers, setting_2 to 2 decimals). The rounding is a
    choice of this audit; check the printed combinations by eye.
    """
    keys = pd.DataFrame(
        {
            "setting_1": df["setting_1"].round(0) + 0.0,
            "setting_2": df["setting_2"].round(2) + 0.0,
            "setting_3": df["setting_3"].round(0) + 0.0,
        }
    )
    return keys.value_counts().sort_index()


def constant_columns(df: pd.DataFrame) -> list[str]:
    """Settings and sensors with a single value in the whole table."""
    cols = cmapss.SETTING_COLS + cmapss.SENSOR_COLS
    return [c for c in cols if df[c].nunique() == 1]


def _spread(s: pd.Series) -> tuple[float, float, float]:
    return float(s.min()), float(s.median()), float(s.max())


def audit_subset(subset: str, raw_dir: Path | None = None) -> dict:
    train = cmapss.load_split(subset, "train", raw_dir)
    test = cmapss.load_split(subset, "test", raw_dir)
    rul = cmapss.load_rul(subset, raw_dir)
    train_len = engine_lengths(train)
    test_len = engine_lengths(test)
    test_full_life = test_len + rul  # aligned on unit number
    return {
        "subset": subset,
        "train_engines": int(len(train_len)),
        "train_rows": int(len(train)),
        "train_life": _spread(train_len),
        "test_engines": int(len(test_len)),
        "test_rows": int(len(test)),
        "test_observed": _spread(test_len),
        "test_rul": _spread(rul),
        "test_full_life": _spread(test_full_life),
        "conditions_train": operating_conditions(train),
        "conditions_test": operating_conditions(test),
        "constant_in_train": constant_columns(train),
        "duplicate_unit_cycle_rows": int(
            train.duplicated(["unit", "cycle"]).sum() + test.duplicated(["unit", "cycle"]).sum()
        ),
    }


def _fmt(spread: tuple[float, float, float]) -> str:
    lo, med, hi = spread
    return f"min {lo:g}, median {med:g}, max {hi:g}"


def format_report(results: list[dict]) -> str:
    lines = ["# C-MAPSS data audit (numbers only)", ""]
    for r in results:
        lines += [
            f"## {r['subset']}",
            f"- Train: {r['train_engines']} engines, {r['train_rows']} rows; cycles per engine: {_fmt(r['train_life'])}",
            f"- Test: {r['test_engines']} engines, {r['test_rows']} rows; observed cycles per engine: {_fmt(r['test_observed'])}",
            f"- Test RUL values: {_fmt(r['test_rul'])}",
            f"- Test full life (observed + RUL): {_fmt(r['test_full_life'])}",
            f"- Distinct operating conditions: train {len(r['conditions_train'])}, test {len(r['conditions_test'])}",
            f"- Constant columns in train: {', '.join(r['constant_in_train']) or 'none'}",
            f"- Duplicate (unit, cycle) rows: {r['duplicate_unit_cycle_rows']}",
            "",
        ]
        if len(r["conditions_train"]) <= 10:
            lines.append("Train condition combinations (setting_1, setting_2, setting_3): rows")
            for key, n in r["conditions_train"].items():
                lines.append(f"  - {tuple(float(k) for k in key)}: {int(n)}")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    print(format_report([audit_subset(s) for s in cmapss.SUBSETS]))


if __name__ == "__main__":
    main()
