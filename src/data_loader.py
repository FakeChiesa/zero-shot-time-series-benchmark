"""Loading and validation for the paired hourly rainfall and discharge data."""

from pathlib import Path

import pandas as pd


def _read_hourly_csv(path: Path, label: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"{label} file is empty: {path}")

    time_column = "time" if "time" in frame.columns else frame.columns[0]
    frame = frame.rename(columns={time_column: "time"})
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    if frame["time"].duplicated().any():
        raise ValueError(f"{label} file contains duplicate timestamps.")
    return frame.sort_values("time").reset_index(drop=True)


def load_hourly_data(
    rainfall_path: str | Path,
    discharge_path: str | Path,
    target_column: str = "lobith_q",
) -> tuple[pd.DataFrame, list[str]]:
    """Load, validate, and join rainfall with the discharge target by timestamp."""
    rainfall = _read_hourly_csv(Path(rainfall_path), "Rainfall")
    discharge = _read_hourly_csv(Path(discharge_path), "Discharge")

    if target_column not in discharge.columns:
        raise ValueError(
            f"Discharge target column {target_column!r} is missing; "
            f"available columns: {list(discharge.columns)}"
        )
    rainfall_columns = [column for column in rainfall.columns if column != "time"]
    if not rainfall_columns:
        raise ValueError("Rainfall file must contain at least one station column.")

    for frame, columns, label in (
        (rainfall, rainfall_columns, "rainfall"),
        (discharge, [target_column], "discharge"),
    ):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[columns].isna().any().any():
            raise ValueError(f"{label.capitalize()} data contains missing or nonnumeric values.")

    joined = rainfall.merge(
        discharge[["time", target_column]],
        on="time",
        how="inner",
        validate="one_to_one",
    ).sort_values("time").reset_index(drop=True)
    if joined.empty:
        raise ValueError("Rainfall and discharge files have no matching timestamps.")
    if len(joined) > 1 and not (
        joined["time"].diff().dropna().dt.total_seconds() == 3600
    ).all():
        raise ValueError("Matched observations must be consecutive hourly timestamps.")

    return joined, rainfall_columns
