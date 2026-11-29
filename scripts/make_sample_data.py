"""Create a small, clean, timestamp-aligned rainfall/discharge sample."""

import argparse
from pathlib import Path

import pandas as pd


def _read_source(path: Path, time_column: str | None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError(f"Source file is empty: {path}")
    selected_time = time_column or ("time" if "time" in frame.columns else frame.columns[0])
    if selected_time not in frame.columns:
        raise ValueError(f"Timestamp column {selected_time!r} not found in {path.name}.")
    frame = frame.rename(columns={selected_time: "time"})
    frame["time"] = pd.to_datetime(frame["time"], errors="raise")
    if frame["time"].duplicated().any():
        raise ValueError(f"Source file has duplicate timestamps: {path.name}")
    return frame.sort_values("time").reset_index(drop=True)


def make_sample(
    rainfall_file: Path,
    discharge_file: Path,
    output_dir: Path,
    rows: int = 1500,
    rainfall_stations: list[str] | None = None,
    target_column: str = "lobith_q",
    rainfall_time_column: str | None = None,
    discharge_time_column: str | None = None,
) -> tuple[Path, Path]:
    """Write the first complete, consecutive hourly overlap of the two sources."""
    if rows < 49:
        raise ValueError("Sample size must be at least 49 rows for a 48-hour forecast.")

    rainfall = _read_source(rainfall_file, rainfall_time_column)
    discharge = _read_source(discharge_file, discharge_time_column)
    stations = rainfall_stations or [
        column for column in rainfall.columns if column != "time"
    ][:1]
    if not 1 <= len(stations) <= 2:
        raise ValueError("Select one or two rainfall station columns.")
    missing_rainfall = [column for column in stations if column not in rainfall.columns]
    if missing_rainfall:
        raise ValueError(f"Rainfall columns not found: {', '.join(missing_rainfall)}")
    if target_column not in discharge.columns:
        raise ValueError(f"Discharge target column not found: {target_column}")

    rainfall = rainfall[["time", *stations]].copy()
    discharge = discharge[["time", target_column]].copy()
    for frame, columns in (
        (rainfall, stations),
        (discharge, [target_column]),
    ):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    overlap = rainfall.merge(discharge, on="time", how="inner", validate="one_to_one")
    complete = overlap[["time", *stations, target_column]].notna().all(axis=1)
    hourly = overlap["time"].diff().dt.total_seconds().eq(3600)
    valid_row = complete & (hourly | overlap.index.to_series().eq(0))
    valid_array = valid_row.to_numpy()

    start = None
    run_length = 0
    for index, valid in enumerate(valid_array):
        run_length = run_length + 1 if valid else 0
        if run_length >= rows:
            start = index - rows + 1
            break
    if start is None:
        raise ValueError(
            f"Could not find {rows} consecutive hourly overlapping rows with complete values."
        )

    sample = overlap.iloc[start : start + rows].copy()
    if len(sample) != rows:
        raise RuntimeError("Internal error while selecting the requested sample length.")

    output_dir.mkdir(parents=True, exist_ok=True)
    rainfall_path = output_dir / "sample_rainfall.csv"
    discharge_path = output_dir / "sample_discharge.csv"
    sample[["time", *stations]].to_csv(rainfall_path, index=False)
    sample[["time", target_column]].to_csv(discharge_path, index=False)
    return rainfall_path, discharge_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rainfall-file", required=True, type=Path)
    parser.add_argument("--discharge-file", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--rows", type=int, default=1500)
    parser.add_argument("--rainfall-stations", default="Sieg")
    parser.add_argument("--target-column", default="lobith_q")
    parser.add_argument("--rainfall-time-column")
    parser.add_argument("--discharge-time-column")
    return parser.parse_args()


if __name__ == "__main__":
    options = _parse_args()
    written = make_sample(
        options.rainfall_file,
        options.discharge_file,
        options.output_dir,
        rows=options.rows,
        rainfall_stations=[
            item.strip() for item in options.rainfall_stations.split(",") if item.strip()
        ],
        target_column=options.target_column,
        rainfall_time_column=options.rainfall_time_column,
        discharge_time_column=options.discharge_time_column,
    )
    print(f"Wrote {written[0]} and {written[1]}")
