"""Run the CPU 48-hour river-flow benchmark."""

import argparse
import importlib.util
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from src.data_loader import load_hourly_data
from src.evaluate import score_forecast
from src.models import (
    arx_forecast,
    autogluon_catboost_forecast,
    chronos_forecast,
    timesfm_forecast,
)


HORIZON = 48
MODEL_FUNCTIONS = {
    "arx": "ARX",
    "chronos": "Chronos",
    "timesfm": "TimesFM",
    "autogluon-catboost": "AutoGluon Chronos + CatBoost",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick-test", action="store_true", help="Run one 48-hour forecast per model.")
    parser.add_argument("--rainfall", default="data/sample_rainfall.csv")
    parser.add_argument("--discharge", default="data/sample_discharge.csv")
    parser.add_argument("--target", default="lobith_q")
    parser.add_argument(
        "--models",
        default=",".join(MODEL_FUNCTIONS),
        help="Comma-separated model names: " + ", ".join(MODEL_FUNCTIONS),
    )
    return parser.parse_args()


def _validate_dependencies(models: list[str]) -> None:
    required = {
        "chronos": ("chronos",),
        "timesfm": ("timesfm",),
        "autogluon-catboost": ("autogluon.timeseries", "catboost"),
    }
    missing = []
    for model in models:
        for module in required.get(model, ()):
            try:
                available = importlib.util.find_spec(module) is not None
            except ModuleNotFoundError:
                available = False
            if not available:
                missing.append(module)
    if missing:
        packages = ", ".join(sorted(set(missing)))
        raise SystemExit(
            f"Missing model dependencies: {packages}. "
            "Install the requirements with `python -m pip install -r requirements.txt`."
        )


def main() -> None:
    args = _parse_args()
    if not args.quick_test:
        raise SystemExit("Use --quick-test to run the reproducible 48-hour benchmark.")

    requested = [name.strip() for name in args.models.split(",") if name.strip()]
    invalid = [name for name in requested if name not in MODEL_FUNCTIONS]
    if invalid:
        raise ValueError(f"Unknown model(s): {', '.join(invalid)}")
    if not requested:
        raise ValueError("Select at least one model.")
    _validate_dependencies(requested)

    data, rainfall_columns = load_hourly_data(
        args.rainfall,
        args.discharge,
        target_column=args.target,
    )
    if len(data) <= HORIZON + 24:
        raise ValueError(f"At least {HORIZON + 25} matched hourly rows are required.")

    split = len(data) - HORIZON
    target_history = data[args.target].to_numpy(dtype=float)[:split]
    rainfall_history = data[rainfall_columns].to_numpy(dtype=float)[:split]
    rainfall_future = data[rainfall_columns].to_numpy(dtype=float)[split:]
    actual = data[args.target].to_numpy(dtype=float)[split:]

    print(f"Forecasting {HORIZON} hours with CPU; training rows: {split}.")
    results = []
    for name in requested:
        if name == "arx":
            predicted = arx_forecast(
                target_history,
                rainfall_history,
                rainfall_future,
                HORIZON,
            )
        elif name == "chronos":
            predicted = chronos_forecast(target_history, HORIZON)
        elif name == "timesfm":
            predicted = timesfm_forecast(target_history, HORIZON)
        else:
            predicted = autogluon_catboost_forecast(
                data.iloc[:split],
                data.iloc[split:],
                args.target,
                rainfall_columns,
                HORIZON,
            )
        results.append((MODEL_FUNCTIONS[name], score_forecast(actual, predicted)))

    print(f"Test interval: {data['time'].iloc[split]} to {data['time'].iloc[-1]}")
    print(f"{'Model':<32} {'MAE':>12} {'RMSE':>12} {'NSE':>12}")
    for name, metrics in results:
        print(
            f"{name:<32} {metrics['MAE']:>12.4f} "
            f"{metrics['RMSE']:>12.4f} {metrics['NSE']:>12.4f}"
        )


if __name__ == "__main__":
    main()
