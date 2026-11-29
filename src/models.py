"""CPU forecasting implementations used by the benchmark."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def arx_forecast(
    target_history: np.ndarray,
    rainfall_history: np.ndarray,
    rainfall_future: np.ndarray,
    horizon: int,
    lags: int = 24,
) -> np.ndarray:
    """Fit a ridge ARX model and recursively forecast with known future rainfall."""
    target_history = np.asarray(target_history, dtype=float)
    rainfall_history = np.asarray(rainfall_history, dtype=float)
    rainfall_future = np.asarray(rainfall_future, dtype=float)
    if rainfall_history.ndim == 1:
        rainfall_history = rainfall_history[:, None]
    if rainfall_future.ndim == 1:
        rainfall_future = rainfall_future[:, None]
    if len(target_history) <= lags:
        raise ValueError(
            f"ARX requires more than {lags} training observations.")
    if (
        len(rainfall_history) != len(target_history)
        or len(rainfall_future) != horizon
        or rainfall_history.shape[1] != rainfall_future.shape[1]
    ):
        raise ValueError(
            "ARX target/rainfall lengths do not match the requested horizon.")

    features, values = [], []
    for index in range(lags, len(target_history)):
        features.append(
            np.concatenate(
                (
                    target_history[index - lags: index][::-1],
                    rainfall_history[index - lags: index + 1][::-1].ravel(),
                )
            )
        )
        values.append(target_history[index])

    estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    estimator.fit(np.asarray(features), np.asarray(values))

    history = target_history.tolist()
    rainfall = np.vstack((rainfall_history, rainfall_future))
    predictions = []
    for index in range(len(target_history), len(target_history) + horizon):
        row = np.concatenate(
            (
                np.asarray(history[-lags:][::-1]),
                rainfall[index - lags: index + 1][::-1].ravel(),
            )
        ).reshape(1, -1)
        prediction = float(estimator.predict(row)[0])
        predictions.append(prediction)
        history.append(prediction)
    return np.asarray(predictions)


def chronos_forecast(context: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast with the compact Chronos checkpoint on CPU."""
    import torch
    from chronos import ChronosPipeline

    pipeline = ChronosPipeline.from_pretrained(
        "amazon/chronos-t5-tiny",
        device_map="cpu",
        torch_dtype=torch.float32,
    )
    with torch.inference_mode():
        samples = pipeline.predict(
            torch.as_tensor(np.asarray(
                context, dtype=np.float32), device="cpu"),
            prediction_length=horizon,
        )
    return samples[0].mean(dim=0).cpu().numpy()


def timesfm_forecast(context: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast with TimesFM 2.5's PyTorch checkpoint on CPU."""
    import torch
    import timesfm

    torch.set_default_device("cpu")
    model = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch",
        torch_compile=False,
    )
    model.compile(
        timesfm.ForecastConfig(
            max_context=512,
            max_horizon=horizon,
            normalize_inputs=True,
            use_continuous_quantile_head=True,
        )
    )
    point_forecast, _ = model.forecast(
        horizon=horizon,
        inputs=[np.asarray(context, dtype=np.float32)],
    )
    return np.asarray(point_forecast[0][:horizon], dtype=float)


def autogluon_catboost_forecast(
    training_data: pd.DataFrame,
    future_data: pd.DataFrame,
    target_column: str,
    rainfall_columns: list[str],
    horizon: int,
) -> np.ndarray:
    """Fit AutoGluon Chronos with its CatBoost known-covariate regressor on CPU."""
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

    if len(future_data) != horizon:
        raise ValueError(
            "Future covariate rows do not match the forecast horizon.")

    train_frame = training_data[[
        "time", target_column, *rainfall_columns]].copy()
    train_frame.insert(0, "item_id", "river")
    future_frame = future_data[["time", *rainfall_columns]].copy()
    future_frame.insert(0, "item_id", "river")

    train_series = TimeSeriesDataFrame.from_data_frame(
        train_frame,
        id_column="item_id",
        timestamp_column="time",
    )
    future_covariates = TimeSeriesDataFrame.from_data_frame(
        future_frame,
        id_column="item_id",
        timestamp_column="time",
    )

    with tempfile.TemporaryDirectory(
        prefix="river-flow-autogluon-",
        ignore_cleanup_errors=True,
    ) as model_dir:
        predictor = TimeSeriesPredictor(
            prediction_length=horizon,
            target=target_column,
            known_covariates_names=rainfall_columns,
            eval_metric="MASE",
            path=str(Path(model_dir) / "predictor"),
        )
        try:
            predictor.fit(
                train_series,
                hyperparameters={
                    "Chronos": {
                        "model_path": "bolt_mini",
                        "covariate_regressor": "CAT",
                        "device": "cpu",
                    }
                },
                time_limit=300,
                verbosity=0,
            )
            forecast = predictor.predict(
                train_series,
                known_covariates=future_covariates,
            )
        finally:
            logger = logging.getLogger("autogluon")
            model_path = Path(model_dir).resolve()
            for handler in logger.handlers[:]:
                if isinstance(handler, logging.FileHandler):
                    try:
                        Path(handler.baseFilename).resolve(
                        ).relative_to(model_path)
                    except ValueError:
                        continue
                    logger.removeHandler(handler)
                    handler.close()
    return forecast["mean"].to_numpy(dtype=float)[:horizon]
