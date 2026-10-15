"""LSTM forecast of the S&P 500 closing price.

Install dependencies with:
	python -m pip install pandas numpy matplotlib yfinance scikit-learn tensorflow
"""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
import yfinance as yf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM


TICKER = "^GSPC"
START_DATE = "2010-01-01"
WINDOW = 30
TEST_SIZE = 60
FUTURE_HORIZON = 30
SEED = 42


def load_series() -> pd.Series:
	data = yf.download(
		TICKER,
		start=START_DATE,
		auto_adjust=False,
		progress=False,
		actions=False,
	)
	if data.empty:
		raise RuntimeError("Yahoo Finance returned no data. Check your internet connection.")
	close = data["Close"]
	if isinstance(close, pd.DataFrame):
		close = close.iloc[:, 0]
	close = close.rename("close").sort_index()
	close.index = pd.DatetimeIndex(close.index).astype("datetime64[ns]")
	missing = int(close.isna().sum())
	close = close.interpolate(method="time").ffill().bfill()
	print(f"Downloaded {len(close):,} observations for {TICKER}.")
	print(f"Missing closing prices handled: {missing}")
	if len(close) < 500:
		raise ValueError("The dataset must contain at least 500 observations.")
	return close


def make_sequences(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	features, targets, target_positions = [], [], []
	for position in range(window, len(values)):
		features.append(values[position - window : position])
		targets.append(values[position])
		target_positions.append(position)
	return (
		np.asarray(features, dtype=np.float32),
		np.asarray(targets, dtype=np.float32),
		np.asarray(target_positions),
	)


def build_model(units: int) -> Sequential:
	model = Sequential(
		[
			Input(shape=(WINDOW, 1)),
			LSTM(units, return_sequences=True),
			Dropout(0.2),
			LSTM(max(units // 2, 8)),
			Dense(1),
		]
	)
	model.compile(optimizer="adam", loss="mse")
	return model


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
	errors = actual - predicted
	return {
		"RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
		"MAE": float(mean_absolute_error(actual, predicted)),
		"MAPE": float(np.mean(np.abs(errors / actual)) * 100),
	}


def recursive_forecast(
	model: Sequential, last_window: np.ndarray, scaler: MinMaxScaler, horizon: int
) -> np.ndarray:
	window = last_window.copy()
	predictions = []
	for _ in range(horizon):
		next_value = float(model.predict(window.reshape(1, WINDOW, 1), verbose=0)[0, 0])
		predictions.append(next_value)
		window = np.append(window[1:], next_value)
	return scaler.inverse_transform(np.asarray(predictions).reshape(-1, 1)).ravel()


def main() -> None:
	np.random.seed(SEED)
	tf.random.set_seed(SEED)
	series = load_series()

	train_end = int(len(series) * 0.70)
	validation_end = int(len(series) * 0.85)
	if len(series) - validation_end < TEST_SIZE:
		validation_end = len(series) - TEST_SIZE

	scaler = MinMaxScaler()
	scaler.fit(series.iloc[:train_end].to_numpy().reshape(-1, 1))
	scaled = scaler.transform(series.to_numpy().reshape(-1, 1))
	features, targets, positions = make_sequences(scaled, WINDOW)

	train_mask = positions < train_end
	validation_mask = (positions >= train_end) & (positions < validation_end)
	test_mask = positions >= validation_end
	x_train, y_train = features[train_mask], targets[train_mask]
	x_validation, y_validation = features[validation_mask], targets[validation_mask]
	x_test, y_test = features[test_mask], targets[test_mask]
	print(
		f"Split sizes: train={len(x_train)}, validation={len(x_validation)}, "
		f"test={len(x_test)}"
	)

	experiments = [
		{"units": 32, "batch_size": 32, "epochs": 25},
		{"units": 64, "batch_size": 32, "epochs": 25},
	]
	results = []
	for config in experiments:
		tf.keras.backend.clear_session()
		model = build_model(config["units"])
		with warnings.catch_warnings():
			warnings.simplefilter("ignore")
			history = model.fit(
				x_train,
				y_train,
				validation_data=(x_validation, y_validation),
				epochs=config["epochs"],
				batch_size=config["batch_size"],
				callbacks=[EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
				verbose=0,
			)
		best_validation_loss = min(history.history["val_loss"])
		results.append((best_validation_loss, config, model, history))
		print(
			f"Experiment units={config['units']}, batch={config['batch_size']}: "
			f"best validation loss={best_validation_loss:.6f}, "
			f"epochs trained={len(history.history['loss'])}"
		)

	_, best_config, model, history = min(results, key=lambda item: item[0])
	scaled_predictions = model.predict(x_test, verbose=0).ravel()
	actual = scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
	predicted = scaler.inverse_transform(scaled_predictions.reshape(-1, 1)).ravel()
	scores = calculate_metrics(actual, predicted)
	naive_predictions = scaler.inverse_transform(x_test[:, -1, 0].reshape(-1, 1)).ravel()
	naive_scores = calculate_metrics(actual, naive_predictions)

	print(f"\nSelected configuration: {best_config}")
	print("Test-set evaluation")
	for name, value in scores.items():
		suffix = "%" if name == "MAPE" else ""
		print(f"  {name}: {value:.4f}{suffix}")
	print("Naive last-value baseline")
	for name, value in naive_scores.items():
		suffix = "%" if name == "MAPE" else ""
		print(f"  {name}: {value:.4f}{suffix}")

	future_values = recursive_forecast(
		model, scaled[-WINDOW:].ravel(), scaler, FUTURE_HORIZON
	)
	future_dates = pd.bdate_range(
		series.index[-1] + pd.offsets.BDay(), periods=FUTURE_HORIZON
	)

	fig, ax = plt.subplots(figsize=(12, 5))
	ax.plot(series, color="black", linewidth=1, label="Observed S&P 500 close")
	ax.axvline(series.index[train_end], color="tab:blue", linestyle="--", label="Train/validation split")
	ax.axvline(series.index[validation_end], color="tab:orange", linestyle="--", label="Validation/test split")
	ax.set(title="S&P 500 closing price and chronological data splits", ylabel="Index level")
	ax.legend()
	fig.tight_layout()
	fig.savefig("lstm_series_splits.png", dpi=150)
	plt.close(fig)

	test_dates = series.index[positions[test_mask]]
	fig, ax = plt.subplots(figsize=(12, 6))
	ax.plot(test_dates, actual, label="Actual test values", color="black")
	ax.plot(test_dates, predicted, label="LSTM predictions", color="tab:orange", linewidth=2)
	ax.plot(future_dates, future_values, label="30-step future forecast", color="tab:green", linewidth=2)
	ax.set(title=f"LSTM forecast for {TICKER}", ylabel="Index level")
	ax.legend()
	fig.tight_layout()
	fig.savefig("lstm_forecast.png", dpi=150)
	plt.close(fig)

	fig, ax = plt.subplots(figsize=(8, 4))
	ax.plot(history.history["loss"], label="Training loss")
	ax.plot(history.history["val_loss"], label="Validation loss")
	ax.set(title="Selected LSTM learning curve", xlabel="Epoch", ylabel="MSE loss")
	ax.legend()
	fig.tight_layout()
	fig.savefig("lstm_learning_curve.png", dpi=150)
	plt.close(fig)

	print("\nInterpretation")
	print(
		"  The 30-day input window lets the LSTM learn short-term price dynamics "
		"from recent observations."
	)
	print(
		f"  The selected model's test MAPE is {scores['MAPE']:.2f}%, versus "
		f"{naive_scores['MAPE']:.2f}% for the naive last-value baseline."
	)
	print(
		"  Because this is a price-level series without explicit seasonal features, "
		"the network can learn local trends but is unlikely to reliably capture "
		"calendar seasonality or sudden market shocks."
	)


if __name__ == "__main__":
	main()
