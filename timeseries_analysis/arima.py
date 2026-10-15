"""ARIMA forecast of the S&P 500 closing price.

The script downloads a real-world financial time series, performs basic EDA and
stationarity checks, selects an ARIMA model by AIC, evaluates it on a holdout
set, and forecasts the next trading observations.

Install dependencies with:
	python -m pip install pandas numpy matplotlib statsmodels yfinance
"""

from __future__ import annotations

import warnings

import matplotlib
import numpy as np
import pandas as pd
import yfinance as yf
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


TICKER = "^GSPC"
START_DATE = "2010-01-01"
TEST_SIZE = 60
FORECAST_HORIZON = 30


def load_series(ticker: str = TICKER) -> pd.Series:
	"""Download and clean daily closing prices."""
	data = yf.download(
		ticker,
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
	# Keep a nanosecond-resolution DatetimeIndex for statsmodels compatibility.
	close.index = pd.DatetimeIndex(close.index).astype("datetime64[ns]")

	missing_before = int(close.isna().sum())
	close = close.interpolate(method="time").ffill().bfill()
	print(f"Downloaded {len(close):,} observations for {ticker}.")
	print(f"Missing closing prices handled: {missing_before}")
	if len(close) < 200:
		raise ValueError("The dataset must contain at least 200 observations.")
	return close


def adf_summary(series: pd.Series, label: str) -> float:
	"""Print ADF results and return the p-value."""
	result = adfuller(series.dropna(), autolag="AIC", result_object=False)
	print(f"\nADF test ({label})")
	print(f"  statistic: {result[0]:.4f}")
	print(f"  p-value:   {result[1]:.4f}")
	print(f"  conclusion: {'stationary' if result[1] < 0.05 else 'non-stationary'} at 5%")
	return float(result[1])


def select_order(train: pd.Series, d: int) -> tuple[int, int, int]:
	"""Select p and q from a compact AIC grid."""
	best_order: tuple[int, int, int] | None = None
	best_aic = np.inf
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		for p in range(4):
			for q in range(4):
				try:
					fitted = ARIMA(train, order=(p, d, q), trend="t").fit()
				except (ValueError, np.linalg.LinAlgError):
					continue
				if fitted.aic < best_aic:
					best_aic = fitted.aic
					best_order = (p, d, q)
	if best_order is None:
		raise RuntimeError("No ARIMA specification could be fitted.")
	print(f"\nSelected order by AIC: {best_order}; AIC = {best_aic:.2f}")
	return best_order


def metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
	errors = actual.to_numpy() - predicted.to_numpy()
	return {
		"RMSE": float(np.sqrt(np.mean(errors**2))),
		"MAE": float(np.mean(np.abs(errors))),
		"MAPE": float(np.mean(np.abs(errors / actual.to_numpy())) * 100),
	}


def main() -> None:
	series = load_series()
	train = series.iloc[:-TEST_SIZE]
	test = series.iloc[-TEST_SIZE:]
	train_model = pd.Series(train.to_numpy())
	series_model = pd.Series(series.to_numpy())

	# EDA: level, trend, and autocorrelation/seasonality clues.
	rolling_mean = series.rolling(60).mean()
	fig, ax = plt.subplots(figsize=(12, 5))
	ax.plot(series, label="S&P 500 close", linewidth=1)
	ax.plot(rolling_mean, label="60-day rolling mean", linewidth=2)
	ax.set(title="S&P 500 closing price: trend and variability", ylabel="Index level")
	ax.legend()
	fig.tight_layout()
	fig.savefig("arima_eda.png", dpi=150)

	original_p = adf_summary(series, "original prices")
	differenced = series.diff().dropna()
	d = 0 if original_p < 0.05 else 1
	if d:
		adf_summary(differenced, "first differences")

	fig, axes = plt.subplots(1, 2, figsize=(12, 4))
	plot_acf(differenced if d else series, lags=40, ax=axes[0])
	plot_pacf(differenced if d else series, lags=40, ax=axes[1], method="ywm")
	axes[0].set_title("ACF: stationary input")
	axes[1].set_title("PACF: stationary input")
	fig.tight_layout()
	fig.savefig("arima_acf_pacf.png", dpi=150)

	order = select_order(train_model, d)
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		fitted = ARIMA(train_model, order=order, trend="t").fit()
	test_forecast = fitted.get_forecast(steps=len(test)).predicted_mean
	test_forecast.index = test.index
	fitted_values = pd.Series(fitted.fittedvalues.to_numpy(), index=train.index)
	scores = metrics(test, test_forecast)

	print("\nHoldout evaluation (last 60 observations)")
	for name, value in scores.items():
		suffix = "%" if name == "MAPE" else ""
		print(f"  {name}: {value:.4f}{suffix}")
	print("\nEstimated parameters")
	print(fitted.params.round(4).to_string())
	print("\nInterpretation")
	print(
		"  d=1 means the model forecasts changes in the index after one difference; "
		"the level forecasts are reconstructed automatically."
	)
	print(
		"  The AR(2) terms capture dependence on the previous two changes, while "
		"the MA(2) terms correct for the previous two forecast errors."
	)
	print(
		"  The holdout metrics indicate typical forecast error of about "
		f"{scores['MAE']:.1f} index points, or {scores['MAPE']:.2f}% in relative terms."
	)

	# Refit on all observations before producing the genuinely future forecast.
	with warnings.catch_warnings():
		warnings.simplefilter("ignore")
		final_model = ARIMA(series_model, order=order, trend="t").fit()
	future = final_model.get_forecast(steps=FORECAST_HORIZON).summary_frame()
	future.index = pd.bdate_range(
		series.index[-1] + pd.offsets.BDay(), periods=FORECAST_HORIZON
	)
	print(f"\nNext {FORECAST_HORIZON} forecast values")
	print(future[["mean", "mean_ci_lower", "mean_ci_upper"]].head(10).round(2).to_string())

	fig, ax = plt.subplots(figsize=(12, 6))
	ax.plot(series, label="Observed", color="black", linewidth=1)
	ax.plot(fitted_values, label="Fitted (training)", color="tab:blue")
	ax.plot(test_forecast, label="Test forecast", color="tab:orange", linewidth=2)
	ax.plot(future.index, future["mean"], label="Future forecast", color="tab:green", linewidth=2)
	ax.fill_between(
		future.index,
		future["mean_ci_lower"],
		future["mean_ci_upper"],
		color="tab:green",
		alpha=0.15,
		label="95% confidence interval",
	)
	ax.axvline(test.index[0], color="gray", linestyle="--", label="Train/test split")
	ax.set(title=f"ARIMA{order} forecast for {TICKER}", ylabel="Index level")
	ax.legend()
	fig.tight_layout()
	fig.savefig("arima_forecast.png", dpi=150)


if __name__ == "__main__":
	main()
