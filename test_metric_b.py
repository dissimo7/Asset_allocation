"""
Metric B criteria test (network-free).

Metric B = 30-week rolling z-score of log(weekly price) and log(weekly volume).
  weekly price  = last daily close of the week (resample 'W').last()
  weekly volume = daily mean of the week      (resample 'W').mean()
  z-score       = (x - rolling_mean_30) / rolling_std_30, equal-weight, sample std

  - Reconstruct both z-series independently and assert equality.
  - Series are at WEEKLY frequency (spacing ~7 days), not daily.
  - < 30 weekly bars -> B is empty (graceful), no crash.
  - Metric B is standalone: it does NOT enter the allocation.
"""

import numpy as np
import pandas as pd

from portfolio import (
    ZSCORE_WEEKS, compute_metrics, compute_allocation, compute_prices,
)
from test_equivalence import make_synthetic


def _reconstruct_z(daily_series, how, window):
    weekly = getattr(daily_series.resample("W"), how)()
    logw = np.log(weekly).replace([np.inf, -np.inf], np.nan).dropna()
    roll_mean = logw.rolling(window=window, min_periods=window).mean()
    roll_std = logw.rolling(window=window, min_periods=window).std()
    z = (logw - roll_mean) / roll_std
    return z.replace([np.inf, -np.inf], np.nan).dropna()


def test_metric_b_reconstruction():
    closes, vols, tickers = make_synthetic()   # ~52 weeks -> enough for a 30-week window
    ed = closes.index[-1]
    res = compute_metrics(closes, vols, tickers, ed, 30)

    for t in tickers:
        zp_expected = _reconstruct_z(closes.loc[:ed, t].dropna(), "last", ZSCORE_WEEKS)
        zv_expected = _reconstruct_z(vols.loc[:ed, t].dropna(), "mean", ZSCORE_WEEKS)
        pd.testing.assert_series_equal(res.signal_b_price_df[t].dropna(), zp_expected, check_names=False)
        pd.testing.assert_series_equal(res.signal_b_volume_df[t].dropna(), zv_expected, check_names=False)

    print("PASS: metric B reconstructs the 30-week z-score of log(price) and log(volume).")


def test_metric_b_is_weekly():
    closes, vols, tickers = make_synthetic()
    ed = closes.index[-1]
    res = compute_metrics(closes, vols, tickers, ed, 30)

    idx = res.signal_b_price_df.index
    day_gaps = idx.to_series().diff().dropna().dt.days
    assert day_gaps.median() == 7           # weekly spacing, not daily
    # far fewer points than the daily Omega series
    assert len(res.signal_b_price_df) < len(res.omega_df)
    print(f"PASS: metric B is weekly (median gap {int(day_gaps.median())}d, {len(res.signal_b_price_df)} bars).")


def test_metric_b_insufficient_history():
    # ~20 weeks of daily data (< 30 weeks) -> B empty, no crash
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2024-01-01", periods=100)
    tickers = ["BTC-USD", "ETH-USD"]
    closes = pd.DataFrame({t: 100 * np.exp(np.cumsum(rng.normal(0.001, 0.03, len(dates)))) for t in tickers}, index=dates)
    vols = pd.DataFrame({t: rng.lognormal(15, 0.5, len(dates)) for t in tickers}, index=dates)
    ed = closes.index[-1]

    res = compute_metrics(closes, vols, tickers, ed, 30)   # Omega still fine (100 > 31 daily)
    assert res.signal_b_price_df.dropna(how="all").empty
    assert res.signal_b_volume_df.dropna(how="all").empty
    assert not res.omega_df.empty                          # daily metrics unaffected
    print("PASS: < 30 weekly bars -> metric B empty and graceful, daily metrics intact.")


def test_metric_b_not_in_allocation():
    closes, vols, tickers = make_synthetic()
    ed = closes.index[-1]
    pn, pc = compute_prices(closes, ed, "crypto", fx_rate=4000.0)
    res = compute_metrics(closes, vols, tickers, ed, 30)
    alloc = compute_allocation(res.final_omega, pc, pn, 437701)

    expected_cols = {"Omega", "CombinedWeight", "Price_native", "Price_COP", "Allocation", "Fraction", "Cost"}
    assert set(alloc.final_df.columns) == expected_cols
    print("PASS: metric B is standalone; not wired into allocation.")


if __name__ == "__main__":
    test_metric_b_reconstruction()
    test_metric_b_is_weekly()
    test_metric_b_insufficient_history()
    test_metric_b_not_in_allocation()
    print("\nAll metric B tests passed.")
