"""
Regression test: Omega + volume signal still match the original pipeline.

yfinance can't run here (no network to Yahoo), so we bypass the download by
injecting synthetic Close/Volume DataFrames straight into the compute layer and
compare against `ref_pipeline`, a VERBATIM copy of the original script's inner
loop. Sharpe was removed by design, so only Omega and the volume signal are
compared now (those computations are unchanged).
"""

import numpy as np
import pandas as pd

from portfolio import (
    ALPHA,
    omega_ratio_ewma, safe_normalize_metric,
    compute_metrics,
)

# Frozen reference: the original pipeline annualized Sharpe with 252.
ANN_FACTOR = 252


def ref_pipeline(all_closes, all_volumes, tickers, effective_date, window,
                 total_capital, computed_prices):
    """Verbatim copy of the ORIGINAL script's compute + allocation."""
    rolled_sharpe_dict = {}
    final_sharpe_dict = {}
    rolled_omega_dict = {}
    final_omega_dict = {}
    rolled_volume_dict = {}

    valid_tickers = [t for t in tickers if t in all_closes.columns and t in all_volumes.columns]

    for ticker in valid_tickers:
        price_hist = all_closes.loc[:effective_date, ticker].dropna()
        volume_hist = all_volumes.loc[:effective_date, ticker].dropna()

        if len(price_hist) < window + 1:
            continue

        log_returns = np.log(price_hist / price_hist.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
        if log_returns.empty:
            continue

        ewma_mean = log_returns.ewm(alpha=ALPHA, adjust=False).mean()
        ewma_std = log_returns.ewm(alpha=ALPHA, adjust=False).std()
        ewma_sharpe = (ewma_mean / ewma_std) * np.sqrt(ANN_FACTOR)
        ewma_sharpe = ewma_sharpe.replace([np.inf, -np.inf], np.nan).dropna()

        if ewma_sharpe.empty:
            continue

        rolled_sharpe_dict[ticker] = ewma_sharpe
        final_sharpe_dict[ticker] = ewma_sharpe.iloc[-1]

        ewma_omega = log_returns.rolling(window=window, min_periods=window).apply(
            lambda x: omega_ratio_ewma(x, threshold=0.0, alpha=ALPHA),
            raw=False,
        )
        ewma_omega = ewma_omega.replace([np.inf, -np.inf], np.nan).dropna()

        if ewma_omega.empty:
            continue

        rolled_omega_dict[ticker] = ewma_omega
        final_omega_dict[ticker] = ewma_omega.iloc[-1]

        if len(volume_hist) >= 2:
            volume_log_diff = np.log(volume_hist / volume_hist.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
            if not volume_log_diff.empty:
                ewma_volume_signal = volume_log_diff.ewm(alpha=ALPHA, adjust=False).mean().dropna()
                if not ewma_volume_signal.empty:
                    rolled_volume_dict[ticker] = ewma_volume_signal

    sharpe_df = pd.DataFrame(rolled_sharpe_dict).sort_index()
    omega_df = pd.DataFrame(rolled_omega_dict).sort_index()
    volume_df = pd.DataFrame(rolled_volume_dict).sort_index()

    final_df = pd.DataFrame({"Sharpe": final_sharpe_dict, "Omega": final_omega_dict}).dropna()
    sharpe_norm = safe_normalize_metric(final_df["Sharpe"])
    omega_norm = safe_normalize_metric(final_df["Omega"])
    naive_weight = 1.0 / len(final_df.index)
    combined_raw = 0.6827 * sharpe_norm + 0.2718 * omega_norm + 0.0455 * naive_weight
    combined_normalized = combined_raw / combined_raw.sum()
    final_df["CombinedWeight"] = combined_normalized
    final_df["Price"] = pd.Series(computed_prices).reindex(final_df.index)
    final_df["Allocation"] = final_df["CombinedWeight"] * total_capital
    valid_price = final_df["Price"].replace(0, np.nan)
    final_df["Fraction"] = (final_df["Allocation"] / valid_price).fillna(0.0)
    final_df["Cost"] = (final_df["Fraction"] * final_df["Price"]).fillna(0.0)
    final_df = final_df.sort_values(by="CombinedWeight", ascending=False)

    return sharpe_df, omega_df, volume_df, final_df


def make_synthetic():
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=260)
    tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD"]
    closes, volumes = {}, {}
    for t in tickers:
        r = rng.normal(0.001, 0.03, len(dates))
        closes[t] = 100 * np.exp(np.cumsum(r))
        volumes[t] = rng.lognormal(15, 0.5, len(dates))
    all_closes = pd.DataFrame(closes, index=dates).sort_index()
    all_volumes = pd.DataFrame(volumes, index=dates).sort_index()
    return all_closes, all_volumes, tickers


def test_omega_and_volume_match_original():
    all_closes, all_volumes, tickers = make_synthetic()
    effective_date = all_closes.index[-1]
    computed_prices = all_closes.loc[effective_date].to_dict()
    window = 30
    total_capital = 437701

    _, ref_omega, ref_volume, ref_final = ref_pipeline(
        all_closes, all_volumes, tickers, effective_date, window, total_capital, computed_prices
    )

    res = compute_metrics(all_closes, all_volumes, tickers, effective_date, window)

    # Omega and the volume signal are unchanged, so they stay bit-identical to the
    # original pipeline. (Sharpe was removed by design; allocation changed too.)
    pd.testing.assert_frame_equal(res.omega_df, ref_omega)
    pd.testing.assert_frame_equal(res.volume_df, ref_volume)
    pd.testing.assert_series_equal(
        pd.Series(res.final_omega).sort_index(), ref_final["Omega"].sort_index(),
        check_names=False,
    )

    print("PASS: Omega + volume signal unchanged vs original pipeline on synthetic data.")
    print(f"      tickers = {sorted(res.final_omega)}")
    print(f"      omega_df shape = {res.omega_df.shape}, volume_df shape = {res.volume_df.shape}")


if __name__ == "__main__":
    test_omega_and_volume_match_original()
