"""
Portfolio allocation via EWMA-weighted Omega.

Step 1 refactor: behavior-preserving separation of pure computation from I/O.
No metric math, magic numbers, or output was changed relative to the original
script. The only intentional structural change is that the network dependency
(yfinance) and the plotting dependency (matplotlib) are imported lazily inside
the functions that use them, so the pure-compute layer can be imported and
tested without either installed. This is what makes later steps (metrics A/B)
and automation testable.

Layers:
    - fetch_*        network I/O (yfinance)
    - compute_*      pure functions (no network, no plotting, no printing)
    - plot_*         output I/O (matplotlib)
    - main           orchestration + printing
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timedelta


ALPHA = 0.0445
PLOT_DAYS = 30
DEFAULT_PERIOD = "6mo"
ZSCORE_WEEKS = 30

VALID_ASSET_CLASSES = ("crypto", "us_stocks", "co_stocks")


# =====================================================================
# Pure helpers (unchanged)
# =====================================================================
def omega_ratio_ewma(returns_series, threshold=0.0, alpha=ALPHA):
    """
    Computes an EWMA-weighted Omega ratio for a 1D array/series of returns.
    """
    arr = np.asarray(returns_series, dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return np.nan

    n = arr.size
    weights = (1 - alpha) ** np.arange(n - 1, -1, -1, dtype=float)
    weights /= weights.sum()

    sorted_idx = np.argsort(arr)
    sorted_returns = arr[sorted_idx]
    sorted_weights = weights[sorted_idx]

    above = sorted_returns > threshold
    below = sorted_returns < threshold

    numerator = np.sum(sorted_weights[above] * (sorted_returns[above] - threshold))
    denominator = np.sum(sorted_weights[below] * (threshold - sorted_returns[below]))

    if np.isclose(denominator, 0.0):
        return np.inf

    return numerator / denominator


def get_last_friday(reference_date=None):
    """
    Returns the most recent Friday relative to reference_date.
    """
    if reference_date is None:
        reference_date = datetime.today()
    offset = (reference_date.weekday() - 4) % 7
    return reference_date - timedelta(days=offset)


def extract_field(data, field, tickers):
    """
    Extracts a field like 'Close' or 'Volume' from yfinance output and
    always returns a DataFrame with ticker columns.
    """
    if isinstance(data.columns, pd.MultiIndex):
        if field not in data.columns.get_level_values(0):
            raise KeyError(f"'{field}' not found in downloaded data.")
        out = data[field].copy()
    else:
        if field not in data.columns:
            raise KeyError(f"'{field}' not found in downloaded data.")
        out = data[[field]].copy()
        out.columns = [tickers[0]]

    if isinstance(out, pd.Series):
        out = out.to_frame(name=tickers[0])

    return out.sort_index()


def safe_normalize_metric(series):
    """
    Z-score -> shift non-negative -> normalize to 1.
    Falls back to equal weights if variance/sum is zero.
    """
    series = series.astype(float)

    if series.empty:
        return series

    std = series.std(ddof=0)
    if np.isnan(std) or np.isclose(std, 0.0):
        return pd.Series(1.0 / len(series), index=series.index)

    z = (series - series.mean()) / std
    shifted = z - z.min()
    total = shifted.sum()

    if np.isnan(total) or np.isclose(total, 0.0):
        return pd.Series(1.0 / len(series), index=series.index)

    return shifted / total


# =====================================================================
# Result containers (compute/I/O boundary)
# =====================================================================
@dataclass
class ComputeResult:
    omega_df: pd.DataFrame
    volume_df: pd.DataFrame
    signal_a_df: pd.DataFrame
    signal_b_price_df: pd.DataFrame
    signal_b_volume_df: pd.DataFrame
    final_omega: dict


@dataclass
class AllocationResult:
    final_df: pd.DataFrame          # unsorted, with all columns
    omega_norm: pd.Series


# =====================================================================
# Network I/O (yfinance imported lazily)
# =====================================================================
def fetch_prices_volumes(tickers, period):
    """Download Close + Volume once. Raises KeyError if a field is missing."""
    import yfinance as yf
    data = yf.download(tickers, period=period, interval="1d", progress=False)
    all_closes = extract_field(data, "Close", tickers)
    all_volumes = extract_field(data, "Volume", tickers)
    return all_closes, all_volumes


def fetch_fx_rate(fx_ticker):
    """Fetch the most recent FX close (today's rate)."""
    import yfinance as yf
    fx_data = yf.Ticker(fx_ticker).history(period="1d")
    return fx_data["Close"].iloc[-1]


# =====================================================================
# Pure computation (no network, no plotting, no printing)
# =====================================================================
def fx_conversion_mask(price_index, asset_class):
    """Which tickers get multiplied by the USD->COP rate, per asset class."""
    if asset_class == "crypto":
        return price_index.to_series().str.endswith("-USD")
    if asset_class == "us_stocks":
        return pd.Series(True, index=price_index)
    if asset_class == "co_stocks":
        return pd.Series(False, index=price_index)
    raise ValueError(f"Unknown asset_class: {asset_class!r}")


def rolling_zscore(series, window):
    """z-score of each point vs its trailing `window`-length window (equal-weight, sample std)."""
    roll_mean = series.rolling(window=window, min_periods=window).mean()
    roll_std = series.rolling(window=window, min_periods=window).std()
    z = (series - roll_mean) / roll_std
    return z.replace([np.inf, -np.inf], np.nan).dropna()


def compute_prices(all_closes, effective_date, asset_class, fx_rate, convert_to_cop=True):
    """
    Return (prices_native, prices_cop) dicts at effective_date.

    Native = raw quote currency (USD for crypto/us_stocks, COP for co_stocks).
    COP    = native converted via fx_rate for the tickers selected by asset_class.
    If convert_to_cop is False (or no fx_rate), COP == native.
    """
    # Use each ticker's most recent close on/before effective_date, not just the
    # single shared bar: tickers that didn't trade exactly on effective_date
    # (holidays, cross-exchange calendars, emerging-market data lag) would
    # otherwise be dropped here and silently get a NaN price / 0 allocation.
    price_native = all_closes.loc[:effective_date].ffill().iloc[-1].dropna().astype(float).copy()
    price_cop = price_native.copy()

    if convert_to_cop and fx_rate is not None:
        mask = fx_conversion_mask(price_native.index, asset_class)
        price_cop.loc[mask] = price_native.loc[mask] * fx_rate

    return price_native.to_dict(), price_cop.to_dict()


def compute_metrics(all_closes, all_volumes, tickers, effective_date, window,
                    alpha=ALPHA):
    """
    Per-ticker rolling EWMA Omega, EWMA volume signal, Metric A
    (EWMA log-return x volume-level ratio), and Metric B
    (30-week z-score of log price and log volume).
    """
    rolled_omega_dict = {}
    final_omega_dict = {}
    rolled_volume_dict = {}
    rolled_signal_a_dict = {}
    rolled_zprice_dict = {}
    rolled_zvol_dict = {}

    valid_tickers = [t for t in tickers if t in all_closes.columns and t in all_volumes.columns]

    for ticker in valid_tickers:
        price_hist = all_closes.loc[:effective_date, ticker].dropna()
        volume_hist = all_volumes.loc[:effective_date, ticker].dropna()

        if len(price_hist) < window + 1:
            continue

        # --- Price ln differences ---
        log_returns = np.log(price_hist / price_hist.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
        if log_returns.empty:
            continue

        # --- EWMA Omega on rolling window of price ln differences ---
        ewma_omega = log_returns.rolling(window=window, min_periods=window).apply(
            lambda x: omega_ratio_ewma(x, threshold=0.0, alpha=alpha),
            raw=False,
        )
        ewma_omega = ewma_omega.replace([np.inf, -np.inf], np.nan).dropna()

        if ewma_omega.empty:
            continue

        rolled_omega_dict[ticker] = ewma_omega
        final_omega_dict[ticker] = ewma_omega.iloc[-1]

        # --- Volume graph: ln differences + EWMA decay ---
        if len(volume_hist) >= 2:
            volume_log_diff = np.log(volume_hist / volume_hist.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
            if not volume_log_diff.empty:
                ewma_volume_signal = volume_log_diff.ewm(alpha=alpha, adjust=False).mean().dropna()
                if not ewma_volume_signal.empty:
                    rolled_volume_dict[ticker] = ewma_volume_signal

        # --- Metric A: EWMA(log ret) * (V_t / EWMA(V)) ---
        ewma_ret = log_returns.ewm(alpha=alpha, adjust=False).mean()
        ewma_vol = volume_hist.ewm(alpha=alpha, adjust=False).mean()
        vol_ratio = (volume_hist / ewma_vol).replace([np.inf, -np.inf], np.nan)
        signal_a = (ewma_ret * vol_ratio).dropna()
        if not signal_a.empty:
            rolled_signal_a_dict[ticker] = signal_a

        # --- Metric B: 30-week z-score of log(price) and log(volume) ---
        weekly_price = price_hist.resample("W").last()
        weekly_volume = volume_hist.resample("W").mean()
        log_wprice = np.log(weekly_price).replace([np.inf, -np.inf], np.nan).dropna()
        log_wvolume = np.log(weekly_volume).replace([np.inf, -np.inf], np.nan).dropna()
        z_price = rolling_zscore(log_wprice, ZSCORE_WEEKS)
        z_volume = rolling_zscore(log_wvolume, ZSCORE_WEEKS)
        if not z_price.empty:
            rolled_zprice_dict[ticker] = z_price
        if not z_volume.empty:
            rolled_zvol_dict[ticker] = z_volume

    omega_df = pd.DataFrame(rolled_omega_dict).sort_index()
    volume_df = pd.DataFrame(rolled_volume_dict).sort_index()
    signal_a_df = pd.DataFrame(rolled_signal_a_dict).sort_index()
    signal_b_price_df = pd.DataFrame(rolled_zprice_dict).sort_index()
    signal_b_volume_df = pd.DataFrame(rolled_zvol_dict).sort_index()

    return ComputeResult(omega_df, volume_df, signal_a_df,
                         signal_b_price_df, signal_b_volume_df, final_omega_dict)


def compute_allocation(final_omega, prices_cop, prices_native, total_capital,
                       w_omega=0.6827, w_naive=0.3173):
    """
    Combine normalized Omega with a naive shrinkage term and size positions.
    Allocation/Cost are in COP; both native and COP unit prices are carried.
    Returns None if no metrics survive cleaning. Does NOT sort (caller sorts for display).
    """
    final_df = pd.DataFrame({
        "Omega": final_omega,
    }).dropna()

    if final_df.empty:
        return None

    omega_norm = safe_normalize_metric(final_df["Omega"])

    naive_weight = 1.0 / len(final_df.index)

    combined_raw = (
        w_omega * omega_norm
        + w_naive * naive_weight
    )
    combined_normalized = combined_raw / combined_raw.sum()

    final_df["CombinedWeight"] = combined_normalized
    final_df["Price_native"] = pd.Series(prices_native).reindex(final_df.index)
    final_df["Price_COP"] = pd.Series(prices_cop).reindex(final_df.index)
    final_df["Allocation"] = final_df["CombinedWeight"] * total_capital

    valid_price = final_df["Price_COP"].replace(0, np.nan)
    final_df["Fraction"] = (final_df["Allocation"] / valid_price).fillna(0.0)
    final_df["Cost"] = (final_df["Fraction"] * final_df["Price_COP"]).fillna(0.0)

    return AllocationResult(final_df, omega_norm)


# =====================================================================
# Output I/O (matplotlib imported lazily)
# =====================================================================
def add_friday_lines(ax, index):
    for dt in index:
        if dt.weekday() == 4:
            ax.axvline(dt, color="gray", linestyle="--", alpha=0.5)


def plot_metric(df, title, reference_line=None):
    """Generic plot helper for the last PLOT_DAYS rows."""
    if df.empty:
        return

    import matplotlib.pyplot as plt

    plot_df = df.tail(PLOT_DAYS)

    fig, ax = plt.subplots(figsize=(12, 6))
    for ticker in plot_df.columns:
        ax.plot(plot_df.index, plot_df[ticker], label=ticker)

    ax.set_title(title)

    if reference_line is not None:
        lines = reference_line if isinstance(reference_line, (list, tuple)) else [reference_line]
        for rl in lines:
            ax.axhline(rl, color="black", linestyle="--", linewidth=1)

    add_friday_lines(ax, plot_df.index)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


# =====================================================================
# Orchestration
# =====================================================================
def main(
    tickers,
    asset_class="crypto",
    total_capital=416784,
    window=30,
    price_date=None,
    period=DEFAULT_PERIOD,
    convert_to_cop=True,
    fx_ticker="USDCOP=X",
):
    """
    Downloads price + volume data, computes an EWMA-weighted Omega ratio and
    an EWMA volume signal chart based on ln(volume_t / volume_t-1),
    and calculates allocations.
    """
    if asset_class not in VALID_ASSET_CLASSES:
        raise ValueError(
            f"asset_class must be one of {list(VALID_ASSET_CLASSES)}, got {asset_class!r}"
        )

    # 1) Download data once: Close + Volume
    try:
        all_closes, all_volumes = fetch_prices_volumes(tickers, period)
    except KeyError as e:
        print(f"{e} Exiting.")
        return None

    if all_closes.empty:
        print("No 'Close' data found from yfinance. Exiting.")
        return None

    # 2) Determine effective price date
    if price_date is None:
        price_date = get_last_friday()
    else:
        price_date = pd.to_datetime(price_date)

    available_dates = all_closes.index[all_closes.index <= price_date]
    if len(available_dates) == 0:
        print(f"No available price data on or before {price_date.date()}. Exiting.")
        return None

    effective_date = available_dates[-1]
    print(f"Using {asset_class} closing prices from {effective_date.date()} for allocation calculations.")

    # 3) Compute prices (converting to COP per asset class)
    needs_fx = convert_to_cop and asset_class != "co_stocks"
    if needs_fx:
        try:
            fx_rate = fetch_fx_rate(fx_ticker)
        except Exception as e:
            print(f"Error fetching {fx_ticker} conversion rate: {e}")
            return None
    else:
        fx_rate = None

    prices_native, prices_cop = compute_prices(
        all_closes, effective_date, asset_class, fx_rate, convert_to_cop
    )

    out_label = "COP" if convert_to_cop else "native quote currency"
    print(f"\nComputed Prices ({asset_class}) [native -> {out_label}]:")
    for t in prices_native:
        print(f"{t}: {prices_native[t]:,.2f} -> {prices_cop[t]:,.2f}")

    # 4) Compute metrics
    res = compute_metrics(all_closes, all_volumes, tickers, effective_date, window)

    if res.omega_df.empty:
        print("No valid EWMA-based metrics for any ticker. Exiting.")
        return None

    # 5) Plot charts
    plot_metric(
        res.omega_df,
        title=f"EWMA-weighted Rolling Omega Ratio (alpha={ALPHA}, last 30 trading days)",
        reference_line=1,
    )
    plot_metric(
        res.volume_df,
        title=f"EWMA Volume Signal from ln(Volume_t / Volume_t-1) (alpha={ALPHA}, last 30 trading days)",
        reference_line=0,
    )
    plot_metric(
        res.signal_a_df,
        title=f"Metric A: EWMA(log ret) x (V_t / EWMA(V)) (alpha={ALPHA}, last 30 trading days)",
        reference_line=0,
    )
    plot_metric(
        res.signal_b_price_df,
        title=f"Metric B: {ZSCORE_WEEKS}-week z-score of log(Price) (bands +/-1/2/3 sigma, last 30 weekly bars)",
        reference_line=[-3, -2, -1, 0, 1, 2, 3],
    )
    plot_metric(
        res.signal_b_volume_df,
        title=f"Metric B: {ZSCORE_WEEKS}-week z-score of log(Volume) (bands +/-1/2/3 sigma, last 30 weekly bars)",
        reference_line=[-3, -2, -1, 0, 1, 2, 3],
    )

    # 6-8) Final metrics, combined weights, allocation
    alloc = compute_allocation(
        res.final_omega,
        prices_cop=prices_cop, prices_native=prices_native,
        total_capital=total_capital,
    )
    if alloc is None:
        print("No final metrics available after cleaning. Exiting.")
        return None
    final_df = alloc.final_df

    print("\nLatest EWMA-based Metrics (each ticker computed individually):")
    print(final_df[["Omega"]])

    print("\nNormalization and Combined Weights:")
    print(pd.DataFrame({
        "Omega": alloc.omega_norm,
        "CombinedWeight": final_df["CombinedWeight"],
    }))

    final_df = final_df.sort_values(by="CombinedWeight", ascending=False)

    total_cost = final_df["Cost"].sum()
    leftover = total_capital - total_cost

    print("\nFinal Weights & Allocation:")
    print(final_df)

    if convert_to_cop:
        unit_label = "COP"
    else:
        unit_label = "same currency as prices"

    print(f"\nTotal capital = {total_capital:,.2f} ({unit_label})")
    print(f"Total cost    = {total_cost:,.2f} ({unit_label})")
    print(f"Leftover cash = {leftover:,.2f} ({unit_label})")
    print("------------------------------------")

    return final_df


# =================== EXAMPLE USAGE ===================
if __name__ == "__main__":
    crypto_tickers = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "LINK-USD"]
    main(
        tickers=crypto_tickers,
        asset_class="crypto",
        total_capital=437701,
        window=90,
        price_date="2026-06-30",
        convert_to_cop=True,
    )
