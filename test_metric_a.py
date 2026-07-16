"""
Metric A criteria test (network-free).

Metric A = EWMA(log return) * (V_t / EWMA(V)).
  - Reconstruct it independently and assert equality.
  - Sign of the signal follows the return (volume ratio never flips sign).
  - Volume ratio is strictly positive; magnitude = |return| * volume ratio.
  - Metric A is standalone: it does NOT enter the allocation.
"""

import numpy as np
import pandas as pd

from portfolio import ALPHA, compute_metrics, compute_allocation, compute_prices
from test_equivalence import make_synthetic


def test_metric_a_construction_and_properties():
    closes, vols, tickers = make_synthetic()
    ed = closes.index[-1]
    res = compute_metrics(closes, vols, tickers, ed, 30)

    assert res.signal_a_df.shape[1] == len(tickers)

    for t in tickers:
        ph = closes.loc[:ed, t].dropna()
        vh = vols.loc[:ed, t].dropna()
        lr = np.log(ph / ph.shift(1)).replace([np.inf, -np.inf], np.nan).dropna()
        ewma_ret = lr.ewm(alpha=ALPHA, adjust=False).mean()
        ewma_vol = vh.ewm(alpha=ALPHA, adjust=False).mean()
        vol_ratio = (vh / ewma_vol).replace([np.inf, -np.inf], np.nan)
        expected = (ewma_ret * vol_ratio).dropna()

        got = res.signal_a_df[t].dropna()
        pd.testing.assert_series_equal(got, expected, check_names=False)

        er = ewma_ret.reindex(expected.index)
        vr = vol_ratio.reindex(expected.index)
        assert (vr > 0).all()                                        # volume ratio never negative
        assert np.array_equal(np.sign(got.values), np.sign(er.values))   # sign follows the return
        assert np.allclose(got.abs().values, er.abs().values * vr.values)  # |signal| = |ret| * ratio

    print("PASS: metric A = EWMA(logret) x (V/EWMA(V)); sign follows return, volume ratio > 0 scales magnitude.")


def test_metric_a_not_in_allocation():
    closes, vols, tickers = make_synthetic()
    ed = closes.index[-1]
    pn, pc = compute_prices(closes, ed, "crypto", fx_rate=4000.0)
    res = compute_metrics(closes, vols, tickers, ed, 30)
    alloc = compute_allocation(res.final_omega, pc, pn, 437701)

    # allocation columns are exactly the Omega+naive baseline set -- metric A did not leak in
    expected_cols = {"Omega", "CombinedWeight", "Price_native", "Price_COP", "Allocation", "Fraction", "Cost"}
    assert set(alloc.final_df.columns) == expected_cols
    print("PASS: metric A is standalone; not wired into allocation.")


if __name__ == "__main__":
    test_metric_a_construction_and_properties()
    test_metric_a_not_in_allocation()
    print("\nAll metric A tests passed.")
