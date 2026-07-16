"""
Baseline test (network-free): Omega + naive allocation, Sharpe fully removed.

Criteria:
  - Sharpe is absent from both compute layers (no field, no column).
  - Weights are a proper distribution.
  - The worst-Omega asset gets the naive floor 0.3173/N, not 0 (no exclusion),
    because naive is now 31.73% instead of 4.55%.
"""

import numpy as np
import pandas as pd

from portfolio import compute_metrics, compute_allocation, compute_prices
from test_equivalence import make_synthetic


def test_sharpe_absent_and_omega_naive_weights():
    closes, vols, tickers = make_synthetic()
    ed = closes.index[-1]
    pn, pc = compute_prices(closes, ed, "crypto", fx_rate=4000.0)

    res = compute_metrics(closes, vols, tickers, ed, 30)
    alloc = compute_allocation(res.final_omega, pc, pn, 437701)
    fdf = alloc.final_df

    # Sharpe is gone entirely (not just out of the blend)
    assert not hasattr(res, "sharpe_df")
    assert not hasattr(res, "final_sharpe")
    assert not hasattr(alloc, "sharpe_norm")
    assert "Sharpe" not in fdf.columns

    # weights are a proper distribution
    n = len(fdf)
    assert abs(fdf["CombinedWeight"].sum() - 1.0) < 1e-12

    # worst-Omega asset gets the naive floor 0.3173/N, not 0
    naive_floor = 0.3173 / n
    assert fdf["CombinedWeight"].min() > 0
    assert np.isclose(fdf["CombinedWeight"].min(), naive_floor)

    print("PASS: Sharpe absent; weights = Omega(0.6827) + naive(0.3173); worst asset gets floor, not 0.")
    print(f"      N={n}, naive floor = {naive_floor:.6f}, min weight = {fdf['CombinedWeight'].min():.6f}")


if __name__ == "__main__":
    test_sharpe_absent_and_omega_naive_weights()
    print("\nBaseline test passed.")
