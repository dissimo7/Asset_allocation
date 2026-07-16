"""
Step-2 criteria tests (network-free), FX/currency behavior only.

(The annualization tests were removed with Sharpe: periods_per_year no longer
exists, since only the Sharpe used it.)
  - The FX conversion mask selects the right tickers per asset class.
  - price_native vs price_cop relate correctly per asset class.
"""

import numpy as np
import pandas as pd

from portfolio import compute_prices, fx_conversion_mask
from test_equivalence import make_synthetic


def test_fx_mask_per_asset_class():
    idx = pd.Index(["BTC-USD", "ETH-USD", "AAPL", "MSFT", "PFAVAL.CL"])
    assert fx_conversion_mask(idx, "crypto").tolist() == [True, True, False, False, False]
    assert fx_conversion_mask(idx, "us_stocks").tolist() == [True] * 5
    assert fx_conversion_mask(idx, "co_stocks").tolist() == [False] * 5
    print("PASS: FX mask selects correct tickers per asset class.")


def test_native_and_cop_prices():
    closes, vols, tickers = make_synthetic()  # crypto -USD tickers
    ed = closes.index[-1]
    fx = 4000.0

    pn, pc = compute_prices(closes, ed, "crypto", fx_rate=fx)
    for t in pn:
        assert np.isclose(pc[t], pn[t] * fx)   # all crypto -USD convert

    pn2, pc2 = compute_prices(closes, ed, "co_stocks", fx_rate=None)
    for t in pn2:
        assert pc2[t] == pn2[t]                # co_stocks: no conversion
    print("PASS: native vs COP price relationship holds per asset class.")


if __name__ == "__main__":
    test_fx_mask_per_asset_class()
    test_native_and_cop_prices()
    print("\nAll step-2 tests passed.")
