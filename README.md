## License

Source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE.md):
free to view, study, and use for noncommercial purposes; commercial use is not
permitted.

# Weekly Portfolio Signals

A small, tested engine that ranks a set of assets by risk-adjusted performance,
turns that ranking into portfolio weights, and runs itself every Monday to email
the allocation plus a set of diagnostic charts. It handles three asset classes
(crypto, US equities, Colombian equities) as independent runs.

The emphasis is on **recency-weighted metrics** — every performance measure
weights recent observations more heavily than old ones (exponential decay),
rather than treating a six-month window as if last week and last quarter matter
equally.

> This is a personal research tool, not investment advice. See [Disclaimer](#disclaimer).

---

## Methodology

The design choices below are deliberate; each one is a place where a simpler or
more conventional option was considered and rejected for a stated reason.

### Allocation: Omega + naive

Weights come from a normalized **Omega ratio** blended with a **naive (1/N)**
term:

```
weight_i  proportional to  0.6827 * zscore(Omega_i)  +  0.3173 * (1/N)
```

then renormalized to sum to 1.

- **Why Omega, and why not Sharpe too?** For normally distributed returns, Omega
  is a monotonic function of the Sharpe ratio — they produce the *same ranking*,
  so carrying both is redundant. Omega is the better single choice because it
  uses the entire return distribution relative to a threshold rather than just
  the first two moments, so it responds to fat tails and skew that Sharpe cannot
  see. Sharpe was removed from the model entirely once this was clear.
- **Why the naive term?** It is a regularizer. A single asset with a degenerate
  Omega (near-zero downside in a short window) would otherwise capture an
  outsized share of capital; the 1/N term shrinks the allocation toward
  equal-weight and keeps every asset in the book. At 31.73% it is strong enough
  that the worst-ranked asset still receives a nonzero floor instead of being
  excluded.
- **The 0.6827 / 0.3173 split** is the mass inside +/-1 sigma of a normal
  distribution (and its complement) — a stylistic anchor, easily changed in one
  place.

### Recency weighting (EWMA)

Every momentum-style measure — Omega, the volume signal, and metric A — is
computed with an exponentially weighted moving average. This is the core thesis:
recent behavior is more informative about what comes next, so it should carry
more weight. The decay rate `alpha` is a single tunable parameter.

Crucially, EWMA is applied **only where it belongs** — to *estimating current
state*. It is deliberately *not* applied to metric B (see below), because
valuation needs a stable anchor, not a moving one.

### Metric A — confirmation signal (diagnostic)

```
A = EWMA(log return) * ( V_t / EWMA(V) )
```

A directional-conviction signal: price movement scaled by participation. The
asymmetry is intentional — the **return** enters as a *change* (it carries the
sign), while **volume** enters as a *level* relative to its own EWMA baseline.
The volume ratio is always positive, so it never flips the sign; it only
amplifies conviction when volume is above its norm and attenuates it when below.
An earlier version that treated both as changes was discarded because
multiplying two changes produces an incoherent sign (bullish when price and
volume merely move together, regardless of direction).

### Metric B — valuation signal (diagnostic)

A rolling **z-score over 30 weekly bars** of `log(price)` and `log(volume)`,
with bands at +/-1/2/3 sigma. Answers "how stretched is the current level versus
its recent norm?" — inspired by the 200-week-MA valuation model, adapted to
standard-deviation bands over a shorter window.

- **Weekly, not daily.** Valuation moves more slowly than momentum, and daily
  bars within a week are highly correlated — using them would inflate the
  effective sample size and understate the standard deviation. Weekly volume is
  the *daily mean* of the week (not the sum), which is robust to
  holiday-shortened weeks.
- **No EWMA here — on purpose.** A z-score measures distance from a norm, which
  requires that norm to be a *stable anchor*. An EWMA baseline would chase the
  current value; in the limit the deviation collapses to zero and the signal is
  destroyed. This is the same property that makes the 200-week MA work: a slow,
  stable reference reveals position in the cycle.
- **Logs** because the z-score assumes rough symmetry (volume is right-skewed;
  `log` fixes it) and to make deviations proportional across price levels.

Metrics A and B are **standalone diagnostics** — computed and charted, but not
wired into the allocation weights. The allocation is Omega + naive only; A and B
are overlays for judgment.

### Asset classes

Crypto, US equities, and Colombian equities run as **separate** analyses, never
mixed in one run. Two reasons: annualization differs (crypto trades 365 days,
equities 252), and mixing factors in the same run would distort the
cross-sectional z-score that drives the weights. FX is handled per class —
crypto and US prices convert USD to COP, Colombian prices are already in COP.

---

## Architecture

The code separates a **pure compute layer** from **I/O**:

- `compute_metrics`, `compute_allocation`, `compute_prices`, `rolling_zscore` —
  pure functions that take DataFrames and return structured results. No network,
  no plotting, no printing.
- `fetch_prices_volumes`, `fetch_fx_rate` — the only network calls, imported
  lazily so the compute layer can be tested without them.
- Plotting and email live in the runner and in `main()`.

This separation is what makes the model both **testable** (the compute layer is
exercised with synthetic data, no network required) and **automatable** (the
weekly runner reuses the compute layer and renders headlessly).

---

## Repository layout

```
.
├── portfolio.py              # the model: fetch, compute, allocate, plot
├── config.json               # ticker lists, capital, and history window per class
├── run_weekly.py             # headless runner: compute -> PNG charts -> inline-image email
├── requirements.txt
├── .github/workflows/
│   └── weekly.yml            # Monday cron + manual trigger
├── test_equivalence.py       # metric parity vs. the original implementation
├── test_baseline.py          # Omega + naive allocation behavior
├── test_step2.py             # per-asset-class FX / currency handling
├── test_metric_a.py          # metric A construction and properties
├── test_metric_b.py          # metric B weekly z-score, graceful on short history
└── test_runner.py            # report rendering + email assembly
```

---

## Setup

1. Create a repository and add these files.
2. Add three repository secrets under **Settings -> Secrets and variables ->
   Actions**:
   - `EMAIL_FROM` — the Gmail address to send from
   - `EMAIL_TO` — where the report lands (may be the same address)
   - `GMAIL_APP_PASSWORD` — a Gmail App Password (requires 2-factor auth enabled)
3. Edit `config.json` with your tickers and per-class capital.

Secrets are read from environment variables at runtime and never appear in the
code or the repository, so the repo is safe to make public.

## Configuration

`config.json` is the only file you edit to change what runs. Each entry under
`groups` is an **independent portfolio** with its own capital and settings:

```json
"US Tech 1": {
  "email_group": "US Stocks",   // which email this group is reported in
  "asset_class": "us_stocks",   // controls annualization (365 vs 252) and FX
  "total_capital": 1000000,
  "window": 90,
  "tickers": ["NVDA", "MSFT", "GOOGL", "AMZN", "META"]
}
```

- `asset_class` (`crypto` | `us_stocks` | `co_stocks`) sets the math: 365 vs 252
  trading days and whether prices convert to COP.
- `email_group` sets delivery: groups are bucketed by this label and **one email
  is sent per bucket** (e.g. all "US Stocks" groups arrive in one message, all
  "ETFs" in another). Change the labels to change how many emails you get.

## Usage

- **Automatic:** Mondays at 12:00 UTC (7:00 AM Bogota). Monday runs pick up the
  week that just closed, which is what metric B needs.
- **Manual:** Actions tab -> *weekly-portfolio-report* -> Run workflow.
- **Local dry run** (no email; writes `report.html` + PNGs):
  ```
  python run_weekly.py --dry-run
  ```

`config.json` uses `period: "2y"` so metric B has the >= 30 weeks of history it
requires.

## Testing

Run each test file directly (e.g. `python test_metric_b.py`), or `python -m
pytest` if you have pytest installed. All tests run on synthetic data with no
network access. They cover metric construction, the allocation math, per-class
currency handling, and the report renderer.

---

## Limitations

- **Data source.** Prices come from `yfinance`, which scrapes Yahoo Finance. It
  is convenient but fragile for unattended use — if Yahoo changes its response
  or rate-limits, a run can fail (the runner degrades gracefully and reports the
  failing class rather than sending nothing). Yahoo's terms do not permit
  commercial use.
- **Estimation in short windows.** Short EWMA windows make ratios like Omega
  responsive but noisier; this is a deliberate responsiveness/stability
  tradeoff, not an oversight.
- **Single-asset metrics.** Omega and the other measures are computed per asset;
  correlations between assets are not modeled, so this is not a covariance-based
  optimizer.

## Disclaimer

This project is a personal research and engineering exercise. It does not
constitute investment advice, and nothing here is a recommendation to buy or
sell any asset. No warranty is provided. Use at your own risk.
