"""
Weekly headless runner for GitHub Actions (or any scheduler).

Reuses portfolio.py's pure compute layer (fetch_*, compute_*) and does its own
headless render: charts -> PNG, allocation -> HTML table, all embedded inline in
one email. It does NOT call portfolio.main() (which is interactive), so main()
stays exactly as-is for Colab use.

Each entry in config.json["groups"] is an independent portfolio: its own
tickers, capital, and asset_class (which controls annualization + FX). Groups
that share an asset_class still run as separate allocations.

Secrets come from environment variables (set as GitHub Actions secrets):
    EMAIL_FROM, EMAIL_TO, GMAIL_APP_PASSWORD

Local dry run (no network to Gmail, writes files instead of sending):
    python run_weekly.py --dry-run
"""

import matplotlib
matplotlib.use("Agg")            # headless: no display, render straight to PNG
import matplotlib.pyplot as plt

import os
import io
import re
import json
import ssl
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

from portfolio import (
    fetch_prices_volumes, fetch_fx_rate, compute_prices,
    compute_metrics, compute_allocation, ALPHA, PLOT_DAYS, ZSCORE_WEEKS,
)

CONFIG_PATH = "config.json"
FX_TICKER = "USDCOP=X"
BANDS = [-3, -2, -1, 0, 1, 2, 3]


def _slug(name):
    """Filesystem/CID-safe token from a group name (keeps CIDs unique per group)."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _fig_to_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _chart_png(df, title, reference_lines, tail=PLOT_DAYS):
    """Render one metric to PNG bytes; None if there is nothing to plot."""
    if df is None or df.empty:
        return None
    plot_df = df.tail(tail)
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in plot_df.columns:
        ax.plot(plot_df.index, plot_df[col], label=col)
    ax.set_title(title)
    for rl in reference_lines:
        ax.axhline(rl, color="black", linestyle="--", linewidth=1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _fig_to_png(fig)


def build_report_for_group(closes, volumes, group_name, asset_class,
                           tickers, total_capital, window, fx_rate):
    """
    Compute + render one group (an independent portfolio) using the latest bar.
    Returns (html_fragment, images) where images is a list of (cid, png_bytes).
    """
    if closes.empty:
        raise ValueError(f"No price data returned for {group_name}.")

    effective_date = closes.index[-1]   # latest available bar ("today")
    prices_native, prices_cop = compute_prices(closes, effective_date, asset_class, fx_rate)

    res = compute_metrics(closes, volumes, tickers, effective_date, window)
    alloc = compute_allocation(res.final_omega, prices_cop, prices_native, total_capital)

    slug = _slug(group_name)
    charts = [
        ("omega",   res.omega_df,           f"Omega (alpha={ALPHA})",                            [1.0]),
        ("volume",  res.volume_df,          f"EWMA volume signal (alpha={ALPHA})",               [0.0]),
        ("signalA", res.signal_a_df,        "Metric A: EWMA(log ret) x (V / EWMA(V))",           [0.0]),
        ("zprice",  res.signal_b_price_df,  f"Metric B: {ZSCORE_WEEKS}w z-score of log(Price)",  BANDS),
        ("zvol",    res.signal_b_volume_df, f"Metric B: {ZSCORE_WEEKS}w z-score of log(Volume)", BANDS),
    ]

    images, imgs_html = [], ""
    for name, df, title, refs in charts:
        png = _chart_png(df, title, refs)
        if png is None:
            imgs_html += f"<p><i>{title}: no data</i></p>"
            continue
        cid = f"{slug}_{name}"
        images.append((cid, png))
        imgs_html += f'<h4>{title}</h4><img src="cid:{cid}" style="max-width:100%;"><br>'

    if alloc is None:
        summary = "<p><i>No allocation (no valid metrics).</i></p>"
    else:
        fdf = alloc.final_df.sort_values("CombinedWeight", ascending=False)
        total_cost = fdf["Cost"].sum()
        leftover = total_capital - total_cost
        summary = (
            fdf.to_html(float_format=lambda x: f"{x:,.4f}")
            + f"<p>Total capital = {total_capital:,.2f} COP &nbsp;|&nbsp; "
            + f"Total cost = {total_cost:,.2f} COP &nbsp;|&nbsp; "
            + f"Leftover = {leftover:,.2f} COP</p>"
        )

    html = (
        f"<h2>{group_name} <small>({asset_class})</small></h2>"
        f"<p>Prices as of {effective_date.date()}</p>"
        f"{summary}<br>{imgs_html}<hr>"
    )
    return html, images


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------
def build_email_message(html_body, images, subject, email_from, email_to):
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = email_from
    msg["To"] = email_to
    msg.set_content("This report needs an HTML-capable email client.")
    msg.add_alternative(html_body, subtype="html")
    for cid, png in images:
        # re-fetch [1] each iteration: after the first add_related it becomes
        # multipart/related and subsequent images append to that container.
        msg.get_payload()[1].add_related(png, maintype="image", subtype="png", cid=f"<{cid}>")
    return msg


def _send_or_dump(html_body, images, subject, dry_run, dump_name="output"):
    email_from = os.environ.get("EMAIL_FROM", "sender@example.com")
    email_to = os.environ.get("EMAIL_TO", email_from)
    msg = build_email_message(html_body, images, subject, email_from, email_to)

    if dry_run:
        with open(f"report_{dump_name}.html", "w") as f:
            f.write(html_body)
        for cid, png in images:
            with open(f"{cid}.png", "wb") as f:
                f.write(png)
        print(f"DRY RUN [{dump_name}]: wrote report_{dump_name}.html and {len(images)} PNG(s).")
        return

    app_password = os.environ["GMAIL_APP_PASSWORD"]
    context = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context) as server:
        server.login(email_from, app_password)
        server.send_message(msg)
    print(f"Email sent to {email_to}: {subject}")


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def run(dry_run=False):
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    period = config.get("period", "2y")
    groups = config["groups"]

    # Fetch the USD->COP rate once (reused by every non-CO group in every bucket).
    needs_fx_any = any(g["asset_class"] != "co_stocks" for g in groups.values())
    fx_rate, fx_error = None, None
    if needs_fx_any:
        try:
            fx_rate = fetch_fx_rate(FX_TICKER)
        except Exception as e:
            fx_error = str(e)

    today = datetime.now(timezone.utc).date().isoformat()

    # Bucket groups by email_group (preserving config order); one email per bucket.
    buckets = {}
    for group_name, cfg in groups.items():
        buckets.setdefault(cfg.get("email_group", "Other"), []).append((group_name, cfg))

    for email_group, members in buckets.items():
        body = [f"<h1>{email_group} &mdash; {today}</h1>"]
        images = []
        for group_name, cfg in members:
            asset_class = cfg["asset_class"]
            try:
                if asset_class != "co_stocks" and fx_rate is None:
                    raise RuntimeError(f"USD->COP rate unavailable: {fx_error}")
                closes, volumes = fetch_prices_volumes(cfg["tickers"], period)
                html, imgs = build_report_for_group(
                    closes, volumes, group_name, asset_class,
                    cfg["tickers"], cfg["total_capital"], cfg.get("window", 90), fx_rate,
                )
                body.append(html)
                images.extend(imgs)
            except Exception as e:
                # one group failing must not kill its bucket or the other buckets
                body.append(f"<h2>{group_name}</h2><p style='color:#c00'>FAILED: {e}</p><hr>")

        _send_or_dump(
            "\n".join(body), images, f"{email_group} - {today}", dry_run, _slug(email_group)
        )


if __name__ == "__main__":
    import sys
    run(dry_run="--dry-run" in sys.argv)
