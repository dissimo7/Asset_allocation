"""
Runner tests (network-free).

Price/volume data is injected and the FX rate is passed directly, so no network
is touched. Verifies: build_report_for_group renders an HTML table + valid PNG
charts (incl. metric B); two groups sharing an asset_class get disjoint image
CIDs (no inline-image collision); the email embeds inline images with correct
Content-IDs; and config.json uses the group schema.
"""

import json
import numpy as np
import pandas as pd

import run_weekly


def _make_synthetic(tickers):
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=260)   # ~52 weeks -> metric B has data
    closes = pd.DataFrame(
        {t: 100 * np.exp(np.cumsum(rng.normal(0.001, 0.03, len(dates)))) for t in tickers},
        index=dates,
    )
    vols = pd.DataFrame({t: rng.lognormal(15, 0.5, len(dates)) for t in tickers}, index=dates)
    return closes, vols


PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def test_build_report_renders_table_and_charts():
    tickers = ["NVDA", "MSFT", "GOOGL"]
    closes, vols = _make_synthetic(tickers)
    html, images = run_weekly.build_report_for_group(
        closes, vols, "US Tech 1", "us_stocks", tickers, 1_000_000, 30, fx_rate=4000.0
    )
    assert "<table" in html
    assert len(images) >= 4                         # omega, volume, signalA, at least one B chart
    for cid, png in images:
        assert png.startswith(PNG_MAGIC)
    assert any("zprice" in cid for cid, _ in images)   # metric B rendered
    print(f"PASS: build_report rendered a table + {len(images)} PNG charts (incl. metric B).")


def test_cids_unique_across_groups_same_class():
    t1, t2 = ["NVDA", "MSFT"], ["AAPL", "TSLA"]
    _, imgs1 = run_weekly.build_report_for_group(*(_make_synthetic(t1)), "US Tech 1", "us_stocks", t1, 1_000_000, 30, 4000.0)
    _, imgs2 = run_weekly.build_report_for_group(*(_make_synthetic(t2)), "US Tech 2", "us_stocks", t2, 1_000_000, 30, 4000.0)
    cids1 = {c for c, _ in imgs1}
    cids2 = {c for c, _ in imgs2}
    assert cids1 and cids2 and cids1.isdisjoint(cids2)   # no collision despite same asset_class
    print("PASS: groups sharing an asset_class produce disjoint image CIDs.")


def test_email_embeds_inline_images():
    imgs = [("us_tech_1_omega", PNG_MAGIC + b"a"), ("us_tech_1_zprice", PNG_MAGIC + b"b")]
    msg = run_weekly.build_email_message(
        "<img src='cid:us_tech_1_omega'><img src='cid:us_tech_1_zprice'>",
        imgs, "subj", "from@example.com", "to@example.com",
    )
    image_parts = [p for p in msg.walk() if p.get_content_maintype() == "image"]
    assert len(image_parts) == 2
    assert {p["Content-ID"] for p in image_parts} == {"<us_tech_1_omega>", "<us_tech_1_zprice>"}
    print("PASS: email embeds both inline images with correct Content-IDs.")


def test_config_valid():
    with open("config.json") as f:
        cfg = json.load(f)
    assert cfg.get("period")
    assert cfg["groups"], "no groups defined"
    valid_classes = {"crypto", "us_stocks", "co_stocks"}
    for name, g in cfg["groups"].items():
        assert g["asset_class"] in valid_classes, f"{name}: bad asset_class"
        assert g.get("email_group"), f"{name}: missing email_group"
        assert isinstance(g["tickers"], list) and g["tickers"], f"{name}: empty tickers"
        assert "total_capital" in g, f"{name}: missing total_capital"
    print(f"PASS: config.json valid ({len(cfg['groups'])} groups, group schema).")


def test_emails_split_by_bucket():
    import glob
    import os
    run_weekly.fetch_prices_volumes = lambda tickers, period: _make_synthetic(tickers)
    run_weekly.fetch_fx_rate = lambda t: 4000.0

    def _clean():
        for f in glob.glob("report_*.html") + glob.glob("*.png"):
            os.remove(f)

    _clean()
    try:
        run_weekly.run(dry_run=True)
        cfg = json.load(open("config.json"))
        expected = {run_weekly._slug(g["email_group"]) for g in cfg["groups"].values()}
        got = {os.path.basename(f)[len("report_"):-len(".html")] for f in glob.glob("report_*.html")}
        assert got == expected, f"buckets {got} != {expected}"
        # membership: the ETFs email carries ETF groups, not US Tech groups
        etfs = open("report_etfs.html").read()
        assert "ETF Indices amplios" in etfs and "US Tech 1" not in etfs
        print(f"PASS: {len(got)} separate emails, one per bucket, correct membership.")
    finally:
        _clean()


if __name__ == "__main__":
    test_config_valid()
    test_build_report_renders_table_and_charts()
    test_cids_unique_across_groups_same_class()
    test_email_embeds_inline_images()
    test_emails_split_by_bucket()
    print("\nAll runner tests passed.")
