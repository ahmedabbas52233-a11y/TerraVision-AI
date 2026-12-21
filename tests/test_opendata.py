"""
tests/test_opendata.py
Offline tests for the open-data fallback: season window, Open-Meteo monthly
aggregation, Sentinel-2 NDVI from local GeoTIFFs, and source labelling in
fetch_sequence. No network access.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from terravision import core, opendata
from terravision.opendata import season_window, window_label


# ── Season window ────────────────────────────────────────────────────────────
class TestSeasonWindow:
    def test_northern_wheat_ends_in_june(self):
        months = season_window(31.5, "Wheat", today=date(2026, 12, 21))
        assert months == [(2026, m) for m in range(1, 7)]

    def test_harvest_not_yet_published_uses_previous_year(self):
        # 30 June + 5-day ERA5 delay is after 3 July, so the 2026 season is not ready.
        months = season_window(31.5, "Wheat", today=date(2026, 7, 3))
        assert months[-1] == (2025, 6)

    def test_southern_hemisphere_shifts_six_months(self):
        months = season_window(-34.0, "Wheat", today=date(2026, 12, 21))
        assert months[-1] == (2025, 12)
        assert months[0] == (2025, 7)

    def test_window_crosses_new_year(self):
        months = season_window(31.5, "Wheat", harvest_month=2, today=date(2026, 12, 21))
        assert months == [
            (2025, 9),
            (2025, 10),
            (2025, 11),
            (2025, 12),
            (2026, 1),
            (2026, 2),
        ]

    def test_harvest_month_override(self):
        months = season_window(31.5, "Wheat", harvest_month=4, today=date(2026, 12, 21))
        assert months[-1] == (2026, 4)

    def test_invalid_harvest_month(self):
        with pytest.raises(ValueError):
            season_window(31.5, "Wheat", harvest_month=13)

    def test_label(self):
        assert window_label([(2025, 9), (2026, 2)]) == {
            "start": "2025-09",
            "end": "2026-02",
        }


# ── Open-Meteo aggregation ───────────────────────────────────────────────────
def _hourly(months, temp=15.0, soil=0.25, rain=0.1, drop_month=None):
    times, t, sm, p = [], [], [], []
    for y, m in months:
        days = 31 if m in (1, 3, 5, 7, 8, 10, 12) else 30 if m != 2 else 28
        for d in range(1, days + 1):
            for h in range(24):
                times.append(f"{y}-{m:02d}-{d:02d}T{h:02d}:00")
                missing = (y, m) == drop_month and d > 5
                t.append(None if missing else temp)
                sm.append(None if missing else soil)
                p.append(None if missing else rain)
    return {
        "time": times,
        "temperature_2m": t,
        "soil_moisture_0_to_7cm": sm,
        "precipitation": p,
    }


class TestOpenMeteo:
    def test_monthly_aggregation(self, monkeypatch):
        months = [(2025, 1), (2025, 2)]
        monkeypatch.setattr(opendata, "_open_meteo_hourly", lambda *a: _hourly(months))
        out = opendata.open_meteo_monthly(31.5, 74.3, months)
        assert out[(2025, 1)]["temp_k"] == pytest.approx(288.15)
        assert out[(2025, 1)]["soil_m3_m3"] == pytest.approx(0.25)
        assert out[(2025, 1)]["precip_mm"] == pytest.approx(0.1 * 31 * 24)

    def test_mostly_missing_month_is_dropped(self, monkeypatch):
        months = [(2025, 1), (2025, 2)]
        monkeypatch.setattr(
            opendata,
            "_open_meteo_hourly",
            lambda *a: _hourly(months, drop_month=(2025, 2)),
        )
        out = opendata.open_meteo_monthly(31.5, 74.3, months)
        assert (2025, 1) in out and (2025, 2) not in out

    def test_request_failure_returns_empty(self, monkeypatch):
        monkeypatch.setattr(opendata, "_open_meteo_hourly", lambda *a: None)
        assert opendata.open_meteo_monthly(31.5, 74.3, [(2025, 1)]) == {}

    def test_recent_30_days(self, monkeypatch):
        hourly = _hourly([(2025, 1)], temp=20.0, rain=0.05)
        monkeypatch.setattr(opendata, "_open_meteo_hourly", lambda *a: hourly)
        out = opendata.open_meteo_recent(31.5, 74.3)
        assert out["temp_c"] == pytest.approx(20.0)
        assert out["precip_mm_month"] == pytest.approx(0.05 * 30 * 24)
        assert out["source"] == "open-meteo-era5"

    def test_http_error_is_handled(self, monkeypatch):
        import requests

        def boom(*a, **k):
            raise requests.ConnectionError("offline")

        monkeypatch.setattr(requests, "get", boom)
        opendata._open_meteo_hourly.cache_clear()
        assert opendata._open_meteo_hourly(1.0, 2.0, "2025-01-01", "2025-01-31") is None


@pytest.fixture(autouse=True)
def _reset_breaker():
    opendata._down_until.clear()
    yield
    opendata._down_until.clear()


def test_failed_service_is_skipped_for_a_while(monkeypatch):
    import requests

    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", boom)
    opendata._open_meteo_hourly.cache_clear()
    assert opendata._open_meteo_hourly(1.0, 2.0, "2025-01-01", "2025-01-31") is None
    assert opendata._open_meteo_hourly(3.0, 4.0, "2025-01-01", "2025-01-31") is None
    assert len(calls) == 1  # the second call did not wait on the network again

    opendata._down_until["open-meteo"] = 0.0  # cooldown over
    assert opendata._open_meteo_hourly(5.0, 6.0, "2025-01-01", "2025-01-31") is None
    assert len(calls) == 2  # retried once the cooldown is over


def test_failures_are_not_cached():
    calls = []

    @opendata._cache_successes(maxsize=4)
    def flaky(x):
        calls.append(x)
        return None if len(calls) == 1 else x * 2

    assert flaky(3) is None
    assert flaky(3) == 6  # retried after the failure
    assert flaky(3) == 6  # now served from cache
    assert len(calls) == 2


# ── Sentinel-2 NDVI from local GeoTIFFs ──────────────────────────────────────
rasterio = pytest.importorskip("rasterio")

LAT, LON = 31.5, 74.3  # UTM zone 43N


def _write_band(path, data, res):
    from rasterio.transform import from_origin
    from rasterio.warp import transform

    xs, ys = transform("EPSG:4326", "EPSG:32643", [LON], [LAT])
    half = data.shape[0] * res / 2
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=data.dtype,
        crs="EPSG:32643",
        transform=from_origin(xs[0] - half, ys[0] + half, res, res),
    ) as dst:
        dst.write(data, 1)


def _fake_item(tmp_path, red=1000, nir=3000, scl_value=4, baseline="05.10", name="a"):
    size = 300  # 3 km at 10 m
    paths = {}
    for band, value, res, n in (
        ("B04", red, 10, size),
        ("B08", nir, 10, size),
        ("SCL", scl_value, 20, size // 2),
    ):
        p = tmp_path / f"{name}_{band}.tif"
        _write_band(p, np.full((n, n), value, dtype="uint16"), res)
        paths[band] = SimpleNamespace(href=str(p))
    return SimpleNamespace(
        assets=paths,
        properties={"s2:processing_baseline": baseline, "eo:cloud_cover": 5},
    )


class TestSentinelNdvi:
    def test_scene_ndvi_with_reflectance_offset(self, tmp_path):
        # Baseline 04.00+ adds 1000: (4000-1000 - (2000-1000)) / (3000 + 1000) = 0.5
        item = _fake_item(tmp_path, red=2000, nir=4000, baseline="05.10")
        assert opendata._scene_ndvi(item, LON, LAT) == pytest.approx(0.5)

    def test_scene_ndvi_old_baseline_has_no_offset(self, tmp_path):
        item = _fake_item(tmp_path, red=1000, nir=3000, baseline="02.14")
        assert opendata._scene_ndvi(item, LON, LAT) == pytest.approx(0.5)

    def test_cloudy_scene_is_rejected(self, tmp_path):
        item = _fake_item(tmp_path, scl_value=9)  # 9 = cloud high probability
        assert opendata._scene_ndvi(item, LON, LAT) is None

    def test_planetary_search_uses_clearest_scenes(self, tmp_path, monkeypatch):
        import planetary_computer  # noqa: F401
        import pystac_client

        items = [
            _fake_item(tmp_path, red=2000, nir=4000, name="clear"),
            _fake_item(tmp_path, scl_value=9, name="cloud"),
        ]

        class FakeSearch:
            def items(self):
                return iter(items)

        class FakeClient:
            def search(self, **kwargs):
                assert kwargs["collections"] == ["sentinel-2-l2a"]
                return FakeSearch()

        monkeypatch.setattr(pystac_client.Client, "open", lambda *a, **k: FakeClient())
        opendata.planetary_ndvi.cache_clear()
        assert opendata.planetary_ndvi(LAT, LON, 2025, 3) == pytest.approx(0.5)

    def test_planetary_failure_returns_none(self, monkeypatch):
        import pystac_client

        def boom(*a, **k):
            raise OSError("offline")

        monkeypatch.setattr(pystac_client.Client, "open", boom)
        opendata.planetary_ndvi.cache_clear()
        assert opendata.planetary_ndvi(1.0, 2.0, 2025, 1) is None


# ── fetch_sequence source labelling ──────────────────────────────────────────
class TestFetchSequence:
    @pytest.fixture(autouse=True)
    def _offline_gee(self, monkeypatch):
        monkeypatch.setattr(core, "_gee_available", lambda: False)

    def test_demo_when_open_data_disabled(self, monkeypatch):
        monkeypatch.setenv("TERRAVISION_OPEN_DATA", "0")
        seq, sources = core.fetch_sequence(31.5, 74.3, "Wheat")
        assert len(seq) == 6
        assert sources["ndvi"] == sources["climate"] == "demo"
        assert set(sources["window"]) == {"start", "end"}

    def test_open_data_fills_every_month(self, monkeypatch):
        monkeypatch.setenv("TERRAVISION_OPEN_DATA", "1")
        monkeypatch.setattr(
            opendata,
            "open_meteo_monthly",
            lambda lat, lon, months: {
                k: {"temp_k": 290.0, "soil_m3_m3": 0.3, "precip_mm": 40.0} for k in months
            },
        )
        monkeypatch.setattr(
            opendata,
            "planetary_ndvi_monthly",
            lambda lat, lon, months: dict.fromkeys(months, 0.6),
        )
        seq, sources = core.fetch_sequence(31.5, 74.3, "Wheat")
        assert seq == [[0.6, 290.0, 0.3]] * 6
        assert sources["ndvi"] == "planetary-computer"
        assert sources["climate"] == "open-meteo"

    def test_partial_open_data_is_labelled_mixed(self, monkeypatch):
        monkeypatch.setenv("TERRAVISION_OPEN_DATA", "1")
        monkeypatch.setattr(opendata, "open_meteo_monthly", lambda *a: {})
        monkeypatch.setattr(
            opendata,
            "planetary_ndvi_monthly",
            lambda lat, lon, months: {months[-1]: 0.7},
        )
        seq, sources = core.fetch_sequence(31.5, 74.3, "Wheat")
        assert seq[-1][0] == pytest.approx(0.7)
        assert sources["ndvi"] == "mixed: demo, planetary-computer"
        assert sources["climate"] == "demo"

    def test_harvest_month_sets_window(self, monkeypatch):
        monkeypatch.setenv("TERRAVISION_OPEN_DATA", "0")
        _, sources = core.fetch_sequence(31.5, 74.3, "Wheat", harvest_month=4)
        assert sources["window"]["end"].endswith("-04")
