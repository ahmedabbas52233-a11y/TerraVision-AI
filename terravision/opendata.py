"""
TerraVision AI: keyless real inputs when Google Earth Engine is not available.

* Season window: the model is trained on the 6 months that end in the harvest
  month, so live requests use the same kind of window (fix for requests that
  used "the last 6 months" whatever the crop calendar).
* Climate: monthly mean air temperature, surface soil moisture (0-7 cm) and
  precipitation from the Open-Meteo historical API (ERA5 / ERA5-Land). Free for
  non-commercial use, no key; data under CC BY 4.0 (attribution: Open-Meteo.com).
* NDVI: Sentinel-2 L2A from the Microsoft Planetary Computer STAC API (no
  account needed), read from cloud-optimised GeoTIFFs around the point, using
  the scene classification layer to keep only vegetation and bare-soil pixels.

Every network call has a timeout, failures return None, and results are cached,
so the caller can fall back to demo values per input.
"""

from __future__ import annotations

import calendar
import logging
import math
import time
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from functools import wraps

log = logging.getLogger("terravision.opendata")

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
PLANETARY_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
HTTP_TIMEOUT_S = 20
ERA5_DELAY_DAYS = 5  # Open-Meteo ERA5 / ERA5-Land are published with a 5-day delay
SEQ_LEN = 6
BUFFER_M = 500  # NDVI is averaged over a 1 km square around the point

# Typical harvest month in the northern hemisphere. The southern hemisphere is
# shifted by 6 months. Training data (CY-Bench Spain/Netherlands) harvests wheat
# in June to August and maize in October to November. Regions differ (Punjab
# wheat is harvested in April to May), so the API accepts harvest_month.
HARVEST_MONTH_NH: dict[str, int] = {"Wheat": 6, "Maize": 10, "Rice": 10, "Soybean": 10}

# Sentinel-2 scene classes kept for NDVI: 4 vegetation, 5 not vegetated (bare soil)
_SCL_VALID = (4, 5)

Month = tuple[int, int]  # (year, month)

# After a service fails (network down, blocked host), skip it for a while so a
# request does not wait on timeouts again and again. Demo values are used meanwhile.
COOLDOWN_S = 600
_down_until: dict[str, float] = {}


def _available(service: str) -> bool:
    return time.monotonic() >= _down_until.get(service, 0.0)


def _mark_down(service: str) -> None:
    _down_until[service] = time.monotonic() + COOLDOWN_S


def _cache_successes(maxsize: int) -> Callable:
    """Like lru_cache, but a failure (None) is not stored, so it is retried later."""

    def deco(fn: Callable) -> Callable:
        store: dict = {}

        @wraps(fn)
        def wrapper(*args):
            if args in store:
                return store[args]
            value = fn(*args)
            if value is not None:
                if len(store) >= maxsize:
                    store.pop(next(iter(store)))
                store[args] = value
            return value

        wrapper.cache_clear = store.clear  # type: ignore[attr-defined]
        return wrapper

    return deco


# ─────────────────────────────────────────────────────────────────────────────
# SEASON WINDOW
# ─────────────────────────────────────────────────────────────────────────────


def _last_day(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def default_harvest_month(lat: float, crop: str) -> int:
    month = HARVEST_MONTH_NH.get(crop, 7)
    if lat < 0:
        month = (month + 5) % 12 + 1  # shift 6 months for the southern hemisphere
    return month


def season_window(
    lat: float,
    crop: str,
    harvest_month: int | None = None,
    today: date | None = None,
) -> list[Month]:
    """
    The 6 months (oldest first) ending in the most recent harvest month whose
    data is already published (ERA5 has a 5-day delay).
    """
    today = today or date.today()
    hm = harvest_month or default_harvest_month(lat, crop)
    if not 1 <= hm <= 12:
        raise ValueError("harvest_month must be 1-12")
    year = today.year
    if _last_day(year, hm) + timedelta(days=ERA5_DELAY_DAYS) > today:
        year -= 1
    months: list[Month] = []
    y, m = year, hm
    for _ in range(SEQ_LEN):
        months.append((y, m))
        y, m = (y, m - 1) if m > 1 else (y - 1, 12)
    return months[::-1]


def window_label(months: list[Month]) -> dict[str, str]:
    (y0, m0), (y1, m1) = months[0], months[-1]
    return {"start": f"{y0}-{m0:02d}", "end": f"{y1}-{m1:02d}"}


# ─────────────────────────────────────────────────────────────────────────────
# OPEN-METEO CLIMATE
# ─────────────────────────────────────────────────────────────────────────────


def _mean(values: Iterable[float | None]) -> tuple[float | None, int]:
    vals = [v for v in values if v is not None]
    return (sum(vals) / len(vals) if vals else None), len(vals)


@_cache_successes(maxsize=256)
def _open_meteo_hourly(lat: float, lon: float, start: str, end: str) -> dict | None:
    if not _available("open-meteo"):
        return None
    try:
        import requests

        resp = requests.get(
            OPEN_METEO_URL,
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": start,
                "end_date": end,
                "hourly": "temperature_2m,soil_moisture_0_to_7cm,precipitation",
                "timezone": "GMT",
            },
            timeout=HTTP_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("error"):
            raise ValueError(data.get("reason", "Open-Meteo error"))
        return data.get("hourly")
    except Exception as exc:
        log.warning("Open-Meteo unavailable, skipping it for %d s: %s", COOLDOWN_S, exc)
        _mark_down("open-meteo")
        return None


def open_meteo_monthly(lat: float, lon: float, months: list[Month]) -> dict[Month, dict]:
    """
    Monthly temp_k, soil_m3_m3 and precip_mm for each month. A month is left
    out when fewer than half of its hours have data.
    """
    lat_r, lon_r = round(lat, 2), round(lon, 2)  # ~1 km, well inside one ERA5-Land cell
    start = date(*months[0], 1).isoformat()
    end = min(_last_day(*months[-1]), date.today() - timedelta(days=ERA5_DELAY_DAYS))
    hourly = _open_meteo_hourly(lat_r, lon_r, start, end.isoformat())
    if not hourly:
        return {}

    by_month: dict[Month, dict[str, list]] = {}
    for i, ts in enumerate(hourly.get("time", [])):
        key = (int(ts[:4]), int(ts[5:7]))
        bucket = by_month.setdefault(key, {"t": [], "sm": [], "p": []})
        bucket["t"].append(hourly["temperature_2m"][i])
        bucket["sm"].append(hourly["soil_moisture_0_to_7cm"][i])
        bucket["p"].append(hourly["precipitation"][i])

    out: dict[Month, dict] = {}
    for key in months:
        b = by_month.get(key)
        if not b:
            continue
        hours = calendar.monthrange(*key)[1] * 24
        temp_c, n_t = _mean(b["t"])
        soil, n_sm = _mean(b["sm"])
        if temp_c is None or soil is None or min(n_t, n_sm) < hours / 2:
            continue
        precip = sum(v for v in b["p"] if v is not None)
        out[key] = {
            "temp_k": temp_c + 273.15,
            "soil_m3_m3": soil,
            "precip_mm": precip
            * hours
            / max(1, len([v for v in b["p"] if v is not None])),
        }
    return out


def open_meteo_recent(lat: float, lon: float, days: int = 30) -> dict | None:
    """Mean temperature (degC) and precipitation (mm per 30 days) for the latest days."""
    end = date.today() - timedelta(days=ERA5_DELAY_DAYS)
    start = end - timedelta(days=days - 1)
    hourly = _open_meteo_hourly(
        round(lat, 2), round(lon, 2), start.isoformat(), end.isoformat()
    )
    if not hourly:
        return None
    temp_c, n_t = _mean(hourly.get("temperature_2m", []))
    precip = [v for v in hourly.get("precipitation", []) if v is not None]
    if temp_c is None or n_t < days * 12 or not precip:
        return None
    precip_30d = sum(precip) * (30 * 24) / len(precip)
    return {
        "temp_c": round(temp_c, 1),
        "precip_mm_month": round(precip_30d, 1),
        "source": "open-meteo-era5",
    }


# ─────────────────────────────────────────────────────────────────────────────
# PLANETARY COMPUTER NDVI
# ─────────────────────────────────────────────────────────────────────────────


def _scene_ndvi(item, lon: float, lat: float) -> float | None:
    """Mean NDVI of valid pixels in a 1 km square around the point, for one scene."""
    import numpy as np
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.warp import transform
    from rasterio.windows import from_bounds

    def read(asset: str, out_shape=None):
        with rasterio.open(item.assets[asset].href) as ds:
            xs, ys = transform("EPSG:4326", ds.crs, [lon], [lat])
            x, y = xs[0], ys[0]
            win = from_bounds(
                x - BUFFER_M, y - BUFFER_M, x + BUFFER_M, y + BUFFER_M, ds.transform
            )
            return ds.read(
                1,
                window=win,
                out_shape=out_shape,
                boundless=True,
                fill_value=0,
                resampling=Resampling.nearest,
            )

    red = read("B04").astype("float64")
    nir = read("B08", out_shape=red.shape).astype("float64")
    scl = read("SCL", out_shape=red.shape)

    # Processing baseline 04.00 (from 25 Jan 2022) adds 1000 to reflectance.
    baseline = str(item.properties.get("s2:processing_baseline", "00.00"))
    if baseline >= "04.00":
        red, nir = red - 1000.0, nir - 1000.0

    valid = np.isin(scl, _SCL_VALID) & (red > 0) & (nir > 0)
    if valid.mean() < 0.3:  # mostly cloud, shadow, water or outside the tile
        return None
    ndvi = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
    return float(np.clip(ndvi.mean(), -1.0, 1.0))


@_cache_successes(maxsize=512)
def planetary_ndvi(lat: float, lon: float, year: int, month: int) -> float | None:
    """Median NDVI of the clearest Sentinel-2 scenes (up to 3) in one month."""
    if not _available("planetary-computer"):
        return None
    try:
        import planetary_computer
        import pystac_client
        import rasterio

        catalog = pystac_client.Client.open(
            PLANETARY_STAC_URL, modifier=planetary_computer.sign_inplace
        )
        start, end = date(year, month, 1), _last_day(year, month)
        items = list(
            catalog.search(
                collections=["sentinel-2-l2a"],
                intersects={"type": "Point", "coordinates": [lon, lat]},
                datetime=f"{start.isoformat()}/{end.isoformat()}",
                query={"eo:cloud_cover": {"lt": 60}},
                max_items=20,
            ).items()
        )
        items.sort(key=lambda it: it.properties.get("eo:cloud_cover", 100))
        values: list[float] = []
        env = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "GDAL_HTTP_TIMEOUT": str(HTTP_TIMEOUT_S),
            "GDAL_HTTP_MAX_RETRY": "2",
        }
        with rasterio.Env(**env):
            for item in items[:3]:
                v = _scene_ndvi(item, lon, lat)
                if v is not None:
                    values.append(v)
        if not values:
            return None
        values.sort()
        return values[len(values) // 2]
    except ImportError as exc:
        log.warning("Planetary Computer NDVI needs extra packages: %s", exc)
        return None
    except Exception as exc:
        log.warning(
            "Planetary Computer unavailable for %d-%02d, skipping it for %d s: %s",
            year,
            month,
            COOLDOWN_S,
            exc,
        )
        _mark_down("planetary-computer")
        return None


def planetary_ndvi_monthly(
    lat: float, lon: float, months: list[Month]
) -> dict[Month, float]:
    lat_r, lon_r = round(lat, 4), round(lon, 4)
    out: dict[Month, float] = {}
    for key in months:
        v = planetary_ndvi(lat_r, lon_r, *key)
        if v is not None and math.isfinite(v):
            out[key] = v
    return out


# ─────────────────────────────────────────────────────────────────────────────
# LIVE CHECK:  python -m terravision.opendata [lat lon crop [harvest_month]]
# ─────────────────────────────────────────────────────────────────────────────


def _check(lat: float, lon: float, crop: str, harvest_month: int | None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    months = season_window(lat, crop, harvest_month)
    label = window_label(months)
    print(
        f"Location {lat}, {lon}  crop {crop}  season {label['start']} to {label['end']}"
    )

    climate = open_meteo_monthly(lat, lon, months)
    print(f"\nOpen-Meteo (ERA5-Land): {len(climate)}/{len(months)} months")
    for key in months:
        c = climate.get(key)
        if c:
            print(
                f"  {key[0]}-{key[1]:02d}  {c['temp_k'] - 273.15:5.1f} degC  "
                f"soil {c['soil_m3_m3']:.3f} m3/m3  rain {c['precip_mm']:6.1f} mm"
            )
        else:
            print(f"  {key[0]}-{key[1]:02d}  no data")

    print("\nPlanetary Computer (Sentinel-2 NDVI), one month at a time:")
    ndvi = {}
    for key in months:
        v = planetary_ndvi(round(lat, 4), round(lon, 4), *key)
        ndvi[key] = v
        print(
            f"  {key[0]}-{key[1]:02d}  "
            + (f"NDVI {v:.3f}" if v is not None else "no clear scene")
        )

    ok = len(climate) == len(months) and any(v is not None for v in ndvi.values())
    print(
        "\nOK: both sources returned real data."
        if ok
        else "\nSome data is missing; see above."
    )
    return 0 if ok else 1


if __name__ == "__main__":
    import sys

    args = sys.argv[1:]
    lat_a, lon_a = (float(args[0]), float(args[1])) if len(args) >= 2 else (31.52, 74.36)
    crop_a = args[2] if len(args) >= 3 else "Wheat"
    hm_a = int(args[3]) if len(args) >= 4 else None
    raise SystemExit(_check(lat_a, lon_a, crop_a, hm_a))
