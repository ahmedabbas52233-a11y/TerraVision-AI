"""
TerraVision AI — terravision/core.py
Shared inference logic consumed by both app.py (Streamlit) and api.py (FastAPI).

Author  : Ahmad Abbas Hussain <ahmedabbas52233@gmail.com>
Version : 3.0.0
License : CC BY 4.0

Fixes applied in this version
──────────────────────────────
[FIX-1] get_live_features() demo fallback now varies by lat/lon instead of
        returning the same hardcoded prior regardless of location.
[FIX-2] get_era5_features() demo fallback now modulates temperature and
        precipitation by latitude so climate values differ per region.
[FIX-3] load_model() returns None gracefully (no crash) when checkpoint is
        missing; callers already check for None before running inference.
[FIX-4] _init_ee_from_json() raises a descriptive error when the GCP project
        is not registered, so the caller can show a targeted warning.
"""

from __future__ import annotations

import math
import os
import pathlib
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TypedDict

import numpy as np
import torch
import torch.nn as nn

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

MODEL_VERSION: str = "3.0.0"
CARBON_FRACTION: float = 0.47  # IPCC 2006 Vol.4 AFOLU carbon fraction
# Fixed confidence reported only in mock mode and in reports without a model.
# MC Dropout confidence from a real model is not clipped to it.
CONFIDENCE_FLOOR: float = 85.0

# Crops present in the V2 model's real training data (CY-Bench). Other crops
# still get a prediction, but the model has never seen a yield for them.
TRAINED_CROPS: tuple[str, ...] = ("Wheat", "Maize")

# Crop bio-physical parameters used for yield scaling and demo priors
CROP_PARAMS: dict[str, dict] = {
    "Wheat": {
        "ndvi_prior": 0.38,
        "temp_K": 285.0,
        "moisture": 0.025,
        "ndvi_scale": 9.5,  # raw → t/ha multiplier
        "opt_temp_c": 18.0,  # optimal growing temperature (°C)
        "opt_precip": 55.0,  # optimal monthly precipitation (mm)
    },
    "Rice": {
        "ndvi_prior": 0.45,
        "temp_K": 299.0,
        "moisture": 0.040,
        "ndvi_scale": 11.0,
        "opt_temp_c": 27.0,
        "opt_precip": 90.0,
    },
    "Maize": {
        "ndvi_prior": 0.52,
        "temp_K": 293.0,
        "moisture": 0.030,
        "ndvi_scale": 14.5,
        "opt_temp_c": 24.0,
        "opt_precip": 70.0,
    },
    "Soybean": {
        "ndvi_prior": 0.42,
        "temp_K": 291.0,
        "moisture": 0.028,
        "ndvi_scale": 7.5,
        "opt_temp_c": 22.0,
        "opt_precip": 65.0,
    },
}

# Model checkpoint paths (V2 preferred, V1 fallback)
_ROOT = pathlib.Path(__file__).parent.parent
_CKPT_V2 = _ROOT / "models" / "terravision_v2.pth"
_CKPT_V1 = _ROOT / "models" / "terravision_v1.pth"

# One loaded model is shared by every request thread. MC Dropout has to switch
# dropout layers on and off, so all forward passes go through this lock to stop
# one request's sampling from leaking into another request's point estimate.
_INFER_LOCK = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# TYPE ALIASES
# ─────────────────────────────────────────────────────────────────────────────


class ConfidenceResult(TypedDict):
    confidence_pct: float
    std_yield: float
    ci_95_lower: float
    ci_95_upper: float
    n_passes: int


# ─────────────────────────────────────────────────────────────────────────────
# MODEL DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────


class TerraVisionTransformer(nn.Module):
    """
    V1 — Single-timestep Spatio-Temporal Transformer.
    Input : (batch, 3)  →  [NDVI, temperature_K, soil_moisture]
    Output: (batch, 1)  →  raw predicted yield (t/ha, unscaled)
    Parameters: 25,089  (~98 KB checkpoint)
    """

    SEQ_LEN: int = 1  # sentinel used by is_v2()

    def __init__(self, input_dim: int = 3, model_dim: int = 64) -> None:
        super().__init__()
        # Per-feature input scaling fitted on the training set and saved in the
        # checkpoint. Defaults (0, 1) leave inputs unchanged.
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        # Conformal calibration: half-width of the 95% interval as a fraction of
        # the predicted yield, measured on held-out years. 0 = not calibrated.
        self.register_buffer("ci_rel_halfwidth", torch.zeros(()))
        # Interval half-width = ci_rel_halfwidth * yield ** ci_power. 1 = proportional
        # to the yield (older checkpoints); smaller values widen less for big yields.
        self.register_buffer("ci_power", torch.ones(()))
        self.input_proj = nn.Linear(input_dim, model_dim)
        self.attention = nn.MultiheadAttention(model_dim, num_heads=4, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, 128),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 3) → unsqueeze to (batch, 1, 3) for attention
        x = (x - self.feat_mean) / self.feat_std
        x = self.input_proj(x.unsqueeze(1))  # (B, 1, 64)
        x, _ = self.attention(x, x, x)  # (B, 1, 64)
        return self.ffn(x.squeeze(1))  # (B, 1)


class TerraVisionTransformerV2(nn.Module):
    """
    V2 — 6-month Spatio-Temporal Transformer with genuine temporal attention.
    Input : (batch, seq_len=6, 3)  →  [NDVI, temperature_K, soil_moisture] × 6 months
    Output: (batch, 1)             →  raw predicted yield (t/ha, unscaled)
    """

    SEQ_LEN: int = 6

    def __init__(self, input_dim: int = 3, model_dim: int = 64, seq_len: int = 6) -> None:
        super().__init__()
        self.seq_len = seq_len
        # Per-feature input scaling fitted on the training set and saved in the
        # checkpoint. Defaults (0, 1) leave inputs unchanged.
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))
        # Conformal calibration: half-width of the 95% interval as a fraction of
        # the predicted yield, measured on held-out years. 0 = not calibrated.
        self.register_buffer("ci_rel_halfwidth", torch.zeros(()))
        # Interval half-width = ci_rel_halfwidth * yield ** ci_power. 1 = proportional
        # to the yield (older checkpoints); smaller values widen less for big yields.
        self.register_buffer("ci_power", torch.ones(()))
        self.input_proj = nn.Linear(input_dim, model_dim)
        self.attention = nn.MultiheadAttention(model_dim, num_heads=4, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, 128),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, 1),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, 3)
        x = (x - self.feat_mean) / self.feat_std
        x = self.input_proj(x)  # (B, S, 64)
        x, _ = self.attention(x, x, x)  # (B, S, 64)
        x = x.mean(dim=1)  # temporal pooling → (B, 64)
        return self.ffn(x)  # (B, 1)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────


def is_v2(model: nn.Module) -> bool:
    """Return True if the loaded model is TerraVisionTransformerV2."""
    return getattr(model, "SEQ_LEN", 1) > 1


# Weather inputs per month: NDVI, temperature (K), soil moisture (m3/m3).
N_WEATHER = 3
N_LOCATION = 3


def location_features(lat: float, lon: float) -> list[float]:
    """
    Latitude and longitude as a point on the unit sphere, so the model sees
    179 and -179 degrees of longitude as neighbours.
    """
    la, lo = math.radians(lat), math.radians(lon)
    return [math.sin(la), math.cos(la) * math.sin(lo), math.cos(la) * math.cos(lo)]


def uses_location(model: nn.Module) -> bool:
    """True for checkpoints trained with location inputs (6 features per month)."""
    return model.input_proj.in_features == N_WEATHER + N_LOCATION


def with_location(model: nn.Module, features: list, lat: float, lon: float) -> list:
    """Append the location features to a V1 vector or to every month of a V2 sequence."""
    if not uses_location(model):
        return features
    loc = location_features(lat, lon)
    if features and isinstance(features[0], (list, tuple)):
        return [list(month) + loc for month in features]
    return list(features) + loc


def load_model() -> nn.Module | None:
    """
    Load model checkpoint.  V2 is preferred; V1 is the fallback.
    Returns None (no crash) if neither checkpoint exists — callers
    must guard with `if model is None`.
    """
    for ckpt, cls in (
        (_CKPT_V2, TerraVisionTransformerV2),
        (_CKPT_V1, TerraVisionTransformer),
    ):
        if ckpt.exists():
            try:
                state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
                # The checkpoint decides the input size: 3 (weather) or 6 (+ location).
                model = cls(input_dim=int(state["input_proj.weight"].shape[1]))
                missing, unexpected = model.load_state_dict(state, strict=False)
                # Checkpoints from before ci_power keep its default (proportional).
                if unexpected or set(missing) - {"ci_power"}:
                    raise RuntimeError(f"checkpoint mismatch: {missing or unexpected}")
                model.eval()
                return model
            except Exception as exc:  # noqa: BLE001
                print(f"[TerraVision] WARNING — could not load {ckpt.name}: {exc}")
    print(
        "[TerraVision] WARNING — no model checkpoint found in models/. "
        "Run train.py to generate terravision_v1.pth."
    )
    return None


# ─────────────────────────────────────────────────────────────────────────────
# GEE HELPER  (internal — not called by app.py/api.py directly)
# ─────────────────────────────────────────────────────────────────────────────


def _gee_available() -> bool:
    """Return True only if GEE has already been initialised by the caller."""
    try:
        import ee

        ee.Number(1).getInfo()  # lightweight probe
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────────────────────
# DEMO FALLBACK  — FIX-1 & FIX-2
# ─────────────────────────────────────────────────────────────────────────────


def _demo_ndvi(lat: float, lon: float, crop: str) -> float:
    """
    Produce a geographically-varied NDVI prior.
    Uses the crop baseline then modulates it with lat/lon trigonometry so
    that every location returns a distinct, agronomically plausible value.
    This replaces the old hardcoded-per-crop constant (FIX-1).
    """
    base = CROP_PARAMS[crop]["ndvi_prior"]
    # Tropical / sub-tropical latitudes tend toward higher NDVI
    lat_mod = 0.12 * math.cos(math.radians(lat * 1.8))
    # Longitudinal variation (continental interiors vs coastal)
    lon_mod = 0.06 * math.sin(math.radians(lon * 0.9))
    # Seasonal signal (June = northern hemisphere summer peak)
    season = 0.05 * math.sin(math.radians(lat * 3.0))
    return float(np.clip(base + lat_mod + lon_mod + season, 0.02, 0.88))


def _demo_temp_k(lat: float) -> float:
    """
    Estimate surface air temperature in Kelvin from latitude.
    Higher latitudes → cooler temperatures (FIX-2).
    """
    # Equator ~303 K (30°C), poles ~255 K (-18°C)
    base_k = 303.0 - (abs(lat) / 90.0) * 48.0
    # Small lon-independent noise for realism
    return round(float(base_k), 2)


def _demo_soil_vwc(lat: float, lon: float) -> float:
    """
    Volumetric surface soil moisture prior (m3/m3) for the V2 model, which is
    trained on GLDAS surface moisture (typically 0.10-0.40). Tropical wetter.
    """
    base = 0.22
    tropical = 0.08 * math.cos(math.radians(lat * 2.0))
    lon_var = 0.02 * math.sin(math.radians(lon))
    return float(np.clip(base + tropical + lon_var, 0.05, 0.45))


def _demo_era5(lat: float, lon: float) -> dict:
    """
    ERA5-Land fallback with realistic geographic variation (FIX-2).
    Returns the same dict shape as the live GEE call.
    """
    temp_k = _demo_temp_k(lat)
    temp_c = temp_k - 273.15
    # Monthly precipitation: tropical/coastal wetter, polar/continental drier
    base_p = 55.0
    trop_p = 40.0 * math.cos(math.radians(lat * 1.6))
    lon_p = 10.0 * math.sin(math.radians(lon * 0.5))
    precip = float(np.clip(base_p + trop_p + lon_p, 5.0, 180.0))
    return {
        "temp_c": round(temp_c, 1),
        "precip_mm_month": round(precip, 1),
        "source": "demo-prior",
    }


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FEATURE EXTRACTORS
# ─────────────────────────────────────────────────────────────────────────────


def _open_data_enabled() -> bool:
    """Open-Meteo / Planetary Computer fallback; TERRAVISION_OPEN_DATA=0 turns it off."""
    return os.getenv("TERRAVISION_OPEN_DATA", "1") != "0"


def _demo_month(lat: float, lon: float, crop: str, index: int) -> list[float]:
    """Location-aware synthetic [NDVI, temp_K, soil_m3_m3] for month ``index`` (0-5)."""
    phase = math.sin(math.radians(index * 60))
    ndvi = float(np.clip(_demo_ndvi(lat, lon, crop) + 0.04 * phase, 0.02, 0.88))
    temp_k = float(_demo_temp_k(lat) + 2.0 * phase)
    soil = float(np.clip(_demo_soil_vwc(lat, lon) + 0.02 * phase, 0.05, 0.45))
    return [ndvi, temp_k, soil]


def _gee_months(lat: float, lon: float, months: list) -> dict:
    """
    Monthly Sentinel-2 NDVI (1 km square) and ERA5-Land temperature and surface
    soil moisture from Earth Engine. Missing values are None.
    """
    import ee

    point = ee.Geometry.Point([lon, lat])
    buf = point.buffer(500)
    out: dict = {}
    for y, m in months:
        mn_start = f"{y}-{m:02d}-01"
        ny, nm = (y, m + 1) if m < 12 else (y + 1, 1)
        mn_end = f"{ny}-{nm:02d}-01"
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(buf)
            .filterDate(mn_start, mn_end)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
            .select(["B4", "B8"])
            .median()
        )
        ndvi = (
            s2.normalizedDifference(["B8", "B4"])
            .reduceRegion(
                reducer=ee.Reducer.mean(), geometry=buf, scale=10, maxPixels=1e6
            )
            .get("nd")
            .getInfo()
        )
        climate = (
            ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
            .filterDate(mn_start, mn_end)
            .select(["temperature_2m", "volumetric_soil_water_layer_1"])
            .mean()
            .reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=point.buffer(10_000),
                scale=11_132,
                maxPixels=1e6,
            )
            .getInfo()
            or {}
        )
        out[(y, m)] = {
            "ndvi": ndvi,
            "temp_k": climate.get("temperature_2m"),
            "soil_m3_m3": climate.get("volumetric_soil_water_layer_1"),
        }
    return out


def _source_label(sources: list[str]) -> str:
    unique = sorted(set(sources))
    return unique[0] if len(unique) == 1 else "mixed: " + ", ".join(unique)


def fetch_sequence(
    lat: float, lon: float, crop: str, harvest_month: int | None = None
) -> tuple[list[list[float]], dict]:
    """
    The model input for one location: 6 months [[NDVI, temp_K, soil_m3_m3]],
    oldest first, ending in the most recent harvest month (as in training).

    Each value comes from the first source that has it:
    Earth Engine → Open-Meteo / Planetary Computer → location-aware demo prior.
    Returns (sequence, {"ndvi": source, "climate": source, "window": {...}}).
    """
    from terravision import opendata

    months = opendata.season_window(lat, crop, harvest_month)
    ndvi: dict = {}
    climate: dict = {}
    ndvi_src: dict = {}
    clim_src: dict = {}

    if _gee_available():
        try:
            for key, v in _gee_months(lat, lon, months).items():
                if v["ndvi"] is not None:
                    ndvi[key], ndvi_src[key] = float(v["ndvi"]), "earth-engine"
                if v["temp_k"] is not None and v["soil_m3_m3"] is not None:
                    climate[key] = {"temp_k": v["temp_k"], "soil_m3_m3": v["soil_m3_m3"]}
                    clim_src[key] = "earth-engine"
        except Exception as exc:
            print(f"[TerraVision] Earth Engine features failed: {exc}")

    if _open_data_enabled():
        missing_clim = [k for k in months if k not in climate]
        if missing_clim:
            for key, v in opendata.open_meteo_monthly(lat, lon, missing_clim).items():
                climate[key], clim_src[key] = v, "open-meteo"
        missing_ndvi = [k for k in months if k not in ndvi]
        if missing_ndvi:
            for key, v in opendata.planetary_ndvi_monthly(lat, lon, missing_ndvi).items():
                ndvi[key], ndvi_src[key] = v, "planetary-computer"

    seq: list[list[float]] = []
    for i, key in enumerate(months):
        demo = _demo_month(lat, lon, crop, i)
        n = float(np.clip(ndvi[key], 0.0, 1.0)) if key in ndvi else demo[0]
        c = climate.get(key)
        t = float(c["temp_k"]) if c else demo[1]
        sm = float(c["soil_m3_m3"]) if c else demo[2]
        seq.append([n, t, sm])
        ndvi_src.setdefault(key, "demo")
        clim_src.setdefault(key, "demo")

    sources = {
        "ndvi": _source_label([ndvi_src[k] for k in months]),
        "climate": _source_label([clim_src[k] for k in months]),
        "window": opendata.window_label(months),
    }
    return seq, sources


def get_live_features_v2(
    lat: float, lon: float, crop: str, harvest_month: int | None = None
) -> list[list[float]]:
    """V2 input: 6 months of [NDVI, temp_K, soil_m3_m3] ending at harvest, oldest first."""
    return fetch_sequence(lat, lon, crop, harvest_month)[0]


def get_live_features(
    lat: float, lon: float, crop: str, harvest_month: int | None = None
) -> list[float]:
    """V1 input: [NDVI, temp_K, soil_m3_m3] for the harvest month (last month of V2)."""
    return get_live_features_v2(lat, lon, crop, harvest_month)[-1]


def get_era5_features(lat: float, lon: float) -> dict:
    """
    Pull 30-day ERA5-Land temperature + precipitation from GEE.
    Returns dict: { temp_c, precip_mm_month, source }
    Falls back to location-aware synthetic values when GEE unavailable (FIX-2).
    """
    if _gee_available():
        try:
            from datetime import date, timedelta

            import ee

            end = date.today()
            start = end - timedelta(days=30)
            point = ee.Geometry.Point([lon, lat])
            buf = point.buffer(10_000)  # 10 km ERA5 sampling buffer

            era5 = (
                ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
                .filterBounds(buf)
                .filterDate(str(start), str(end))
                .select(["temperature_2m", "total_precipitation_sum"])
                .mean()
            )
            stats = era5.reduceRegion(
                reducer=ee.Reducer.mean(), geometry=buf, scale=11_132, maxPixels=1e6
            ).getInfo()

            temp_k = stats.get("temperature_2m")
            precip = stats.get("total_precipitation_sum")

            if temp_k is None or precip is None:
                raise ValueError("ERA5 returned None values")

            temp_c = float(temp_k) - 273.15
            precip_mm_mo = float(precip) * 1000 * 30  # m/day → mm/month
            return {
                "temp_c": round(temp_c, 1),
                "precip_mm_month": round(precip_mm_mo, 1),
                "source": "era5-land",
            }

        except Exception as exc:
            print(f"[TerraVision] ERA5 fallback: {exc}")

    if _open_data_enabled():
        from terravision import opendata

        recent = opendata.open_meteo_recent(lat, lon)
        if recent:
            return recent

    return _demo_era5(lat, lon)


def get_ndvi_tile_url(lat: float, lon: float) -> str | None:
    """
    Build a 12-month Sentinel-2 NDVI composite tile URL via GEE.
    Returns None when GEE is unavailable (caller hides the layer).
    """
    if not _gee_available():
        return None
    try:
        from datetime import date, timedelta

        import ee

        end = date.today()
        start = end - timedelta(days=365)
        point = ee.Geometry.Point([lon, lat])
        buf = point.buffer(50_000)

        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(buf)
            .filterDate(str(start), str(end))
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 20))
            .select(["B4", "B8"])
            .median()
        )
        ndvi_img = s2.normalizedDifference(["B8", "B4"]).rename("NDVI")

        vis_params = {
            "min": -0.1,
            "max": 0.8,
            "palette": [
                "8B4513",
                "D2691E",
                "F4D03F",
                "A9D18E",
                "4CAF50",
                "1B7A3E",
                "005A1F",
            ],
        }
        map_id = ndvi_img.getMapId(vis_params)
        return map_id["tile_fetcher"].url_format

    except Exception as exc:
        print(f"[TerraVision] NDVI tile URL failed: {exc}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# YIELD COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────


def compute_yield(raw: float, ndvi: float, crop: str) -> float:
    """
    Scale raw transformer output to agronomically plausible t/ha.
    Applies NDVI-based penalties for bare soil / sparse vegetation.
    """
    params = CROP_PARAMS[crop]
    scale = params["ndvi_scale"]
    base = abs(raw) * scale

    # NDVI-based modifiers
    if ndvi < 0.05:
        # Bare soil / water — severe penalty
        modifier = 0.15
    elif ndvi < 0.10:
        modifier = 0.15 + (ndvi - 0.05) / 0.05 * 0.25  # 0.15 → 0.40
    elif ndvi < 0.20:
        # Critical — low vegetation
        modifier = 0.40 + (ndvi - 0.10) / 0.10 * 0.35  # 0.40 → 0.75
    elif ndvi < 0.30:
        # Stressed
        modifier = 0.75 + (ndvi - 0.20) / 0.10 * 0.15  # 0.75 → 0.90
    elif ndvi < 0.60:
        # Normal growth
        modifier = 0.90 + (ndvi - 0.30) / 0.30 * 0.10  # 0.90 → 1.00
    else:
        # Optimal / high photosynthetic activity
        modifier = 1.00 + (ndvi - 0.60) / 0.40 * 0.15  # 1.00 → 1.15 max

    return float(max(0.0, base * modifier))


def era5_yield_adjustment(
    yield_base: float,
    temp_c: float,
    precip_mm_month: float,
    crop: str,
) -> float:
    """
    Apply ERA5-Land biophysical correction to the transformer base yield.
    Uses Gaussian thermal-stress and precipitation-adequacy functions.
    """
    params = CROP_PARAMS[crop]
    opt_t = params["opt_temp_c"]
    opt_p = params["opt_precip"]

    # Gaussian thermal stress (σ = 8°C → gentle curve)
    thermal = math.exp(-0.5 * ((temp_c - opt_t) / 8.0) ** 2)

    # Precipitation adequacy: penalty for drought (<50%) and waterlogging (>200%)
    p_ratio = precip_mm_month / opt_p
    if p_ratio < 0.5:
        precip_factor = 0.70 + p_ratio * 0.60  # drought: 0.70 → 1.00
    elif p_ratio <= 2.0:
        precip_factor = 1.00  # adequate
    else:
        precip_factor = 1.00 - min(0.20, (p_ratio - 2.0) * 0.10)  # waterlogging

    adjustment = thermal * precip_factor
    return float(max(0.0, yield_base * adjustment))


# ─────────────────────────────────────────────────────────────────────────────
# CONFIDENCE (MC DROPOUT)
# ─────────────────────────────────────────────────────────────────────────────


def _set_dropout(model: nn.Module, active: bool) -> None:
    """Switch only the Dropout layers, leaving the rest of the model in eval mode."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(active)


def mc_dropout_confidence(
    model: nn.Module,
    tensor: torch.Tensor,
    n_passes: int = 15,
    to_yield: Callable[[float], float] | None = None,
    point_estimate: float | None = None,
) -> ConfidenceResult:
    """
    Estimate prediction uncertainty: Monte Carlo Dropout, widened by the model's
    conformal calibration when it has one.

    Each stochastic pass gives a raw model output. ``to_yield`` converts a raw
    output into the reported unit (t/ha), so the std and the 95% CI are in the
    same unit as the yield shown to the user. Without it the numbers stay in raw
    model units and no calibration is applied.

    The interval is centred on ``point_estimate`` (the deterministic yield)
    when given, so it always contains the reported yield. Confidence is
    100 x (1 - half-width / yield): a ±40% interval gives 60%.
    """
    convert = to_yield or (lambda r: r)
    samples: list[float] = []
    with _INFER_LOCK:
        try:
            model.eval()
            _set_dropout(model, True)
            with torch.no_grad():
                for _ in range(n_passes):
                    samples.append(convert(float(model(tensor).item())))
        finally:
            model.eval()

    arr = np.array(samples, dtype=np.float64)
    centre = float(arr.mean()) if point_estimate is None else float(point_estimate)
    std_y = float(arr.std())

    # MC Dropout alone only measures how much the model wobbles, and on held-out
    # years its "95%" interval held the true yield about 1 time in 4. A model
    # trained with conformal calibration stores how wide the interval must be
    # (relative to the yield) to cover real errors; use that when it is larger.
    rel = float(getattr(model, "ci_rel_halfwidth", torch.zeros(())))
    power = float(getattr(model, "ci_power", torch.ones(())))
    if to_yield is not None and rel > 0:
        half_width = max(rel * abs(centre) ** power, 1.96 * std_y)
        std_y = half_width / 1.96
    else:
        half_width = 1.96 * std_y

    # Narrower interval relative to the yield = higher confidence
    raw_conf = max(0.0, 1.0 - half_width / (abs(centre) + 1e-6)) * 100.0
    conf = float(np.clip(raw_conf, 0.0, 99.9))

    return ConfidenceResult(
        confidence_pct=round(conf, 1),
        std_yield=round(std_y, 4),
        # A yield cannot be negative; raw model units (no to_yield) can be.
        ci_95_lower=round(
            max(0.0, centre - half_width) if to_yield else centre - half_width, 4
        ),
        ci_95_upper=round(centre + half_width, 4),
        n_passes=n_passes,
    )


# ─────────────────────────────────────────────────────────────────────────────
# END-TO-END INFERENCE  (shared by api.py and app.py)
# ─────────────────────────────────────────────────────────────────────────────


def get_features_with_sources(
    model: nn.Module, lat: float, lon: float, crop: str, harvest_month: int | None = None
) -> tuple[list, dict]:
    """Features in the shape the model expects, plus where each input came from."""
    seq, sources = fetch_sequence(lat, lon, crop, harvest_month)
    return (seq if is_v2(model) else seq[-1]), sources


def get_features(
    model: nn.Module, lat: float, lon: float, crop: str, harvest_month: int | None = None
) -> list:
    """Fetch features in the shape the loaded model expects (V1 vector or V2 sequence)."""
    return get_features_with_sources(model, lat, lon, crop, harvest_month)[0]


def current_ndvi(features: list) -> float:
    """NDVI of the most recent observation, for a V1 vector or a V2 monthly sequence."""
    if features and isinstance(features[0], (list, tuple)):
        return float(features[-1][0])  # V2: oldest month first, so the last is newest
    return float(features[0])


def predict_yield(
    model: nn.Module,
    features: list,
    crop: str,
    era5: dict,
    n_passes: int = 20,
    lat: float | None = None,
    lon: float | None = None,
) -> tuple[float, float, float, ConfidenceResult]:
    """
    Run the model on prepared features.
    Returns (ndvi, base_yield_t_ha, era5_adjusted_yield_t_ha, confidence).
    Models trained with location inputs need ``lat`` and ``lon``.
    """
    ndvi = current_ndvi(features)
    if uses_location(model):
        if lat is None or lon is None:
            raise ValueError("This model needs lat and lon to make a prediction")
        features = with_location(model, features, lat, lon)
    tensor = torch.tensor([features], dtype=torch.float32)

    # Both models are trained on real yields and already see temperature and soil
    # moisture. On held-out years the extra hand-made ERA5 correction made the V2
    # model far less accurate (R2 0.74 -> -1.0, see models/training_stats.json),
    # so it is not applied to model output; ``era5`` is kept for reporting.
    def to_yield(raw: float) -> float:
        return compute_yield(raw, ndvi, crop)

    with _INFER_LOCK, torch.no_grad():
        model.eval()
        raw = float(model(tensor).item())

    yield_base = compute_yield(raw, ndvi, crop)
    yield_adj = to_yield(raw)
    conf = mc_dropout_confidence(
        model, tensor, n_passes=n_passes, to_yield=to_yield, point_estimate=yield_adj
    )
    return ndvi, yield_base, yield_adj, conf


# ─────────────────────────────────────────────────────────────────────────────
# NDVI HEALTH CLASSIFICATION
# ─────────────────────────────────────────────────────────────────────────────


def ndvi_status(ndvi: float) -> tuple[str, str, str]:
    """
    Classify NDVI into an agronomic health category.
    Returns (label, recommended_action, streamlit_alert_type).
    """
    if ndvi < 0.20:
        return (
            "🔴 Critical — Low Vegetation Density",
            "Immediate nitrogen-based soil enrichment recommended. "
            "Schedule irrigation audit within 48 hours.",
            "error",
        )
    if ndvi < 0.30:
        return (
            "🟠 Stressed Vegetation",
            "Targeted fertiliser application and irrigation audit advised. "
            "Monitor weekly.",
            "warning",
        )
    if ndvi < 0.60:
        return (
            "🔵 Normal Growth Cycle",
            "Standard agronomic practices appropriate. "
            "Schedule next monitoring in 14 days.",
            "info",
        )
    return (
        "🟢 Optimal — High Photosynthetic Activity",
        "Maintain current agronomic regime. Begin harvest-window planning.",
        "success",
    )


# ─────────────────────────────────────────────────────────────────────────────
# REPORT BUILDER
# ─────────────────────────────────────────────────────────────────────────────


def build_report(
    lat: float,
    lon: float,
    crop: str,
    ndvi: float,
    yield_base: float,
    yield_adj: float,
    carbon: float,
    label: str,
    action: str,
    era5: dict,
    conf: ConfidenceResult | None = None,
) -> str:
    """
    Generate a structured plain-text intelligence report for download.
    """
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    sep = "─" * 72
    conf_pct = conf["confidence_pct"] if conf else CONFIDENCE_FLOOR
    yield_std = conf["std_yield"] if conf else 0.0
    n_passes = conf["n_passes"] if conf else 0
    conf_method = (
        f"MC Dropout · {n_passes} passes" if n_passes else "fixed estimate, no model"
    )

    lines = [
        "╔══════════════════════════════════════════════════════════════════════════╗",
        "║            TerraVision AI — Satellite Intelligence Report               ║",
        "║        Spatio-Temporal Transformer · Sentinel-2 · ERA5-Land             ║",
        "╚══════════════════════════════════════════════════════════════════════════╝",
        "",
        f"  Generated      : {ts}",
        f"  Model Version  : v{MODEL_VERSION}",
        f"  Coordinates    : {lat:+.4f}°, {lon:+.4f}°",
        f"  Crop           : {crop}",
        "",
        sep,
        "  SATELLITE DATA (Sentinel-2 SR Harmonized · 10 m)",
        sep,
        f"  NDVI Index     : {ndvi:.4f}",
        f"  Health Status  : {label}",
        f"  Recommendation : {action}",
        "  Analysis Buffer: 500 m radius",
        "",
        sep,
        "  ERA5-LAND CLIMATE (30-day · 11 km)",
        sep,
        f"  Air Temp (2 m) : {era5.get('temp_c', 'N/A')} °C",
        f"  Monthly Precip : {era5.get('precip_mm_month', 'N/A')} mm",
        f"  Data Source    : {era5.get('source', 'N/A')}",
        "",
        sep,
        "  YIELD FORECAST",
        sep,
        f"  Base Yield     : {yield_base:.3f} t/ha  (transformer output)",
        f"  ERA5-Adj Yield : {yield_adj:.3f} t/ha  (biophysical correction)",
        f"  Yield Delta    : {yield_adj - yield_base:+.3f} t/ha",
        f"  Confidence     : {conf_pct:.1f} %  ({conf_method})",
        f"  Yield Std Dev  : ± {yield_std:.4f} t/ha",
        "",
        sep,
        "  CARBON SEQUESTRATION  (IPCC 2006 Vol. 4 AFOLU)",
        sep,
        f"  C_ag = ŷ × BCEF × CF  ≈  ŷ × {CARBON_FRACTION}",
        f"  Carbon Est.    : {carbon:.3f} Mg C/ha",
        f"  Carbon Fraction: {CARBON_FRACTION} (IPCC CF for dry matter)",
        "",
        sep,
        "  DISCLAIMER",
        sep,
        "  Research & educational use only. Not intended for operational",
        "  agricultural decision-making, financial planning, or carbon",
        "  credit verification without independent field-level validation.",
        "",
        "  © 2026 TerraVision AI · Ahmad Abbas Hussain",
        "  https://github.com/ahmedabbas52233-a11y/TerraVision-AI",
        "",
    ]
    return "\n".join(lines)
