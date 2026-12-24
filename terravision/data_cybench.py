"""
TerraVision AI: real training data from CY-Bench.

CY-Bench (Paudel, Kallenberg et al., Earth Syst. Sci. Data 18, 3997-4018, 2026,
https://doi.org/10.5194/essd-18-3997-2026) pairs official subnational yield
statistics with satellite and weather predictors. This module turns a CY-Bench
folder into the model's input format: one sample per (region, harvest year), a
6-month sequence ending in the harvest month, each month holding

    [NDVI, mean air temperature (K), surface soil moisture (m3/m3)]

and the target is the reported yield in t/ha.

Sources inside CY-Bench: NDVI from NASA MOD09CMG, temperature from AgERA5,
soil moisture from NASA GLDAS, yields from national and EU statistics. The
data is not redistributed with this repository; ``download_sample`` fetches the
public CY-Bench sample (Spain and the Netherlands, wheat and maize).
"""

from __future__ import annotations

import pathlib
import subprocess
from dataclasses import dataclass

import numpy as np
import pandas as pd

SAMPLE_REPO = "https://github.com/WUR-AI/sample_data.git"
SEQ_LEN = 6

# CY-Bench crop folder → TerraVision crop name
CROPS = {"wheat": "Wheat", "maize": "Maize"}

# Yields outside these bounds (t/ha) are reporting errors, e.g. 33.7 t/ha wheat.
YIELD_BOUNDS = {"Wheat": (0.3, 12.0), "Maize": (0.5, 20.0)}

# GLDAS surface layer is 0-2 cm: kg/m2 / (1000 kg/m3 * 0.02 m) = m3/m3
SSM_KG_M2_TO_M3_M3 = 1.0 / 20.0


@dataclass
class Dataset:
    X: np.ndarray  # (n, 6, 3)
    y: np.ndarray  # (n,) yield t/ha
    crop: np.ndarray  # (n,) "Wheat" | "Maize"
    country: np.ndarray  # (n,)
    region: np.ndarray  # (n,) CY-Bench adm_id
    year: np.ndarray  # (n,) harvest year
    prec_last_month: np.ndarray  # (n,) mm, for evaluating the ERA5 correction
    temp_last_month: np.ndarray  # (n,) degC


def download_sample(dest: str | pathlib.Path) -> pathlib.Path:
    """Shallow-clone the public CY-Bench sample if it is not already there."""
    dest = pathlib.Path(dest)
    if not (dest / "wheat").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", SAMPLE_REPO, str(dest)], check=True
        )
    return dest


def ndvi_from_mod09cmg(raw: pd.Series) -> pd.Series:
    """MOD09CMG stores NDVI as 50-250; 0 is no data. CY-Bench: (x - 50) / 200."""
    raw = raw.where(raw > 0)
    return ((raw - 50.0) / 200.0).clip(-0.2, 1.0)


def _monthly(df: pd.DataFrame, cols: list[str], how: str = "mean") -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    df["ym"] = df["date"].dt.to_period("M")
    return df.groupby(["adm_id", "ym"])[cols].agg(how)


def _harvest_month(eos_doy: float) -> int:
    """Month (1-12) of the end-of-season day of year."""
    doy = int(round(eos_doy)) % 366 or 1
    return int((pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=doy - 1)).month)


def load_country(root: pathlib.Path, crop_dir: str, cc: str) -> Dataset | None:
    folder = root / crop_dir / cc
    if not folder.exists():
        return None
    crop = CROPS[crop_dir]

    def read(name: str, **kw) -> pd.DataFrame:
        return pd.read_csv(folder / f"{name}_{crop_dir}_{cc}.csv", **kw)

    yields = read("yield").rename(columns={"yield": "yield_t_ha"})
    cal = read("crop_calendar").set_index("adm_id")
    ndvi = read("ndvi")
    ndvi["ndvi"] = ndvi_from_mod09cmg(ndvi["ndvi"])
    meteo = read("meteo", usecols=["adm_id", "date", "tavg", "prec"])
    soil = read("soil_moisture", usecols=["adm_id", "date", "ssm"])

    nd_m = _monthly(ndvi, ["ndvi"])
    tm_m = _monthly(meteo, ["tavg"])
    pr_m = _monthly(meteo, ["prec"], how="sum")
    sm_m = _monthly(soil, ["ssm"])
    monthly = nd_m.join([tm_m, pr_m, sm_m], how="inner")

    lo, hi = YIELD_BOUNDS[crop]
    yields = yields[yields["yield_t_ha"].between(lo, hi)]

    rows: dict[str, list] = {k: [] for k in Dataset.__dataclass_fields__}
    for rec in yields.itertuples(index=False):
        if rec.adm_id not in cal.index:
            continue
        end = pd.Period(
            year=int(rec.harvest_year),
            month=_harvest_month(cal.loc[rec.adm_id, "eos"]),
            freq="M",
        )
        months = [end - k for k in range(SEQ_LEN - 1, -1, -1)]  # oldest first
        try:
            block = monthly.loc[[(rec.adm_id, m) for m in months]]
        except KeyError:
            continue  # a month is missing (e.g. soil moisture starts in 2003)
        if block.isna().any().any():
            continue
        seq = np.column_stack(
            [
                block["ndvi"].to_numpy(),
                block["tavg"].to_numpy() + 273.15,
                block["ssm"].to_numpy() * SSM_KG_M2_TO_M3_M3,
            ]
        )
        rows["X"].append(seq)
        rows["y"].append(float(rec.yield_t_ha))
        rows["crop"].append(crop)
        rows["country"].append(cc)
        rows["region"].append(rec.adm_id)
        rows["year"].append(int(rec.harvest_year))
        rows["prec_last_month"].append(float(block["prec"].iloc[-1]))
        rows["temp_last_month"].append(float(block["tavg"].iloc[-1]))

    if not rows["X"]:
        return None
    return Dataset(**{k: np.asarray(v) for k, v in rows.items()})


def load_cybench(root: str | pathlib.Path) -> Dataset:
    """Load every wheat and maize country folder found under ``root``."""
    root = pathlib.Path(root)
    parts = []
    for crop_dir in CROPS:
        base = root / crop_dir
        if not base.exists():
            continue
        for cc_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            ds = load_country(root, crop_dir, cc_dir.name)
            if ds is not None:
                parts.append(ds)
    if not parts:
        raise FileNotFoundError(f"No CY-Bench wheat/maize folders under {root}")
    return Dataset(
        **{
            k: np.concatenate([getattr(p, k) for p in parts])
            for k in Dataset.__dataclass_fields__
        }
    )


def load_prepared(path: str | pathlib.Path) -> Dataset:
    """
    Load the .npz written by scripts/prepare_cybench.py: the full CY-Bench
    wheat and maize sets, already reduced to 6-month sequences per region-year.
    """
    d = np.load(path)
    return Dataset(
        X=d["X"].astype(np.float32),
        y=d["y"].astype(np.float32),
        crop=d["crop"].astype(str),
        country=d["country"].astype(str),
        region=d["region"].astype(str),
        year=d["year"].astype(int),
        prec_last_month=d["prec_last_month"].astype(np.float32),
        temp_last_month=d["temp_last_month"].astype(np.float32),
    )


def load_prepared_coords(path: str | pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude of each region-year in a prepared .npz."""
    d = np.load(path)
    return d["lat"].astype(np.float32), d["lon"].astype(np.float32)
