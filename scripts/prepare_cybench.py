"""
Prepare CY-Bench for TerraVision training, straight from the downloaded zip.

    python scripts/prepare_cybench.py cybench-data.zip cybench_prepared.npz

Needs only Python 3.10+, numpy and pandas. Reads the zip in chunks (no need to
extract its 6+ GB), and writes one small .npz file: for every region and
harvest year, the 6 months up to harvest of

    [NDVI, mean temperature (K), surface soil moisture (m3/m3)]

with the reported yield (t/ha), plus each region's coordinates.

Data: CY-Bench (Paudel, Kallenberg et al., Earth Syst. Sci. Data 18, 3997-4018,
2026, doi:10.5194/essd-18-3997-2026), EUPL 1.2. NDVI from NASA MOD09CMG,
temperature from AgERA5, soil moisture from NASA GLDAS.
"""

from __future__ import annotations

import io
import sys
import time
import zipfile
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

SEQ_LEN = 6
CROPS = {"wheat": "Wheat", "maize": "Maize"}
YIELD_BOUNDS = {"Wheat": (0.3, 12.0), "Maize": (0.5, 20.0)}
CHUNK = 2_000_000


class Source:
    """A CY-Bench zip or extracted folder; lists and opens the per-country CSVs."""

    def __init__(self, path: str):
        self.path = path
        if path.lower().endswith(".zip"):
            self.zip = zipfile.ZipFile(path)
            self.names = {
                PurePosixPath(n).name: n
                for n in self.zip.namelist()
                if n.endswith(".csv")
            }
        else:
            from pathlib import Path

            self.zip = None
            self.names = {p.name: str(p) for p in Path(path).rglob("*.csv")}

    def has(self, name: str) -> bool:
        return name in self.names

    def open(self, name: str):
        if self.zip:
            return io.TextIOWrapper(self.zip.open(self.names[name]), encoding="utf-8")
        return open(self.names[name], encoding="utf-8")

    def countries(self, crop: str) -> list[str]:
        prefix = f"yield_{crop}_"
        return sorted(n[len(prefix) : -4] for n in self.names if n.startswith(prefix))


def monthly(
    src: Source, name: str, cols: list[str], how: dict[str, str], convert=None
) -> pd.DataFrame:
    """
    Aggregate a daily/dekadal file to (adm_id, year*100+month) in chunks.
    ``convert(chunk)`` rescales values per observation, before averaging.
    """
    parts = []
    with src.open(name) as fh:
        for chunk in pd.read_csv(fh, usecols=["adm_id", "date", *cols], chunksize=CHUNK):
            if convert is not None:
                chunk = convert(chunk)
            chunk["ym"] = pd.to_numeric(chunk["date"], errors="coerce") // 100
            chunk = chunk.dropna(subset=["ym"])
            g = chunk.groupby(["adm_id", "ym"])
            agg = {}
            for c in cols:
                agg[f"{c}_sum"] = g[c].sum(min_count=1)
                agg[f"{c}_n"] = g[c].count()
            parts.append(pd.DataFrame(agg))
    if not parts:
        return pd.DataFrame()
    total = pd.concat(parts).groupby(level=[0, 1]).sum(min_count=1)
    out = pd.DataFrame(index=total.index)
    for c in cols:
        if how[c] == "sum":
            out[c] = total[f"{c}_sum"]
        else:
            out[c] = total[f"{c}_sum"] / total[f"{c}_n"].replace(0, np.nan)
    return out


class NdviConverter:
    """
    MOD09CMG raw NDVI is 50-250 with 0 for no data; later releases may store NDVI
    already. The scale is decided once per file, from its first chunk.
    """

    def __init__(self) -> None:
        self.raw: bool | None = None

    def __call__(self, chunk: pd.DataFrame) -> pd.DataFrame:
        v = chunk["ndvi"]
        if self.raw is None:
            self.raw = bool(v.max(skipna=True) > 2)
        if self.raw:
            v = (v.where(v != 0) - 50.0) / 200.0
        chunk["ndvi"] = v.clip(-0.2, 1.0)
        return chunk


def soil_scale(ssm: pd.Series) -> pd.Series:
    """GLDAS surface layer in kg/m2 over 0-2 cm → m3/m3 (/20); keep if already m3/m3."""
    return ssm / 20.0 if ssm.median(skipna=True) > 1.0 else ssm


def harvest_month(eos_doy: float) -> int:
    doy = int(round(eos_doy)) % 366 or 1
    return int((pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=doy - 1)).month)


def prev_ym(ym: int, k: int) -> int:
    y, m = divmod(int(ym), 100)
    m -= k
    while m <= 0:
        m += 12
        y -= 1
    return y * 100 + m


def country(src: Source, crop: str, cc: str) -> dict | None:
    need = ["yield", "crop_calendar", "ndvi", "meteo", "soil_moisture"]
    names = {k: f"{k}_{crop}_{cc}.csv" for k in need + ["location"]}
    missing = [k for k in need if not src.has(names[k])]
    if missing:
        print(f"  {crop} {cc}: skipped, no {', '.join(missing)}")
        return None
    name = CROPS[crop]
    with src.open(names["yield"]) as fh:
        yields = pd.read_csv(fh).rename(columns={"yield": "yield_t_ha"})
    with src.open(names["crop_calendar"]) as fh:
        cal = pd.read_csv(fh).drop_duplicates("adm_id").set_index("adm_id")

    nd = monthly(src, names["ndvi"], ["ndvi"], {"ndvi": "mean"}, convert=NdviConverter())
    if nd.empty:
        return None
    me = monthly(src, names["meteo"], ["tavg", "prec"], {"tavg": "mean", "prec": "sum"})
    sm = monthly(src, names["soil_moisture"], ["ssm"], {"ssm": "mean"})
    sm["ssm"] = soil_scale(sm["ssm"])
    table = nd.join([me, sm], how="inner")
    table = table.dropna()
    lookup = table.to_dict("index")

    lo, hi = YIELD_BOUNDS[name]
    yields = yields[yields["yield_t_ha"].between(lo, hi)]
    rows = {k: [] for k in ("X", "y", "region", "year", "prec_last", "temp_last")}
    for rec in yields.itertuples(index=False):
        if rec.adm_id not in cal.index or pd.isna(cal.loc[rec.adm_id, "eos"]):
            continue
        end = int(rec.harvest_year) * 100 + harvest_month(cal.loc[rec.adm_id, "eos"])
        seq, ok = [], True
        for k in range(SEQ_LEN - 1, -1, -1):
            v = lookup.get((rec.adm_id, prev_ym(end, k)))
            if v is None:
                ok = False
                break
            seq.append([v["ndvi"], v["tavg"] + 273.15, v["ssm"]])
        if not ok:
            continue
        rows["X"].append(seq)
        rows["y"].append(float(rec.yield_t_ha))
        rows["region"].append(rec.adm_id)
        rows["year"].append(int(rec.harvest_year))
        last = lookup[(rec.adm_id, end)]
        rows["prec_last"].append(float(last["prec"]))
        rows["temp_last"].append(float(last["tavg"]))
    if not rows["X"]:
        print(f"  {crop} {cc}: no complete region-years")
        return None

    coords = {}
    if src.has(names["location"]):
        with src.open(names["location"]) as fh:
            loc = pd.read_csv(fh)
        coords = {
            r.adm_id: (r.latitude, r.longitude) for r in loc.itertuples(index=False)
        }
    lat = [coords.get(r, (np.nan, np.nan))[0] for r in rows["region"]]
    lon = [coords.get(r, (np.nan, np.nan))[1] for r in rows["region"]]
    n = len(rows["y"])
    print(f"  {crop} {cc}: {n} region-years, {len(set(rows['region']))} regions")
    return {
        "X": np.asarray(rows["X"], dtype=np.float32),
        "y": np.asarray(rows["y"], dtype=np.float32),
        "crop": np.asarray([name] * n),
        "country": np.asarray([cc] * n),
        "region": np.asarray(rows["region"]),
        "year": np.asarray(rows["year"], dtype=np.int16),
        "prec_last_month": np.asarray(rows["prec_last"], dtype=np.float32),
        "temp_last_month": np.asarray(rows["temp_last"], dtype=np.float32),
        "lat": np.asarray(lat, dtype=np.float32),
        "lon": np.asarray(lon, dtype=np.float32),
    }


def main(src_path: str, out_path: str) -> None:
    t0 = time.time()
    src = Source(src_path)
    parts = []
    for crop in CROPS:
        for cc in src.countries(crop):
            try:
                part = country(src, crop, cc)
            except Exception as exc:  # one bad file should not stop the rest
                print(f"  {crop} {cc}: skipped, {type(exc).__name__}: {exc}")
                continue
            if part:
                parts.append(part)
    if not parts:
        sys.exit("No usable wheat or maize data found.")
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    np.savez_compressed(out_path, **data)
    print(
        f"\nWrote {out_path}: {len(data['y'])} region-years, "
        f"{len(set(zip(data['crop'], data['country'], strict=True)))} crop-country sets, "
        f"in {time.time() - t0:.0f} s"
    )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python scripts/prepare_cybench.py cybench-data.zip out.npz")
    main(sys.argv[1], sys.argv[2])
