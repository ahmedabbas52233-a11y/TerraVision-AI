"""
tests/test_data_cybench.py
Tests for the CY-Bench loader on a small hand-made folder (no download).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from terravision.data_cybench import (
    SEQ_LEN,
    _harvest_month,
    load_country,
    load_cybench,
    ndvi_from_mod09cmg,
)


def _write_country(root, crop="wheat", cc="XX", years=(2010, 2011), yields=(4.0, 5.0)):
    folder = root / crop / cc
    folder.mkdir(parents=True)
    dates = pd.date_range("2009-01-01", "2011-12-31", freq="D")
    day = dates.strftime("%Y%m%d").astype(int)
    region = "XX1"
    pd.DataFrame(
        {
            "crop_name": crop,
            "country_code": cc,
            "adm_id": region,
            "harvest_year": list(years) + [2011],
            "yield": list(yields) + [99.0],  # the last row is an outlier
            "harvest_area": 1.0,
            "production": 1.0,
        }
    ).to_csv(folder / f"yield_{crop}_{cc}.csv", index=False)
    # Harvest on day 182 (1 July), so the window is February to July.
    pd.DataFrame(
        {"crop_name": crop, "adm_id": [region], "sos": [300.0], "eos": [182.0]}
    ).to_csv(folder / f"crop_calendar_{crop}_{cc}.csv", index=False)
    pd.DataFrame(
        {"crop_name": crop, "adm_id": region, "date": day, "ndvi": 130.0}
    ).to_csv(folder / f"ndvi_{crop}_{cc}.csv", index=False)
    pd.DataFrame(
        {"crop_name": crop, "adm_id": region, "date": day, "tavg": 15.0, "prec": 2.0}
    ).to_csv(folder / f"meteo_{crop}_{cc}.csv", index=False)
    pd.DataFrame(
        {"crop_name": crop, "adm_id": region, "date": day, "ssm": 5.0, "rsm": 100.0}
    ).to_csv(folder / f"soil_moisture_{crop}_{cc}.csv", index=False)


def test_ndvi_rescaling():
    out = ndvi_from_mod09cmg(pd.Series([0.0, 50.0, 150.0, 250.0]))
    assert np.isnan(out[0])  # 0 means no data
    assert out[1:].tolist() == [0.0, 0.5, 1.0]


@pytest.mark.parametrize(("doy", "month"), [(1, 1), (182, 7), (305, 11), (365, 12)])
def test_harvest_month(doy, month):
    assert _harvest_month(doy) == month


def test_load_country_builds_sequences(tmp_path):
    _write_country(tmp_path)
    ds = load_country(tmp_path, "wheat", "XX")
    assert ds.X.shape == (2, SEQ_LEN, 3)
    ndvi, temp_k, soil = ds.X[0, 0]
    assert ndvi == pytest.approx(0.4)  # (130 - 50) / 200
    assert temp_k == pytest.approx(288.15)
    assert soil == pytest.approx(0.25)  # 5 kg/m2 over the 0-2 cm layer
    assert ds.y.tolist() == [4.0, 5.0]  # the 99 t/ha outlier is dropped
    assert set(ds.crop) == {"Wheat"}
    assert ds.prec_last_month[0] == pytest.approx(62.0)  # July: 31 days of 2 mm


def test_missing_months_are_skipped(tmp_path):
    _write_country(tmp_path, years=(2009, 2010), yields=(4.0, 5.0))
    # Weather starts in 2009, but February to July 2009 needs no earlier data,
    # so remove a month inside the 2010 window instead.
    path = tmp_path / "wheat" / "XX" / "meteo_wheat_XX.csv"
    meteo = pd.read_csv(path)
    meteo = meteo[~meteo["date"].astype(str).str.startswith("201004")]
    meteo.to_csv(path, index=False)
    ds = load_country(tmp_path, "wheat", "XX")
    assert ds.year.tolist() == [2009]


def test_load_cybench_combines_crops(tmp_path):
    _write_country(tmp_path, crop="wheat")
    _write_country(tmp_path, crop="maize")
    ds = load_cybench(tmp_path)
    assert sorted(set(ds.crop)) == ["Maize", "Wheat"]
    assert len(ds.y) == 4


def test_empty_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cybench(tmp_path)
