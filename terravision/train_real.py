"""
TerraVision AI: train the V2 model on real yields (CY-Bench).

    python -m terravision.train_real                 # downloads the CY-Bench sample
    python -m terravision.train_real --data PATH     # a full CY-Bench download
    python -m terravision.train_real --data cybench_prepared.npz   # from scripts/prepare_cybench.py

Writes models/terravision_v2.pth, models/terravision_v1.pth and
models/training_stats.json. V2 reads the 6-month sequence; V1 reads only the
harvest month (the last month of the sequence).

Evaluation is deliberately strict:
  * temporal hold-out: train on harvests up to 2014, pick the epoch on 2015-2016,
    report on 2017-2020, which the model never saw;
  * spatial hold-out: 5-fold cross-validation over regions, so every score is on
    regions the model never saw, which is how the API is used (any lat/lon);
  * baselines on the same splits: per-crop mean, the region's own historical
    mean (only possible for known regions), and gradient boosting on the same
    inputs.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from terravision.core import (
    TerraVisionTransformer,
    TerraVisionTransformerV2,
    compute_yield,
    era5_yield_adjustment,
    location_features,
    mc_dropout_confidence,
)
from terravision.data_cybench import (
    Dataset,
    download_sample,
    load_cybench,
    load_prepared,
    load_prepared_coords,
)

log = logging.getLogger("terravision.train_real")

ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models"
CROPS = ("Wheat", "Maize")


def _scale_factor(ds: Dataset) -> np.ndarray:
    """compute_yield(raw, ndvi, crop) == raw * factor, for the latest month's NDVI."""
    return np.array(
        [compute_yield(1.0, x[-1, 0], c) for x, c in zip(ds.X, ds.crop, strict=True)]
    )


def add_location(ds: Dataset, lat: np.ndarray, lon: np.ndarray) -> None:
    """Append each region's location (unit-sphere x, y, z) to every month of X."""
    loc = np.array(
        [location_features(a, o) for a, o in zip(lat, lon, strict=True)], np.float32
    )
    ds.X = np.concatenate(
        [ds.X, np.repeat(loc[:, None, :], ds.X.shape[1], axis=1)], axis=2
    )


def _metrics(y: np.ndarray, p: np.ndarray, crop: np.ndarray, mask: np.ndarray) -> dict:
    out = {
        "r2": r2_score(y[mask], p[mask]),
        "rmse_t_ha": mean_squared_error(y[mask], p[mask]) ** 0.5,
        "mae_t_ha": mean_absolute_error(y[mask], p[mask]),
        "n": int(mask.sum()),
    }
    for c in CROPS:
        m = mask & (crop == c)
        if m.sum() > 1:
            out[f"r2_{c.lower()}"] = r2_score(y[m], p[m])
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}


def _inputs(ds: Dataset, version: str) -> torch.Tensor:
    """V2: the 6-month sequence. V1: only the harvest month."""
    X = ds.X if version == "v2" else ds.X[:, -1, :]
    return torch.tensor(X, dtype=torch.float32)


def fit_model(
    ds: Dataset,
    train: np.ndarray,
    val: np.ndarray,
    seed: int,
    version: str = "v2",
    epochs: int | None = None,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch: int | None = None,
    patience: int | None = None,
) -> tuple[torch.nn.Module, float]:
    """
    Train in t/ha space: the loss is on compute_yield(raw), not on raw output.
    Defaults scale with the data: small sets get many small-batch epochs, large
    ones (the full CY-Bench) bigger batches and early stopping on validation loss.
    """
    n_train = int(train.sum())
    large = n_train > 20_000
    epochs = epochs or (150 if large else 400)
    batch = batch or (1024 if large else 64)
    patience = patience or (20 if large else epochs)
    if large:
        lr = max(lr, 2e-3)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = _inputs(ds, version)
    y = torch.tensor(ds.y, dtype=torch.float32)
    k = torch.tensor(_scale_factor(ds), dtype=torch.float32)

    dim = X.shape[-1]
    model = (
        TerraVisionTransformerV2(input_dim=dim)
        if version == "v2"
        else TerraVisionTransformer(input_dim=dim)
    )
    flat = X[torch.from_numpy(train)].reshape(-1, X.shape[-1])
    model.feat_mean.copy_(flat.mean(0))
    model.feat_std.copy_(flat.std(0).clamp_min(1e-6))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tr_idx = np.where(train)[0]
    va_idx = torch.from_numpy(np.where(val)[0])
    best_loss, best_state, since_best = float("inf"), None, 0

    for _ in range(epochs):
        model.train()
        rng.shuffle(tr_idx)
        for start in range(0, len(tr_idx), batch):
            j = torch.from_numpy(tr_idx[start : start + batch])
            opt.zero_grad()
            loss = ((model(X[j]).squeeze(1) * k[j] - y[j]) ** 2).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            v = ((model(X[va_idx]).squeeze(1) * k[va_idx] - y[va_idx]) ** 2).mean().item()
        if v < best_loss:
            best_loss, since_best = v, 0
            best_state = {n: t.clone() for n, t in model.state_dict().items()}
        else:
            since_best += 1
            if since_best >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss


def predict_t_ha(model: torch.nn.Module, ds: Dataset) -> np.ndarray:
    version = "v2" if isinstance(model, TerraVisionTransformerV2) else "v1"
    with torch.no_grad():
        raw = model(_inputs(ds, version)).squeeze(1).numpy()
    return np.abs(raw) * _scale_factor(ds)


def _boosting(ds: Dataset, train: np.ndarray) -> np.ndarray:
    feats = np.column_stack([ds.X.reshape(len(ds.X), -1), ds.crop == "Maize"])
    gb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    return gb.fit(feats[train], ds.y[train]).predict(feats)


def _crop_mean(ds: Dataset, train: np.ndarray) -> np.ndarray:
    means = {c: ds.y[train & (ds.crop == c)].mean() for c in CROPS}
    return np.array([means[c] for c in ds.crop])


def _region_mean(ds: Dataset, train: np.ndarray) -> np.ndarray:
    fallback = _crop_mean(ds, train)
    out = fallback.copy()
    for c, r in set(zip(ds.crop[train], ds.region[train], strict=True)):
        m = (ds.crop == c) & (ds.region == r)
        out[m] = ds.y[train & m].mean()
    return out


def _anomaly_r2(ds: Dataset, pred: np.ndarray, mask: np.ndarray) -> float:
    """Skill on year-to-year changes: both series centred on each region's mean."""
    ya, pa = ds.y.astype(float).copy(), pred.astype(float).copy()
    for c, r in set(zip(ds.crop[mask], ds.region[mask], strict=True)):
        m = mask & (ds.crop == c) & (ds.region == r)
        ya[m] -= ya[m].mean()
        pa[m] -= pa[m].mean()
    return round(r2_score(ya[mask], pa[mask]), 3)


def _by_country(
    ds: Dataset, pred: np.ndarray, mask: np.ndarray, min_n: int = 200
) -> dict:
    """Test-set metrics per crop and country, for sets with enough samples."""
    out = {}
    for c, k in sorted(set(zip(ds.crop[mask], ds.country[mask], strict=True))):
        m = mask & (ds.crop == c) & (ds.country == k)
        if m.sum() >= min_n:
            out[f"{c} {k}"] = {
                "r2": round(r2_score(ds.y[m], pred[m]), 3),
                "mae_t_ha": round(mean_absolute_error(ds.y[m], pred[m]), 3),
                "n": int(m.sum()),
            }
    return out


def _best_fit(ds, train, val, seeds, version):
    """Pick the seed by validation loss only; test data stays unseen."""
    fits = [fit_model(ds, train, val, s, version) for s in seeds]
    return min(fits, key=lambda f: f[1])[0]


CI_POWERS = (0.0, 0.25, 0.5, 0.75, 1.0)


def calibrate(
    model: torch.nn.Module, ds: Dataset, mask: np.ndarray, level=0.95
) -> tuple[float, float]:
    """
    Split-conformal calibration on held-out data. The interval half-width is
    q * yield ** p: p = 1 is proportional to the yield, p = 0 a fixed width.
    For each p, q is the 95th percentile of |error| / yield ** p, so every
    choice covers 95% of the calibration data; the p with the narrowest median
    interval is kept. Stored in the model so the API's interval reflects real
    errors, not only MC Dropout spread.
    """
    pred = np.maximum(predict_t_ha(model, ds)[mask], 0.1)
    err = np.abs(ds.y[mask] - pred)
    best = None
    for p in CI_POWERS:
        scale = pred**p
        q = float(np.quantile(err / scale, level))
        width = float(np.median(q * scale))
        if best is None or width < best[2]:
            best = (q, p, width)
    q, p, _ = best
    model.ci_rel_halfwidth.fill_(q)
    model.ci_power.fill_(p)
    return q, p


def interval_check(
    model: torch.nn.Module, ds: Dataset, mask: np.ndarray, n: int = 120
) -> dict:
    """
    How the MC Dropout 95% interval behaves on unseen data: median confidence,
    and how often the reported yield actually falls inside the interval.
    """
    version = "v2" if isinstance(model, TerraVisionTransformerV2) else "v1"
    X = _inputs(ds, version)
    k = _scale_factor(ds)
    point = predict_t_ha(model, ds)
    idx = np.where(mask)[0]
    idx = np.random.default_rng(0).choice(idx, min(n, len(idx)), replace=False)
    inside, confs, widths = [], [], []
    torch.manual_seed(0)
    for i in idx:
        conf = mc_dropout_confidence(
            model,
            X[i : i + 1],
            n_passes=30,
            to_yield=lambda r, f=k[i]: abs(r) * f,
            point_estimate=float(point[i]),
        )
        inside.append(conf["ci_95_lower"] <= ds.y[i] <= conf["ci_95_upper"])
        confs.append(conf["confidence_pct"])
        widths.append(conf["ci_95_upper"] - conf["ci_95_lower"])
    return {
        "n": len(idx),
        "median_confidence_pct": round(float(np.median(confs)), 1),
        "median_interval_width_t_ha": round(float(np.median(widths)), 2),
        "share_of_true_yields_inside_95pct_interval": round(float(np.mean(inside)), 3),
    }


def temporal_evaluation(ds: Dataset, seeds: list[int]) -> tuple[dict, dict]:
    train = ds.year <= 2014
    val = (ds.year >= 2015) & (ds.year <= 2016)
    test = ds.year >= 2017

    models = {v: _best_fit(ds, train, val, seeds, v) for v in ("v2", "v1")}
    # Calibrate on the validation years; the test years stay unseen.
    q = {v: calibrate(m, ds, val) for v, m in models.items()}
    pred = predict_t_ha(models["v2"], ds)
    pred_v1 = predict_t_ha(models["v1"], ds)

    # Does the hand-made ERA5 correction help a model that already sees weather?
    adj = np.array(
        [
            era5_yield_adjustment(p, t, pr, c)
            for p, t, pr, c in zip(
                pred, ds.temp_last_month, ds.prec_last_month, ds.crop, strict=True
            )
        ]
    )
    results = {
        "split": "train <=2014, validation 2015-2016, test 2017-2020",
        "terravision_v2": _metrics(ds.y, pred, ds.crop, test),
        "terravision_v1_harvest_month_only": _metrics(ds.y, pred_v1, ds.crop, test),
        "terravision_v2_with_era5_adjustment": _metrics(ds.y, adj, ds.crop, test),
        "baseline_crop_mean": _metrics(ds.y, _crop_mean(ds, train), ds.crop, test),
        "baseline_region_mean_known_regions": _metrics(
            ds.y, _region_mean(ds, train), ds.crop, test
        ),
        "baseline_gradient_boosting_same_inputs": _metrics(
            ds.y, _boosting(ds, train), ds.crop, test
        ),
        "year_to_year_anomaly_r2": _anomaly_r2(ds, pred, test),
        "terravision_v2_by_country": _by_country(ds, pred, test),
        "interval_calibration": {
            "method": "split conformal on validation years; half-width = q * yield ** p, "
            "p chosen for the narrowest interval at 95% coverage",
            "v2": {"q": round(q["v2"][0], 3), "p": q["v2"][1]},
            "v1": {"q": round(q["v1"][0], 3), "p": q["v1"][1]},
        },
        "interval_check_v2": interval_check(models["v2"], ds, test),
        "interval_check_v1": interval_check(models["v1"], ds, test),
    }
    return results, models


def spatial_evaluation(ds: Dataset, seed: int, folds: int = 5) -> dict:
    """Every prediction is for a region left out of training (and of validation)."""
    groups = np.array([f"{c}|{r}" for c, r in zip(ds.crop, ds.region, strict=True)])
    preds = {k: np.zeros_like(ds.y, dtype=float) for k in ("v2", "v1", "gb", "cm")}
    rng = np.random.default_rng(seed)
    for tr_idx, te_idx in GroupKFold(n_splits=folds).split(ds.X, ds.y, groups):
        train = np.zeros(len(ds.y), bool)
        train[tr_idx] = True
        # Hold out 15% of the training regions for epoch selection.
        tr_groups = np.unique(groups[train])
        val_groups = rng.choice(
            tr_groups, max(1, len(tr_groups) * 15 // 100), replace=False
        )
        val = train & np.isin(groups, val_groups)
        fit = train & ~val
        test = np.zeros(len(ds.y), bool)
        test[te_idx] = True
        for version in ("v2", "v1"):
            model, _ = fit_model(ds, fit, val, seed, version)
            preds[version][test] = predict_t_ha(model, ds)[test]
        preds["gb"][test] = _boosting(ds, train)[test]
        preds["cm"][test] = _crop_mean(ds, train)[test]
    allm = np.ones(len(ds.y), bool)
    return {
        "split": f"{folds}-fold cross-validation over regions (unseen regions)",
        "terravision_v2": _metrics(ds.y, preds["v2"], ds.crop, allm),
        "terravision_v1_harvest_month_only": _metrics(ds.y, preds["v1"], ds.crop, allm),
        "baseline_crop_mean": _metrics(ds.y, preds["cm"], ds.crop, allm),
        "baseline_gradient_boosting_same_inputs": _metrics(
            ds.y, preds["gb"], ds.crop, allm
        ),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", help="CY-Bench folder (default: download the sample)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--no-spatial", action="store_true", help="skip region cross-validation"
    )
    ap.add_argument(
        "--no-location", action="store_true", help="train on weather inputs only"
    )
    args = ap.parse_args()

    root = Path(args.data) if args.data else download_sample(ROOT / ".cache" / "cybench")
    ds = load_prepared(root) if root.suffix == ".npz" else load_cybench(root)
    if root.suffix == ".npz" and not args.no_location:
        add_location(ds, *load_prepared_coords(root))
    log.info("Loaded %d region-years from %s", len(ds.y), root)

    temporal, models = temporal_evaluation(ds, list(range(args.seeds)))
    log.info("Temporal hold-out: %s", json.dumps(temporal, indent=2))
    spatial = None if args.no_spatial else spatial_evaluation(ds, seed=0)
    if spatial:
        log.info("Spatial hold-out: %s", json.dumps(spatial, indent=2))

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(models["v2"].state_dict(), MODEL_DIR / "terravision_v2.pth")
    torch.save(models["v1"].state_dict(), MODEL_DIR / "terravision_v1.pth")

    combos = sorted({f"{c} {k}" for c, k in zip(ds.crop, ds.country, strict=True)})
    stats = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "model_version": "TerraVisionTransformerV2 (V1 is the harvest-month-only fallback)",
        "training_data": {
            "source": "CY-Bench (Paudel, Kallenberg et al. 2026, doi:10.5194/essd-18-3997-2026)",
            "subset": combos,
            "samples": len(ds.y),
            "years": [int(ds.year.min()), int(ds.year.max())],
            "inputs": "6 months to harvest: NDVI (MOD09CMG), mean temperature K "
            "(AgERA5), surface soil moisture m3/m3 (GLDAS)",
            "target": "reported subnational yield, t/ha",
        },
        "evaluation_temporal": temporal,
        "evaluation_spatial": spatial,
        "note": (
            "Metrics are in t/ha on data the model never saw. Region means beat the "
            "model on known regions, because most yield variation is local "
            "(irrigation, soil, practice); they cannot be used for new locations. "
            f"Trained on wheat and maize in {len(set(ds.country))} countries."
        ),
    }
    (MODEL_DIR / "training_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    log.info(
        "Saved models/terravision_v2.pth, terravision_v1.pth and training_stats.json"
    )


if __name__ == "__main__":
    main()
