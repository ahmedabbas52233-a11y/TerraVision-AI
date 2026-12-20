"""
TerraVision AI: train the V2 model on real yields (CY-Bench).

    python -m terravision.train_real                 # downloads the CY-Bench sample
    python -m terravision.train_real --data PATH     # a full CY-Bench download

Writes models/terravision_v2.pth and models/training_stats.json.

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
    TerraVisionTransformerV2,
    compute_yield,
    era5_yield_adjustment,
    mc_dropout_confidence,
)
from terravision.data_cybench import Dataset, download_sample, load_cybench

log = logging.getLogger("terravision.train_real")

ROOT = Path(__file__).parent.parent
MODEL_DIR = ROOT / "models"
CROPS = ("Wheat", "Maize")


def _scale_factor(ds: Dataset) -> np.ndarray:
    """compute_yield(raw, ndvi, crop) == raw * factor, for the latest month's NDVI."""
    return np.array(
        [compute_yield(1.0, x[-1, 0], c) for x, c in zip(ds.X, ds.crop, strict=True)]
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


def fit_v2(
    ds: Dataset,
    train: np.ndarray,
    val: np.ndarray,
    seed: int,
    epochs: int = 400,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    batch: int = 64,
) -> tuple[TerraVisionTransformerV2, float]:
    """Train in t/ha space: the loss is on compute_yield(raw), not on raw output."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X = torch.tensor(ds.X, dtype=torch.float32)
    y = torch.tensor(ds.y, dtype=torch.float32)
    k = torch.tensor(_scale_factor(ds), dtype=torch.float32)

    model = TerraVisionTransformerV2()
    flat = X[torch.from_numpy(train)].reshape(-1, X.shape[-1])
    model.feat_mean.copy_(flat.mean(0))
    model.feat_std.copy_(flat.std(0).clamp_min(1e-6))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tr_idx = np.where(train)[0]
    va_idx = torch.from_numpy(np.where(val)[0])
    best_loss, best_state = float("inf"), None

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
            best_loss = v
            best_state = {n: t.clone() for n, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, best_loss


def predict_t_ha(model: TerraVisionTransformerV2, ds: Dataset) -> np.ndarray:
    with torch.no_grad():
        raw = model(torch.tensor(ds.X, dtype=torch.float32)).squeeze(1).numpy()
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


def temporal_evaluation(
    ds: Dataset, seeds: list[int]
) -> tuple[dict, TerraVisionTransformerV2]:
    train = ds.year <= 2014
    val = (ds.year >= 2015) & (ds.year <= 2016)
    test = ds.year >= 2017

    # The seed is chosen on validation years only; test years stay unseen.
    fits = [fit_v2(ds, train, val, s) for s in seeds]
    model, _ = min(fits, key=lambda f: f[1])
    pred = predict_t_ha(model, ds)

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
        "terravision_v2_with_era5_adjustment": _metrics(ds.y, adj, ds.crop, test),
        "baseline_crop_mean": _metrics(ds.y, _crop_mean(ds, train), ds.crop, test),
        "baseline_region_mean_known_regions": _metrics(
            ds.y, _region_mean(ds, train), ds.crop, test
        ),
        "baseline_gradient_boosting_same_inputs": _metrics(
            ds.y, _boosting(ds, train), ds.crop, test
        ),
        "year_to_year_anomaly_r2": _anomaly_r2(ds, pred, test),
    }
    return results, model


def spatial_evaluation(ds: Dataset, seed: int, folds: int = 5) -> dict:
    """Every prediction is for a region left out of training (and of validation)."""
    groups = np.array([f"{c}|{r}" for c, r in zip(ds.crop, ds.region, strict=True)])
    pred_v2 = np.zeros_like(ds.y, dtype=float)
    pred_gb = np.zeros_like(pred_v2)
    pred_cm = np.zeros_like(pred_v2)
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
        model, _ = fit_v2(ds, fit, val, seed)
        test = np.zeros(len(ds.y), bool)
        test[te_idx] = True
        pred_v2[test] = predict_t_ha(model, ds)[test]
        pred_gb[test] = _boosting(ds, train)[test]
        pred_cm[test] = _crop_mean(ds, train)[test]
    allm = np.ones(len(ds.y), bool)
    return {
        "split": f"{folds}-fold cross-validation over regions (unseen regions)",
        "terravision_v2": _metrics(ds.y, pred_v2, ds.crop, allm),
        "baseline_crop_mean": _metrics(ds.y, pred_cm, ds.crop, allm),
        "baseline_gradient_boosting_same_inputs": _metrics(ds.y, pred_gb, ds.crop, allm),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--data", help="CY-Bench folder (default: download the sample)")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument(
        "--no-spatial", action="store_true", help="skip region cross-validation"
    )
    args = ap.parse_args()

    root = Path(args.data) if args.data else download_sample(ROOT / ".cache" / "cybench")
    ds = load_cybench(root)
    log.info("Loaded %d region-years from %s", len(ds.y), root)

    temporal, model = temporal_evaluation(ds, list(range(args.seeds)))
    log.info("Temporal hold-out: %s", json.dumps(temporal, indent=2))
    spatial = None if args.no_spatial else spatial_evaluation(ds, seed=0)
    if spatial:
        log.info("Spatial hold-out: %s", json.dumps(spatial, indent=2))

    MODEL_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "terravision_v2.pth")
    sample = torch.tensor(ds.X[:1], dtype=torch.float32)
    conf = mc_dropout_confidence(model, sample, n_passes=30)

    combos = sorted({f"{c} {k}" for c, k in zip(ds.crop, ds.country, strict=True)})
    stats = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "model_version": "TerraVisionTransformerV2",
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
        "mc_dropout_example": {"n_passes": 30, "confidence_pct": conf["confidence_pct"]},
        "note": (
            "Metrics are in t/ha on data the model never saw. Region means beat the "
            "model on known regions, because most yield variation is local "
            "(irrigation, soil, practice); they cannot be used for new locations. "
            "Trained only on wheat and maize in Spain and the Netherlands."
        ),
    }
    (MODEL_DIR / "training_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    log.info("Saved models/terravision_v2.pth and models/training_stats.json")


if __name__ == "__main__":
    main()
