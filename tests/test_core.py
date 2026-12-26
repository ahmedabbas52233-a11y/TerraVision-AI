"""
tests/test_core.py
Unit tests for terravision/core.py: models, loading, demo features, yield
scaling, ERA5 correction, MC Dropout confidence, NDVI status and the report.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest
import torch

from terravision import core
from terravision.core import (
    CARBON_FRACTION,
    CONFIDENCE_FLOOR,
    CROP_PARAMS,
    TerraVisionTransformer,
    TerraVisionTransformerV2,
    build_report,
    compute_yield,
    current_ndvi,
    era5_yield_adjustment,
    get_era5_features,
    get_features,
    get_live_features,
    get_live_features_v2,
    get_ndvi_tile_url,
    is_v2,
    load_model,
    mc_dropout_confidence,
    ndvi_status,
    predict_yield,
)

CROPS = list(CROP_PARAMS)
ERA5_OPTIMAL = {"temp_c": 18.0, "precip_mm_month": 55.0, "source": "era5-land"}


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Never touch Earth Engine from unit tests."""
    monkeypatch.setattr(core, "_gee_available", lambda: False)


@pytest.fixture(scope="module")
def shipped_model():
    model = load_model()
    assert model is not None, "models/ checkpoints should load"
    return model


# ── Models ───────────────────────────────────────────────────────────────────
class TestModels:
    def test_v1_output_shape(self):
        out = TerraVisionTransformer().eval()(torch.rand(4, 3))
        assert out.shape == (4, 1)

    def test_v2_output_shape(self):
        out = TerraVisionTransformerV2().eval()(torch.rand(4, 6, 3))
        assert out.shape == (4, 1)

    def test_is_v2(self):
        assert is_v2(TerraVisionTransformerV2())
        assert not is_v2(TerraVisionTransformer())

    def test_load_model_prefers_v2(self, shipped_model):
        assert isinstance(shipped_model, TerraVisionTransformerV2)
        assert not shipped_model.training

    def test_load_model_falls_back_to_v1(self, monkeypatch, tmp_path):
        monkeypatch.setattr(core, "_CKPT_V2", tmp_path / "missing.pth")
        assert isinstance(load_model(), TerraVisionTransformer)

    def test_load_model_returns_none_without_checkpoints(self, monkeypatch, tmp_path):
        monkeypatch.setattr(core, "_CKPT_V2", tmp_path / "a.pth")
        monkeypatch.setattr(core, "_CKPT_V1", tmp_path / "b.pth")
        assert load_model() is None

    def test_corrupt_checkpoint_is_skipped(self, monkeypatch, tmp_path):
        bad = tmp_path / "bad.pth"
        bad.write_bytes(b"not a checkpoint")
        monkeypatch.setattr(core, "_CKPT_V2", bad)
        assert isinstance(load_model(), TerraVisionTransformer)


# ── Demo features (no Earth Engine) ──────────────────────────────────────────
class TestDemoFeatures:
    @pytest.mark.parametrize("crop", CROPS)
    def test_v1_features_shape_and_bounds(self, crop):
        ndvi, temp_k, soil = get_live_features(31.5, 74.3, crop)
        assert 0.02 <= ndvi <= 0.88
        assert 250 <= temp_k <= 310
        assert 0.05 <= soil <= 0.45  # volumetric m3/m3, as in training

    def test_v2_sequence_shape(self):
        seq = get_live_features_v2(31.5, 74.3, "Wheat")
        assert len(seq) == 6
        assert all(len(month) == 3 for month in seq)

    def test_features_vary_by_location(self):
        here = get_live_features(31.5, 74.3, "Wheat")
        there = get_live_features(52.0, -1.0, "Wheat")
        assert here != there

    def test_get_features_matches_model_version(self):
        assert len(get_features(TerraVisionTransformerV2(), 1, 2, "Rice")) == 6
        assert len(get_features(TerraVisionTransformer(), 1, 2, "Rice")) == 3

    def test_era5_demo_prior(self):
        e = get_era5_features(31.5, 74.3)
        assert e["source"] == "demo-prior"
        assert 5.0 <= e["precip_mm_month"] <= 180.0

    def test_equator_warmer_than_poles(self):
        assert get_era5_features(0, 0)["temp_c"] > get_era5_features(70, 0)["temp_c"]

    def test_tile_url_none_offline(self):
        assert get_ndvi_tile_url(31.5, 74.3) is None


class TestCurrentNdvi:
    def test_v1_vector(self):
        assert current_ndvi([0.42, 290.0, 0.02]) == 0.42

    def test_v2_uses_most_recent_month(self):
        seq = [[0.1, 290.0, 0.02]] * 5 + [[0.6, 290.0, 0.02]]
        assert current_ndvi(seq) == 0.6


# ── Yield scaling ────────────────────────────────────────────────────────────
class TestComputeYield:
    @pytest.mark.parametrize("crop", CROPS)
    def test_never_negative(self, crop):
        assert compute_yield(-3.0, 0.5, crop) >= 0.0

    def test_monotonic_in_ndvi(self):
        values = [compute_yield(0.5, n / 100, "Maize") for n in range(0, 101, 5)]
        assert values == sorted(values)

    def test_bare_soil_penalty(self):
        assert compute_yield(0.5, 0.01, "Wheat") == pytest.approx(0.5 * 9.5 * 0.15)

    def test_bands_join_without_jumps(self):
        for edge in (0.05, 0.10, 0.20, 0.30, 0.60):
            lo = compute_yield(0.5, edge - 1e-9, "Wheat")
            hi = compute_yield(0.5, edge, "Wheat")
            assert hi == pytest.approx(lo, rel=1e-6)


class TestEra5Adjustment:
    def test_optimal_conditions_no_change(self):
        assert era5_yield_adjustment(4.0, 18.0, 55.0, "Wheat") == pytest.approx(4.0)

    def test_heat_stress_reduces_yield(self):
        assert era5_yield_adjustment(4.0, 40.0, 55.0, "Wheat") < 4.0

    def test_drought_reduces_yield(self):
        assert era5_yield_adjustment(4.0, 18.0, 5.0, "Wheat") < 4.0

    def test_waterlogging_capped_at_20_percent(self):
        assert era5_yield_adjustment(4.0, 18.0, 5_000.0, "Wheat") == pytest.approx(3.2)


# ── MC Dropout ───────────────────────────────────────────────────────────────
class TestMcDropout:
    def test_model_left_in_eval_mode(self, shipped_model):
        mc_dropout_confidence(shipped_model, torch.rand(1, 6, 6), n_passes=5)
        assert not any(m.training for m in shipped_model.modules())

    def test_eval_mode_restored_after_error(self):
        class Boom(TerraVisionTransformer):
            def forward(self, x):
                raise RuntimeError("boom")

        model = Boom().eval()
        with pytest.raises(RuntimeError):
            mc_dropout_confidence(model, torch.rand(1, 3), n_passes=3)
        assert not any(m.training for m in model.modules())

    def test_result_fields(self, shipped_model):
        conf = mc_dropout_confidence(shipped_model, torch.rand(1, 6, 6), n_passes=7)
        assert conf["n_passes"] == 7
        assert 0.0 <= conf["confidence_pct"] <= 99.9
        assert conf["ci_95_lower"] <= conf["ci_95_upper"]

    def test_to_yield_converts_units(self, shipped_model):
        x = torch.rand(1, 6, 6)
        torch.manual_seed(0)
        small = mc_dropout_confidence(shipped_model, x, 10, to_yield=lambda r: r * 100)
        torch.manual_seed(0)
        large = mc_dropout_confidence(shipped_model, x, 10, to_yield=lambda r: r * 1000)
        assert large["std_yield"] == pytest.approx(small["std_yield"] * 10, rel=1e-3)


class TestPredictYield:
    @pytest.mark.parametrize("crop", CROPS)
    def test_interval_in_reported_units(self, shipped_model, crop):
        feats = get_live_features_v2(31.5, 74.3, crop)
        ndvi, base, adj, conf = predict_yield(
            shipped_model, feats, crop, ERA5_OPTIMAL, n_passes=20, lat=31.5, lon=74.3
        )
        assert ndvi == feats[-1][0]
        assert base >= 0 and adj >= 0
        # The 95% interval brackets the yield it describes, in t/ha.
        assert conf["ci_95_lower"] <= adj <= conf["ci_95_upper"]
        assert conf["std_yield"] < max(adj, 1e-6)

    def test_point_estimate_is_deterministic(self, shipped_model):
        feats = get_live_features_v2(31.5, 74.3, "Wheat")
        runs = {
            predict_yield(
                shipped_model, feats, "Wheat", ERA5_OPTIMAL, 5, lat=31.5, lon=74.3
            )[2]
            for _ in range(5)
        }
        assert len(runs) == 1

    def test_concurrent_requests_do_not_disturb_each_other(self, shipped_model):
        feats = get_live_features_v2(31.5, 74.3, "Wheat")
        expected = predict_yield(
            shipped_model, feats, "Wheat", ERA5_OPTIMAL, 5, lat=31.5, lon=74.3
        )[2]
        results: list[float] = []

        def worker() -> None:
            for _ in range(5):
                out = predict_yield(
                    shipped_model, feats, "Wheat", ERA5_OPTIMAL, 30, lat=31.5, lon=74.3
                )
                results.append(out[2])

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert len(results) == 20
        assert all(r == pytest.approx(expected) for r in results)

    def test_v2_skips_era5_correction(self, shipped_model):
        # The real-data model already sees weather; the extra correction hurt it.
        feats = get_live_features_v2(31.5, 74.3, "Wheat")
        hot_dry = {"temp_c": 40.0, "precip_mm_month": 1.0, "source": "era5-land"}
        _, base, adj, _ = predict_yield(
            shipped_model, feats, "Wheat", hot_dry, 5, lat=31.5, lon=74.3
        )
        assert adj == pytest.approx(base)

    def test_v1_also_skips_era5_correction(self):
        model = TerraVisionTransformer().eval()
        feats = get_live_features(31.5, 74.3, "Wheat")
        hot_dry = {"temp_c": 40.0, "precip_mm_month": 1.0, "source": "era5-land"}
        _, base, adj, _ = predict_yield(model, feats, "Wheat", hot_dry, 5)
        assert adj == pytest.approx(base)

    def test_confidence_is_not_floored(self):
        # A wildly uncertain model must be able to report low confidence.
        class Noisy(TerraVisionTransformer):
            def forward(self, x):
                return torch.randn(x.shape[0], 1) * 10

        model = Noisy().eval()
        torch.manual_seed(0)
        conf = mc_dropout_confidence(
            model, torch.rand(1, 3), 30, to_yield=lambda r: abs(r), point_estimate=1.0
        )
        assert conf["confidence_pct"] < CONFIDENCE_FLOOR

    def test_shipped_model_has_fitted_input_scaling(self, shipped_model):
        assert not torch.allclose(
            shipped_model.feat_std, torch.ones_like(shipped_model.feat_std)
        )

    def test_shipped_v1_is_trained_on_real_data(self, monkeypatch, tmp_path):
        monkeypatch.setattr(core, "_CKPT_V2", tmp_path / "missing.pth")
        v1 = load_model()
        assert isinstance(v1, TerraVisionTransformer)
        assert not torch.allclose(v1.feat_std, torch.ones_like(v1.feat_std))

    def test_v2_demo_soil_moisture_is_volumetric(self):
        seq = get_live_features_v2(31.5, 74.3, "Wheat")
        assert all(0.05 <= month[2] <= 0.45 for month in seq)

    def test_shipped_interval_is_calibrated(self, shipped_model):
        rel = float(shipped_model.ci_rel_halfwidth)
        power = float(shipped_model.ci_power)
        assert (
            rel > 0 and 0.0 <= power <= 1.0
        )  # fitted on held-out years, see training_stats.json
        feats = get_live_features_v2(31.5, 74.3, "Wheat")
        _, _, adj, conf = predict_yield(
            shipped_model, feats, "Wheat", ERA5_OPTIMAL, 20, lat=31.5, lon=74.3
        )
        assert conf["ci_95_upper"] - adj >= rel * adj**power - 1e-3
        expected = 100 * (1 - (conf["ci_95_upper"] - adj) / adj)
        assert conf["confidence_pct"] == pytest.approx(max(0.0, expected), abs=0.2)

    def test_uncalibrated_model_uses_mc_spread_only(self):
        model = TerraVisionTransformer().eval()
        torch.manual_seed(0)
        conf = mc_dropout_confidence(
            model, torch.rand(1, 3), 30, to_yield=lambda r: abs(r) + 5, point_estimate=5.0
        )
        assert conf["ci_95_upper"] - 5.0 == pytest.approx(
            1.96 * conf["std_yield"], abs=1e-3
        )

    def test_v1_model_path(self):
        model = TerraVisionTransformer().eval()
        feats = get_live_features(31.5, 74.3, "Rice")
        ndvi, _, adj, conf = predict_yield(model, feats, "Rice", ERA5_OPTIMAL, 5)
        assert ndvi == feats[0]
        assert conf["ci_95_lower"] <= adj <= conf["ci_95_upper"]


# ── NDVI status ──────────────────────────────────────────────────────────────
class TestNdviStatus:
    @pytest.mark.parametrize(
        ("ndvi", "alert"),
        [
            (0.0, "error"),
            (0.19, "error"),
            (0.2, "warning"),
            (0.3, "info"),
            (0.6, "success"),
        ],
    )
    def test_thresholds(self, ndvi, alert):
        assert ndvi_status(ndvi)[2] == alert


# ── Report ───────────────────────────────────────────────────────────────────
class TestReport:
    @staticmethod
    def _report(conf=None) -> str:
        carbon = 2.8 * CARBON_FRACTION
        return build_report(
            31.5,
            74.3,
            "Wheat",
            0.45,
            3.0,
            2.8,
            carbon,
            "label",
            "action",
            ERA5_OPTIMAL,
            conf,
        )

    def test_contains_key_fields(self):
        text = self._report()
        for part in ("Wheat", "+31.5000", "2.800 t/ha", "UTC", "era5-land"):
            assert part in text

    def test_without_model_says_so(self):
        assert "fixed estimate, no model" in self._report()

    def test_with_mc_dropout(self):
        conf = {
            "confidence_pct": 91.0,
            "std_yield": 0.1,
            "ci_95_lower": 2.6,
            "ci_95_upper": 3.0,
            "n_passes": 20,
        }
        assert "MC Dropout · 20 passes" in self._report(conf)


# ── Location inputs ──────────────────────────────────────────────────────────
class TestLocation:
    def test_shipped_models_use_location(self, shipped_model, monkeypatch, tmp_path):
        assert core.uses_location(shipped_model)
        monkeypatch.setattr(core, "_CKPT_V2", tmp_path / "missing.pth")
        assert core.uses_location(load_model())

    def test_location_is_a_unit_vector(self):
        x, y, z = core.location_features(31.5, 74.3)
        assert x**2 + y**2 + z**2 == pytest.approx(1.0)

    def test_antimeridian_neighbours_are_close(self):
        a = np.array(core.location_features(10.0, 179.9))
        b = np.array(core.location_features(10.0, -179.9))
        assert np.linalg.norm(a - b) < 0.01

    def test_location_is_added_to_every_month(self, shipped_model):
        seq = get_live_features_v2(31.5, 74.3, "Wheat")
        out = core.with_location(shipped_model, seq, 31.5, 74.3)
        assert all(
            len(m) == 6 and m[:3] == list(s) for m, s in zip(out, seq, strict=True)
        )

    def test_location_changes_the_prediction(self, shipped_model):
        seq = get_live_features_v2(31.5, 74.3, "Wheat")
        lahore = predict_yield(
            shipped_model, seq, "Wheat", ERA5_OPTIMAL, 2, lat=31.5, lon=74.3
        )
        paris = predict_yield(
            shipped_model, seq, "Wheat", ERA5_OPTIMAL, 2, lat=48.9, lon=2.35
        )
        assert lahore[2] != pytest.approx(paris[2])

    def test_location_model_needs_lat_lon(self, shipped_model):
        seq = get_live_features_v2(31.5, 74.3, "Wheat")
        with pytest.raises(ValueError, match="lat and lon"):
            predict_yield(shipped_model, seq, "Wheat", ERA5_OPTIMAL, 2)

    def test_weather_only_model_ignores_location(self):
        model = TerraVisionTransformerV2().eval()
        seq = [[0.55, 291.5, 0.25]] * 6
        assert core.with_location(model, seq, 31.5, 74.3) == seq

    def test_older_checkpoints_still_load(self, monkeypatch, tmp_path):
        """Checkpoints saved before ci_power and location inputs keep working."""
        state = TerraVisionTransformerV2().state_dict()
        del state["ci_power"]
        torch.save(state, tmp_path / "v2.pth")
        monkeypatch.setattr(core, "_CKPT_V2", tmp_path / "v2.pth")
        model = load_model()
        assert isinstance(model, TerraVisionTransformerV2)
        assert not core.uses_location(model)
        assert float(model.ci_power) == 1.0
