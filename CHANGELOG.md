# Changelog

All notable changes to TerraVision AI are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [Unreleased]

### Added

- Both models are retrained on the full CY-Bench benchmark: 208,378 region-years of wheat and
  maize in 43 countries, 2003 to 2023 (previously 1,764 in Spain and the Netherlands). On unseen
  years V2 reaches R² 0.67 (RMSE 1.82 t/ha); on unseen regions R² 0.80. The previous models
  scored R² -1.2 on the same test.
- The models take the field's location as an input (latitude and longitude on the unit sphere).
  This alone lifts R² on unseen years from 0.60 to 0.67. `predict_yield` takes `lat` and `lon`,
  and checkpoints record whether they use location, so older checkpoints still load.
- `scripts/prepare_cybench.py` turns the 6 GB CY-Bench download into one small `.npz`;
  `train_real --data file.npz` trains on it, with batch size and early stopping scaled to the data.
- The 95% interval width now scales as q × yield^p, with p chosen at calibration for the
  narrowest interval at 95% coverage. Median confidence on unseen years rises from 13% to 22%.
- Per-country test metrics in `models/training_stats.json`.
- Real inputs without Earth Engine (`terravision/opendata.py`): monthly Sentinel-2 NDVI from the
  Microsoft Planetary Computer and ERA5-Land temperature, soil moisture and rain from Open-Meteo,
  both keyless. Failed services are skipped for 10 minutes. `python -m terravision.opendata`
  checks both from your machine.
- API responses include `input_sources` and `season_window`; `gee_mode` can be `open-data`.
- Requests accept `harvest_month`; the agent can pass it.
- Conformal calibration of the 95% interval, stored in each checkpoint.

### Changed

- The live 6-month window now ends in the crop's harvest month, as in training, instead of
  "the last 6 months".
- Confidence is no longer floored at 85%. It is 100 × (1 − interval half-width / yield) and is
  typically around 40% for V2: the calibrated interval holds the true yield 87% of the time on
  unseen years, against 26% for raw MC Dropout.
- V1 is retrained on the real data (harvest month only, R² 0.69 on unseen years).
- The ERA5 correction is no longer applied to either trained model.
- `python-dateutil` replaced by `pystac-client`, `planetary-computer` and `rasterio`.

## [1.1.0] - 2026-12-21

Real-data model and review fixes (pull requests #18 and #19).

### Changed

- The V2 model is retrained on real yields: 1,764 region-years of wheat and maize in Spain and
  the Netherlands from CY-Bench, with 6 months of NDVI, temperature and soil moisture before
  harvest. Held-out R² is 0.74 on unseen years and 0.69 on unseen regions (was 0.03 on
  synthetic data). See README "Model Evaluation" for the limits.
- V2 stores its input scaling in the checkpoint.
- Live V2 inputs use each month's ERA5-Land temperature and surface soil moisture instead of a
  fixed per-crop value; the demo soil moisture prior is now volumetric (m3/m3).
- The ERA5 yield correction is no longer applied to V2; on held-out years it made results worse.
- API responses include `crop_in_training_data`; the agent mentions it for rice and soybean.

### Added

- `terravision/data_cybench.py` (CY-Bench loader) and `terravision/train_real.py` (training with
  temporal and spatial hold-out evaluation against baselines).

### Fixed

- Streamlit app crashed on every prediction: it always built single-month V1 features, but
  `load_model()` loads the shipped V2 checkpoint, which needs a 6-month sequence. Both apps now
  share `get_features()` and `predict_yield()` from `core.py`.
- Confidence interval and std were in the model's raw output units while the yield was in t/ha,
  so the "95% CI" did not contain the reported yield. Each MC Dropout sample is now converted to
  t/ha, and the interval is centred on the reported yield.
- MC Dropout switched the shared model into train mode while other request threads could be
  using it. Inference now runs under a lock, only Dropout layers are toggled, and eval mode is
  restored even if a pass fails.
- The API reported the oldest month's NDVI; it now reports the most recent month.
- A fully clouded month in the live V2 sequence became NDVI 0.0 (read as bare soil); it now uses
  the location prior.
- Mock-mode seed collided for swapped or equal-sum coordinates and ignored the crop.
- Frontend build failed on Vite 8 (`manualChunks` object form); ESLint had no config file.
- `docker-compose` healthcheck called `/health` (404), so the Streamlit service never started.
- Agent: importing `agent.loop` crashed without `GROQ_API_KEY`; non-numeric coordinates and
  extra tool arguments from the LLM could crash a turn. `groq` and `requests` were missing
  from `requirements.txt`.
- Coverage config excluded every line (`"..."` is a regex), so the coverage gate measured
  nothing. Real coverage is now about 79%.
- Wrong GitHub links in the frontend, landing page, `CITATION.cff` and `CONTRIBUTING.md`.

### Added

- Real unit tests for `core.py` (`tests/test_core.py` was a copy of an old `core.py` with no
  tests in it), offline agent tests, and API tests for rate limiting, CORS, interval ordering
  and NDVI month selection. 128 tests in total.
- CI lints the whole repo and builds and lints the frontend.

## [1.0.0] — 2026-06-01

### Initial Public Release

- Spatio-Temporal Transformer (4-head MHSA, 25,089 parameters) for crop yield regression

- Live Sentinel-2 SR NDVI extraction via Google Earth Engine (10 m, 500 m buffer, <20 % cloud)

- ERA5-Land weather intelligence — 30-day temperature + precipitation with Gaussian thermal-stress
  and precipitation-adequacy yield correction

- FastAPI REST API with versioned routes (`/v1/predict`, `/v1/health`, `/v1/crops`),
  X-API-Key authentication, slowapi rate limiting (30 req/min), and OpenAPI docs at `/v1/docs`

- React SPA frontend (`frontend/index.html`) — Leaflet satellite map, live API calls,
  ERA5 climate panel, region presets, and report download; no build step required

- Streamlit web app with 3D glassmorphism UI, animated star-field, NDVI heatmap overlay,
  and downloadable intelligence reports

- NDVI heatmap TileLayer — 12-month Sentinel-2 composite with 7-stop colour palette and toggle

- `train.py` — full training pipeline with Adam, CosineAnnealingLR, early stopping (patience=20),
  and Monte Carlo Dropout uncertainty quantification (50 passes)

- 80 pytest tests (42 unit + 38 integration) with 80 % coverage enforced in CI

- X-API-Key header authentication on all prediction endpoints

- slowapi rate limiting — 30 requests/minute per IP

- CORS restricted to configurable allow-list in production; wildcard only in development

- All FastAPI routes are `async def`; GEE calls run via `asyncio.to_thread()`

- Multi-stage Dockerfile with non-root user (`terravision`) and `HEALTHCHECK`

- `docker-compose.yml` orchestrating FastAPI API + Streamlit app with health dependency

- `terravision/` Python package — all business logic separated from entry points

- `pyproject.toml` — unified project metadata, Black, Ruff, isort, pytest configuration

- `SECURITY.md` — vulnerability disclosure policy

- `LICENSE` — CC BY 4.0

- Demo Mode — app runs gracefully without GEE credentials using crop-specific priors

### Supported Crops

- Wheat, Rice, Maize, Soybean

### Architecture

- Data tier: Sentinel-2 SR Harmonized (10 m) + ERA5-Land Daily Aggregates (11 km) via GEE

- Inference tier: Spatio-Temporal Transformer, GELU activation, Xavier init, Dropout(0.10)

- API tier: FastAPI v1 — authenticated, rate-limited, versioned, async, CORS-hardened

- Frontend tier: React 18 SPA + Leaflet.js (no build step)

- Deploy tier: Streamlit Cloud + Railway + Vercel + GitHub Pages + Hugging Face Spaces

---

## [Unreleased]

### Planned

- ERA5 precipitation and temperature fed as additional dimensions into the transformer
  (currently applied as a post-hoc correction layer)

- Plotly 12-month NDVI time-series chart for trend analysis

- CSV batch-prediction mode — accept a file of lat/lon pairs, export a results spreadsheet

- GeoJSON field-boundary upload — aggregate NDVI inside a user-defined polygon

- FastAPI `/v1/predict/batch` endpoint for programmatic batch processing

- Confidence interval bands in yield output using Monte Carlo Dropout at inference time

- PostgreSQL table for inference history with `/v1/history` endpoint

- Multi-language UI — Arabic, Spanish, French
