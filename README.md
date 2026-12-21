# 🛰️ TerraVision AI

<div align="center">

**A satellite-native crop intelligence pipeline: a Spatio-Temporal Transformer for yield
forecasting, live Sentinel-2/ERA5 ingestion via Google Earth Engine, IPCC-aligned carbon
estimation, a production FastAPI backend, and an LLM tool-calling agent layer on top.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Google Earth Engine](https://img.shields.io/badge/Google_Earth_Engine-Sentinel--2_+_ERA5-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://earthengine.google.com/)
[![Groq](https://img.shields.io/badge/Groq-Llama_3.3_70B-F55036?style=for-the-badge)](https://groq.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://hub.docker.com/)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)

*Developed by [Ahmad Abbas Hussain](mailto:ahmedabbas52233@gmail.com)*

</div>

---

## What this project actually is

TerraVision AI is a research-grade **prototype**, not a validated production system. It
demonstrates an end-to-end ML engineering pipeline:

1. A small Spatio-Temporal Transformer (~25K params) trained on **real reported yields**: 1,764
   region-years of wheat and maize in Spain and the Netherlands from the CY-Bench benchmark,
   with NDVI, temperature and soil moisture for the 6 months before harvest. On years and on
   regions it never saw it reaches R² 0.74 and 0.69 (see [Model Evaluation](#-model-evaluation)),
   with clear limits listed there.
2. A live satellite/climate data pipeline: Google Earth Engine when configured, otherwise free
   keyless open data (Sentinel-2 from the Microsoft Planetary Computer, ERA5-Land from
   Open-Meteo), with a labeled fallback to demo values. Each response says which source fed
   each input.
3. A production-shaped FastAPI backend: rate limiting, API-key auth, async I/O, Pydantic v2
   schemas, auto-generated OpenAPI docs, MC Dropout uncertainty with conformal calibration.
4. **New:** an LLM tool-calling agent (Groq / Llama 3.3 70B) that lets you ask natural-language
   questions about a field, which calls the real pipeline as a tool and reasons over the actual
   returned numbers, with guardrails against fabrication and an automated eval suite.

Every claim below is described at the level of confidence it actually deserves. Where something
is a placeholder, a fallback, or a known gap, it's labeled as such rather than glossed over.

---

## 📋 Table of Contents

- [System Architecture](#-system-architecture)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [REST API](#-rest-api)
- [🤖 LLM Agent Layer](#-llm-agent-layer)
- [Carbon Sequestration Module](#-carbon-sequestration-module)
- [NDVI Health Classification](#-ndvi-health-classification)
- [Model Evaluation](#-model-evaluation)
- [Known Issues / Honest Limitations](#-known-issues--honest-limitations)
- [Security Notes](#-security-notes)
- [Version History](#-version-history)
- [Contributing](#-contributing)
- [Author](#-author)
- [License](#-license)
- [Disclaimer](#-disclaimer)

---

## 🏗️ System Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                  TerraVision AI: Multi-Tier Architecture                │
├──────────────────┬──────────────────────┬────────────────────────────────┤
│     TIER 1       │      TIER 2          │          TIER 3                │
│  Data Acquisition│  Inference Engine    │  Agent / Deployment            │
├──────────────────┼──────────────────────┼────────────────────────────────┤
│ Google Earth     │ ST-Transformer       │ FastAPI REST backend           │
│ Engine (GEE)     │ (TerraVision)        │ (auth, rate limit, async)      │
│ • Sentinel-2 SR  │ • Input Projection   │                                │
│   Harmonized     │ • MHSA (4 heads)     │ Groq / Llama 3.3 70B agent      │
│ • ERA5-Land      │ • GELU FFN + Dropout │ • predict_crop_yield tool       │
│ • Demo fallback  │ • MC Dropout conf.   │ • guardrails + eval suite       │
│   when GEE unset │ • Mock fallback if   │                                │
│                  │   no checkpoint      │ Streamlit web app (legacy UI)   │
└──────────────────┴──────────────────────┴────────────────────────────────┘
```

Both the real inference path and the GEE data path have **transparent fallback modes** 
`model_mode: "trained" | "mock"`, `gee_mode: "live" | "open-data" | "demo"` and
`input_sources` are returned on every API response, so nothing is silently faked.

---

## 🧠 Model Architecture

```python
class TerraVisionTransformer(torch.nn.Module):
    """
    Input : (batch, 3) → [NDVI, temperature_K, soil_moisture]
    Output: (batch, 1) → raw model output, converted to yield (t/ha) by compute_yield()
    """
    def __init__(self, input_dim=3, model_dim=64):
        super().__init__()
        self.input_proj = torch.nn.Linear(input_dim, model_dim)
        self.attention  = torch.nn.MultiheadAttention(model_dim, num_heads=4, batch_first=True)
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(model_dim, 128),
            torch.nn.GELU(),
            torch.nn.Dropout(p=0.10),
            torch.nn.Linear(128, 1),
        )
```

| Layer | Dimensions | Parameters |
|---|---|---|
| Input Projection (Linear) | 3 → 64 | 256 |
| Multi-Head Self-Attention | 64, 4 heads (d_k = 16) | 16,384 |
| FFN Layer 1 (Linear + GELU) | 64 → 128 | 8,320 |
| FFN Layer 2 (Linear) | 128 → 1 | 129 |
| **Total Trainable Parameters** | - | **25,089** |

A V2 variant (`TerraVisionTransformerV2`) extends this to a 6-month time-series input with
temporal attention, rather than a single observation. V2 also stores the input scaling it was
trained with, and it is the model the API and the Streamlit app load.

---

## 📈 Model Evaluation

The V2 model is trained on **real data** from
[CY-Bench](https://doi.org/10.5194/essd-18-3997-2026) (Paudel, Kallenberg et al., 2026): official
subnational yields paired with MODIS NDVI, AgERA5 temperature and GLDAS soil moisture. Each sample
is one region and harvest year, with the 6 months before harvest as input. The public CY-Bench
sample covers wheat and maize in Spain and the Netherlands, 2003 to 2020: 1,764 region-years.

Every score is in t/ha on data the model never saw:

| Test | TerraVision V2 | V1 (harvest month only) | Per-crop average | Gradient boosting, same inputs |
|---|---|---|---|---|
| Unseen years (train to 2014, test 2017 to 2020) | **R² 0.74**, RMSE 2.15 t/ha | R² 0.69 | R² 0.41 | R² 0.75 |
| Unseen regions (5-fold cross-validation) | **R² 0.69**, RMSE 2.19 t/ha | R² 0.56 | R² 0.35 | R² 0.74 |

V1 is the fallback model, used only if the V2 checkpoint is missing.

What these numbers do and do not show:

- Most of the skill comes from telling climates apart (cool, wet Netherlands versus hot, dry
  Spain). Within one country the model only shows real skill for Spanish maize (R² 0.54).
- It does **not** predict good versus bad years within a region: on year-to-year changes its
  R² is below zero.
- A region's own historical average beats it on known regions (R² 0.85), because most yield
  variation is local (irrigation, soil, practice). That average is not available for a new
  location, which is how the API is used.
- The hand-made ERA5 correction made the trained model much worse on held-out years (R² 0.74
  to -1.0), so it is not applied to either model. `yield_delta_t_ha` is 0 for trained models.
- **The 95% interval is calibrated.** MC Dropout alone gave intervals that held the true yield
  only 26% of the time on unseen years. Each checkpoint now stores a conformal calibration
  fitted on validation years, and the interval holds the true yield 87% of the time (V1: 92%).
  Honest intervals are wide, about ±58% of the predicted yield, so typical confidence is around
  40%. Confidence is 100 × (1 − half-width / yield) and is not clipped.
- Only wheat and maize are in the training data. Rice and soybean still get a prediction, but
  the response marks them with `"crop_in_training_data": false`.

Full numbers are in `models/training_stats.json`. To retrain (downloads the CY-Bench sample, about
270 MB, into `.cache/`):

```bash
python -m terravision.train_real                    # sample: Spain and the Netherlands
python -m terravision.train_real --data path/to/cybench-data   # full CY-Bench download
```

---

## ⚙️ Installation

```bash
# 1. Clone
git clone https://github.com/ahmedabbas52233-a11y/TerraVision-AI.git
cd TerraVision-AI

# 2. Install dependencies (use a virtualenv: see note below)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# edit .env: set TERRAVISION_API_KEY, GROQ_API_KEY (for the agent), etc.

# 4. (Optional) Authenticate Earth Engine. Without it, the API reads free open
#    data instead (Planetary Computer, Open-Meteo); check it works with:
python -m terravision.opendata 31.52 74.36 Wheat 4
earthengine authenticate

# 5. Run the API
python -m uvicorn api:app --reload
# → http://127.0.0.1:8000/v1/docs  (interactive OpenAPI docs)

# 6. (Optional) Run the legacy Streamlit UI
streamlit run app.py
```

**Windows note:** use `127.0.0.1` rather than `localhost` when configuring `TERRAVISION_BASE_URL`
- Windows can resolve `localhost` to IPv6 first, causing spurious connection failures against an
IPv4-only server.

---

## 🔌 REST API

Full OpenAPI docs auto-generated at **`/v1/docs`**.

```bash
curl http://127.0.0.1:8000/v1/health

curl -s -X POST http://127.0.0.1:8000/v1/predict \
  -H "X-API-Key: your-key-here" -H "Content-Type: application/json" \
  -d '{"lat":31.5204,"lon":74.3587,"crop":"Wheat","harvest_month":4,"include_report":true}'
```

**Every response includes explicit mode flags**: no silent fallbacks:

```json
{
  "lat": 31.5204, "lon": 74.3587, "crop": "Wheat",
  "ndvi": 0.4912,
  "yield_adj_t_ha": 3.459,
  "yield_std_t_ha": 1.03,
  "ci_95_lower": 1.441,
  "ci_95_upper": 5.477,
  "confidence_pct": 41.6,
  "model_name": "TerraVisionTransformerV2",
  "model_mode": "trained",
  "gee_mode": "open-data",
  "input_sources": {"ndvi": "planetary-computer", "climate": "open-meteo"},
  "season_window": {"start": "2025-11", "end": "2026-04"},
  "inference_ms": 6.0
}
```

The model reads the 6 months ending in the harvest month, as in training. By default that is a
typical month for the crop and hemisphere (wheat: June in the north); send `harvest_month` for
local calendars, such as 4 for wheat in Punjab. `ndvi` is the harvest month's value. The std and
the 95% interval are in t/ha, the same unit as `yield_adj_t_ha`, and the interval is centred on
it. Without Earth Engine, NDVI comes from Sentinel-2 on the Microsoft Planetary Computer and
climate from Open-Meteo (ERA5-Land, data by Open-Meteo.com, CC BY 4.0); if either is
unreachable, that input falls back to a labeled demo value and the service is skipped for 10
minutes.

---

## 🧪 Testing

```bash
pip install -r requirements.txt
pytest                         # unit, API and agent tests with coverage
cd frontend && npm ci && npm run lint && npm run build
```

The suite runs fully offline: Earth Engine is mocked and the agent tests use a scripted fake
LLM client, so no GEE credentials or Groq key are needed. CI runs the same steps on every push
and pull request, and fails below 70% coverage.

---

## 🤖 LLM Agent Layer

An agentic layer on top of `/v1/predict`: ask natural-language questions about crop yield, and
the agent calls the real pipeline as a tool, then reasons over the actual returned data -
never fabricating NDVI, yield, or climate numbers.

**Stack:** Groq (Llama 3.3 70B) · raw OpenAI-compatible function-calling · Python

**Flow:** user question → LLM decides whether/how to call `predict_crop_yield` → real FastAPI
backend runs (satellite + climate + yield + uncertainty) → LLM synthesizes a grounded answer,
citing the tool's actual returned numbers.

### Guardrails
- Refuses unsupported crop types rather than guessing a substitute
- Asks for missing location/crop info instead of inventing coordinates
- Validates lat/lon/crop client-side before hitting the real API
- Won't retry an identical failing call twice
- Transparently surfaces `model_mode`/`gee_mode` caveats to the end user
- Distinguishes general knowledge questions (answered directly, no tool call) from
  data questions (require a tool call)

### Evaluation
`agent/eval.py` runs 5 automated test cases: unsupported input, missing information, invalid
parameters, non-data questions, and multi-location reasoning.

**Known limitation:** the invalid-coordinate case is intermittently flaky across repeated runs
(observed 4-5 / 5 passing). LLM-generated tool arguments don't always relay the user's raw input
verbatim: the model occasionally "corrects" malformed values before they reach client-side
validation, rather than passing them through as-is. A more robust fix would pre-parse numeric
fields from the user's raw text via regex, bypassing model-generated arguments for
validation-critical parameters. Documented here as a known class of tool-calling reliability
issue, not silently patched over.

### Run it
```bash
# Terminal 1
python -m uvicorn api:app --reload

# Terminal 2
python -m agent.loop "What's the wheat yield outlook near Faisalabad, 31.4, 73.1?"
python -m agent.eval   # full automated test suite → agent/eval_results.json
```
Requires `GROQ_API_KEY` in `.env` (free tier at console.groq.com).

---

## ☁️ Carbon Sequestration Module

**IPCC 2006 Volume 4 (AFOLU) formula:**
```
C_ag = ŷ × BCEF × CF ≈ ŷ × 0.47   (Mg C/ha)
```
| Symbol | Meaning | Value |
|---|---|---|
| `ŷ` | Predicted crop yield | t/ha |
| `BCEF` | Biomass Conversion and Extension Factor | ≈ 1.0 |
| `CF` | IPCC carbon fraction of dry matter | 0.47 |

This is a standard, published conversion factor applied to the model's yield output: the
formula itself is real and correctly cited; the yield feeding into it comes from the model
evaluated above, with the limits listed there.

---

## 🌿 NDVI Health Classification

| NDVI Range | Classification | Recommended Action |
|---|---|---|
| NDVI < 0.20 | 🔴 Critical: Low Density | Immediate nitrogen-based soil enrichment |
| 0.20 ≤ NDVI < 0.30 | 🟠 Stressed Vegetation | Targeted fertiliser + irrigation audit |
| 0.30 ≤ NDVI < 0.60 | 🔵 Normal Growth Cycle | Standard practices; monitor in 14 days |
| NDVI ≥ 0.60 | 🟢 Optimal: High Activity | Maintain regime; begin harvest planning |

---

## ⚠️ Known Issues / Honest Limitations

- **Limited training data.** Two crops in two European countries. The model has not been tested
  on other regions, such as South Asia; see [Model Evaluation](#-model-evaluation).
- **Open-data inputs are new.** Without Earth Engine the API reads Sentinel-2 and ERA5-Land
  from free open services. That code is tested offline (including real GeoTIFF reads) but has
  had little live use; run `python -m terravision.opendata` to check it from your machine. If
  both services are unreachable, inputs are labeled demo values (`gee_mode: "demo"`).
- **Different satellites in training and live use.** Training NDVI is regional MODIS; live NDVI
  is Sentinel-2 around the point. Both measure the same index, at very different resolutions.
- **Harvest month defaults are rough.** One month per crop and hemisphere cannot fit every
  region; pass `harvest_month` when you know it. A forecast for a season still in progress is
  not supported: the model always reads the last completed season.
- **Agent eval flakiness**: see [LLM Agent Layer](#-llm-agent-layer) above.

**Resolved:** `train.py` was previously out of sync with `core.py` (referenced a removed
`YIELD_MAX` constant and an outdated model layer/`ConfidenceResult` shape), so committed
checkpoints failed to load and the API ran on a mock-inference fallback. `train.py` has been
rewritten to train against `compute_yield()`'s actual NDVI-based scaling, and both V1 and V2
checkpoints have been retrained and verified to load cleanly (`model_mode: "trained"` in
API responses). The mock-inference fallback in `api.py` remains in place as a graceful
degradation path (e.g. if a checkpoint file goes missing), not as the primary code path.

---

## 🔒 Security Notes

- API key comparison uses constant-time comparison (`hmac.compare_digest`) to avoid timing
  side-channels.
- The insecure default API key (`dev-insecure-key`) is rejected outside `TERRAVISION_ENV=development`;
 the app refuses to start with the default key set in a non-development environment.
- CORS is locked to explicit origins outside development mode.
- `.env` is git-ignored; use `.env.example` as a template and never commit real secrets.
- Docker deployments should use `--env-file` rather than passing secrets as inline `-e` flags
  (inline flags leak into shell history and process listings).

---

## 📦 Experimental Setup

| Parameter | Value |
| --- | --- |
| Framework | PyTorch 2.x |
| Optimiser | AdamW (lr = 1e-3, weight_decay = 1e-3), best of 5 seeds on validation years |
| Loss | MSE on yield in t/ha |
| Training data | CY-Bench sample: wheat and maize, Spain and the Netherlands, 2003 to 2020 |
| Satellite source | Sentinel-2 SR Harmonized (GEE), demo fallback available |
| Agent LLM | Groq: Llama 3.3 70B |

---

## 🆕 Version History

**v3.0.0**: ERA5-Land climate correction, FastAPI REST wrapper, NDVI heatmap tile layer,
`core.py` refactor (shared logic for `app.py`/`api.py`). *(Introduced the train/core drift
documented above.)*
**v3.1.0 (this update)**: LLM tool-calling agent layer with guardrails and automated eval;
mock-inference fallback for graceful degradation; security hardening (constant-time key
comparison, fail-closed default key); README rewritten for accuracy.
**v2.0**: GELU activation, dropout, Xavier init, Soybean support, `weights_only=True` security
fix (CVE-2024-40715).

---

## 🤝 Contributing

**Good first issues:** training on the full CY-Bench dataset (29 countries), CSV
batch-processing mode, time-series NDVI charting, regex-based argument pre-validation for the
agent layer. Please run the tests above before opening a pull request.

---

## 👤 Author

**Ahmad Abbas Hussain**: AI & Full-Stack Developer
[Email](mailto:ahmedabbas52233@gmail.com) · [LinkedIn](https://www.linkedin.com/in/ahmadabbashussain/) · [GitHub](https://github.com/ahmedabbas52233-a11y)

---

## 📜 License

Licensed under **Creative Commons Attribution 4.0 International**. Free to share and adapt with
appropriate credit. Commercial enquiries: [ahmedabbas52233@gmail.com](mailto:ahmedabbas52233@gmail.com)

---

## ⚠️ Disclaimer

> **RESEARCH & EDUCATIONAL USE ONLY.** TerraVision AI is a research prototype trained on a small
> real dataset (wheat and maize in Spain and the Netherlands). Yield predictions and carbon
> estimates are **not validated for other regions or crops** and are not intended for
> operational agricultural decision-making, financial
> planning, insurance, or policy formulation. Software provided "AS IS" without warranty of any
> kind.
>
> *Ahmad Abbas Hussain, 2026*
