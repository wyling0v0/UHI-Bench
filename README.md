# UHI-Bench

Public benchmark code for **UHI-Bench: Benchmarking Dual-Source Urban Heat
Island Modeling Across Cities in Diverse Climate Regimes** (KDD 2027, Datasets
and Benchmarks Track; DOI [10.1145/3862868.3871537](https://doi.org/10.1145/3862868.3871537)).

This repository contains experiment runners, common data loaders, and baseline
implementations. The benchmark dataset is distributed separately on Hugging Face:
<https://huggingface.co/datasets/WyLing0v0/uhi-bench>.

## Supplementary Material

The proceedings version of the paper is limited to 12 pages. All material that
does not fit is provided here and is cited in the paper with an `S` prefix
(e.g., Supplementary Table S15):

- `supplementary/UHI-Bench_supplementary.pdf`: transfer diagnostics, full
  dataset summary, related UHI modeling methods, data construction details
  (LST downscaling, AirT-UHI construction, feature definitions), complete
  evaluation setup and results, and the camera-ready analyses (AirT-UHI
  provenance separation, independent station validation, ERA5-UHI attribution
  sensitivity, expanded 16-city transfer, leakage-control protocol).
- `results/CITY_PROVENANCE.csv`: city group and AirT-UHI provenance
  (H = HOSTRADA-based, M = model-derived) for all 22 cities.
- `results/airt_provenance/`: provenance-grouped summaries of the published
  results and Task 1 city-cluster bootstrap intervals.
- `results/task3b_transfer16/`: directed LST-UHI transfer over all 16 core
  cities (240 pairs per horizon) for XGBoost and ChronosAdapter.

AirT-UHI target provenance: Berlin, Munich, Hamburg, Cologne, Dortmund,
Düsseldorf, Frankfurt, and Stuttgart are HOSTRADA-based (H); Cairo, Lagos,
Johannesburg, Riyadh, Bucharest, Warsaw, Buenos Aires, and São Paulo are
model-derived (M). Results for M cities measure performance against
reconstructed AirT-UHI fields rather than independent observations.

## Repository Layout

- `common/`: shared path configuration, data loaders, masks, covariate loaders,
  and baseline models.
- `1a/`: cross-source LST-UHI / AirT-UHI consistency diagnostics.
- `1b/`: heat-risk timing and extreme-event detection diagnostics.
- `2a/`: LST-UHI cloud-gap reconstruction.
- `2b/`: AirT-UHI sparse reconstruction.
- `2c/`: dual-source UHI forecasting.
- `2d/`: driver attribution and mechanism-stability summaries.
- `3/`: source-set transfer and directed climate-pair transfer.
- `data_pipeline/`: public static-feature construction and rural reference-ring
  selection utilities.

Large data files, raw source exports, generated caches, figures, and experiment
outputs are intentionally excluded from this GitHub release.

## Data Setup

Download or clone the dataset from Hugging Face, then point the code to that
directory:

```bash
git lfs install
git clone https://huggingface.co/datasets/WyLing0v0/uhi-bench /path/to/uhi-bench-data
export UHI_BENCH_DATA=/path/to/uhi-bench-data
```

The expected dataset root contains:

- `lstuhi_1km_hourly/`
- `hostrada_uhi/`
- `atuhi_ood_1km_hourly/`
- `temporal_weather/`
- `static_features/`
- `station_uhi/`

Optional environment variables:

```bash
export UHI_BENCH_OUTPUT=/path/to/outputs
export UHI_BENCH_CACHE=/path/to/cache
```

If unset, outputs and caches are written under `./outputs/`.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional foundation-model baselines require additional packages:

```bash
pip install -r requirements-fm.txt
```

Some optional model packages can be version-sensitive; the non-FM benchmark
scripts do not require them.

Optional data-construction utilities require additional geospatial packages:

```bash
pip install -r requirements-pipeline.txt
```

## Default Temporal Protocol

> **2015–2022 train / 2023–2025 evaluation**

This is the default downstream benchmark split. Models and fitted preprocessing
objects—including normalization statistics, missing-value fill values,
climatologies, and event thresholds—must be fitted on 2015–2022 only and then
frozen for evaluation on 2023–2025.

The benchmark uses no additional temporal embargo by default. For forecasting
and detection, an evaluation target at time `t` may use observations strictly
before `t` as context, including late-2022 context for the first 2023 targets;
evaluation targets are never used for training. Task-specific runners document
their context-window and masking settings in code and output metadata.

This split describes downstream benchmark fitting and evaluation. The same
frozen-fitting rule also governs construction of the released target products:

- **RF-TsHARP.** RF-TsHARP and the associated downscaling/imputation components
  are fitted only on 2015–2022 data and frozen for 2023–2025.
- **AirT residual reconstruction.** The benchmark-generation model is fitted
  only on 2015–2022 German HOSTRADA–ERA5 residuals and frozen for 2023–2025.
  No 2023–2025 HOSTRADA observations are used for model fitting.

No 2023–2025 observations are used to fit any benchmark-generation component;
product-specific construction details are documented in the Hugging Face
dataset card and provenance records.

## License

The code in this GitHub repository is released under the MIT License; see
`LICENSE`.

The benchmark dataset is distributed separately on Hugging Face and follows the
license and third-party data-source terms described in the dataset card. The
dataset license is not changed by the MIT license used for this code repository.

External model packages, pretrained model weights, and third-party data sources
retain their own licenses and terms of use.
