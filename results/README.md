# Result files accompanying the camera-ready paper

| Folder / file | Content | Basis |
|---|---|---|
| `CITY_PROVENANCE.csv` | City group (dual-source / LST-only / station-format) and AirT-UHI provenance (H = HOSTRADA-based, M = model-derived) for all 22 cities | Verified against the released folder structure (`hostrada_uhi/`, `atuhi_ood_1km_hourly/`, `lstuhi_1km_hourly/`, `station_uhi/`) |
| `airt_provenance/` | `AIR_T_PROVENANCE.csv` (H/M map of the 16 core cities) and provenance-grouped summaries of published Task 1, 2b, 2c, 2d, and 3b results; `task1_city_bootstrap_ci.csv` (95% city-cluster bootstrap CIs of Task 1 city-macro F1, 10,000 paired resamples of the 8 cities, seed 0) | Values transcribed from the published tables and figures; group means are unweighted city means; no model was rerun |
| `task3b_transfer16/` | Directed LST-UHI transfer between all 16 core cities (240 pairs per horizon; 1, 6, 24 h) for XGBoost (`core16_*`) and ChronosAdapter (`core16_chronos_adapter_lst_*`) | Fitted on 2015–2022 source-city data, evaluated on 2023–2025 target-city data; brackets in summaries are 95% two-way source/target-city bootstrap CIs |

See `supplementary/UHI-Bench_supplementary.pdf`, Section S6, for the corresponding tables.
