# Yun_Solutions_Sangli_Submission
# Sangli District Crop Season Detection & Multi-Crop Classification

Reproducible reverse-engineering and evaluation of Google's ALU + AMED crop-monitoring pipeline across Sangli district, Maharashtra (2020-2026).

## Directory Layout

- `src/config.py` - relative paths, constants, target crops, AMED defaults (`seed=42`)
- `src/task1_forensics.py` - full-district forensics across shards `000-009` (122,029 fields, 820,044 seasons)
- `src/sampling.py` - spatially stratified 30-cluster field sampler across shards `000-009`
- `src/satellite_extract.py` - Planetary Computer STAC Sentinel-2 L2A & Sentinel-1 RTC extractor
- `src/task2_season_detector.py` - AMED Appendix B season detector and benchmark vs. Google outputs
- `src/features.py` - causal `t_start + 60d` and full-season S1+S2 feature builder
- `src/task3_classify.py` - 5-fold spatially disjoint shard CV, sensor/window ablations, blind inference
- `src/verify_pipeline.py` - causal cutoff bit-invariance test and submission schema validator
- `src/run_all.py` - single deterministic pipeline entrypoint
- `data_cache/` - cached S1/S2 observations, sampled geometries, and causal feature tables
- `blind_predictions.csv` - Stage 1 + Stage 2 predictions for all 297 fields in `blind_test_fields.geojson`
- `REPORT.pdf` - technical report covering Tasks 1-4

## Environment Setup (Python 3.11)

```bash
uv venv --python 3.11 .venv
# Windows: .venv\Scripts\activate  (Linux/macOS: source .venv/bin/activate)
uv pip install duckdb polars geopandas shapely pyproj pystac-client planetary-computer rasterio odc-stac xarray dask lightgbm xgboost scikit-learn matplotlib seaborn pyarrow scipy tqdm
```

## Running the Pipeline

To reproduce all tables, figures, CV ablations, and `blind_predictions.csv` offline from `data_cache/` (~4-5 min):

```bash
python -m src.run_all --skip-extract
python -m src.verify_pipeline
```

To re-run live STAC satellite extraction from scratch (Planetary Computer):

```bash
python -m src.run_all --workers 6
```

Individual stage modules can also be run standalone:

```bash
python -m src.task1_forensics
python -m src.sampling
python -m src.satellite_extract --workers 6
python -m src.task2_season_detector
python -m src.task3_classify
python -m src.verify_pipeline
```

## Design Notes

- Spatial/metadata columns (`lat`, `lon`, `field_id`, Plus Codes, `shard`, `area_ha`) are stripped and checked via `FORBIDDEN_META_COLS` assertions before training.
- Stage 2 CV uses 5-fold `StratifiedGroupKFold` grouped by `shard` with explicit disjointness assertions on both `field_id` and `shard`, and uses fixed regularized hyperparameters (`max_depth=4/5`, `reg_lambda=3.0`) so validation folds never influence stopping or tuning.
- In `60d` mode, raw Sentinel-1 and Sentinel-2 observations are filtered to `date <= season_start + 60 days` prior to binning, slope computation, or aggregation (verified via perturbation test in `src/verify_pipeline.py`).
- Sentinel-2 L2A scenes from 2024-2026 (Processing Baseline >= 04.00) include a `+1000` DN `BOA_ADD_OFFSET`, which is subtracted prior to reflectance scaling alongside strict Sen2Cor masking (`SCL in {4, 5, 6}`).
- Smallholder parcels that collapse under AMED's `-10 m` inward buffer fall back cleanly to `-5 m` and then `all_touched=True` in UTM Zone 43N (`EPSG:32643`).
