# CLAUDE.md

Course project (Sección B) on the Kaggle **Predict Future Sales** dataset (1C Company). Goal: predict
monthly units `item_cnt_month` per shop–item pair for November 2015 (`date_block_num = 34`); metric RMSE.
Built on Cookiecutter Data Science v2. **All prose, notebooks, docstrings and identifiers are in Spanish** —
keep new content in Spanish.

## Environment

- Active environment is **`.venv`** (Python 3.12 + pip, Jupyter kernel `venv_future_sales`). Use
  `.venv/Scripts/python.exe` directly. Conda (`env_future_sales`, `environment.yml`) is the legacy
  alternative: Windows Smart App Control blocks conda-forge's pandas on this machine.
- Every new dependency must be added to **both** `requirements.txt` and `environment.yml`.
- The package is installed editable (`-e .` in requirements). The `.pkl` models unpickle classes from
  `predict_future_sales.features`, so **renaming/moving those classes breaks `models/*.pkl`**.
- Credentials (Kaggle `KAGGLE_API_TOKEN`, GitHub tokens) go only in env vars or the untracked `.env`
  (loaded by `config.py` via python-dotenv) — never in files under version control.

## Commands

```bash
python -m predict_future_sales.dataset      # download the 5 Kaggle CSVs into data/raw/ (--force to redo)
ruff format --check && ruff check           # lint (make lint); `make format` to fix. Line length 99
```

There are no tests. `make` targets assume conda/POSIX `find`; prefer the direct commands above on Windows.

## Layout and data flow

Work happens in numbered notebooks; `predict_future_sales/features.py` holds the reusable code.

| Notebook | Role | Output |
|---|---|---|
| `01_exploratory_data_analysis` | EDA (Proyecto #1); defines cleaning rules | figures `reports/figures/0X_*.png` |
| `02_feature_exploration` | picks lags/transformations | figures `p2_02_*` |
| `03_feature_creation` | builds and fits the feature pipeline | `models/feature_pipeline.pkl` |
| `04_model_training_n_tunning` | model tournament (Ridge, ElasticNet, RF, LightGBM, XGBoost) | `models/full_pipeline.pkl` |
| `05_inference_calculation` | predicts on raw `test.csv` | `data/processed/submission.csv` (`ID,item_cnt_month`) |

`features.py`:
1. **Data prep functions**: `cargar_crudos` → `limpiar_ventas` (drop dups, price ≤0 or >100k, qty >1000;
   merge duplicate shops `SHOP_MAP = {0:57, 1:58, 11:10}`; returns kept) → `ventas_mensuales` →
   `construir_grilla` (per month: all active shops × all items sold, zeros filled, target clipped to
   [0, 20]) and `preparar_catalogos` (category group/platform, shop city).
2. **sklearn operators** assembled by `crear_pipeline_features` in this order: `Mapper` (shop unification)
   → `CatalogMerger` → `LagFeatureBuilder` → `GroupMedianImputer` → `ModeImputer` →
   `TargetOrderedMapper` → `Winsorizer` (q=0.99) → `YeoJohnsonTransformer` → `ColumnSelector(FEATURES)`
   → `StandardScaler`. `ClippedRegressor` wraps the model and clips predictions to [0, 20].

Key design points:
- **Anti-leakage rule**: lags for month `m` use only months `< m`. `LagFeatureBuilder` stores the monthly
  history inside itself, so the full pipeline accepts **raw `test.csv`** (just `shop_id`, `item_id`;
  month defaults to 34): `joblib.load("models/full_pipeline.pkl").predict(pd.read_csv("data/raw/test.csv"))`.
- Split: train months 12–26, validation 27–33. Winner XGBoost (depth 6, valid RMSE ≈ 0.813), then refit
  on months 12–33 for `full_pipeline.pkl`.
- Column lists (`FEATURES`, `VARS_*`, `LAGS_*`) at the top of `features.py` are the single source of truth.

`config.py` defines path constants (`RAW_DATA_DIR`, `MODELS_DIR`, `FIGURES_DIR`, …). Notebooks instead
compute `PROJ_ROOT` from `Path.cwd()`. `modeling/train.py`, `modeling/predict.py` and `plots.py` are
untouched CCDS stubs — the real training/inference lives in notebooks 04/05.

## Proyecto #3 (sibling repos)

The API (`../predict_future_sales_api`, FastAPI) and web app (`../predict_future_sales_webapp`,
Streamlit) live in separate repos next to this one, each with its own `.venv`. The API vendors an exact
copy of `predict_future_sales/features.py` to unpickle `full_pipeline.pkl` — if the classes here change,
retrain and copy both files there. The pipeline's real inputs are only `shop_id`, `item_id`,
`date_block_num`.

## Git / data rules

- `data/**` and `*.csv` are git-ignored (raw data ~100 MB is never committed); only `.gitkeep` files and
  the exception `data/processed/submission.csv` are tracked. `models/*.pkl` and `reports/figures/*.png`
  are committed.
- Remote: `github.com/mariasazo-boop/predict-future-sales`, branch `main`.
- Notebooks are committed **executed** (outputs and interpretation markdown included).
