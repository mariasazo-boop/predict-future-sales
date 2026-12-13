# predict-future-sales

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Proyecto del curso sobre el dataset
[Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales)
(ventas diarias de la cadena rusa 1C Company). El objetivo es predecir las ventas **mensuales**
(`item_cnt_month`) de cada par tienda‑producto para noviembre de 2015; la métrica es el RMSE.

| Fase | Notebook | Salida |
|---|---|---|
| Proyecto #1 · EDA | [`01_exploratory_data_analysis.ipynb`](notebooks/01_exploratory_data_analysis.ipynb) | Hallazgos y datos limpios |
| Proyecto #2 · Exploración de features | [`02_feature_exploration.ipynb`](notebooks/02_feature_exploration.ipynb) | Lags y transformaciones elegidas |
| Proyecto #2 · Pipeline de features | [`03_feature_creation.ipynb`](notebooks/03_feature_creation.ipynb) | `models/feature_pipeline.pkl` |
| Proyecto #2 · Entrenamiento | [`04_model_training_n_tunning.ipynb`](notebooks/04_model_training_n_tunning.ipynb) | `models/full_pipeline.pkl` |
| Proyecto #2 · Inferencia | [`05_inference_calculation.ipynb`](notebooks/05_inference_calculation.ipynb) | `data/processed/submission.csv` |
| Proyecto #3 · API de predicción | [predict_future_sales_api](https://github.com/mariasazo-boop/predict_future_sales_api) (repositorio aparte) | FastAPI que sirve `models/full_pipeline.pkl` |
| Proyecto #3 · Web app | [predict_future_sales_webapp](https://github.com/mariasazo-boop/predict_future_sales_webapp) (repositorio aparte) | Dashboard y predicción en Streamlit |

El Proyecto #3 pone el modelo a disposición del equipo de negocio: el **API** (FastAPI, puerto 8000)
carga el pipeline completo de este repositorio y la **web app** (Streamlit, puerto 8501) lo consume por
HTTP, sin cargar el modelo. Las instrucciones para levantar cada pieza están en sus README.

Los operadores de sklearn del pipeline (`Mapper`, lags, imputadores, codificador, Winsorizer, Yeo‑Johnson…)
están en [`predict_future_sales/features.py`](predict_future_sales/features.py); los `.pkl` dependen de ese
módulo, por lo que el paquete debe estar instalado (`pip install -e .`, incluido en `requirements.txt`).

Uso rápido del pipeline completo:

```python
import joblib, pandas as pd
pipeline = joblib.load("models/full_pipeline.pkl")
pred = pipeline.predict(pd.read_csv("data/raw/test.csv"))   # test.csv crudo -> item_cnt_month
```

## Cómo trabajar localmente

```bash
# 1. Clonar (o actualizar) el repositorio
git clone https://github.com/mariasazo-boop/predict-future-sales.git
cd predict-future-sales
git pull origin main

# 2a. Entorno con venv + pip (Python >= 3.11) — usado para el Proyecto #2
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m ipykernel install --user --name venv_future_sales --display-name "Python (.venv predict-future-sales)"

# 2b. Alternativa con conda
conda env create -f environment.yml
conda activate env_future_sales

# 3. Descargar los datos a data/raw/ (NO se versionan, ~100 MB)
#    - Aceptar las reglas de la competencia en Kaggle (una sola vez)
#    - Definir la credencial: KAGGLE_API_TOKEN=<tu token>  (variable de entorno o archivo .env)
python -m predict_future_sales.dataset
```

> Nota (Windows): en equipos con *Smart App Control* activado, algunos binarios de conda-forge
> (p.ej. pandas) pueden ser bloqueados; en ese caso usar la opción 2a (venv + pip).

Después abrir los notebooks en VS Code y seleccionar el kernel correspondiente.

## Datos

| Archivo | Contenido |
|---|---|
| `sales_train.csv` | Ventas diarias históricas (ene‑2013 a oct‑2015) |
| `items.csv` | Catálogo de productos |
| `item_categories.csv` | Catálogo de categorías |
| `shops.csv` | Catálogo de tiendas |
| `test.csv` | Pares tienda‑producto a predecir (nov‑2015) |

Los archivos se colocan en `data/raw/` y están excluidos por `.gitignore` (solo se versionan los `.gitkeep`
para conservar la estructura de carpetas).

## Project Organization

```
├── Makefile           <- Makefile with convenience commands like `make data` or `make train`
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
├── docs               <- A default mkdocs project; see www.mkdocs.org for details
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering),
│                         the creator's initials, and a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         predict_future_sales and configuration for tools like black
│
├── references         <- Data dictionaries, manuals, and all other explanatory materials.
│
├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
│   └── figures        <- Generated graphics and figures to be used in reporting
│
├── requirements.txt   <- The requirements file for reproducing the analysis environment, e.g.
│                         generated with `pip freeze > requirements.txt`
│
└── predict_future_sales   <- Source code for use in this project.
    │
    ├── __init__.py             <- Makes predict_future_sales a Python module
    │
    ├── config.py               <- Store useful variables and configuration
    │
    ├── dataset.py              <- Scripts to download or generate data
    │
    ├── features.py             <- Code to create features for modeling
    │
    ├── modeling                
    │   ├── __init__.py 
    │   ├── predict.py          <- Code to run model inference with trained models          
    │   └── train.py            <- Code to train models
    │
    └── plots.py                <- Code to create visualizations
```

--------

