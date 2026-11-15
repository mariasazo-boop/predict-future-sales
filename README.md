# predict-future-sales

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

Proyecto #1 — **Exploratory Data Analysis (EDA)** del dataset
[Predict Future Sales](https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales)
(ventas diarias de la cadena rusa 1C Company). El objetivo final de la competencia es predecir las ventas
**mensuales** de cada par tienda‑producto para noviembre de 2015; este EDA prepara esa etapa de *forecasting*.

* Notebook principal: [`notebooks/01_exploratory_data_analysis.ipynb`](notebooks/01_exploratory_data_analysis.ipynb)
* Figuras exportadas: [`reports/figures/`](reports/figures/)

## Cómo trabajar localmente

```bash
# 1. Clonar (o actualizar) el repositorio
git clone https://github.com/mariasazo-boop/predict-future-sales.git
cd predict-future-sales
git pull origin main

# 2. Crear y activar el entorno conda
conda env create -f environment.yml
conda activate env_future_sales
python -m ipykernel install --user --name env_future_sales --display-name "Python (env_future_sales)"

# 3. Descargar los datos a data/raw/ (NO se versionan, ~100 MB)
#    - Aceptar las reglas de la competencia en Kaggle (una sola vez)
#    - Definir la credencial: KAGGLE_API_TOKEN=<tu token>  (variable de entorno o archivo .env)
python -m predict_future_sales.dataset
```

Después abrir el notebook en VS Code y seleccionar el kernel **Python (env_future_sales)**.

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

