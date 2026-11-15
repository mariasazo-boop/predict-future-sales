"""Descarga el dataset de Kaggle *Predict Future Sales* a ``data/raw/``.

Requisitos:
    1. Aceptar las reglas de la competencia en
       https://www.kaggle.com/competitions/competitive-data-science-predict-future-sales/rules
    2. Definir la credencial de Kaggle como variable de entorno (``KAGGLE_API_TOKEN``) o en
       el archivo ``.env`` (que no se versiona). Nunca escribir el token en el código.

Uso:
    python -m predict_future_sales.dataset
"""

from pathlib import Path
import shutil
import zipfile

from loguru import logger
import typer

from predict_future_sales.config import RAW_DATA_DIR

COMPETITION = "competitive-data-science-predict-future-sales"
EXPECTED_FILES = [
    "sales_train.csv",
    "items.csv",
    "item_categories.csv",
    "shops.csv",
    "test.csv",
]

app = typer.Typer()


@app.command()
def main(output_dir: Path = RAW_DATA_DIR, force: bool = False) -> None:
    """Descarga los CSV de la competencia y los copia en ``output_dir``."""
    import kagglehub

    output_dir.mkdir(parents=True, exist_ok=True)
    if not force and all((output_dir / f).exists() for f in EXPECTED_FILES):
        logger.info(f"Los archivos ya existen en {output_dir}; use --force para volver a bajarlos.")
        return

    logger.info(f"Descargando la competencia '{COMPETITION}' con kagglehub...")
    cache_dir = Path(kagglehub.competition_download(COMPETITION, force_download=force))

    for zip_path in cache_dir.rglob("*.zip"):
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(cache_dir)

    for name in EXPECTED_FILES:
        matches = list(cache_dir.rglob(name))
        if not matches:
            raise FileNotFoundError(f"No se encontró {name} en la descarga ({cache_dir}).")
        shutil.copy2(matches[0], output_dir / name)
        logger.info(f"{name} -> {output_dir / name}")

    logger.success("Descarga completa.")


if __name__ == "__main__":
    app()
