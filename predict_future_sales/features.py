"""Preparación de datos e ingeniería de características — Predict Future Sales.

El módulo tiene dos partes:

1. **Preparación de datos** (funciones): limpieza de las ventas diarias según las reglas
   del EDA, agregación mensual y construcción de la grilla tienda × producto × mes con
   ceros, que es la tabla sobre la que se entrena el modelo.
2. **Operadores de sklearn** (clases): transformadores compatibles con ``Pipeline`` que
   implementan cada proceso de ingeniería de características. ``crear_pipeline_features``
   los ensambla en el orden definido en ``02_feature_exploration.ipynb``.

Regla anti-fuga: todos los lags de un mes ``m`` se calculan exclusivamente con meses
``< m``. Para el test (``m = 34``) se usan los meses 33, 32, 31, …
"""

from __future__ import annotations

import calendar
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------------------
# Constantes derivadas del EDA
# --------------------------------------------------------------------------------------
MES = "date_block_num"
OBJETIVO = "item_cnt_month"
SHOP_MAP = {0: 57, 1: 58, 11: 10}          # tiendas duplicadas (EDA 4.c)
PRECIO_MAX, CANT_MAX = 100_000, 1_000      # outliers extremos (EDA 7.c)
CLIP_MIN, CLIP_MAX = 0, 20                 # recorte del objetivo (reglas de la competencia)
TIENDAS_ONLINE = (12, 55)                  # tienda online y almacén digital
MES_TEST = 34

PLATAFORMAS = ["PS2", "PS3", "PS4", "PSP", "PSVita", "XBOX 360", "XBOX ONE", "PC",
               "Android", "MAC"]

LAGS_PAR = (1, 2, 3, 6, 12)
LAGS_ITEM = (1, 2, 3, 6, 12)
LAGS_TIENDA = (1, 2, 3, 12)

# Variables por tipo de transformación (ver lista escrita en el notebook 02)
VARS_CATEGORICAS = ["city", "cat_group", "platform"]
VARS_A_CODIFICAR = ["shop_id", "item_category_id", "city", "cat_group", "platform"]
VARS_IMPUTAR_NUM = ["item_price_hist"]
VARS_WINSORIZAR = (["item_price_hist", "cat_lag_1", "shop_cat_lag_1", "item_mean_3"]
                   + [f"item_lag_{k}" for k in LAGS_ITEM]
                   + [f"shop_lag_{k}" for k in LAGS_TIENDA])
VARS_TRANSFORMAR = VARS_WINSORIZAR

FEATURES = (
    ["shop_id", "item_id", "item_category_id", "shop_online", "month", "days_in_month",
     "n_weekend_days"]
    + [f"{v}_enc" for v in VARS_A_CODIFICAR]
    + [f"pair_lag_{k}" for k in LAGS_PAR] + ["pair_mean_3"]
    + [f"item_lag_{k}" for k in LAGS_ITEM] + ["item_mean_3"]
    + [f"shop_lag_{k}" for k in LAGS_TIENDA]
    + ["cat_lag_1", "shop_cat_lag_1",
       "item_age", "item_nuevo", "pair_age", "pair_nuevo", "item_price_hist"]
)


# --------------------------------------------------------------------------------------
# 1. Preparación de datos
# --------------------------------------------------------------------------------------
def cargar_crudos(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """Lee los cinco CSV originales de Kaggle desde ``raw_dir``."""
    raw_dir = Path(raw_dir)
    return {
        "sales": pd.read_csv(raw_dir / "sales_train.csv"),
        "items": pd.read_csv(raw_dir / "items.csv"),
        "categories": pd.read_csv(raw_dir / "item_categories.csv"),
        "shops": pd.read_csv(raw_dir / "shops.csv"),
        "test": pd.read_csv(raw_dir / "test.csv"),
    }


def limpiar_ventas(sales: pd.DataFrame) -> pd.DataFrame:
    """Aplica la limpieza decidida en el EDA a ``sales_train``.

    Elimina duplicados exactos, precios <= 0 y los outliers extremos, y unifica las
    tiendas duplicadas. Las devoluciones (cantidades negativas) se conservan.
    """
    s = sales.drop_duplicates()
    s = s[(s.item_price > 0) & (s.item_price <= PRECIO_MAX) & (s.item_cnt_day <= CANT_MAX)].copy()
    s["shop_id"] = s.shop_id.replace(SHOP_MAP)
    s["item_cnt_day"] = s.item_cnt_day.astype("int32")
    return s.reset_index(drop=True)


def ventas_mensuales(sales_clean: pd.DataFrame) -> pd.DataFrame:
    """Agrega las ventas diarias a nivel (mes, tienda, producto).

    Devuelve ``item_cnt_month`` (suma de unidades netas, sin recortar) y ``item_price``
    (precio promedio del mes). Tipos compactos para que el ``.pkl`` sea liviano.
    """
    m = (sales_clean.groupby([MES, "shop_id", "item_id"], as_index=False)
         .agg(item_cnt_month=("item_cnt_day", "sum"), item_price=("item_price", "mean")))
    return m.astype({MES: "int16", "shop_id": "int16", "item_id": "int32",
                     "item_cnt_month": "float32", "item_price": "float32"})


def construir_grilla(mensual: pd.DataFrame, meses: list[int] | range | None = None) -> pd.DataFrame:
    """Construye la grilla tienda × producto de cada mes, con 0 en los pares sin venta.

    Para cada mes se cruzan todas las tiendas activas con todos los productos vendidos
    ese mes (mismo diseño que ``test.csv``: 42 tiendas × 5,100 productos). El objetivo
    se recorta a [0, 20].
    """
    meses = sorted(mensual[MES].unique()) if meses is None else meses
    bloques = []
    for m in meses:
        v = mensual[mensual[MES] == m]
        tiendas, items = v.shop_id.unique(), v.item_id.unique()
        bloques.append(pd.DataFrame({
            MES: np.int16(m),
            "shop_id": np.repeat(tiendas, len(items)).astype("int16"),
            "item_id": np.tile(items, len(tiendas)).astype("int32"),
        }))
    grilla = pd.concat(bloques, ignore_index=True)
    grilla = grilla.merge(mensual[[MES, "shop_id", "item_id", OBJETIVO]],
                          on=[MES, "shop_id", "item_id"], how="left")
    grilla[OBJETIVO] = grilla[OBJETIVO].fillna(0).clip(CLIP_MIN, CLIP_MAX).astype("float32")
    return grilla


def preparar_catalogos(items: pd.DataFrame, categories: pd.DataFrame,
                       shops: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deriva atributos de texto: grupo y plataforma de la categoría, ciudad de la tienda."""
    cat = categories.copy()
    nombre = cat.item_category_name.astype(str)
    cat["cat_group"] = nombre.str.split(" - ").str[0].str.strip()
    cat["platform"] = "otro"
    for p in PLATAFORMAS:  # orden: los nombres más específicos se evalúan al final
        cat.loc[nombre.str.contains(p, regex=False), "platform"] = p
    items_cat = (items[["item_id", "item_category_id"]]
                 .merge(cat[["item_category_id", "cat_group", "platform"]],
                        on="item_category_id", how="left"))
    sh = shops.copy()
    sh["city"] = sh.shop_name.astype(str).str.replace("!", "", regex=False).str.split().str[0]
    sh["shop_id"] = sh.shop_id.replace(SHOP_MAP)
    shops_cat = sh.drop_duplicates("shop_id")[["shop_id", "city"]]
    return items_cat.reset_index(drop=True), shops_cat.reset_index(drop=True)


def dias_fin_de_semana(mes: int) -> int:
    """Número de sábados + domingos del ``date_block_num`` indicado."""
    anio, m = 2013 + mes // 12, mes % 12 + 1
    return sum(1 for d in range(1, calendar.monthrange(anio, m)[1] + 1)
               if calendar.weekday(anio, m, d) >= 5)


# --------------------------------------------------------------------------------------
# 2. Operadores de sklearn
# --------------------------------------------------------------------------------------
class Mapper(BaseEstimator, TransformerMixin):
    """Aplica un diccionario de mapeo a cada variable (operador de clase).

    Parameters
    ----------
    variables : lista de columnas a mapear.
    mappings : dict ``{columna: {valor_original: valor_nuevo}}``.
    passthrough : si True, los valores sin mapeo conservan su valor original; si False,
        reciben ``unknown_value``.
    suffix : sufijo de la columna de salida ("" sobrescribe la original).
    """

    def __init__(self, variables, mappings, passthrough=True, unknown_value=-1, suffix=""):
        self.variables = variables
        self.mappings = mappings
        self.passthrough = passthrough
        self.unknown_value = unknown_value
        self.suffix = suffix

    def fit(self, X, y=None):
        return self

    def __sklearn_is_fitted__(self):
        """Operador sin estado: siempre está listo para transformar."""
        return True

    def _aplicar(self, X, mappings):
        X = X.copy()
        for v in self.variables:
            mapeado = X[v].map(mappings[v])
            if self.passthrough:
                mapeado = mapeado.where(mapeado.notna(), X[v])
            else:
                mapeado = mapeado.fillna(self.unknown_value)
            X[v + self.suffix] = mapeado.astype("float32") if self.suffix else mapeado
        return X

    def transform(self, X):
        return self._aplicar(X, self.mappings)


class TargetOrderedMapper(Mapper):
    """Codificación ordinal guiada por el objetivo.

    En ``fit`` aprende, para cada variable, un mapeo ``categoría -> rango`` ordenando las
    categorías por la media del objetivo en el set de entrenamiento. Categorías no vistas
    reciben ``unknown_value``. Escribe la salida en ``<variable>_enc``.
    """

    def __init__(self, variables, unknown_value=-1, suffix="_enc"):
        super().__init__(variables=variables, mappings=None, passthrough=False,
                         unknown_value=unknown_value, suffix=suffix)

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, dtype="float64"), index=X.index)
        self.mappings_ = {}
        for v in self.variables:
            orden = y.groupby(X[v], observed=True).mean().sort_values().index
            self.mappings_[v] = {cat: i for i, cat in enumerate(orden)}
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self, "mappings_")

    def transform(self, X):
        return self._aplicar(X, self.mappings_)


class CatalogMerger(BaseEstimator, TransformerMixin):
    """Agrega atributos de catálogo (categoría, grupo, plataforma, ciudad, tienda online)."""

    def __init__(self, items_cat, shops_cat):
        self.items_cat = items_cat
        self.shops_cat = shops_cat

    def __sklearn_is_fitted__(self):
        """Operador sin estado: siempre está listo para transformar."""
        return True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.merge(self.items_cat, on="item_id", how="left")
        X = X.merge(self.shops_cat, on="shop_id", how="left")
        X["shop_online"] = X.shop_id.isin(TIENDAS_ONLINE).astype("int8")
        return X


class LagFeatureBuilder(BaseEstimator, TransformerMixin):
    """Construye lags y variables de historia usando SOLO meses anteriores al de cada fila.

    El historial mensual (``monthly``) se guarda dentro del operador, de modo que el
    pipeline puede recibir ``test.csv`` crudo (solo ``shop_id`` e ``item_id``) y calcular
    sus lags a partir de los meses 33, 32, …

    Variables generadas
    -------------------
    pair_lag_k    ventas del par tienda-producto en m-k (recortadas a [0, 20]).
    item_lag_k    ventas del producto en m-k, promedio por tienda activa.
    shop_lag_k    ventas totales de la tienda en m-k.
    cat_lag_1     ventas de la categoría en m-1, promedio por tienda activa.
    shop_cat_lag_1 ventas de la categoría en esa tienda en m-1.
    pair_mean_3 / item_mean_3  promedio de los lags 1-3.
    item_age / pair_age        meses desde la primera venta (0 si no hay historia).
    item_nuevo / pair_nuevo    1 si no hay ninguna venta antes de m.
    item_price_hist            precio medio histórico del producto en meses < m (NaN si nuevo).
    month, days_in_month, n_weekend_days  calendario del mes a predecir.
    """

    def __init__(self, monthly, items_cat, pair_lags=LAGS_PAR, item_lags=LAGS_ITEM,
                 shop_lags=LAGS_TIENDA, default_month=MES_TEST):
        self.monthly = monthly
        self.items_cat = items_cat
        self.pair_lags = pair_lags
        self.item_lags = item_lags
        self.shop_lags = shop_lags
        self.default_month = default_month

    # ---- tablas de historia (dependen solo de ``monthly``, no de X) -------------------
    def fit(self, X=None, y=None):
        m = self.monthly[[MES, "shop_id", "item_id", OBJETIVO, "item_price"]].copy()
        m["cnt"] = m[OBJETIVO].clip(CLIP_MIN, CLIP_MAX).astype("float32")
        m = m.merge(self.items_cat[["item_id", "item_category_id"]], on="item_id", how="left")
        n_tiendas = m.groupby(MES).shop_id.nunique()

        self.pair_ = m[[MES, "shop_id", "item_id", "cnt"]]
        item = m.groupby([MES, "item_id"], as_index=False).cnt.sum()
        item["cnt"] = (item.cnt / item[MES].map(n_tiendas)).astype("float32")
        self.item_ = item
        self.shop_ = m.groupby([MES, "shop_id"], as_index=False).cnt.sum()
        cat = m.groupby([MES, "item_category_id"], as_index=False).cnt.sum()
        cat["cnt"] = (cat.cnt / cat[MES].map(n_tiendas)).astype("float32")
        self.cat_ = cat
        self.shop_cat_ = m.groupby([MES, "shop_id", "item_category_id"], as_index=False).cnt.sum()
        self.item_first_ = m.groupby("item_id")[MES].min().rename("first_item").reset_index()
        self.pair_first_ = (m.groupby(["shop_id", "item_id"])[MES].min()
                            .rename("first_pair").reset_index())

        # Precio medio acumulado del producto con meses estrictamente anteriores
        ultimo = int(m[MES].max()) + 1
        p = (m.groupby(["item_id", MES]).item_price.mean().unstack(MES)
             .reindex(columns=range(0, ultimo + 1)))
        suma = p.fillna(0).cumsum(axis=1).shift(1, axis=1)
        cuenta = p.notna().cumsum(axis=1).shift(1, axis=1)
        hist = (suma / cuenta.replace(0, np.nan)).stack().rename("item_price_hist")
        hist.index.names = ["item_id", MES]
        self.price_ = hist.reset_index().astype({MES: "int16", "item_price_hist": "float32"})
        return self

    @staticmethod
    def _lag(X, tabla, claves, k, nombre):
        t = tabla.rename(columns={"cnt": nombre}).copy()
        t[MES] = (t[MES] + k).astype("int16")
        X = X.merge(t, on=[MES] + claves, how="left")
        X[nombre] = X[nombre].fillna(0).astype("float32")
        return X

    def transform(self, X):
        X = X.copy()
        if MES not in X.columns:
            X[MES] = self.default_month
        X[MES] = X[MES].astype("int16")
        X["shop_id"] = X.shop_id.astype("int16")
        X["item_id"] = X.item_id.astype("int32")
        if "item_category_id" not in X.columns:
            X = X.merge(self.items_cat[["item_id", "item_category_id"]], on="item_id", how="left")
        orden_original = X.index

        for k in self.pair_lags:
            X = self._lag(X, self.pair_, ["shop_id", "item_id"], k, f"pair_lag_{k}")
        for k in self.item_lags:
            X = self._lag(X, self.item_, ["item_id"], k, f"item_lag_{k}")
        for k in self.shop_lags:
            X = self._lag(X, self.shop_, ["shop_id"], k, f"shop_lag_{k}")
        X = self._lag(X, self.cat_, ["item_category_id"], 1, "cat_lag_1")
        X = self._lag(X, self.shop_cat_, ["shop_id", "item_category_id"], 1, "shop_cat_lag_1")

        X["pair_mean_3"] = X[["pair_lag_1", "pair_lag_2", "pair_lag_3"]].mean(axis=1)
        X["item_mean_3"] = X[["item_lag_1", "item_lag_2", "item_lag_3"]].mean(axis=1)

        X = X.merge(self.item_first_, on="item_id", how="left")
        X = X.merge(self.pair_first_, on=["shop_id", "item_id"], how="left")
        for nivel, col in [("item", "first_item"), ("pair", "first_pair")]:
            nuevo = X[col].isna() | (X[col] >= X[MES])
            X[f"{nivel}_nuevo"] = nuevo.astype("int8")
            X[f"{nivel}_age"] = np.where(nuevo, 0, X[MES] - X[col]).astype("float32")
        X = X.drop(columns=["first_item", "first_pair"])

        X = X.merge(self.price_, on=["item_id", MES], how="left")

        X["month"] = (X[MES] % 12 + 1).astype("int8")
        bloques = X[MES].unique()
        X["days_in_month"] = X[MES].map(
            {b: calendar.monthrange(2013 + int(b) // 12, int(b) % 12 + 1)[1]
             for b in bloques}).astype("int8")
        X["n_weekend_days"] = X[MES].map({b: dias_fin_de_semana(int(b))
                                          for b in X[MES].unique()}).astype("int8")
        X.index = orden_original
        return X


class ModeImputer(BaseEstimator, TransformerMixin):
    """Imputación categórica con la moda aprendida en entrenamiento."""

    def __init__(self, variables):
        self.variables = variables

    def fit(self, X, y=None):
        self.modas_ = {v: X[v].mode(dropna=True).iloc[0] for v in self.variables}
        return self

    def transform(self, X):
        X = X.copy()
        for v in self.variables:
            X[v] = X[v].fillna(self.modas_[v])
        return X


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Imputación numérica con la mediana de un grupo (p.ej. la categoría del producto).

    Si el grupo tampoco tiene valores, usa la mediana global de entrenamiento.
    """

    def __init__(self, variables, group):
        self.variables = variables
        self.group = group

    def fit(self, X, y=None):
        self.medianas_grupo_ = {v: X.groupby(self.group)[v].median().to_dict()
                                for v in self.variables}
        self.medianas_ = {v: float(X[v].median()) for v in self.variables}
        return self

    def transform(self, X):
        X = X.copy()
        for v in self.variables:
            por_grupo = X[self.group].map(self.medianas_grupo_[v])
            X[v] = X[v].fillna(por_grupo).fillna(self.medianas_[v]).astype("float32")
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta la cola superior de cada variable al cuantil ``q`` aprendido en ``fit``."""

    def __init__(self, variables, q=0.99):
        self.variables = variables
        self.q = q

    def fit(self, X, y=None):
        self.limites_ = {v: float(X[v].quantile(self.q)) for v in self.variables}
        return self

    def transform(self, X):
        X = X.copy()
        for v in self.variables:
            X[v] = X[v].clip(upper=self.limites_[v])
        return X


class YeoJohnsonTransformer(BaseEstimator, TransformerMixin):
    """Transformación Yeo-Johnson por variable para reducir la asimetría.

    El parámetro λ de cada variable se estima en ``fit`` con una muestra aleatoria de
    ``n_muestra`` filas (la estimación por máxima verosimilitud es costosa con millones
    de filas y λ se estabiliza mucho antes). No estandariza: de eso se encarga el escalado.
    """

    def __init__(self, variables, n_muestra=200_000, random_state=42):
        self.variables = variables
        self.n_muestra = n_muestra
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.preprocessing import PowerTransformer

        muestra = X[self.variables]
        if len(muestra) > self.n_muestra:
            muestra = muestra.sample(self.n_muestra, random_state=self.random_state)
        self.pt_ = PowerTransformer(method="yeo-johnson", standardize=False)
        self.pt_.fit(muestra.astype("float64"))
        self.lambdas_ = dict(zip(self.variables, self.pt_.lambdas_))
        return self

    def transform(self, X):
        X = X.copy()
        X[self.variables] = self.pt_.transform(X[self.variables].astype("float64")).astype("float32")
        return X


class ColumnSelector(BaseEstimator, TransformerMixin):
    """Conserva únicamente las columnas de ``columns`` (en ese orden)."""

    def __init__(self, columns):
        self.columns = columns

    def __sklearn_is_fitted__(self):
        """Operador sin estado: siempre está listo para transformar."""
        return True

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X[list(self.columns)].astype("float32")


class ClippedRegressor(BaseEstimator, RegressorMixin):
    """Envuelve un regresor y recorta sus predicciones a [low, high]."""

    def __init__(self, estimator, low=CLIP_MIN, high=CLIP_MAX):
        self.estimator = estimator
        self.low = low
        self.high = high

    def fit(self, X, y):
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return np.clip(self.estimator_.predict(X), self.low, self.high)


def crear_pipeline_features(monthly: pd.DataFrame, items_cat: pd.DataFrame,
                            shops_cat: pd.DataFrame) -> Pipeline:
    """Ensambla el pipeline de ingeniería de características (sin modelo)."""
    return Pipeline([
        ("unificar_tiendas", Mapper(variables=["shop_id"], mappings={"shop_id": SHOP_MAP},
                                    passthrough=True)),
        ("catalogo", CatalogMerger(items_cat=items_cat, shops_cat=shops_cat)),
        ("lags", LagFeatureBuilder(monthly=monthly, items_cat=items_cat)),
        ("imputacion_numerica", GroupMedianImputer(variables=VARS_IMPUTAR_NUM,
                                                   group="item_category_id")),
        ("imputacion_categorica", ModeImputer(variables=VARS_CATEGORICAS)),
        ("codificacion", TargetOrderedMapper(variables=VARS_A_CODIFICAR)),
        ("outliers", Winsorizer(variables=VARS_WINSORIZAR, q=0.99)),
        ("transformacion", YeoJohnsonTransformer(variables=VARS_TRANSFORMAR)),
        ("seleccion", ColumnSelector(columns=FEATURES)),
        ("escalado", StandardScaler().set_output(transform="pandas")),
    ])
