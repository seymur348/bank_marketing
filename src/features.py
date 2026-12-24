"""Подготовка признаков: один Pipeline для любой модели."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def get_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Числовые и текстовые колонки — по типу данных, без ручного списка."""
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    return num_cols, cat_cols


def make_pipe(num_cols: list[str], cat_cols: list[str], model) -> Pipeline:
    """Подготовка + модель в одном объекте.

    При кросс-валидации медиана, scaler и OneHot учатся только на учебной
    части каждого фолда, поэтому утечки нет.
    """
    num_pipe = Pipeline([
        # медиана: миллионеры в balance не тянут её вверх, в отличие от среднего
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        # пропуск = отдельная категория. 37 тыс. клиентов с poutcome=NaN — это
        # «раньше не звонили», а не «провал» (most_frequent сделал бы failure). Дало +0.015 PR-AUC
        ("imputer", SimpleImputer(strategy="constant", fill_value="none")),
        # ignore: новая категория в тесте -> нули вместо падения
        # sparse_output=False: HistGradientBoosting не принимает разреженные таблицы
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    return Pipeline([
        ("prep", prep),
        ("model", model),
    ])
