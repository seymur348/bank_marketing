"""Прогноз для одного клиента: звонить или нет."""
import joblib
import numpy as np
import pandas as pd

from src.train import MODEL_PATH


def should_call(client: dict) -> tuple[float, bool]:
    bundle = joblib.load(MODEL_PATH)
    num_cols, cat_cols = bundle["num_cols"], bundle["cat_cols"]

    row = pd.DataFrame([client])[num_cols + cat_cols]
    # одна строка с NaN pandas сделает числовой колонкой — возвращаем текстовый тип
    row[cat_cols] = row[cat_cols].astype(object)

    proba = float(bundle["pipeline"].predict_proba(row)[0, 1])
    return proba, proba > bundle["threshold"]


if __name__ == "__main__":
    # пенсионер, прошлая кампания закончилась успехом
    client = {
        "age": 67, "job": "retired", "marital": "married", "education": "secondary",
        "default": "no", "balance": 3500, "housing": "no", "loan": "no",
        "contact": "cellular", "day_of_week": 12, "month": "oct",
        "campaign": 1, "pdays": 120, "previous": 2, "poutcome": "success",
    }
    proba, call = should_call(client)
    print(f"Вероятность согласия: {proba:.2f} -> {'звонить' if call else 'не звонить'}")
