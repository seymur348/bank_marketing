"""Деньги: кому звонить, чтобы кампания принесла больше прибыли.

Цифры условные — реальные банк не публикует, но логика расчёта настоящая.
"""
import numpy as np
import pandas as pd

CALL_COST = 5        # €, стоимость одного звонка
DEPOSIT_PROFIT = 50  # €, прибыль банка с одного открытого депозита


def campaign_profit(y_true, proba, threshold: float,
                    call_cost: float = CALL_COST,
                    deposit_profit: float = DEPOSIT_PROFIT) -> dict:
    """Звоним всем, у кого вероятность выше порога, и считаем результат."""
    y_true = np.asarray(y_true)
    call = np.asarray(proba) > threshold
    n_calls = int(call.sum())
    n_yes = int(y_true[call].sum())
    return {
        "threshold": round(float(threshold), 2),
        "calls": n_calls,
        "deposits": n_yes,
        "profit": deposit_profit * n_yes - call_cost * n_calls,
    }


def best_threshold(y_true, proba, thresholds=None) -> tuple[float, pd.DataFrame]:
    """Перебрать пороги и вернуть тот, где прибыль максимальна, плюс всю таблицу."""
    if thresholds is None:
        thresholds = np.arange(0.05, 1.0, 0.05)
    table = pd.DataFrame([campaign_profit(y_true, proba, t) for t in thresholds])
    best = table.loc[table["profit"].idxmax(), "threshold"]
    return float(best), table
