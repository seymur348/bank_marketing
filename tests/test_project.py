"""Тесты без интернета: маленькие выдуманные таблицы вместо настоящих данных."""
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from src.business import best_threshold, campaign_profit
from src.data import LEAKY, prepare
from src.features import get_column_types, make_pipe


def make_clients(n: int = 40) -> pd.DataFrame:
    """Выдуманные клиенты с пропусками в категориях, как в настоящих данных."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "age": rng.integers(18, 90, n),
        "balance": rng.integers(-500, 5000, n),
        "job": rng.choice(["student", "retired", "technician", None], n),
        "poutcome": rng.choice(["success", "failure", None], n),
    })


def test_prepare_drops_leak_and_maps_target():
    raw = pd.DataFrame({"age": [30, 60], "duration": [100, 500], "y": ["no", "yes"]})
    X, y = prepare(raw)
    for col in LEAKY:
        assert col not in X.columns
    assert "y" not in X.columns
    assert y.tolist() == [0, 1]


def test_column_types():
    num_cols, cat_cols = get_column_types(make_clients())
    assert num_cols == ["age", "balance"]
    assert cat_cols == ["job", "poutcome"]


@pytest.mark.parametrize("model", [
    LogisticRegression(max_iter=1000),
    HistGradientBoostingClassifier(max_iter=10),
])
def test_pipeline_handles_missing_and_new_category(model):
    X = make_clients()
    y = np.tile([0, 1], len(X) // 2)
    num_cols, cat_cols = get_column_types(X)
    pipe = make_pipe(num_cols, cat_cols, model).fit(X, y)

    new_client = pd.DataFrame({"age": [40], "balance": [100],
                               "job": ["astronaut"], "poutcome": [np.nan]})
    new_client[cat_cols] = new_client[cat_cols].astype(object)
    proba = pipe.predict_proba(new_client)[0, 1]
    assert 0 <= proba <= 1


def test_campaign_profit_by_hand():
    y = [1, 0, 1, 0]
    proba = [0.9, 0.8, 0.2, 0.1]
    result = campaign_profit(y, proba, threshold=0.5, call_cost=5, deposit_profit=50)
    # звоним двоим (0.9 и 0.8), согласился один: 50*1 - 5*2 = 40
    assert result == {"threshold": 0.5, "calls": 2, "deposits": 1, "profit": 40}


def test_best_threshold_picks_max_profit():
    y = [1, 1, 0, 0, 0, 0]
    proba = [0.9, 0.8, 0.4, 0.3, 0.2, 0.1]
    t, table = best_threshold(y, proba, thresholds=[0.0, 0.5, 0.85])
    # 0.0: 6 звонков, 2 «да» -> 70; 0.5: 2 звонка, 2 «да» -> 90; 0.85: 1 и 1 -> 45
    assert t == 0.5
    assert table["profit"].tolist() == [70, 90, 45]
