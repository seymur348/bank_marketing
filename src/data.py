"""Загрузка и подготовка данных Bank Marketing (UCI, id=222).

Банк обзванивал клиентов и предлагал открыть депозит.
Цель: до звонка предсказать, кто согласится (y = 1).
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "bank_marketing.csv"

TARGET = "y"
# duration — длительность ТЕКУЩЕГО звонка. Она известна только после звонка,
# а мы решаем, звонить ли вообще. С ней модель «подсматривает» ответ: утечка.
LEAKY = ["duration"]

TEST_SIZE = 0.2
RANDOM_STATE = 42


def fetch_raw() -> pd.DataFrame:
    """Скачать датасет один раз и дальше читать с диска."""
    if RAW_PATH.exists():
        return pd.read_csv(RAW_PATH)

    from ucimlrepo import fetch_ucirepo  # импорт здесь, чтобы тесты не требовали интернет

    bank = fetch_ucirepo(id=222)
    df = bank.data.features.copy()
    df[TARGET] = bank.data.targets[TARGET]

    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    return df


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Отделить признаки от ответа, выкинуть утечку, yes/no -> 1/0."""
    y = (df[TARGET] == "yes").astype(int)
    X = df.drop(columns=[TARGET, *LEAKY])
    return X, y


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    return prepare(fetch_raw())


def split(X: pd.DataFrame, y: pd.Series):
    """Сейф: 20% в тест. stratify — чтобы доля «да» (~11.7%) была одинаковой в обеих частях."""
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    print(f"Клиентов: {len(X):,}, признаков: {X.shape[1]}")
    print(f"Train: {len(X_train):,}, test: {len(X_test):,}")
    print(f"Доля «да»: {y.mean():.3f}")
