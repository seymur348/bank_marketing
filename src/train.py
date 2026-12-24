"""Обучение: сравнение моделей, выбор порога под деньги, честный тест, сохранение."""
from pathlib import Path

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import cross_val_predict, cross_val_score

from src.business import best_threshold, campaign_profit
from src.data import RANDOM_STATE, load_data, split
from src.features import get_column_types, make_pipe

MODEL_PATH = Path("models") / "model.joblib"


def get_models() -> dict:
    # class_weight="balanced": «да» всего 11.7%, без весов модель его игнорирует
    return {
        "logreg": LogisticRegression(class_weight="balanced", max_iter=1000),
        "hgb": HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE),
    }


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    num_cols, cat_cols = get_column_types(X_train)
    print(f"Монетка (доля «да»): PR-AUC = {y_train.mean():.3f}")

    # 1. Сравнение моделей по PR-AUC на кросс-валидации (только train)
    models = get_models()
    for name, model in models.items():
        scores = cross_val_score(make_pipe(num_cols, cat_cols, model), X_train, y_train,
                                 cv=5, scoring="average_precision")
        print(f"{name}: PR-AUC = {scores.mean():.3f} ± {scores.std():.3f}")

    pipe = make_pipe(num_cols, cat_cols, models["hgb"])

    # 2. Порог выбираем НЕ на тесте: честные вероятности для train через cross_val_predict
    proba_oof = cross_val_predict(pipe, X_train, y_train, cv=5, method="predict_proba")[:, 1]
    threshold, table = best_threshold(y_train, proba_oof)
    print(f"\nЛучший порог по прибыли на train: {threshold}")
    print(table.to_string(index=False))

    # 3. Честный тест: обучаем на всём train, тест трогаем один раз
    pipe.fit(X_train, y_train)
    proba_test = pipe.predict_proba(X_test)[:, 1]
    print(f"\nТест PR-AUC: {average_precision_score(y_test, proba_test):.3f}")

    model_result = campaign_profit(y_test, proba_test, threshold)
    everyone = campaign_profit(y_test, proba_test, threshold=-1)  # порог ниже любой вероятности
    print(f"Звонить всем: {everyone}")
    print(f"Модель:       {model_result}")
    print(f"Прибыль больше в {model_result['profit'] / everyone['profit']:.1f} раза, "
          f"звонков меньше в {everyone['calls'] / model_result['calls']:.1f} раза")

    # 4. Сохраняем модель вместе с порогом и списками колонок
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipe, "threshold": threshold,
                 "num_cols": num_cols, "cat_cols": cat_cols}, MODEL_PATH)
    print(f"\nМодель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()
