"""
Скрипт обучения моделей.
Запускать один раз: python train_models.py
Результат: models.pkl рядом со скриптом.
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ── Загрузка и очистка данных ────────────────────────────────────────────────
df = pd.read_excel("данные_финальные.xlsx")
df = df.drop(columns=["ИНН"], errors="ignore")

# Убираем нулевую выручку
df = df[df["выручка"] > 0].copy()
print(f"После удаления нулей: {len(df)} предприятий")

X = df.drop(columns=["выручка"])
y_raw = df["выручка"]

# Логарифмируем выручку — нормализует сильный разброс между предприятиями
y = np.log1p(y_raw)
print(f"Предикторов: {X.shape[1]}")

feature_names = list(X.columns)

# ── Нормализация ──────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── Кросс-валидация и обучение ────────────────────────────────────────────────
cv = KFold(n_splits=5, shuffle=True, random_state=42)

models_def = {
    "Линейная регрессия": LinearRegression(),
    "Градиентный бустинг": GradientBoostingRegressor(
        n_estimators=200, learning_rate=0.05, max_depth=2,
        min_samples_leaf=3, random_state=42
    ),
    "Метод опорных векторов (SVR)": SVR(kernel="rbf", C=10, epsilon=0.1),
}

model_metrics = {}
trained_models = {}

for name, model in models_def.items():
    X_input = X_scaled if name == "Метод опорных векторов (SVR)" else X.values

    r2_scores   = cross_val_score(model, X_input, y, cv=cv, scoring="r2")
    mae_scores  = cross_val_score(model, X_input, y, cv=cv,
                                   scoring="neg_mean_absolute_error")
    rmse_scores = cross_val_score(model, X_input, y, cv=cv,
                                   scoring="neg_root_mean_squared_error")

    r2_cv   = round(float(np.mean(r2_scores)),   3)
    mae_cv  = round(float(np.mean(-mae_scores)),  4)
    rmse_cv = round(float(np.mean(-rmse_scores)), 4)

    model.fit(X_input, y)
    trained_models[name] = model

    model_metrics[name] = {
        "R² (кросс-валидация)": r2_cv,
        "MAE (log)": mae_cv,
        "RMSE (log)": rmse_cv,
    }
    print(f"{name}: R²={r2_cv}, MAE={mae_cv}, RMSE={rmse_cv}")

best_name = max(model_metrics, key=lambda k: model_metrics[k]["R² (кросс-валидация)"])
print(f"\nЛучшая модель: {best_name} "
      f"(R²={model_metrics[best_name]['R² (кросс-валидация)']})")

# ── Сохранение ────────────────────────────────────────────────────────────────
bundle = {
    "models":          trained_models,
    "scaler":          scaler,
    "feature_names":   feature_names,
    "model_metrics":   model_metrics,
    "best_model_name": best_name,
    "log_target":      True,          # флаг: целевая логарифмирована
    "X_train_stats": {
        "min":  dict(X.min()),
        "max":  dict(X.max()),
        "mean": dict(X.mean()),
    },
    "y_mean_log": float(y.mean()),    # среднее log-выручки
    "y_mean_raw": float(y_raw[y_raw > 0].mean()),  # среднее реальной выручки
}

with open("models.pkl", "wb") as f:
    pickle.dump(bundle, f)

print("\nФайл models.pkl сохранён.")