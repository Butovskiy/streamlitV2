import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
import seaborn as sns
import pickle
import os
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error
import requests
import io
from datetime import date

# ── YandexGPT ────────────────────────────────────────────────────────────────
YANDEX_API_KEY = "AQVNxX3bCALjzPC0eBeaF38vw1_hY3S5UL2Fw_LP"
YANDEX_FOLDER_ID = "b1gl98cav2tssdklas5b"

def get_ai_recommendations(factor_names: list, factor_values: list,
                            years_context: str = "") -> str:
    factors_text = "\n".join(
        f"- {name}: {value:.3f}"
        for name, value in zip(factor_names, factor_values)
    )
    context_block = f"\nДинамика выручки по годам:\n{years_context}\n" if years_context else ""
    prompt = f"""Ты финансовый аналитик торгового предприятия. Отвечай строго по структуре ниже.

На основе регрессионного анализа выявлены топ-5 факторов, наиболее негативно влияющих на выручку:

{factors_text}
{context_block}
Для КАЖДОГО из 5 факторов обязательно напиши:
1. Заключение — что означает данное значение показателя и почему это плохо для предприятия
2. Причины — приведи 2-3 конкретных примера из реальной практики торговых предприятий, из-за чего может возникать такая проблема
3. Рекомендации — 2-3 конкретных практических действия по улучшению

После разбора всех 5 факторов обязательно напиши раздел "Общая рекомендация":
- Найди взаимосвязи между факторами (что их сочетание говорит о предприятии)
- Предложи комплексное решение, которое устранит сразу несколько проблем
- Укажи с чего начать в первую очередь

Ответ должен быть развёрнутым и углублённым — базовый анализ уже проведён, нужны экспертные рекомендации с примерами из практики."""

    try:
        response = requests.post(
            "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
            headers={
                "Authorization": f"Api-Key {YANDEX_API_KEY}",
                "x-folder-id": YANDEX_FOLDER_ID,
            },
            json={
                "modelUri": f"gpt://{YANDEX_FOLDER_ID}/yandexgpt/latest",
                "completionOptions": {"stream": False, "temperature": 0.5, "maxTokens": 2000},
                "messages": [{"role": "user", "text": prompt}],
            },
            timeout=60,
        )
        if response.status_code == 200:
            return response.json()["result"]["alternatives"][0]["message"]["text"]
        else:
            return f"Ошибка API: {response.status_code} — {response.text}"
    except Exception as e:
        return f"Ошибка соединения: {e}"


def ask_ai(user_question: str) -> str:
    try:
        response = requests.post(
            "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
            headers={
                "Authorization": f"Api-Key {YANDEX_API_KEY}",
                "x-folder-id": YANDEX_FOLDER_ID,
            },
            json={
                "modelUri": f"gpt://{YANDEX_FOLDER_ID}/yandexgpt/latest",
                "completionOptions": {"stream": False, "temperature": 0.6, "maxTokens": 1500},
                "messages": [{"role": "user", "text": user_question}],
            },
            timeout=30,
        )
        if response.status_code == 200:
            return response.json()["result"]["alternatives"][0]["message"]["text"]
        else:
            return f"Ошибка API: {response.status_code} — {response.text}"
    except Exception as e:
        return f"Ошибка соединения: {e}"
# ─────────────────────────────────────────────────────────────────────────────

# Список предикторов
predictors = [
    "Уровень конкуренции в отрасли региона",
    "Концентрация отраслевых рисков в регионе",
    "Доля отрасли, в которой функционирует предприятие в ВРП",
    "Экономическая ситуация в регионе",
    "Влияние региональных и макроэкономических рисков",
    "Качество (наличие/отсутствие) кредитной истории",
    "Количество полученных кредитов (займов) у предприятия",
    "Залогоспособность",
    "Срок функционирования предприятия в регионе",
    "Коэффициент парка наличного оборудования",
    "Коэффициент парка установленного оборудования",
    "Коэффициент интенсивности загрузки оборудования",
    "Коэффициент выполнения плана (по валовой продукции)",
    "Оценка средне реализуемых цен предприятия по отрасли",
    "Удельный вес новой продукции (услуги) в общем выпуске",
    "Доля крупного покупателя в выручке от реализации продукции",
    "Удельный вес наиболее трудоспособного и квалифицированного персонала",
    "Общий коэффициент кадрового обеспечения",
    "Уровень квалификации сотрудников предприятия",
    "Индекс роста квалификации",
    "Квалификация кадрового состава в области финансового менеджмента",
    "Коэффициент текучести кадров",
    "Обратный коэффициент Кейна",
    "Коэффициент текущей ликвидности",
    "Коэффициент обеспеченности собственными оборотными средствами",
    "Период оборачиваемости дебиторской задолженности",
    "Период оборачиваемости кредиторской задолженности",
    "Отношение периодов оборачиваемости задолженности",
    "Период оборачиваемости остатков готовой продукции",
    "Коэффициент финансовой активности",
    "Коэффициент финансовой независимости",
    "Коэффициент собственных оборотных капиталов обеспеченности запасами",
    "Общая рентабельность",
    "Коэффициент рентабельности продаж"
]

# Нормативные значения для алертов
norms = {
    "Коэффициент текущей ликвидности": (1.5, 2.5, "норма 1.5–2.5"),
    "Коэффициент финансовой независимости": (0.5, 1.0, "норма ≥ 0.5"),
    "Общая рентабельность": (0.05, None, "норма ≥ 5%"),
    "Коэффициент рентабельности продаж": (0.05, None, "норма ≥ 5%"),
    "Коэффициент текучести кадров": (None, 0.1, "норма ≤ 10%"),
    "Коэффициент обеспеченности собственными оборотными средствами": (0.1, None, "норма ≥ 0.1"),
}

# ── Загрузка предобученных моделей ───────────────────────────────────────────
@st.cache_resource
def load_pretrained_models():
    """Загружает предобученные модели из models.pkl."""
    if not os.path.exists("models.pkl"):
        return None
    with open("models.pkl", "rb") as f:
        return pickle.load(f)

bundle = load_pretrained_models()

@st.cache_data
def load_data(file, sheet_name):
    return pd.read_excel(file, sheet_name=sheet_name)

# ── Интерфейс ─────────────────────────────────────────────────────────────────
st.title("Финансовый анализ торгового предприятия")

if bundle is None:
    st.error(
        "Файл models.pkl не найден. "
        "Запустите скрипт обучения: python train_models.py"
    )
    st.stop()

# Извлекаем из bundle
pretrained_models   = bundle["models"]
pretrained_scaler   = bundle["scaler"]
feature_names       = bundle["feature_names"]   # x1..x35 в правильном порядке
model_metrics_pre   = bundle["model_metrics"]
best_model_name_pre = bundle["best_model_name"]
X_train_stats       = bundle["X_train_stats"]
log_target          = bundle.get("log_target", False)
y_mean_raw          = bundle.get("y_mean_raw", None)

# Линейная регрессия из bundle — для коэффициентов и топ-5
reg_model_pre = pretrained_models["Линейная регрессия"]
r2_pre        = model_metrics_pre["Линейная регрессия"]["R² (кросс-валидация)"]

# Коэффициенты регрессии (на обучающих данных)
coef_series = pd.Series(reg_model_pre.coef_, index=feature_names)
coefficients_pre = pd.DataFrame({
    "Коэффициент": coef_series,
    "Абсолютное значение": coef_series.abs()
})

# Топ-5 по коэффициентам обученной модели
top_5_neg_cols = coef_series.sort_values().head(5).index
top_5_pos_cols = coef_series.sort_values(ascending=False).head(5).index

top_5_neg_names = [predictors[feature_names.index(c)]
                   for c in top_5_neg_cols if c in feature_names]
top_5_pos_names = [predictors[feature_names.index(c)]
                   for c in top_5_pos_cols if c in feature_names]

# ── Загрузка данных пользователя ─────────────────────────────────────────────
st.subheader("Загрузите данные предприятия")
uploaded_file = st.file_uploader(
    "Файл Excel с показателями предприятия (x1–x35)",
    type=["xlsx"]
)
data_full = None

if uploaded_file is not None:
    sheet_name = st.text_input("Название листа", "Sheet1")
    if sheet_name:
        try:
            data_full = load_data(uploaded_file, sheet_name)
        except ValueError:
            st.error("Убедитесь, что название листа указано правильно.")
else:
    st.info("Загрузите файл Excel с показателями предприятия для анализа.")

if data_full is not None:

    # Контекст выручки по годам для YandexGPT
    years_context = ""
    if "Год" in data_full.columns and "выручка" in data_full.columns:
        rev_by_year = data_full.groupby("Год")["выручка"].mean()
        years_context = "\n".join(
            f"  {yr}: {val:,.0f}" for yr, val in rev_by_year.items()
        )

    data = data_full.copy()
    drop_cols = [c for c in ["ИНН", "Год"] if c in data.columns]
    if drop_cols:
        data = data.drop(columns=drop_cols)

    # Приводим к нужным колонкам модели
    missing = [c for c in feature_names if c not in data.columns]
    if missing:
        st.error(f"В файле отсутствуют столбцы: {missing}")
        st.stop()

    X_user = data[feature_names].copy()

    # ── Алерты ───────────────────────────────────────────────────────────────
    alerts = []
    for i, col in enumerate(feature_names):
        col_name = predictors[i] if i < len(predictors) else col
        if col_name in norms:
            val = float(X_user[col].mean())
            low, high, label = norms[col_name]
            if low is not None and val < low:
                alerts.append(f"⚠️ **{col_name}** = {val:.3f} — ниже нормы ({label})")
            elif high is not None and val > high:
                alerts.append(f"⚠️ **{col_name}** = {val:.3f} — выше нормы ({label})")

    if alerts:
        with st.expander("⚠️ Обнаружены отклонения от нормы", expanded=True):
            for a in alerts:
                st.markdown(a)

    # Корреляционная матрица по данным пользователя
    data_for_corr = data[feature_names].copy()
    if "выручка" in data.columns:
        data_for_corr["выручка"] = data["выручка"]
    corr_full = data_for_corr.corr().round(2)

    # ИНН для отчёта
    inn_value = "не указан"
    if "ИНН" in data_full.columns:
        inn_vals = data_full["ИНН"].dropna().unique()
        if len(inn_vals) > 0:
            inn_value = str(inn_vals[0])

    # ── Вкладки ──────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Данные",
        "Матрица корреляций",
        "Регрессионная модель",
        "Негативные факторы",
        "Позитивные факторы",
        "Динамика по годам",
    ])

    with tab1:
        st.subheader("Данные предприятия")
        st.write(data_full)

    with tab2:
        st.subheader("Матрица корреляций")

        short_names = {}
        for col in corr_full.columns:
            if col == "выручка":
                short_names[col] = "Выручка"
            elif col in feature_names:
                idx = feature_names.index(col)
                if idx < len(predictors):
                    words = predictors[idx].split()
                    short_names[col] = " ".join(words[:3]) + ("..." if len(words) > 3 else "")
                else:
                    short_names[col] = col
            else:
                short_names[col] = col

        corr_named = corr_full.rename(index=short_names, columns=short_names)
        mask = np.triu(np.ones_like(corr_named, dtype=bool), k=1)

        threshold = st.slider("Показывать корреляции сильнее:", 0.0, 1.0, 0.0, 0.05,
                              help="0 — показать все, 0.5 — только сильные связи")
        corr_filtered = corr_named.copy()
        if threshold > 0:
            corr_filtered = corr_filtered.where(corr_filtered.abs() >= threshold)

        fig1, ax1 = plt.subplots(figsize=(18, 14))
        sns.heatmap(
            corr_filtered, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, ax=ax1,
            annot_kws={"size": 7}, linewidths=0.3,
            vmin=-1, vmax=1, cbar_kws={"label": "Коэффициент корреляции"}
        )
        ax1.set_title("Матрица корреляций", fontsize=14, pad=15)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0, fontsize=7)
        plt.tight_layout()
        st.pyplot(fig1, clear_figure=True)

        st.subheader("Корреляция факторов с выручкой")
        if "выручка" in corr_full.columns:
            rev_corr = corr_full["выручка"].drop("выручка").rename(index=short_names)
            rev_corr_df = rev_corr.reset_index()
            rev_corr_df.columns = ["Фактор", "Корреляция с выручкой"]
            rev_corr_df = rev_corr_df.sort_values("Корреляция с выручкой", ascending=False)
            rev_corr_df["Сила связи"] = rev_corr_df["Корреляция с выручкой"].abs().apply(
                lambda v: "🔴 Сильная" if v >= 0.7 else ("🟡 Средняя" if v >= 0.4 else "⚪ Слабая")
            )
            st.dataframe(rev_corr_df, use_container_width=True)
        else:
            st.info("Добавьте столбец 'выручка' в файл для отображения корреляции с выручкой.")

        st.subheader("Топ-10 сильнейших корреляций между факторами")
        corr_pairs = (
            corr_full.where(mask == False)
            .stack().reset_index()
        )
        corr_pairs.columns = ["Фактор 1", "Фактор 2", "Корреляция"]
        corr_pairs = corr_pairs[corr_pairs["Фактор 1"] != corr_pairs["Фактор 2"]]
        corr_pairs["|Корреляция|"] = corr_pairs["Корреляция"].abs()
        corr_pairs = corr_pairs.sort_values("|Корреляция|", ascending=False).head(10)
        corr_pairs["Фактор 1"] = corr_pairs["Фактор 1"].map(short_names).fillna(corr_pairs["Фактор 1"])
        corr_pairs["Фактор 2"] = corr_pairs["Фактор 2"].map(short_names).fillna(corr_pairs["Фактор 2"])
        corr_pairs["Интерпретация"] = corr_pairs["Корреляция"].apply(
            lambda v: "🔴 Сильная положительная" if v >= 0.7
            else ("🔵 Сильная отрицательная" if v <= -0.7
            else ("🟡 Средняя положительная" if v >= 0.4
            else ("🟢 Средняя отрицательная" if v <= -0.4 else "⚪ Слабая")))
        )
        st.dataframe(
            corr_pairs[["Фактор 1", "Фактор 2", "Корреляция", "Интерпретация"]],
            use_container_width=True
        )

    with tab3:
        st.subheader("Регрессионная модель и прогноз выручки")

        # ── Сравнение предобученных моделей ──────────────────────────────────
        st.subheader("Сравнение моделей (5-фолдовая кросс-валидация, обучающие данные)")
        metrics_df = pd.DataFrame({
            "Модель": list(model_metrics_pre.keys()),
            "R² (кросс-валидация)": [v["R² (кросс-валидация)"] for v in model_metrics_pre.values()],
            "MAE (log)": [v.get("MAE (log)", v.get("MAE", "—")) for v in model_metrics_pre.values()],
            "RMSE (log)": [v.get("RMSE (log)", v.get("RMSE", "—")) for v in model_metrics_pre.values()],
        })
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)
        st.success(f"Лучшая модель: **{best_model_name_pre}** "
                   f"(R² = {model_metrics_pre[best_model_name_pre]['R² (кросс-валидация)']})")
        if log_target:
            st.caption("Примечание: метрики рассчитаны для логарифма выручки "
                       "(log-преобразование применено для устранения правосторонней асимметрии).")

        # ── Выбор модели для прогноза ─────────────────────────────────────────
        selected_model_name = st.radio(
            "Модель для прогноза:",
            list(pretrained_models.keys()),
            horizontal=True,
            index=list(pretrained_models.keys()).index(best_model_name_pre)
        )
        selected_model = pretrained_models[selected_model_name]
        selected_r2 = model_metrics_pre[selected_model_name]["R² (кросс-валидация)"]
        st.metric("R² выбранной модели", f"{selected_r2}",
                  help="R² по кросс-валидации на обучающей выборке из 79 предприятий")

        # ── Ползунки — диапазон из обучающих данных ───────────────────────────
        input_data = {}
        for i, col in enumerate(feature_names):
            predictor_name = predictors[i] if i < len(predictors) else col
            label = f"{col} | {predictor_name}"
            min_val = float(X_train_stats["min"].get(col, X_user[col].min()))
            max_val = float(X_train_stats["max"].get(col, X_user[col].max()))
            # Начальное положение — среднее из данных пользователя
            mean_val = float(X_user[col].mean())
            mean_val = max(min_val, min(max_val, mean_val))
            if min_val == max_val:
                min_val -= 1
                max_val += 1
            input_data[col] = st.slider(label, min_val, max_val, mean_val)

        input_df = pd.DataFrame([input_data])

        # Прогноз
        if selected_model_name == "Метод опорных векторов (SVR)":
            pred_log = selected_model.predict(pretrained_scaler.transform(input_df))[0]
        else:
            pred_log = selected_model.predict(input_df)[0]

        if log_target:
            predicted_revenue = np.expm1(pred_log)
        else:
            predicted_revenue = pred_log

        base_revenue = y_mean_raw if y_mean_raw else predicted_revenue
        delta = predicted_revenue - base_revenue
        st.metric("Прогнозируемая выручка, тыс. руб.",
                  f"{predicted_revenue:,.2f}",
                  delta=f"{delta:+,.2f} к среднему по обучающей выборке")

        # ── Графики ───────────────────────────────────────────────────────────
        current_values = np.array([input_data[col] for col in feature_names])
        contributions = reg_model_pre.coef_ * current_values
        contrib_df = pd.DataFrame({
            "Коэффициент": reg_model_pre.coef_,
            "Вклад при текущих значениях": contributions
        }, index=feature_names)

        plt.close("all")
        fig2, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(16, 14))

        colors_coef = ["#d62728" if v < 0 else "#2ca02c" for v in contrib_df["Коэффициент"]]
        ax_top.bar(contrib_df.index, contrib_df["Коэффициент"], color=colors_coef)
        ax_top.set_title("Коэффициенты линейной регрессии", fontsize=13)
        ax_top.axhline(0, color="black", linewidth=0.8)
        ax_top.set_xticks(range(len(contrib_df.index)))
        ax_top.set_xticklabels(contrib_df.index, rotation=90, fontsize=8)
        ax_top.set_ylabel("Коэффициент")

        colors_contrib = ["#d62728" if v < 0 else "#2ca02c"
                          for v in contrib_df["Вклад при текущих значениях"]]
        ax_bot.bar(contrib_df.index, contrib_df["Вклад при текущих значениях"],
                   color=colors_contrib)
        ax_bot.set_title("Вклад каждого фактора при текущих значениях ползунков", fontsize=13)
        ax_bot.axhline(0, color="black", linewidth=0.8)
        ax_bot.set_xticks(range(len(contrib_df.index)))
        ax_bot.set_xticklabels(contrib_df.index, rotation=90, fontsize=8)
        ax_bot.set_ylabel("Вклад в log(выручка)" if log_target else "Вклад в выручку")

        plt.tight_layout()
        st.pyplot(fig2, clear_figure=True)

    with tab4:
        st.subheader("Топ-5 негативно влияющих факторов")
        st.write(coefficients_pre.loc[top_5_neg_cols])
        st.write("Наименования предикторов:")
        for name in top_5_neg_names:
            st.write(f"- {name}")

        st.divider()
        if st.button("Получить рекомендации от YandexGPT"):
            factor_values = [float(X_user[col].mean()) for col in top_5_neg_cols]
            with st.spinner("YandexGPT анализирует данные..."):
                ai_response = get_ai_recommendations(
                    top_5_neg_names, factor_values, years_context
                )
            st.session_state["ai_response"] = ai_response
            st.markdown(ai_response)
        elif "ai_response" in st.session_state:
            st.markdown(st.session_state["ai_response"])

        st.divider()
        st.subheader("Задать вопрос YandexGPT")
        user_question = st.text_area(
            "Введите ваш вопрос:",
            placeholder="Например: Как улучшить рентабельность при высокой текучести кадров?",
            height=100
        )
        if st.button("Отправить вопрос"):
            if user_question.strip():
                with st.spinner("YandexGPT отвечает..."):
                    answer = ask_ai(user_question)
                st.markdown(answer)
            else:
                st.warning("Введите вопрос перед отправкой.")

    with tab5:
        st.subheader("Топ-5 позитивно влияющих факторов")
        st.write(coefficients_pre.loc[top_5_pos_cols])
        st.write("Наименования предикторов:")
        for name in top_5_pos_names:
            st.write(f"- {name}")
        st.info("Эти факторы наиболее сильно увеличивают выручку — усиливайте их в первую очередь.")

        st.divider()
        if st.button("Получить рекомендации по усилению факторов"):
            factor_values_pos = [float(X_user[col].mean()) for col in top_5_pos_cols]
            pos_prompt = f"""Ты финансовый аналитик торгового предприятия. Отвечай строго по структуре ниже.

На основе регрессионного анализа выявлены топ-5 факторов, наиболее позитивно влияющих на выручку:

{chr(10).join(f"- {name}: {val:.3f}" for name, val in zip(top_5_pos_names, factor_values_pos))}

Для КАЖДОГО из 5 факторов обязательно напиши:
1. Заключение — почему данный фактор положительно влияет на выручку и что означает его текущее значение
2. Возможности — приведи 2-3 конкретных примера как торговые предприятия успешно развивали этот фактор
3. Рекомендации — 2-3 конкретных действия по усилению данного фактора

После разбора всех 5 факторов напиши раздел "Стратегия развития":
- Как комплексное усиление этих факторов может синергетически увеличить выручку
- С чего начать и в какой последовательности развивать факторы
- Ожидаемый эффект от реализации рекомендаций"""

            with st.spinner("YandexGPT анализирует данные..."):
                try:
                    response = requests.post(
                        "https://llm.api.cloud.yandex.net/foundationModels/v1/completion",
                        headers={
                            "Authorization": f"Api-Key {YANDEX_API_KEY}",
                            "x-folder-id": YANDEX_FOLDER_ID,
                        },
                        json={
                            "modelUri": f"gpt://{YANDEX_FOLDER_ID}/yandexgpt/latest",
                            "completionOptions": {"stream": False, "temperature": 0.5,
                                                   "maxTokens": 2000},
                            "messages": [{"role": "user", "text": pos_prompt}],
                        },
                        timeout=60,
                    )
                    if response.status_code == 200:
                        pos_response = response.json()["result"]["alternatives"][0]["message"]["text"]
                        st.session_state["ai_response_positive"] = pos_response
                        st.markdown(pos_response)
                    else:
                        st.error(f"Ошибка API: {response.status_code}")
                except Exception as e:
                    st.error(f"Ошибка соединения: {e}")
        elif "ai_response_positive" in st.session_state:
            st.markdown(st.session_state["ai_response_positive"])

    with tab6:
        st.subheader("Динамика по годам")
        if "Год" not in data_full.columns:
            st.warning("В файле нет столбца 'Год' — динамика недоступна.")
        elif "выручка" not in data_full.columns:
            st.warning("В файле нет столбца 'выручка' — динамика недоступна.")
        else:
            rev_by_year = data_full.groupby("Год")["выручка"].mean().reset_index()
            fig_rev, ax_rev = plt.subplots(figsize=(10, 4))
            ax_rev.plot(rev_by_year["Год"], rev_by_year["выручка"],
                        marker="o", color="#2ca02c", linewidth=2)
            ax_rev.fill_between(rev_by_year["Год"], rev_by_year["выручка"],
                                 alpha=0.1, color="#2ca02c")
            for _, row in rev_by_year.iterrows():
                ax_rev.annotate(f'{row["выручка"]:,.0f}',
                                (row["Год"], row["выручка"]),
                                textcoords="offset points", xytext=(0, 8),
                                ha="center", fontsize=9)
            ax_rev.set_title("Средняя выручка по годам", fontsize=13)
            ax_rev.set_xlabel("Год")
            ax_rev.set_ylabel("Выручка, тыс. руб.")
            ax_rev.grid(axis="y", linestyle="--", alpha=0.5)
            ax_rev.spines["top"].set_visible(False)
            ax_rev.spines["right"].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig_rev, clear_figure=True)

            available_years = sorted(data_full["Год"].unique())
            if len(available_years) > 1:
                selected_year = st.selectbox("Сравнить год:", available_years,
                                              index=len(available_years) - 1)
                yr_idx = available_years.index(selected_year)
                if yr_idx > 0:
                    prev_year = available_years[yr_idx - 1]
                    prev_data = data_full[data_full["Год"] == prev_year][feature_names].mean()
                    curr_data = data_full[data_full["Год"] == selected_year][feature_names].mean()
                    delta_df = pd.DataFrame({
                        f"{prev_year}": prev_data,
                        f"{selected_year}": curr_data,
                    })
                    delta_df["Изменение"] = delta_df[f"{selected_year}"] - delta_df[f"{prev_year}"]
                    delta_df["Изм. %"] = (
                        delta_df["Изменение"] / delta_df[f"{prev_year}"].abs() * 100
                    ).round(1)
                    delta_df["↕"] = delta_df["Изменение"].apply(
                        lambda x: "🟢" if x > 0 else "🔴")
                    st.subheader(f"Сравнение {prev_year} → {selected_year}")
                    st.dataframe(
                        delta_df[[f"{prev_year}", f"{selected_year}", "Изм. %", "↕"]],
                        use_container_width=True
                    )

    # ── Экспорт отчёта ────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📥 Экспорт отчёта")

    col_org, col_period = st.columns(2)
    with col_org:
        org_name = st.text_input("Наименование предприятия", placeholder="ООО «Название»")
    with col_period:
        report_period = st.text_input("Отчётный период", placeholder="2014–2018")

    export_format = st.radio("Формат:", ["PDF", "Excel"], horizontal=True)
    report_date = date.today().strftime("%d.%m.%Y")

    A4 = (8.27, 11.69)
    HEADER_H = 0.10
    FOOTER_H = 0.04
    CONTENT_Y = FOOTER_H + 0.02
    CONTENT_H = 1.0 - HEADER_H - FOOTER_H - 0.04

    def make_page(title, page_num, total_pages):
        fig = plt.figure(figsize=A4)
        fig.patch.set_facecolor("white")
        header_bg = plt.Rectangle((0, 1 - HEADER_H), 1, HEADER_H,
                                   transform=fig.transFigure,
                                   facecolor="#1a3a5c", zorder=0, clip_on=False)
        fig.add_artist(header_bg)
        fig.text(0.5, 0.975,
                 f"{org_name if org_name else 'Торговое предприятие'}   |   ИНН: {inn_value}",
                 ha="center", va="top", fontsize=9, color="white",
                 transform=fig.transFigure)
        fig.text(0.5, 0.955, title,
                 ha="center", va="top", fontsize=12, fontweight="bold",
                 color="white", transform=fig.transFigure)
        fig.text(0.5, 0.932,
                 f"Период: {report_period if report_period else 'не указан'}"
                 f"   |   Сформировано: {report_date}",
                 ha="center", va="top", fontsize=8, color="#c8d8e8",
                 transform=fig.transFigure)
        footer_bg = plt.Rectangle((0, 0), 1, FOOTER_H,
                                   transform=fig.transFigure,
                                   facecolor="#f0f4f8", zorder=0, clip_on=False)
        fig.add_artist(footer_bg)
        fig.text(0.05, FOOTER_H / 2,
                 "Система финансового анализа торговых предприятий",
                 ha="left", va="center", fontsize=7, color="#888888",
                 transform=fig.transFigure)
        fig.text(0.95, FOOTER_H / 2, f"Стр. {page_num} / {total_pages}",
                 ha="right", va="center", fontsize=7, color="#888888",
                 transform=fig.transFigure)
        return fig

    if st.button("Сформировать и скачать отчёт"):
        if export_format == "PDF":
            has_dynamics = ("Год" in data_full.columns and "выручка" in data_full.columns)
            has_ai = ("ai_response" in st.session_state and st.session_state["ai_response"])
            total_pages = 6 + (1 if has_dynamics else 0) + (1 if has_ai else 0)
            buf = io.BytesIO()

            with pdf_backend.PdfPages(buf) as pdf:
                page_num = 1

                # Стр. 1 — Титул
                fig = plt.figure(figsize=A4)
                fig.patch.set_facecolor("#1a3a5c")
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis("off")
                white = plt.Rectangle((0.07, 0.15), 0.86, 0.70,
                                       facecolor="white", edgecolor="none",
                                       transform=fig.transFigure, clip_on=False)
                fig.add_artist(white)
                fig.text(0.5, 0.92, "АНАЛИТИЧЕСКИЙ ОТЧЁТ",
                         ha="center", va="center", fontsize=24, fontweight="bold",
                         color="white", transform=fig.transFigure)
                fig.text(0.5, 0.86,
                         "Финансовый анализ торгового предприятия\nс использованием рекомендательной системы на основе ИИ",
                         ha="center", va="center", fontsize=12, color="#c8d8e8",
                         transform=fig.transFigure, linespacing=1.7)
                rows = [
                    ("Предприятие", org_name if org_name else "не указано"),
                    ("ИНН", inn_value),
                    ("Отчётный период", report_period if report_period else "не указан"),
                    ("Дата формирования", report_date),
                    ("Лучшая модель (R²)",
                     f"{best_model_name_pre} "
                     f"({model_metrics_pre[best_model_name_pre]['R² (кросс-валидация)']})")
                ]
                for i, (lbl, val) in enumerate(rows):
                    y = 0.77 - i * 0.075
                    fig.text(0.20, y, lbl + ":", ha="left", va="center",
                             fontsize=10, color="#555555", transform=fig.transFigure)
                    fig.text(0.52, y, val, ha="left", va="center",
                             fontsize=10, fontweight="bold", color="#1a1a1a",
                             transform=fig.transFigure)
                    line = plt.Line2D([0.12, 0.88], [y - 0.025, y - 0.025],
                                      color="#eeeeee", linewidth=0.5,
                                      transform=fig.transFigure, clip_on=False)
                    fig.add_artist(line)
                fig.text(0.5, 0.10,
                         "Отчёт сформирован автоматически. Рекомендации носят аналитический характер.",
                         ha="center", va="center", fontsize=8, color="#c8d8e8",
                         transform=fig.transFigure, style="italic")
                fig.text(0.5, 0.05, f"Стр. {page_num} / {total_pages}",
                         ha="center", va="center", fontsize=8, color="#c8d8e8",
                         transform=fig.transFigure)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # Стр. 2 — Сравнение моделей
                fig = make_page("СРАВНЕНИЕ МОДЕЛЕЙ МАШИННОГО ОБУЧЕНИЯ", page_num, total_pages)
                ax = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H])
                ax.axis("off")
                tbl_data = [["Модель", "R² (кросс-валидация)", "MAE", "RMSE"]]
                for name, m in model_metrics_pre.items():
                    tbl_data.append([name,
                                     str(m["R² (кросс-валидация)"]),
                                     str(m.get("MAE (log)", m.get("MAE", "—"))),
                                     str(m.get("RMSE (log)", m.get("RMSE", "—")))])
                tbl = ax.table(cellText=tbl_data[1:], colLabels=tbl_data[0],
                               loc="upper center", cellLoc="center",
                               colWidths=[0.45, 0.20, 0.17, 0.18])
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(10)
                tbl.scale(1, 2.2)
                for j in range(4):
                    tbl[0, j].set_facecolor("#1a3a5c")
                    tbl[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, len(tbl_data)):
                    for j in range(4):
                        tbl[i, j].set_facecolor("#f7fafd" if i % 2 == 0 else "white")
                        tbl[i, j].set_edgecolor("#e0e8f0")
                note = ("Метрики рассчитаны методом 5-фолдовой кросс-валидации на 79 предприятиях "
                        "Краснодарского края. Целевая переменная логарифмирована (log(1+выручка)) "
                        "для устранения правосторонней асимметрии распределения.")
                ax.text(0.5, 0.25, note, ha="center", va="center", fontsize=9,
                        transform=ax.transAxes, style="italic", color="#555555",
                        wrap=True, linespacing=1.5)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # Стр. 3 — Топ-5 негативных
                fig = make_page("ТОП-5 НЕГАТИВНО ВЛИЯЮЩИХ ФАКТОРОВ", page_num, total_pages)
                ax_chart = fig.add_axes([0.10, CONTENT_Y + CONTENT_H * 0.42,
                                         0.82, CONTENT_H * 0.52])
                neg_coefs = coefficients_pre.loc[top_5_neg_cols, "Коэффициент"].values
                bars = ax_chart.barh(top_5_neg_names, neg_coefs,
                                     color="#c0392b", edgecolor="#922b21",
                                     linewidth=0.5, height=0.5)
                ax_chart.axvline(0, color="#333", linewidth=0.8)
                ax_chart.set_xlabel("Коэффициент регрессии", fontsize=9)
                for bar, val in zip(bars, neg_coefs):
                    ax_chart.text(val / 2, bar.get_y() + bar.get_height() / 2,
                                  f"{val:.4f}", va="center", ha="center",
                                  fontsize=8, color="white", fontweight="bold")
                ax_chart.spines["top"].set_visible(False)
                ax_chart.spines["right"].set_visible(False)
                ax_chart.tick_params(axis="y", labelsize=8)
                ax_chart.grid(axis="x", linestyle="--", alpha=0.3)
                ax_tbl = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H * 0.38])
                ax_tbl.axis("off")
                neg_rows = [[name, f"{coef:.4f}"]
                            for name, coef in zip(top_5_neg_names, neg_coefs)]
                tbl_n = ax_tbl.table(
                    cellText=neg_rows,
                    colLabels=["Наименование фактора", "Коэффициент регрессии"],
                    loc="upper center", cellLoc="left", colWidths=[0.78, 0.22]
                )
                tbl_n.auto_set_font_size(False)
                tbl_n.set_fontsize(8)
                tbl_n.scale(1, 1.8)
                for j in range(2):
                    tbl_n[0, j].set_facecolor("#1a3a5c")
                    tbl_n[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, 6):
                    for j in range(2):
                        tbl_n[i, j].set_facecolor("#fff5f5" if i % 2 == 0 else "white")
                        tbl_n[i, j].set_edgecolor("#f0d0d0")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # Стр. 4 — Топ-5 позитивных
                fig = make_page("ТОП-5 ПОЗИТИВНО ВЛИЯЮЩИХ ФАКТОРОВ", page_num, total_pages)
                ax_chart2 = fig.add_axes([0.10, CONTENT_Y + CONTENT_H * 0.42,
                                          0.82, CONTENT_H * 0.52])
                pos_coefs = coefficients_pre.loc[top_5_pos_cols, "Коэффициент"].values
                bars2 = ax_chart2.barh(top_5_pos_names, pos_coefs,
                                       color="#27ae60", edgecolor="#1e8449",
                                       linewidth=0.5, height=0.5)
                ax_chart2.axvline(0, color="#333", linewidth=0.8)
                ax_chart2.set_xlabel("Коэффициент регрессии", fontsize=9)
                for bar, val in zip(bars2, pos_coefs):
                    ax_chart2.text(val / 2, bar.get_y() + bar.get_height() / 2,
                                   f"{val:.4f}", va="center", ha="center",
                                   fontsize=8, color="white", fontweight="bold")
                ax_chart2.spines["top"].set_visible(False)
                ax_chart2.spines["right"].set_visible(False)
                ax_chart2.tick_params(axis="y", labelsize=8)
                ax_chart2.grid(axis="x", linestyle="--", alpha=0.3)
                ax_tbl2 = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H * 0.38])
                ax_tbl2.axis("off")
                pos_rows = [[name, f"{coef:.4f}"]
                            for name, coef in zip(top_5_pos_names, pos_coefs)]
                tbl_p = ax_tbl2.table(
                    cellText=pos_rows,
                    colLabels=["Наименование фактора", "Коэффициент регрессии"],
                    loc="upper center", cellLoc="left", colWidths=[0.78, 0.22]
                )
                tbl_p.auto_set_font_size(False)
                tbl_p.set_fontsize(8)
                tbl_p.scale(1, 1.8)
                for j in range(2):
                    tbl_p[0, j].set_facecolor("#1a3a5c")
                    tbl_p[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, 6):
                    for j in range(2):
                        tbl_p[i, j].set_facecolor("#f0fff4" if i % 2 == 0 else "white")
                        tbl_p[i, j].set_edgecolor("#c8e6c9")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # Стр. 5 — Все коэффициенты (график)
                fig = make_page("КОЭФФИЦИЕНТЫ РЕГРЕССИОННОЙ МОДЕЛИ",
                                page_num, total_pages)
                ax_c = fig.add_axes([0.08, CONTENT_Y, 0.84, CONTENT_H])
                colors_c = ["#c0392b" if v < 0 else "#27ae60"
                            for v in coefficients_pre["Коэффициент"]]
                ax_c.bar(range(len(coefficients_pre)),
                         coefficients_pre["Коэффициент"].values,
                         color=colors_c, edgecolor="white", linewidth=0.3, width=0.7)
                ax_c.axhline(0, color="#333", linewidth=0.8)
                ax_c.set_xticks(range(len(coefficients_pre)))
                ax_c.set_xticklabels(coefficients_pre.index, rotation=90, fontsize=6.5)
                ax_c.set_ylabel("Коэффициент", fontsize=9)
                ax_c.spines["top"].set_visible(False)
                ax_c.spines["right"].set_visible(False)
                ax_c.grid(axis="y", linestyle="--", alpha=0.3)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # Стр. 6 — Таблица всех коэффициентов
                fig = make_page("ТАБЛИЦА КОЭФФИЦИЕНТОВ РЕГРЕССИОННОЙ МОДЕЛИ",
                                page_num, total_pages)
                ax_ct = fig.add_axes([0.05, CONTENT_Y, 0.90, CONTENT_H])
                ax_ct.axis("off")
                coef_rows = []
                for i, col in enumerate(feature_names):
                    full_name = predictors[i] if i < len(predictors) else col
                    coef_val = float(coefficients_pre.loc[col, "Коэффициент"])
                    direction = "Положительное" if coef_val > 0 else "Отрицательное"
                    coef_rows.append([col, full_name[:45], f"{coef_val:.4f}", direction])
                tbl_all = ax_ct.table(
                    cellText=coef_rows,
                    colLabels=["Код", "Наименование фактора", "Коэффициент", "Влияние"],
                    loc="upper center", cellLoc="left",
                    colWidths=[0.07, 0.55, 0.18, 0.20]
                )
                tbl_all.auto_set_font_size(False)
                tbl_all.set_fontsize(7)
                tbl_all.scale(1, 1.35)
                for j in range(4):
                    tbl_all[0, j].set_facecolor("#1a3a5c")
                    tbl_all[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, len(coef_rows) + 1):
                    coef_v = float(coef_rows[i - 1][2])
                    for j in range(4):
                        if coef_v < 0:
                            tbl_all[i, j].set_facecolor(
                                "#fff5f5" if i % 2 == 0 else "#fff8f8")
                        else:
                            tbl_all[i, j].set_facecolor(
                                "#f0fff4" if i % 2 == 0 else "#f5fff7")
                        tbl_all[i, j].set_edgecolor("#e0e8f0")
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # Стр. 7 — Динамика выручки
                if has_dynamics:
                    fig = make_page("ДИНАМИКА ВЫРУЧКИ ПО ГОДАМ", page_num, total_pages)
                    rev_df = data_full.groupby("Год")["выручка"].mean().reset_index()
                    ax1_r = fig.add_axes([0.10, CONTENT_Y + CONTENT_H * 0.45,
                                          0.82, CONTENT_H * 0.50])
                    ax1_r.plot(rev_df["Год"], rev_df["выручка"],
                               marker="o", color="#1a3a5c", linewidth=2, markersize=7)
                    ax1_r.fill_between(rev_df["Год"], rev_df["выручка"],
                                       alpha=0.08, color="#1a3a5c")
                    for _, row in rev_df.iterrows():
                        ax1_r.annotate(f'{row["выручка"]:,.0f}',
                                       (row["Год"], row["выручка"]),
                                       textcoords="offset points", xytext=(0, 10),
                                       ha="center", fontsize=8, fontweight="bold")
                    ax1_r.set_ylabel("Средняя выручка, тыс. руб.", fontsize=9)
                    ax1_r.grid(axis="y", linestyle="--", alpha=0.3)
                    ax1_r.spines["top"].set_visible(False)
                    ax1_r.spines["right"].set_visible(False)
                    ax2_r = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H * 0.40])
                    ax2_r.axis("off")
                    rev_df2 = rev_df.copy()
                    rev_df2["Изм., %"] = rev_df2["выручка"].pct_change().mul(100).round(1)
                    rev_df2["Изм., %"] = rev_df2["Изм., %"].apply(
                        lambda x: f"{x:+.1f}%" if pd.notna(x) else "—")
                    rev_df2["выручка"] = rev_df2["выручка"].apply(lambda x: f"{x:,.0f}")
                    tbl2 = ax2_r.table(
                        cellText=rev_df2.values,
                        colLabels=["Год", "Средняя выручка", "Изм. к пред. году"],
                        loc="upper center", cellLoc="center"
                    )
                    tbl2.auto_set_font_size(False)
                    tbl2.set_fontsize(9)
                    tbl2.scale(1, 1.8)
                    for j in range(3):
                        tbl2[0, j].set_facecolor("#1a3a5c")
                        tbl2[0, j].set_text_props(color="white", fontweight="bold")
                    for i in range(1, len(rev_df) + 1):
                        for j in range(3):
                            tbl2[i, j].set_facecolor(
                                "#f7fafd" if i % 2 == 0 else "white")
                            tbl2[i, j].set_edgecolor("#e0e8f0")
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)
                    page_num += 1

                # Стр. 8 — Рекомендации ИИ
                if has_ai:
                    fig = make_page(
                        "РЕКОМЕНДАЦИИ СИСТЕМЫ ИСКУССТВЕННОГО ИНТЕЛЛЕКТА",
                        page_num, total_pages
                    )
                    ax_ai = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H])
                    ax_ai.axis("off")
                    ai_text = st.session_state["ai_response"][:3000]
                    if len(st.session_state["ai_response"]) > 3000:
                        ai_text += "\n\n[Текст сокращён. Полный ответ доступен в приложении.]"
                    ax_ai.text(0.0, 1.0, ai_text,
                               va="top", ha="left", fontsize=7.5,
                               transform=ax_ai.transAxes,
                               linespacing=1.55, color="#1a1a1a",
                               bbox=dict(boxstyle="round,pad=0.6",
                                         facecolor="#f7fafd", edgecolor="#dce8f5",
                                         linewidth=0.5))
                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)

            buf.seek(0)
            fname = (f"report_{(org_name or 'predpriyatie').replace(' ', '_')}"
                     f"_{report_date.replace('.', '-')}.pdf")
            st.success(f"Отчёт готов — {total_pages} страниц")
            st.download_button("📄 Скачать PDF", buf, file_name=fname,
                               mime="application/pdf")

        else:  # Excel
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                data_full.to_excel(writer, sheet_name="Данные", index=False)

                coef_export = coefficients_pre.copy()
                coef_export.index = [
                    predictors[feature_names.index(c)] if c in feature_names else c
                    for c in coef_export.index
                ]
                coef_export.to_excel(writer, sheet_name="Коэффициенты модели")

                neg_export = coefficients_pre.loc[top_5_neg_cols].copy()
                neg_export.index = top_5_neg_names
                neg_export.to_excel(writer, sheet_name="Топ-5 негативных факторов")

                pos_export = coefficients_pre.loc[top_5_pos_cols].copy()
                pos_export.index = top_5_pos_names
                pos_export.to_excel(writer, sheet_name="Топ-5 позитивных факторов")

                metrics_export = pd.DataFrame(model_metrics_pre).T.drop(columns=["model"], errors="ignore")
                metrics_export.to_excel(writer, sheet_name="Сравнение моделей")

                if "Год" in data_full.columns and "выручка" in data_full.columns:
                    rev_exp = data_full.groupby("Год")["выручка"].mean().reset_index()
                    rev_exp.columns = ["Год", "Средняя выручка"]
                    rev_exp["Изм. к пред. году, %"] = (
                        rev_exp["Средняя выручка"].pct_change().mul(100).round(1))
                    rev_exp.to_excel(writer, sheet_name="Динамика выручки", index=False)

                if "ai_response" in st.session_state and st.session_state["ai_response"]:
                    ai_df = pd.DataFrame(
                        {"Рекомендации YandexGPT": [st.session_state["ai_response"]]})
                    ai_df.to_excel(writer, sheet_name="Рекомендации ИИ", index=False)

            buf.seek(0)
            fname = (f"report_{(org_name or 'предприятие').replace(' ', '_')}"
                     f"_{report_date.replace('.', '-')}.xlsx")
            st.download_button(
                "📊 Скачать Excel", buf, file_name=fname,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )