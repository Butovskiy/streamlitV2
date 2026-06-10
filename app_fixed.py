import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf_backend
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import requests
import io

# ── YandexGPT ───────────────────────────────────────────────────────────────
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
# ────────────────────────────────────────────────────────────────────────────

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

@st.cache_data
def load_data(file, sheet_name):
    return pd.read_excel(file, sheet_name=sheet_name)

# ── Интерфейс ────────────────────────────────────────────────────────────────
st.title("Анализ данных из Excel")

uploaded_file = st.file_uploader("Загрузите файл Excel", type=["xlsx"])
data_full = None

if uploaded_file is not None:
    sheet_name = st.text_input("Введите название листа", "Sheet1")
    if sheet_name:
        try:
            data_full = load_data(uploaded_file, sheet_name)
        except ValueError:
            st.error("Убедитесь, что название листа указано правильно.")
else:
    st.info("Пожалуйста, загрузите файл Excel для анализа.")

if data_full is not None:

    # ── Выбор года ───────────────────────────────────────────────────────────
    years_context = ""
    selected_year = None
    prev_year_data = None

    if "Год" in data_full.columns:
        available_years = sorted(data_full["Год"].unique())
        selected_year = st.selectbox(
            "Выберите год для просмотра данных:",
            available_years,
            index=len(available_years) - 1
        )
        # Данные выбранного года — для отображения и алертов
        data = data_full[data_full["Год"] == selected_year].copy()
        # Все данные — для обучения модели
        data_model = data_full.copy()
        # Контекст выручки по годам для YandexGPT
        if "выручка" in data_full.columns:
            rev_by_year = data_full.groupby("Год")["выручка"].mean()
            years_context = "\n".join(
                f"  {yr}: {val:,.0f}" for yr, val in rev_by_year.items()
            )
    else:
        data = data_full.copy()
        data_model = data_full.copy()

    # Удаление ненужных столбцов
    drop_cols = [c for c in ["ИНН", "Год"] if c in data.columns]
    if drop_cols:
        data = data.drop(columns=drop_cols)
    drop_cols_model = [c for c in ["ИНН", "Год"] if c in data_model.columns]
    if drop_cols_model:
        data_model = data_model.drop(columns=drop_cols_model)

    # ── Алерты (по выбранному году) ──────────────────────────────────────────
    alerts = []
    for col in data.columns:
        col_name = predictors[list(data.columns).index(col)] if list(data.columns).index(col) < len(predictors) else col
        if col_name in norms:
            val = data[col].mean()
            low, high, label = norms[col_name]
            if low is not None and val < low:
                alerts.append(f"⚠️ **{col_name}** = {val:.3f} — ниже нормы ({label})")
            elif high is not None and val > high:
                alerts.append(f"⚠️ **{col_name}** = {val:.3f} — выше нормы ({label})")

    if alerts:
        with st.expander("⚠️ Обнаружены отклонения от нормы", expanded=True):
            for a in alerts:
                st.markdown(a)

    # ── Подготовка данных (модель обучается на всех годах) ───────────────────
    correlation_matrix = data.corr().round(1)

    # Регрессия на всех данных
    X = data_model.drop(columns=["выручка"])
    y = data_model["выручка"]
    reg_model = LinearRegression()
    reg_model.fit(X, y)
    r2 = r2_score(y, reg_model.predict(X))

    # X_display — для ползунков, средние берём из выбранного года
    X_display = data.drop(columns=["выручка"])

    coefficients = pd.DataFrame(reg_model.coef_, X.columns, columns=["Коэффициент"])
    coefficients["Абсолютное значение"] = coefficients["Коэффициент"].abs()

    # Топ-5 отрицательных и положительных факторов
    top_5_negative_predictors = coefficients["Коэффициент"].sort_values().head(5).index
    top_5_positive_predictors = coefficients["Коэффициент"].sort_values(ascending=False).head(5).index
    top_5_negative_df = coefficients.loc[top_5_negative_predictors]
    top_5_positive_df = coefficients.loc[top_5_positive_predictors]

    top_5_negative_predictors_names = []
    for col in top_5_negative_predictors:
        idx = list(X.columns).index(col)
        if idx < len(predictors):
            top_5_negative_predictors_names.append(predictors[idx])

    top_5_positive_predictors_names = []
    for col in top_5_positive_predictors:
        idx = list(X.columns).index(col)
        if idx < len(predictors):
            top_5_positive_predictors_names.append(predictors[idx])

    scaler = StandardScaler()
    scaler.fit(X)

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
        st.subheader("Данные")
        st.write(data)

    with tab2:
        st.subheader("Матрица корреляций")

        # Матрица считается по ВСЕМ годам (data_model уже без ИНН и Год)
        corr_full = data_model.corr().round(2)

        # Короткие названия: выручка остаётся, x1..x35 → первые 3 слова предиктора
        short_names = {}
        for col in corr_full.columns:
            if col == "выручка":
                short_names[col] = "Выручка"
            elif col[1:].isdigit():
                idx = int(col[1:]) - 1
                if idx < len(predictors):
                    words = predictors[idx].split()
                    short_names[col] = " ".join(words[:3]) + ("..." if len(words) > 3 else "")
                else:
                    short_names[col] = col
            else:
                short_names[col] = col

        corr_named = corr_full.rename(index=short_names, columns=short_names)

        # Скрываем верхний треугольник
        mask = np.triu(np.ones_like(corr_named, dtype=bool), k=1)

        # Фильтр силы корреляции
        threshold = st.slider("Показывать корреляции сильнее:", 0.0, 1.0, 0.0, 0.05,
                              help="0 — показать все, 0.5 — только сильные связи")

        corr_filtered = corr_named.copy()
        if threshold > 0:
            corr_filtered = corr_filtered.where(corr_filtered.abs() >= threshold)

        fig1, ax1 = plt.subplots(figsize=(18, 14))
        sns.heatmap(
            corr_filtered,
            mask=mask,
            annot=True, fmt=".2f",
            cmap="coolwarm", center=0,
            ax=ax1,
            annot_kws={"size": 7},
            linewidths=0.3,
            vmin=-1, vmax=1,
            cbar_kws={"label": "Коэффициент корреляции"}
        )
        ax1.set_title("Матрица корреляций (все годы)", fontsize=14, pad=15)
        ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45, ha="right", fontsize=7)
        ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0, fontsize=7)
        plt.tight_layout()
        st.pyplot(fig1, clear_figure=True)

        # ── Корреляция каждого фактора с выручкой ────────────────────────────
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

        # ── Топ-10 сильнейших пар ────────────────────────────────────────────
        st.subheader("Топ-10 сильнейших корреляций между факторами")
        corr_pairs = (
            corr_full.where(mask == False)  # noqa
            .stack()
            .reset_index()
        )
        corr_pairs.columns = ["Фактор 1", "Фактор 2", "Корреляция"]
        corr_pairs = corr_pairs[corr_pairs["Фактор 1"] != corr_pairs["Фактор 2"]]
        corr_pairs["|Корреляция|"] = corr_pairs["Корреляция"].abs()
        corr_pairs = corr_pairs.sort_values("|Корреляция|", ascending=False).head(10)
        corr_pairs["Фактор 1"] = corr_pairs["Фактор 1"].map(short_names)
        corr_pairs["Фактор 2"] = corr_pairs["Фактор 2"].map(short_names)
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
        st.subheader("Коэффициенты регрессионной модели")
        st.metric("R² модели", f"{r2:.3f}",
                  help="Чем ближе к 1 — тем точнее модель объясняет выручку")

        input_data = {}
        for i, col in enumerate(X.columns):
            predictor_name = predictors[i] if i < len(predictors) else f"x{i+1}"
            label = f"{col} | {predictor_name}"
            min_val = float(X[col].min())
            max_val = float(X[col].max())
            mean_val = float(X_display[col].mean()) if col in X_display.columns else float(X[col].mean())
            if min_val == max_val:
                min_val -= 1
                max_val += 1
            input_data[col] = st.slider(label, min_val, max_val, mean_val)

        input_df = pd.DataFrame([input_data])
        predicted_revenue = reg_model.predict(input_df)[0]

        # Сравнение с базовым прогнозом (средние значения)
        base_df = pd.DataFrame([{col: float(data[col].mean()) for col in X.columns}])
        base_revenue = reg_model.predict(base_df)[0]
        delta = predicted_revenue - base_revenue
        st.metric("Прогнозируемая выручка", f"{predicted_revenue:,.2f}",
                  delta=f"{delta:+,.2f} к среднему")

        current_values = np.array([input_data[col] for col in X.columns])
        contributions = reg_model.coef_ * current_values
        contrib_df = pd.DataFrame({
            "Коэффициент": reg_model.coef_,
            "Вклад при текущих значениях": contributions
        }, index=X.columns)

        plt.close("all")
        fig2, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(16, 14))

        colors_coef = ["#d62728" if v < 0 else "#2ca02c" for v in contrib_df["Коэффициент"]]
        ax_top.bar(contrib_df.index, contrib_df["Коэффициент"], color=colors_coef)
        ax_top.set_title("Коэффициенты регрессионной модели", fontsize=13)
        ax_top.axhline(0, color="black", linewidth=0.8)
        ax_top.set_xticks(range(len(contrib_df.index)))
        ax_top.set_xticklabels(contrib_df.index, rotation=90, fontsize=8)
        ax_top.set_ylabel("Коэффициент")

        colors_contrib = ["#d62728" if v < 0 else "#2ca02c" for v in contrib_df["Вклад при текущих значениях"]]
        ax_bot.bar(contrib_df.index, contrib_df["Вклад при текущих значениях"], color=colors_contrib)
        ax_bot.set_title("Вклад каждого фактора при текущих значениях ползунков", fontsize=13)
        ax_bot.axhline(0, color="black", linewidth=0.8)
        ax_bot.set_xticks(range(len(contrib_df.index)))
        ax_bot.set_xticklabels(contrib_df.index, rotation=90, fontsize=8)
        ax_bot.set_ylabel("Вклад в выручку")

        plt.tight_layout()
        st.pyplot(fig2, clear_figure=True)

    with tab4:
        st.subheader("Топ-5 негативно влияющих факторов")
        st.write(top_5_negative_df)
        st.write("Наименования предикторов:")
        for name in top_5_negative_predictors_names:
            st.write(f"- {name}")

        st.divider()
        if st.button("Получить рекомендации от YandexGPT"):
            factor_values = [float(data[col].mean()) for col in top_5_negative_predictors]
            with st.spinner("YandexGPT анализирует данные..."):
                ai_response = get_ai_recommendations(
                    top_5_negative_predictors_names,
                    factor_values,
                    years_context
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
        st.write(top_5_positive_df)
        st.write("Наименования предикторов:")
        for name in top_5_positive_predictors_names:
            st.write(f"- {name}")
        st.info("Эти факторы наиболее сильно увеличивают выручку — усиливайте их в первую очередь.")

    with tab6:
        st.subheader("Динамика по годам")
        if "Год" not in data_full.columns:
            st.warning("В файле нет столбца 'Год' — динамика недоступна.")
        elif "выручка" not in data_full.columns:
            st.warning("В файле нет столбца 'выручка'.")
        else:
            # График выручки по годам
            rev_by_year = data_full.groupby("Год")["выручка"].mean().reset_index()
            fig_rev, ax_rev = plt.subplots(figsize=(10, 4))
            ax_rev.plot(rev_by_year["Год"], rev_by_year["выручка"],
                        marker="o", color="#2ca02c", linewidth=2)
            ax_rev.fill_between(rev_by_year["Год"], rev_by_year["выручка"], alpha=0.1, color="#2ca02c")
            for _, row in rev_by_year.iterrows():
                ax_rev.annotate(f'{row["выручка"]:,.0f}',
                                (row["Год"], row["выручка"]),
                                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
            ax_rev.set_title("Средняя выручка по годам", fontsize=13)
            ax_rev.set_xlabel("Год")
            ax_rev.set_ylabel("Выручка")
            ax_rev.grid(axis="y", linestyle="--", alpha=0.5)
            plt.tight_layout()
            st.pyplot(fig_rev, clear_figure=True)

            # Сравнение текущего и предыдущего года
            if selected_year and len(available_years) > 1:
                yr_idx = available_years.index(selected_year)
                if yr_idx > 0:
                    prev_year = available_years[yr_idx - 1]
                    prev_data = data_full[data_full["Год"] == prev_year].copy()
                    curr_data = data_full[data_full["Год"] == selected_year].copy()

                    for df in [prev_data, curr_data]:
                        drop = [c for c in ["ИНН", "Год"] if c in df.columns]
                        if drop:
                            df.drop(columns=drop, inplace=True)

                    common_cols = [c for c in prev_data.columns if c in curr_data.columns and c != "выручка"]
                    delta_df = pd.DataFrame({
                        f"{prev_year}": prev_data[common_cols].mean(),
                        f"{selected_year}": curr_data[common_cols].mean(),
                    })
                    delta_df["Изменение"] = delta_df[f"{selected_year}"] - delta_df[f"{prev_year}"]
                    delta_df["Изменение %"] = (delta_df["Изменение"] / delta_df[f"{prev_year}"].abs() * 100).round(1)
                    delta_df["↕"] = delta_df["Изменение"].apply(lambda x: "🟢" if x > 0 else "🔴")

                    st.subheader(f"Сравнение {prev_year} → {selected_year}")
                    st.dataframe(
                        delta_df[[f"{prev_year}", f"{selected_year}", "Изменение %", "↕"]],
                        use_container_width=True
                    )

    # ── Экспорт отчёта ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("📥 Экспорт отчёта")

    col_org, col_period = st.columns(2)
    with col_org:
        org_name = st.text_input("Наименование предприятия", placeholder="ООО «Название»")
    with col_period:
        report_period = st.text_input("Отчётный период", placeholder="2020–2024")

    # ИНН предприятия из данных
    inn_value = "не указан"
    if "ИНН" in data_full.columns:
        inn_vals = data_full["ИНН"].dropna().unique()
        if len(inn_vals) > 0:
            inn_value = str(inn_vals[0])

    export_format = st.radio("Формат:", ["PDF", "Excel"], horizontal=True)

    from datetime import date
    report_date = date.today().strftime("%d.%m.%Y")

    # A4 вертикальный в дюймах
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
                 ha="center", va="top", fontsize=12, fontweight="bold", color="white",
                 transform=fig.transFigure)
        fig.text(0.5, 0.932,
                 f"Период: {report_period if report_period else 'не указан'}   |   Сформировано: {report_date}",
                 ha="center", va="top", fontsize=8, color="#c8d8e8",
                 transform=fig.transFigure)
        footer_bg = plt.Rectangle((0, 0), 1, FOOTER_H,
                                   transform=fig.transFigure,
                                   facecolor="#f0f4f8", zorder=0, clip_on=False)
        fig.add_artist(footer_bg)
        fig.text(0.05, FOOTER_H / 2,
                 "Система анализа и оптимизации расходов торговых предприятий",
                 ha="left", va="center", fontsize=7, color="#888888",
                 transform=fig.transFigure)
        fig.text(0.95, FOOTER_H / 2, f"Стр. {page_num} / {total_pages}",
                 ha="right", va="center", fontsize=7, color="#888888",
                 transform=fig.transFigure)
        return fig

    if st.button("Сформировать и скачать отчёт"):
        if export_format == "PDF":

            # Считаем сколько страниц будет
            has_dynamics = "Год" in data_full.columns and "выручка" in data_full.columns
            has_ai = "ai_response" in st.session_state and st.session_state["ai_response"]
            total_pages = 6 + (1 if has_dynamics else 0) + (1 if has_ai else 0)

            buf = io.BytesIO()
            with pdf_backend.PdfPages(buf) as pdf:
                page_num = 1

                # ── Стр. 1: Титульный лист ───────────────────────────────
                fig = plt.figure(figsize=A4)
                fig.patch.set_facecolor("#1a3a5c")
                ax = fig.add_axes([0, 0, 1, 1])
                ax.axis("off")

                # Белый блок по центру
                white = plt.Rectangle((0.07, 0.15), 0.86, 0.70,
                                       facecolor="white", edgecolor="none",
                                       transform=fig.transFigure, clip_on=False)
                fig.add_artist(white)

                fig.text(0.5, 0.92, "АНАЛИТИЧЕСКИЙ ОТЧЁТ",
                         ha="center", va="center", fontsize=24, fontweight="bold",
                         color="white", transform=fig.transFigure)
                fig.text(0.5, 0.86,
                         "Анализ и оптимизация расходов\nторгового предприятия",
                         ha="center", va="center", fontsize=13, color="#c8d8e8",
                         transform=fig.transFigure, linespacing=1.7)

                rows = [
                    ("Предприятие", org_name if org_name else "не указано"),
                    ("ИНН", inn_value),
                    ("Отчётный период", report_period if report_period else "не указан"),
                    ("Дата формирования", report_date),
                    ("Точность модели (R²)", f"{r2:.3f}  ({'высокая' if r2 > 0.8 else 'средняя' if r2 > 0.5 else 'низкая'})"),
                    ("Период просмотра", str(selected_year) if selected_year else "все годы"),
                ]
                for i, (lbl, val) in enumerate(rows):
                    y = 0.77 - i * 0.075
                    fig.text(0.20, y, lbl + ":", ha="left", va="center",
                             fontsize=10, color="#555555", transform=fig.transFigure)
                    fig.text(0.52, y, val, ha="left", va="center",
                             fontsize=10, fontweight="bold", color="#1a1a1a",
                             transform=fig.transFigure)
                    # Разделительная линия
                    line = plt.Line2D([0.12, 0.88], [y - 0.025, y - 0.025],
                                      color="#eeeeee", linewidth=0.5,
                                      transform=fig.transFigure, clip_on=False)
                    fig.add_artist(line)

                fig.text(0.5, 0.10,
                         "Отчёт сформирован автоматически. Рекомендации носят аналитический характер\n"
                         "и подлежат верификации уполномоченным специалистом предприятия.",
                         ha="center", va="center", fontsize=8, color="#c8d8e8",
                         transform=fig.transFigure, linespacing=1.6, style="italic")
                fig.text(0.5, 0.05, f"Стр. {page_num} / {total_pages}",
                         ha="center", va="center", fontsize=8, color="#c8d8e8",
                         transform=fig.transFigure)

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # ── Стр. 2: Сводная таблица ──────────────────────────────
                fig = make_page("СВОДНАЯ ИНФОРМАЦИЯ", page_num, total_pages)
                ax = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H])
                ax.axis("off")

                summary_data = [["Показатель", "Значение"]]
                summary_data.append(["Предприятие", org_name if org_name else "не указано"])
                summary_data.append(["ИНН", inn_value])
                summary_data.append(["Отчётный период", report_period if report_period else "не указан"])
                summary_data.append(["Дата формирования отчёта", report_date])
                summary_data.append(["Точность регрессионной модели (R²)",
                                      f"{r2:.3f} ({'высокая' if r2 > 0.8 else 'средняя' if r2 > 0.5 else 'низкая'})"])
                summary_data.append(["Число наблюдений (строк)", str(len(data_model))])
                summary_data.append(["Число факторов в модели", str(len(X.columns))])

                if "выручка" in data_full.columns:
                    rev_mean = data_full["выручка"].mean()
                    rev_min = data_full["выручка"].min()
                    rev_max = data_full["выручка"].max()
                    summary_data.append(["Средняя выручка (все годы)", f"{rev_mean:,.0f}"])
                    summary_data.append(["Минимальная выручка", f"{rev_min:,.0f}"])
                    summary_data.append(["Максимальная выручка", f"{rev_max:,.0f}"])

                if "Год" in data_full.columns:
                    yrs = sorted(data_full["Год"].unique())
                    summary_data.append(["Годы в данных", " — ".join([str(y) for y in yrs])])

                tbl = ax.table(cellText=summary_data[1:], colLabels=summary_data[0],
                               loc="upper center", cellLoc="left", colWidths=[0.6, 0.4])
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(9)
                tbl.scale(1, 1.9)
                for j in range(2):
                    tbl[0, j].set_facecolor("#1a3a5c")
                    tbl[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, len(summary_data)):
                    for j in range(2):
                        tbl[i, j].set_facecolor("#f7fafd" if i % 2 == 0 else "white")
                        tbl[i, j].set_edgecolor("#e0e8f0")

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # ── Стр. 3: Динамика выручки ─────────────────────────────
                if has_dynamics:
                    fig = make_page("ДИНАМИКА ВЫРУЧКИ ПО ГОДАМ", page_num, total_pages)
                    rev_df = data_full.groupby("Год")["выручка"].mean().reset_index()

                    # График
                    ax1 = fig.add_axes([0.10, CONTENT_Y + CONTENT_H * 0.45, 0.82, CONTENT_H * 0.50])
                    ax1.plot(rev_df["Год"], rev_df["выручка"],
                             marker="o", color="#1a3a5c", linewidth=2, markersize=7)
                    ax1.fill_between(rev_df["Год"], rev_df["выручка"], alpha=0.08, color="#1a3a5c")
                    for _, row in rev_df.iterrows():
                        ax1.annotate(f'{row["выручка"]:,.0f}',
                                     (row["Год"], row["выручка"]),
                                     textcoords="offset points", xytext=(0, 10),
                                     ha="center", fontsize=8, fontweight="bold", color="#1a3a5c")
                    ax1.set_ylabel("Средняя выручка", fontsize=9)
                    ax1.grid(axis="y", linestyle="--", alpha=0.3)
                    ax1.spines["top"].set_visible(False)
                    ax1.spines["right"].set_visible(False)
                    ax1.tick_params(labelsize=8)

                    # Таблица под графиком
                    ax2 = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H * 0.40])
                    ax2.axis("off")
                    rev_df["Изм., %"] = rev_df["выручка"].pct_change().mul(100).round(1)
                    rev_df["Изм., %"] = rev_df["Изм., %"].apply(
                        lambda x: f"{x:+.1f}%" if pd.notna(x) else "—")
                    rev_df["выручка"] = rev_df["выручка"].apply(lambda x: f"{x:,.0f}")
                    tbl2 = ax2.table(
                        cellText=rev_df.values,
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
                            tbl2[i, j].set_facecolor("#f7fafd" if i % 2 == 0 else "white")
                            tbl2[i, j].set_edgecolor("#e0e8f0")

                    pdf.savefig(fig, bbox_inches="tight")
                    plt.close(fig)
                    page_num += 1

                # ── Стр. 4: Топ-5 негативных факторов ───────────────────
                fig = make_page("ТОП-5 НЕГАТИВНО ВЛИЯЮЩИХ ФАКТОРОВ", page_num, total_pages)

                ax_chart = fig.add_axes([0.10, CONTENT_Y + CONTENT_H * 0.42, 0.82, CONTENT_H * 0.52])
                bars = ax_chart.barh(top_5_negative_predictors_names,
                                     top_5_negative_df["Коэффициент"].values,
                                     color="#c0392b", edgecolor="#922b21", linewidth=0.5, height=0.5)
                ax_chart.axvline(0, color="#333", linewidth=0.8)
                ax_chart.set_xlabel("Коэффициент регрессии", fontsize=9)
                for bar, val in zip(bars, top_5_negative_df["Коэффициент"].values):
                    ax_chart.text(val / 2, bar.get_y() + bar.get_height() / 2,
                                  f"{val:.4f}", va="center", ha="center",
                                  fontsize=8, color="white", fontweight="bold")
                ax_chart.spines["top"].set_visible(False)
                ax_chart.spines["right"].set_visible(False)
                ax_chart.tick_params(axis="y", labelsize=8)
                ax_chart.grid(axis="x", linestyle="--", alpha=0.3)

                ax_tbl = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H * 0.38])
                ax_tbl.axis("off")
                neg_rows = [[name, f"{coef:.4f}", f"{abs_val:.4f}"]
                            for name, (_, (coef, abs_val))
                            in zip(top_5_negative_predictors_names,
                                   top_5_negative_df.iterrows())]
                tbl_n = ax_tbl.table(
                    cellText=neg_rows,
                    colLabels=["Наименование фактора", "Коэффициент", "|Коэффициент|"],
                    loc="upper center", cellLoc="left", colWidths=[0.65, 0.18, 0.17]
                )
                tbl_n.auto_set_font_size(False)
                tbl_n.set_fontsize(8)
                tbl_n.scale(1, 1.8)
                for j in range(3):
                    tbl_n[0, j].set_facecolor("#1a3a5c")
                    tbl_n[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, 6):
                    for j in range(3):
                        tbl_n[i, j].set_facecolor("#fff5f5" if i % 2 == 0 else "white")
                        tbl_n[i, j].set_edgecolor("#f0d0d0")

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # ── Стр. 5: Топ-5 позитивных факторов ───────────────────
                fig = make_page("ТОП-5 ПОЗИТИВНО ВЛИЯЮЩИХ ФАКТОРОВ", page_num, total_pages)

                ax_chart2 = fig.add_axes([0.10, CONTENT_Y + CONTENT_H * 0.42, 0.82, CONTENT_H * 0.52])
                bars2 = ax_chart2.barh(top_5_positive_predictors_names,
                                       top_5_positive_df["Коэффициент"].values,
                                       color="#27ae60", edgecolor="#1e8449", linewidth=0.5, height=0.5)
                ax_chart2.axvline(0, color="#333", linewidth=0.8)
                ax_chart2.set_xlabel("Коэффициент регрессии", fontsize=9)
                for bar, val in zip(bars2, top_5_positive_df["Коэффициент"].values):
                    ax_chart2.text(val / 2, bar.get_y() + bar.get_height() / 2,
                                   f"{val:.4f}", va="center", ha="center",
                                   fontsize=8, color="white", fontweight="bold")
                ax_chart2.spines["top"].set_visible(False)
                ax_chart2.spines["right"].set_visible(False)
                ax_chart2.tick_params(axis="y", labelsize=8)
                ax_chart2.grid(axis="x", linestyle="--", alpha=0.3)

                ax_tbl2 = fig.add_axes([0.07, CONTENT_Y, 0.86, CONTENT_H * 0.38])
                ax_tbl2.axis("off")
                pos_rows = [[name, f"{coef:.4f}", f"{abs_val:.4f}"]
                            for name, (_, (coef, abs_val))
                            in zip(top_5_positive_predictors_names,
                                   top_5_positive_df.iterrows())]
                tbl_p = ax_tbl2.table(
                    cellText=pos_rows,
                    colLabels=["Наименование фактора", "Коэффициент", "|Коэффициент|"],
                    loc="upper center", cellLoc="left", colWidths=[0.65, 0.18, 0.17]
                )
                tbl_p.auto_set_font_size(False)
                tbl_p.set_fontsize(8)
                tbl_p.scale(1, 1.8)
                for j in range(3):
                    tbl_p[0, j].set_facecolor("#1a3a5c")
                    tbl_p[0, j].set_text_props(color="white", fontweight="bold")
                for i in range(1, 6):
                    for j in range(3):
                        tbl_p[i, j].set_facecolor("#f0fff4" if i % 2 == 0 else "white")
                        tbl_p[i, j].set_edgecolor("#c8e6c9")

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # ── Стр. 6: Все коэффициенты ─────────────────────────────
                fig = make_page(f"КОЭФФИЦИЕНТЫ РЕГРЕССИОННОЙ МОДЕЛИ  (R² = {r2:.3f})",
                                page_num, total_pages)
                ax_c = fig.add_axes([0.08, CONTENT_Y, 0.84, CONTENT_H])
                colors_c = ["#c0392b" if v < 0 else "#27ae60"
                            for v in coefficients["Коэффициент"]]
                ax_c.bar(range(len(coefficients)), coefficients["Коэффициент"].values,
                         color=colors_c, edgecolor="white", linewidth=0.3, width=0.7)
                ax_c.axhline(0, color="#333", linewidth=0.8)
                ax_c.set_xticks(range(len(coefficients)))
                ax_c.set_xticklabels(coefficients.index, rotation=90, fontsize=6.5)
                ax_c.set_ylabel("Коэффициент", fontsize=9)
                ax_c.spines["top"].set_visible(False)
                ax_c.spines["right"].set_visible(False)
                ax_c.grid(axis="y", linestyle="--", alpha=0.3)

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # ── Стр. 7: Таблица всех коэффициентов ───────────────────
                fig = make_page("ТАБЛИЦА КОЭФФИЦИЕНТОВ РЕГРЕССИОННОЙ МОДЕЛИ",
                                page_num, total_pages)
                ax_ct = fig.add_axes([0.05, CONTENT_Y, 0.90, CONTENT_H])
                ax_ct.axis("off")
                coef_rows = []
                for col in coefficients.index:
                    idx = list(X.columns).index(col)
                    full_name = predictors[idx] if idx < len(predictors) else col
                    coef_val = coefficients.loc[col, "Коэффициент"]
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
                            tbl_all[i, j].set_facecolor("#fff5f5" if i % 2 == 0 else "#fff8f8")
                        else:
                            tbl_all[i, j].set_facecolor("#f0fff4" if i % 2 == 0 else "#f5fff7")
                        tbl_all[i, j].set_edgecolor("#e0e8f0")

                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
                page_num += 1

                # ── Стр. 8: Рекомендации ИИ ──────────────────────────────
                if has_ai:
                    fig = make_page("РЕКОМЕНДАЦИИ СИСТЕМЫ ИСКУССТВЕННОГО ИНТЕЛЛЕКТА",
                                    page_num, total_pages)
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
            fname = f"report_{(org_name or 'predpriyatie').replace(' ', '_')}_{report_date.replace('.', '-')}.pdf"
            st.success(f"Отчёт готов — {total_pages} страниц")
            st.download_button("📄 Скачать PDF", buf, file_name=fname, mime="application/pdf")

        else:  # Excel
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as writer:
                # Лист 1 — Данные выбранного года
                data.to_excel(writer, sheet_name="Данные", index=False)

                # Лист 2 — Коэффициенты модели
                coef_export = coefficients.copy()
                coef_export.index = [
                    predictors[list(X.columns).index(c)] if list(X.columns).index(c) < len(predictors) else c
                    for c in coef_export.index
                ]
                coef_export.to_excel(writer, sheet_name="Коэффициенты модели")

                # Лист 3 — Топ-5 негативных
                neg_export = top_5_negative_df.copy()
                neg_export.index = top_5_negative_predictors_names
                neg_export.to_excel(writer, sheet_name="Топ-5 негативных факторов")

                # Лист 4 — Топ-5 позитивных
                pos_export = top_5_positive_df.copy()
                pos_export.index = top_5_positive_predictors_names
                pos_export.to_excel(writer, sheet_name="Топ-5 позитивных факторов")

                # Лист 5 — Динамика выручки
                if "Год" in data_full.columns and "выручка" in data_full.columns:
                    rev_export = data_full.groupby("Год")["выручка"].mean().reset_index()
                    rev_export.columns = ["Год", "Средняя выручка"]
                    rev_export["Изм. к пред. году, %"] = rev_export["Средняя выручка"].pct_change().mul(100).round(1)
                    rev_export.to_excel(writer, sheet_name="Динамика выручки", index=False)

                # Лист 6 — Корреляция с выручкой
                if "выручка" in data_model.columns:
                    rev_corr_export = data_model.corr()["выручка"].drop("выручка").reset_index()
                    rev_corr_export.columns = ["Фактор (код)", "Корреляция с выручкой"]
                    rev_corr_export["Наименование"] = rev_corr_export["Фактор (код)"].apply(
                        lambda c: predictors[list(X.columns).index(c)]
                        if c in X.columns and list(X.columns).index(c) < len(predictors) else c
                    )
                    rev_corr_export = rev_corr_export.sort_values("Корреляция с выручкой", ascending=False)
                    rev_corr_export.to_excel(writer, sheet_name="Корреляция с выручкой", index=False)

                # Лист 7 — Рекомендации ИИ
                if "ai_response" in st.session_state and st.session_state["ai_response"]:
                    ai_df = pd.DataFrame({"Рекомендации YandexGPT": [st.session_state["ai_response"]]})
                    ai_df.to_excel(writer, sheet_name="Рекомендации ИИ", index=False)

            buf.seek(0)
            fname = f"report_{(org_name or 'предприятие').replace(' ', '_')}_{report_date.replace('.', '-')}.xlsx"
            st.download_button("📊 Скачать Excel", buf, file_name=fname,
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")