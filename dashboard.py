"""Universal Streamlit dashboard that adapts to any uploaded CSV dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st


DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "ipl_sample_data.csv"


st.set_page_config(
    page_title="Adaptive Data Analytics Dashboard",
    page_icon="📊",
    layout="wide",
)


# Dark premium styling + smooth motion.
st.markdown(
    """
    <style>
      :root {
                --text: #ecfeff;
                --muted: #a7f3d0;
      }
      .stApp {
                background: radial-gradient(circle at 15% 15%, #0f3a34 0%, #082221 45%, #020a0f 100%);
        background-size: 180% 180%;
        animation: gradientFlow 12s ease-in-out infinite;
        color: var(--text);
      }
      section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, rgba(6,26,27,0.98), rgba(3,16,18,0.96));
                border-right: 1px solid rgba(45, 212, 191, 0.28);
      }
      .hero-card {
        position: relative;
        overflow: hidden;
                background: linear-gradient(135deg, rgba(5, 28, 30, 0.9), rgba(16, 58, 61, 0.72));
                border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 18px;
        padding: 1.25rem;
        margin-bottom: 1rem;
                box-shadow: 0 10px 32px rgba(2, 18, 17, 0.45);
        animation: fadeUp 700ms ease-out;
      }
      .hero-orb {
        position: absolute;
        width: 170px;
        height: 170px;
        right: -40px;
        top: -50px;
        border-radius: 999px;
                background: radial-gradient(circle at 35% 35%, rgba(16,185,129,0.52), rgba(34,211,238,0.08));
        animation: floatOrb 5s ease-in-out infinite;
      }
      .hero-title {
        font-size: 1.75rem;
        font-weight: 700;
                color: #ecfeff;
        margin-bottom: 0.35rem;
      }
      .hero-subtitle {
                color: #99f6e4;
        margin: 0;
      }
      .section-fade {
        animation: fadeUp 700ms ease-out both;
      }
      div[data-testid="stMetric"] {
                background: rgba(7, 35, 38, 0.78);
                border: 1px solid rgba(45, 212, 191, 0.28);
        border-radius: 14px;
        padding: 0.75rem;
        transition: transform 220ms ease, box-shadow 220ms ease;
      }
      div[data-testid="stMetric"]:hover {
        transform: translateY(-4px);
                box-shadow: 0 10px 26px rgba(20, 184, 166, 0.22);
      }
      div[data-testid="stDataFrame"],
      div[data-testid="stPyplot"] {
                border: 1px solid rgba(45, 212, 191, 0.24);
        border-radius: 14px;
        overflow: hidden;
                background: rgba(5, 28, 30, 0.42);
      }
      h1, h2, h3, p, label {
        color: var(--text) !important;
      }
      @keyframes gradientFlow {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
      }
      @keyframes fadeUp {
        from { opacity: 0; transform: translateY(12px); }
        to { opacity: 1; transform: translateY(0); }
      }
      @keyframes floatOrb {
        0% { transform: translateY(0px) scale(1); }
        50% { transform: translateY(10px) scale(1.05); }
        100% { transform: translateY(0px) scale(1); }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_default_data() -> pd.DataFrame:
    """Load fallback sample data when no file is uploaded."""
    return pd.read_csv(DEFAULT_DATA_PATH)


@st.cache_data
def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    """Load uploaded CSV file."""
    return pd.read_csv(uploaded_file)


def deduplicate_column_names(columns: list[str]) -> list[str]:
    """Ensure column names are unique after cleaning."""
    seen: dict[str, int] = {}
    result: list[str] = []
    for col in columns:
        base = col.strip() if isinstance(col, str) else str(col)
        if base == "":
            base = "unnamed"
        if base not in seen:
            seen[base] = 0
            result.append(base)
            continue
        seen[base] += 1
        result.append(f"{base}_{seen[base]}")
    return result


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standard cleanup that works across domains."""
    cleaned = df.copy()
    cleaned.columns = deduplicate_column_names([str(col) for col in cleaned.columns])

    # Trim string cells for cleaner category values.
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype("string").str.strip()

    return cleaned


def infer_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], pd.DataFrame]:
    """Infer numeric, categorical, and datetime columns and return normalized frame."""
    working = df.copy()

    for col in working.columns:
        if pd.api.types.is_object_dtype(working[col]) or pd.api.types.is_string_dtype(working[col]):
            numeric_version = pd.to_numeric(working[col], errors="coerce")
            non_null = working[col].notna().sum()
            if non_null > 0 and numeric_version.notna().sum() / non_null >= 0.85:
                working[col] = numeric_version

    datetime_cols: list[str] = []
    for col in working.columns:
        if col in working.select_dtypes(include=["number"]).columns:
            continue
        parsed = pd.to_datetime(working[col], errors="coerce", infer_datetime_format=True)
        non_null = working[col].notna().sum()
        if non_null > 0 and parsed.notna().sum() / non_null >= 0.8:
            datetime_cols.append(col)
            working[col] = parsed

    numeric_cols = working.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in working.columns if c not in numeric_cols and c not in datetime_cols]

    return numeric_cols, categorical_cols, datetime_cols, working


def has_cricket_schema(df: pd.DataFrame) -> bool:
    """Detect default IPL-like schema for enhanced startup experience."""
    expected = {"player_name", "team", "runs", "matches", "strike_rate"}
    return expected.issubset(set(df.columns))


def render_cricket_smart_view(df: pd.DataFrame) -> None:
    """Render targeted cricket visuals when IPL-style columns are available."""
    st.subheader("Cricket Smart View")

    k1, k2, k3 = st.columns(3)
    k1.metric("Top Scorer", df.sort_values("runs", ascending=False).iloc[0]["player_name"])
    k2.metric("Highest Team Runs", int(df.groupby("team")["runs"].sum().max()))
    k3.metric("Avg Strike Rate", f"{df['strike_rate'].mean():.2f}")

    left, right = st.columns(2)
    with left:
        top_players = df.groupby("player_name", as_index=False)["runs"].sum().sort_values("runs", ascending=False).head(10)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        sns.barplot(data=top_players, x="runs", y="player_name", palette="crest", ax=ax)
        ax.set_title("Top 10 Players by Runs")
        ax.set_xlabel("Runs")
        ax.set_ylabel("Player")
        plt.tight_layout()
        st.pyplot(fig)

    with right:
        team_perf = df.groupby("team", as_index=False)["runs"].sum().sort_values("runs", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(data=team_perf, x="team", y="runs", palette="mako", ax=ax)
        ax.set_title("Team Runs Contribution")
        ax.set_xlabel("Team")
        ax.set_ylabel("Total Runs")
        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig)


def apply_filters(df: pd.DataFrame, categorical_cols: list[str]) -> pd.DataFrame:
    """Apply dynamic filters for any categorical columns."""
    filtered = df.copy()

    st.sidebar.header("Dynamic Filters")
    filterable_cols = [col for col in categorical_cols if filtered[col].nunique(dropna=True) <= 50]

    for col in filterable_cols[:4]:
        options = sorted([str(v) for v in filtered[col].dropna().unique().tolist()])
        selected = st.sidebar.multiselect(f"Filter by {col}", options=options)
        if selected:
            filtered = filtered[filtered[col].astype(str).isin(selected)]

    return filtered


def render_overview(filtered_df: pd.DataFrame) -> None:
    """Show high-level quality and volume metrics."""
    total_missing = int(filtered_df.isna().sum().sum())
    duplicate_rows = int(filtered_df.duplicated().sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{len(filtered_df):,}")
    m2.metric("Columns", f"{filtered_df.shape[1]:,}")
    m3.metric("Missing Values", f"{total_missing:,}")
    m4.metric("Duplicate Rows", f"{duplicate_rows:,}")


def render_auto_insights(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> None:
    """Generate simple automatic insights from the current filtered data."""
    insights: list[str] = []

    if numeric_cols:
        means = df[numeric_cols].mean(numeric_only=True).sort_values(ascending=False)
        top_metric = means.index[0]
        insights.append(f"Highest average metric is '{top_metric}' at {means.iloc[0]:.2f}.")

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).abs()
        corr = corr.where(~np.eye(corr.shape[0], dtype=bool))
        stacked = corr.stack()
        if not stacked.empty:
            max_pair = stacked.idxmax()
            max_value = stacked.max()
            insights.append(
                f"Strongest relationship: '{max_pair[0]}' vs '{max_pair[1]}' with |correlation| = {max_value:.2f}."
            )

    if categorical_cols:
        best_cat = max(categorical_cols, key=lambda c: df[c].nunique(dropna=True))
        top_value = df[best_cat].astype(str).value_counts(dropna=True)
        if not top_value.empty:
            insights.append(f"Most frequent value in '{best_cat}' is '{top_value.index[0]}' ({top_value.iloc[0]} rows).")

    if insights:
        st.subheader("Auto Insights")
        for item in insights[:3]:
            st.write(f"- {item}")


def generate_recommendations(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> list[str]:
    """Generate practical recommendations based on dataset shape and quality."""
    recs: list[str] = []

    total_cells = df.shape[0] * df.shape[1]
    missing_ratio = float(df.isna().sum().sum() / total_cells) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum())

    if missing_ratio > 0.10:
        recs.append("High missing-value ratio detected. Apply robust imputation before deeper modeling.")
    elif missing_ratio > 0:
        recs.append("Some null values exist. Clean/impute missing data to improve result consistency.")

    if duplicate_rows > 0:
        recs.append(f"Found {duplicate_rows} duplicate rows. Remove duplicates to avoid skewed summaries.")

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).abs()
        corr_values = corr.where(~np.eye(corr.shape[0], dtype=bool)).stack()
        if not corr_values.empty and corr_values.max() >= 0.80:
            recs.append("Strongly correlated numeric features found. Consider dimensionality reduction or feature selection.")

    high_card_cols = [c for c in categorical_cols if df[c].nunique(dropna=True) > 50]
    if high_card_cols:
        recs.append(f"High-cardinality categories detected in: {', '.join(high_card_cols[:3])}. Group rare values.")

    if datetime_cols and numeric_cols:
        recs.append("Date and numeric columns are available. Add rolling averages and period-over-period trend analysis.")

    if not recs:
        recs.append("Data quality is good. Next step: define domain KPIs and build predictive models.")

    return recs


def render_recommendations(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> None:
    """Render recommendation list at the end of dashboard analysis."""
    st.subheader("Recommendations")
    for item in generate_recommendations(df, numeric_cols, categorical_cols, datetime_cols):
        st.write(f"- {item}")


def render_missing_plot(df: pd.DataFrame) -> None:
    """Visualize missing values by column."""
    miss = df.isna().sum().sort_values(ascending=False)
    miss = miss[miss > 0]

    if miss.empty:
        st.info("No missing values detected in the filtered data.")
        return

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(x=miss.index, y=miss.values, palette="rocket", ax=ax)
    ax.set_title("Missing Values by Column")
    ax.set_xlabel("Column")
    ax.set_ylabel("Missing Count")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    st.pyplot(fig)


def render_numeric_distribution(df: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Histogram for a selected numeric column."""
    if not numeric_cols:
        st.info("No numeric columns available for distribution analysis.")
        return

    default_index = numeric_cols.index("runs") if "runs" in numeric_cols else 0
    selected_col = st.selectbox("Select numeric column for distribution", options=numeric_cols, index=default_index)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(df[selected_col].dropna(), kde=True, color="#22d3ee", ax=ax)
    ax.set_title(f"Distribution: {selected_col}")
    ax.set_xlabel(selected_col)
    ax.set_ylabel("Count")
    plt.tight_layout()
    st.pyplot(fig)


def render_categorical_plot(df: pd.DataFrame, categorical_cols: list[str]) -> None:
    """Bar chart for top values of a selected categorical column."""
    if not categorical_cols:
        st.info("No categorical columns available for category analysis.")
        return

    default_index = categorical_cols.index("team") if "team" in categorical_cols else 0
    selected_col = st.selectbox("Select categorical column for frequency", options=categorical_cols, index=default_index)
    top_counts = df[selected_col].astype(str).value_counts(dropna=True).head(12)

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(x=top_counts.index, y=top_counts.values, palette="mako", ax=ax)
    ax.set_title(f"Top Categories: {selected_col}")
    ax.set_xlabel(selected_col)
    ax.set_ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    st.pyplot(fig)


def render_correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Correlation heatmap for numeric features."""
    if len(numeric_cols) < 2:
        st.info("Need at least two numeric columns to compute correlations.")
        return

    corr = df[numeric_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(corr, cmap="mako", annot=True, fmt=".2f", linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    st.pyplot(fig)


def render_scatter(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str]) -> None:
    """Flexible scatter plot from detected numeric columns."""
    if len(numeric_cols) < 2:
        st.info("Need at least two numeric columns for scatter analysis.")
        return

    c1, c2, c3 = st.columns(3)
    x_col = c1.selectbox("X axis", options=numeric_cols, index=0)
    y_col = c2.selectbox("Y axis", options=numeric_cols, index=1)
    hue_options = ["None"] + categorical_cols
    hue_col = c3.selectbox("Color by", options=hue_options, index=0)

    fig, ax = plt.subplots(figsize=(8, 5))
    if hue_col == "None":
        sns.scatterplot(data=df, x=x_col, y=y_col, color="#38bdf8", alpha=0.75, ax=ax)
    else:
        sns.scatterplot(data=df, x=x_col, y=y_col, hue=hue_col, alpha=0.75, ax=ax)
    ax.set_title(f"Scatter: {x_col} vs {y_col}")
    plt.tight_layout()
    st.pyplot(fig)


def render_time_trend(df: pd.DataFrame, datetime_cols: list[str], numeric_cols: list[str]) -> None:
    """Trend line when datetime data is available."""
    if not datetime_cols or not numeric_cols:
        st.info("Datetime + numeric columns required for trend analysis.")
        return

    dcol = st.selectbox("Date column", options=datetime_cols)
    vcol = st.selectbox("Numeric metric", options=numeric_cols)

    temp = df[[dcol, vcol]].copy()
    temp[dcol] = pd.to_datetime(temp[dcol], errors="coerce")
    temp = temp.dropna(subset=[dcol, vcol]).sort_values(dcol)

    if temp.empty:
        st.info("No valid rows available for time trend chart.")
        return

    trend = temp.groupby(pd.Grouper(key=dcol, freq="M"), as_index=False)[vcol].mean()

    fig, ax = plt.subplots(figsize=(9, 4))
    sns.lineplot(data=trend, x=dcol, y=vcol, marker="o", color="#22d3ee", ax=ax)
    ax.set_title(f"Time Trend: Average {vcol} by Month")
    ax.set_xlabel(dcol)
    ax.set_ylabel(f"Average {vcol}")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    st.pyplot(fig)


def main() -> None:
    """Render adaptive analytics dashboard for any tabular CSV domain."""
    sns.set_theme(style="darkgrid")

    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-orb"></div>
          <div class="hero-title">Universal CSV Analytics Dashboard</div>
          <p class="hero-subtitle">Upload any domain data (sports, food, market, product, company, crops) and get instant analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.sidebar.header("Data Source")
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

    try:
        if uploaded_file is not None:
            raw_df = load_uploaded_data(uploaded_file)
            source_name = uploaded_file.name
        else:
            raw_df = load_default_data()
            source_name = "Default sample dataset"
    except Exception as exc:
        st.error(f"Unable to load CSV file: {exc}")
        return

    if raw_df.empty:
        st.error("The uploaded file is empty. Please upload a valid CSV with at least one row.")
        return

    df = preprocess_dataframe(raw_df)
    numeric_cols, categorical_cols, datetime_cols, typed_df = infer_column_groups(df)
    df = typed_df

    st.caption(f"Data source: {source_name}")

    filtered_df = apply_filters(df, categorical_cols)
    if filtered_df.empty:
        st.warning("No rows remain after applying filters. Adjust selections in the sidebar.")
        return

    st.markdown('<div class="section-fade">', unsafe_allow_html=True)
    render_overview(filtered_df)
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Filtered Data")
    st.dataframe(filtered_df, use_container_width=True)

    if has_cricket_schema(filtered_df):
        render_cricket_smart_view(filtered_df)

    render_auto_insights(filtered_df, numeric_cols, categorical_cols)

    left, right = st.columns(2)
    with left:
        st.subheader("Numeric Distribution")
        render_numeric_distribution(filtered_df, numeric_cols)
    with right:
        st.subheader("Category Frequencies")
        render_categorical_plot(filtered_df, categorical_cols)

    left2, right2 = st.columns(2)
    with left2:
        st.subheader("Correlation Analysis")
        render_correlation_heatmap(filtered_df, numeric_cols)
    with right2:
        st.subheader("Scatter Explorer")
        render_scatter(filtered_df, numeric_cols, categorical_cols)

    st.subheader("Missing Data Quality")
    render_missing_plot(filtered_df)

    st.subheader("Time Trend (if date columns exist)")
    render_time_trend(filtered_df, datetime_cols, numeric_cols)

    render_recommendations(filtered_df, numeric_cols, categorical_cols, datetime_cols)


if __name__ == "__main__":
    main()
