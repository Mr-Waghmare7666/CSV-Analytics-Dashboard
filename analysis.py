"""Generic CSV analysis script with automatic summaries and visualizations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "ipl_sample_data.csv"
OUTPUT_DIR = Path(__file__).parent / "outputs"


sns.set_theme(style="darkgrid", context="talk")


def parse_args() -> argparse.Namespace:
    """Parse optional CSV input path from command line."""
    parser = argparse.ArgumentParser(description="Run automatic analysis for any CSV dataset.")
    parser.add_argument(
        "--csv",
        type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path to the CSV file to analyze.",
    )
    return parser.parse_args()


def deduplicate_column_names(columns: list[str]) -> list[str]:
    """Create unique names when CSV contains duplicate column headers."""
    seen: dict[str, int] = {}
    output: list[str] = []

    for col in columns:
        base = col.strip() if isinstance(col, str) else str(col)
        if base == "":
            base = "unnamed"
        if base not in seen:
            seen[base] = 0
            output.append(base)
        else:
            seen[base] += 1
            output.append(f"{base}_{seen[base]}")

    return output


def load_and_prepare_data(csv_path: Path) -> pd.DataFrame:
    """Load dataset and apply minimal cross-domain cleanup."""
    df = pd.read_csv(csv_path)
    df.columns = deduplicate_column_names([str(c) for c in df.columns])

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    return df


def infer_column_groups(df: pd.DataFrame) -> tuple[list[str], list[str], list[str], pd.DataFrame]:
    """Infer numeric, categorical, and datetime columns, returning normalized data."""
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


def print_summary(df: pd.DataFrame, numeric_cols: list[str], categorical_cols: list[str], datetime_cols: list[str]) -> None:
    """Print general-purpose summary tables for any dataset."""
    print("\n=== DATASET OVERVIEW ===")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {df.shape[1]:,}")
    print(f"Missing values: {int(df.isna().sum().sum()):,}")
    print(f"Duplicate rows: {int(df.duplicated().sum()):,}")

    print("\n=== COLUMN TYPE INFERENCE ===")
    print(f"Numeric columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    print(f"Datetime columns ({len(datetime_cols)}): {datetime_cols}")

    if numeric_cols:
        print("\n=== NUMERIC SUMMARY ===")
        print(df[numeric_cols].describe().round(2).to_string())

    if categorical_cols:
        print("\n=== TOP CATEGORIES (first 3 categorical columns) ===")
        for col in categorical_cols[:3]:
            print(f"\nColumn: {col}")
            print(df[col].astype(str).value_counts(dropna=True).head(10).to_string())


def generate_recommendations(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> list[str]:
    """Create actionable recommendations based on data quality and structure."""
    recs: list[str] = []

    total_cells = df.shape[0] * df.shape[1]
    missing_ratio = float(df.isna().sum().sum() / total_cells) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum())

    if missing_ratio > 0.10:
        recs.append(
            "High missing data detected. Apply imputation rules (mean/median for numeric, mode for categorical) before modeling."
        )
    elif missing_ratio > 0:
        recs.append("Small amount of missing data detected. Clean or impute null values for more stable insights.")

    if duplicate_rows > 0:
        recs.append(f"Found {duplicate_rows} duplicate rows. Remove duplicates to avoid biased aggregates.")

    if len(numeric_cols) >= 2:
        corr = df[numeric_cols].corr(numeric_only=True).abs()
        corr_values = corr.where(~(corr == 1.0)).stack()
        if not corr_values.empty and corr_values.max() >= 0.80:
            recs.append(
                "Strong correlation exists between numeric features. Consider feature selection to reduce redundancy."
            )
        else:
            recs.append("Numeric features have moderate/low correlation. Multi-factor analysis may reveal deeper patterns.")

    high_card_cols = [c for c in categorical_cols if df[c].nunique(dropna=True) > 50]
    if high_card_cols:
        recs.append(
            f"High-cardinality columns found ({', '.join(high_card_cols[:3])}). Group rare categories for clearer visualizations."
        )

    if datetime_cols and numeric_cols:
        recs.append(
            "Datetime and numeric fields are available. Add rolling trends and seasonality checks for forecasting insights."
        )

    if not recs:
        recs.append("Dataset looks clean and analysis-ready. Proceed with domain-specific KPI design and predictive modeling.")

    return recs


def print_and_save_recommendations(recommendations: list[str]) -> None:
    """Print recommendations to console and persist them for reporting."""
    print("\n=== RECOMMENDATIONS ===")
    for idx, item in enumerate(recommendations, start=1):
        print(f"{idx}. {item}")

    OUTPUT_DIR.mkdir(exist_ok=True)
    rec_path = OUTPUT_DIR / "recommendations.txt"
    with rec_path.open("w", encoding="utf-8") as rec_file:
        rec_file.write("Recommendations\n")
        rec_file.write("===============\n")
        for idx, item in enumerate(recommendations, start=1):
            rec_file.write(f"{idx}. {item}\n")


def save_visualizations(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    datetime_cols: list[str],
) -> None:
    """Create common visualizations that fit many domains."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1) Missing values chart.
    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if not missing.empty:
        plt.figure(figsize=(11, 5))
        sns.barplot(x=missing.index, y=missing.values, palette="rocket")
        plt.title("Missing Values by Column")
        plt.xlabel("Column")
        plt.ylabel("Missing Count")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "missing_values_bar.png", dpi=150)
        plt.close()

    # 2) Correlation heatmap.
    if len(numeric_cols) >= 2:
        plt.figure(figsize=(8, 6))
        corr = df[numeric_cols].corr(numeric_only=True)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="mako", linewidths=0.4)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=150)
        plt.close()

    # 3) Top categories chart.
    if categorical_cols:
        col = categorical_cols[0]
        top_counts = df[col].astype(str).value_counts(dropna=True).head(12)
        plt.figure(figsize=(11, 5))
        sns.barplot(x=top_counts.index, y=top_counts.values, palette="viridis")
        plt.title(f"Top Categories: {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "top_categories_bar.png", dpi=150)
        plt.close()

    # 4) Numeric distribution chart.
    if numeric_cols:
        col = numeric_cols[0]
        plt.figure(figsize=(10, 5))
        sns.histplot(df[col].dropna(), kde=True, color="#22d3ee")
        plt.title(f"Distribution: {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "numeric_distribution_hist.png", dpi=150)
        plt.close()

    # 5) Time trend chart when date is available.
    if datetime_cols and numeric_cols:
        dcol = datetime_cols[0]
        vcol = numeric_cols[0]
        trend = df[[dcol, vcol]].dropna().sort_values(dcol)
        if not trend.empty:
            trend = trend.groupby(pd.Grouper(key=dcol, freq="M"), as_index=False)[vcol].mean()
            plt.figure(figsize=(10, 5))
            sns.lineplot(data=trend, x=dcol, y=vcol, marker="o", color="#38bdf8")
            plt.title(f"Time Trend: Average {vcol}")
            plt.xlabel(dcol)
            plt.ylabel(f"Average {vcol}")
            plt.xticks(rotation=30, ha="right")
            plt.tight_layout()
            plt.savefig(OUTPUT_DIR / "time_trend_line.png", dpi=150)
            plt.close()


def main() -> None:
    """Run complete auto-analysis pipeline for any CSV file."""
    args = parse_args()
    csv_path = Path(args.csv)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = load_and_prepare_data(csv_path)
    if df.empty:
        raise ValueError("Input CSV is empty. Provide a dataset with at least one row.")

    numeric_cols, categorical_cols, datetime_cols, prepared_df = infer_column_groups(df)
    print_summary(prepared_df, numeric_cols, categorical_cols, datetime_cols)
    save_visualizations(prepared_df, numeric_cols, categorical_cols, datetime_cols)
    recommendations = generate_recommendations(prepared_df, numeric_cols, categorical_cols, datetime_cols)
    print_and_save_recommendations(recommendations)

    print(f"\nAnalysis complete. Charts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
