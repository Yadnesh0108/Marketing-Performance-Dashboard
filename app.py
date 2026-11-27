from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

DATA_PATH = Path("data/processed/marketing_campaign_cleaned.csv")

DIMENSION_LABELS = {
    "Company": "Company",
    "Campaign_Type": "Campaign Type",
    "Channel_Used": "Channel",
    "Target_Audience": "Target Audience",
    "Customer_Segment": "Customer Segment",
    "Location": "Location",
    "Language": "Language",
    "Duration": "Duration",
}

FILTER_COLS = [col for col in DIMENSION_LABELS if col != "Duration"]

METRICS = {
    "Avg ROI": {"fmt": ".2f", "suffix": "x", "prefix": ""},
    "CTR (%)": {"fmt": ".2f", "suffix": "%", "prefix": ""},
    "Conversion Rate (%)": {"fmt": ".2f", "suffix": "%", "prefix": ""},
    "Avg Engagement": {"fmt": ".2f", "suffix": "", "prefix": ""},
    "Avg Spend": {"fmt": ",.0f", "suffix": "", "prefix": "$"},
}

TREND_METRICS = ["Avg ROI", "CTR (%)", "Conversion Rate (%)", "Avg Engagement"]
COMPARE_METRICS = list(METRICS.keys())

ACCENT_BLUE = "#2563EB"
MUTED_SLATE = "#94A3B8"


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    if not pd.api.types.is_numeric_dtype(df["Acquisition_Cost"]):
        df["Acquisition_Cost"] = (
            df["Acquisition_Cost"]
            .astype(str)
            .str.replace(r"[$,]", "", regex=True)
            .astype(float)
        )
    return df


def reset_filters() -> None:
    for key in list(st.session_state.keys()):
        if key.startswith("filter_"):
            del st.session_state[key]


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    header_col, btn_col = st.sidebar.columns([2, 1], vertical_alignment="center")
    header_col.subheader("Filters")
    btn_col.button("Reset", on_click=reset_filters, width="stretch")

    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    date_range = st.sidebar.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        key="filter_date_range",
    )

    mask = pd.Series(True, index=df.index)
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_date, end_date = date_range
        mask &= (df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)

    for col in FILTER_COLS:
        options = sorted(df[col].dropna().unique().tolist())
        selected = st.sidebar.multiselect(DIMENSION_LABELS[col], options, placeholder="All", key=f"filter_{col}")
        if selected:
            mask &= df[col].isin(selected)

    return df.loc[mask]


def format_compact(value: float, prefix: str = "") -> str:
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= threshold:
            return f"{prefix}{value / threshold:.2f}{suffix}"
    return f"{prefix}{value:,.0f}"


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    impressions = float(df["Impressions"].sum())
    clicks = float(df["Clicks"].sum())
    return {
        "campaigns": float(len(df)),
        "spend": float(df["Acquisition_Cost"].sum()),
        "impressions": impressions,
        "clicks": clicks,
        "ctr": (clicks / impressions * 100.0) if impressions > 0 else 0.0,
        "conv": float(df["Conversion_Rate"].mean() * 100.0),
        "roi": float(df["ROI"].mean()),
        "engagement": float(df["Engagement_Score"].mean()),
    }


def summarize_by(df: pd.DataFrame, group_cols: str | list[str]) -> pd.DataFrame:
    grouped = (
        df.groupby(group_cols, observed=True)
        .agg(
            Campaigns=("Campaign_ID", "count"),
            Total_Spend=("Acquisition_Cost", "sum"),
            Avg_Spend=("Acquisition_Cost", "mean"),
            Impressions=("Impressions", "sum"),
            Clicks=("Clicks", "sum"),
            Conv_Rate=("Conversion_Rate", "mean"),
            Avg_ROI=("ROI", "mean"),
            Avg_Engagement=("Engagement_Score", "mean"),
        )
        .reset_index()
    )
    grouped["CTR (%)"] = (
        grouped["Clicks"].div(grouped["Impressions"].where(grouped["Impressions"] > 0)).fillna(0.0)
        * 100.0
    )
    grouped["Conversion Rate (%)"] = grouped["Conv_Rate"] * 100.0
    return grouped.rename(
        columns={
            "Total_Spend": "Total Spend",
            "Avg_Spend": "Avg Spend",
            "Avg_ROI": "Avg ROI",
            "Avg_Engagement": "Avg Engagement",
        }
    ).drop(columns=["Conv_Rate"])


def format_metric_value(val: float, metric: str) -> str:
    spec = METRICS[metric]
    return f"{spec['prefix']}{val:{spec['fmt']}}{spec['suffix']}"


def render_kpis(filtered: pd.DataFrame, baseline: dict[str, float], is_filtered: bool) -> None:
    kpis = compute_kpis(filtered)

    def delta_str(key: str, unit: str) -> str | None:
        if not is_filtered:
            return None
        diff = kpis[key] - baseline[key]
        return f"{diff:+.2f}{unit} vs all"

    row1 = st.columns(4)
    row1[0].metric(
        "Campaigns",
        f"{int(kpis['campaigns']):,}",
        delta=f"{kpis['campaigns'] / baseline['campaigns'] * 100:.1f}% of total" if is_filtered else None,
        delta_color="off",
        border=True,
    )
    row1[1].metric(
        "Total Spend",
        format_compact(kpis["spend"], "$"),
        help=f"${kpis['spend']:,.2f}",
        border=True,
    )
    row1[2].metric(
        "Impressions",
        format_compact(kpis["impressions"]),
        help=f"{int(kpis['impressions']):,}",
        border=True,
    )
    row1[3].metric(
        "Clicks",
        format_compact(kpis["clicks"]),
        help=f"{int(kpis['clicks']):,}",
        border=True,
    )

    row2 = st.columns(4)
    row2[0].metric("CTR", f"{kpis['ctr']:.2f}%", delta=delta_str("ctr", "%"), border=True)
    row2[1].metric("Avg Conversion Rate", f"{kpis['conv']:.2f}%", delta=delta_str("conv", "%"), border=True)
    row2[2].metric("Avg ROI", f"{kpis['roi']:.2f}x", delta=delta_str("roi", "x"), border=True)
    row2[3].metric("Avg Engagement", f"{kpis['engagement']:.2f} / 10", delta=delta_str("engagement", ""), border=True)


def render_bar_chart(summary: pd.DataFrame, dim_col: str, metric: str, height: int = 240) -> None:
    data = summary.sort_values(metric, ascending=False).copy()
    data["_label"] = data[metric].map(lambda v: format_metric_value(v, metric))
    data["_is_top"] = data[metric] == data[metric].max()
    max_val = float(data[metric].max()) if not data.empty else 1.0
    domain_max = max_val * 1.18 if max_val > 0 else 1.0

    tooltips = [
        alt.Tooltip(f"{dim_col}:N", title=DIMENSION_LABELS.get(dim_col, dim_col)),
        alt.Tooltip("Campaigns:Q", format=","),
        alt.Tooltip("Avg ROI:Q", format=".2f"),
        alt.Tooltip("CTR (%):Q", format=".2f"),
        alt.Tooltip("Conversion Rate (%):Q", format=".2f"),
        alt.Tooltip("Avg Spend:Q", format="$,.0f"),
    ]

    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=22)
        .encode(
            x=alt.X(
                f"{metric}:Q",
                title=metric,
                scale=alt.Scale(domain=[0, domain_max]),
                axis=alt.Axis(format=METRICS[metric]["fmt"], grid=True, tickCount=4),
            ),
            y=alt.Y(f"{dim_col}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
            color=alt.condition(alt.datum._is_top, alt.value(ACCENT_BLUE), alt.value(MUTED_SLATE)),
            tooltip=tooltips,
        )
    )

    labels = (
        alt.Chart(data)
        .mark_text(align="left", baseline="middle", dx=6, fontSize=12)
        .encode(
            x=alt.X(f"{metric}:Q"),
            y=alt.Y(f"{dim_col}:N", sort="-x"),
            text="_label:N",
        )
    )

    chart = (bars + labels).properties(height=height).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")


def render_monthly_trend(df: pd.DataFrame, metric: str) -> None:
    cols = ["Campaign_ID", "Acquisition_Cost", "Impressions", "Clicks", "Conversion_Rate", "ROI", "Engagement_Score"]
    monthly = df[cols].assign(Month=df["Date"].dt.to_period("M").dt.to_timestamp())
    monthly = summarize_by(monthly, "Month").sort_values("Month")
    overall_mean = float(monthly[metric].mean())

    y_min = float(monthly[metric].min())
    y_max = float(monthly[metric].max())
    pad = max((y_max - y_min) * 0.25, 0.01)

    base = alt.Chart(monthly).encode(
        x=alt.X("Month:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0)),
        tooltip=[
            alt.Tooltip("Month:T", title="Month", format="%b %Y"),
            alt.Tooltip("Campaigns:Q", format=","),
            alt.Tooltip("Avg ROI:Q", format=".2f"),
            alt.Tooltip("CTR (%):Q", format=".2f"),
            alt.Tooltip("Conversion Rate (%):Q", format=".2f"),
            alt.Tooltip("Avg Engagement:Q", format=".2f"),
            alt.Tooltip("Total Spend:Q", format="$,.0f"),
        ],
    )

    line = base.mark_line(color=ACCENT_BLUE, strokeWidth=2.5).encode(
        y=alt.Y(
            f"{metric}:Q",
            title=metric,
            scale=alt.Scale(domain=[y_min - pad, y_max + pad]),
            axis=alt.Axis(format=METRICS[metric]["fmt"]),
        )
    )
    points = base.mark_circle(color=ACCENT_BLUE, size=65).encode(y=f"{metric}:Q")
    mean_rule = (
        alt.Chart(pd.DataFrame({"mean": [overall_mean]}))
        .mark_rule(strokeDash=[4, 4], color=MUTED_SLATE, strokeWidth=1.5)
        .encode(y="mean:Q")
    )

    chart = (mean_rule + line + points).properties(height=300).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")


def render_heatmap(df: pd.DataFrame, row_col: str, col_col: str, metric: str) -> None:
    grouped = summarize_by(df, [row_col, col_col])
    grouped["_label"] = grouped[metric].map(lambda v: format_metric_value(v, metric))
    midpoint = (float(grouped[metric].min()) + float(grouped[metric].max())) / 2.0

    base = alt.Chart(grouped).encode(
        x=alt.X(f"{col_col}:N", title=DIMENSION_LABELS.get(col_col, col_col), axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{row_col}:N", title=DIMENSION_LABELS.get(row_col, row_col)),
        tooltip=[
            alt.Tooltip(f"{row_col}:N", title=DIMENSION_LABELS.get(row_col, row_col)),
            alt.Tooltip(f"{col_col}:N", title=DIMENSION_LABELS.get(col_col, col_col)),
            alt.Tooltip("Campaigns:Q", format=","),
            alt.Tooltip(f"{metric}:Q", format=METRICS[metric]["fmt"]),
        ],
    )

    rect = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color(
            f"{metric}:Q",
            title=metric,
            scale=alt.Scale(range=["#EFF6FF", "#93C5FD", "#1D4ED8"]),
        )
    )
    text = base.mark_text(fontSize=12, fontWeight=500).encode(
        text="_label:N",
        color=alt.condition(
            alt.datum[metric] > midpoint,
            alt.value("#FFFFFF"),
            alt.value("#0F172A"),
        ),
    )

    height = max(220, grouped[row_col].nunique() * 44)
    chart = (rect + text).properties(height=height).configure_view(strokeWidth=0)
    st.altair_chart(chart, width="stretch")


def summary_table_config(dim_label: str) -> dict:
    return {
        dim_label: st.column_config.TextColumn(dim_label),
        "Campaigns": st.column_config.NumberColumn(format="%,d"),
        "Total Spend": st.column_config.NumberColumn(format="$%,.0f"),
        "Avg Spend": st.column_config.NumberColumn(format="$%,.0f"),
        "Impressions": st.column_config.NumberColumn(format="%,d"),
        "Clicks": st.column_config.NumberColumn(format="%,d"),
        "CTR (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "Conversion Rate (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "Avg ROI": st.column_config.NumberColumn(format="%.2fx"),
        "Avg Engagement": st.column_config.NumberColumn(format="%.2f"),
    }


def render_spend_tiers(df: pd.DataFrame) -> None:
    if df["Acquisition_Cost"].nunique() < 4:
        st.info("Not enough spend variation in the active slice to group into spend tiers.")
        return

    cols = ["Campaign_ID", "Acquisition_Cost", "Impressions", "Clicks", "Conversion_Rate", "ROI", "Engagement_Score"]
    binned = df[cols].copy()
    binned["Spend Tier"] = pd.qcut(binned["Acquisition_Cost"], q=4, duplicates="drop")
    tier_order = [
        f"${iv.left / 1000:.1f}k–${iv.right / 1000:.1f}k"
        for iv in binned["Spend Tier"].cat.categories
    ]
    binned["Spend Tier"] = binned["Spend Tier"].cat.rename_categories(tier_order)

    summary = summarize_by(binned, "Spend Tier")
    summary["Spend Tier"] = pd.Categorical(summary["Spend Tier"], categories=tier_order, ordered=True)
    summary = summary.sort_values("Spend Tier")
    summary["Cost / Click"] = summary["Total Spend"].div(summary["Clicks"].where(summary["Clicks"] > 0)).fillna(0.0)

    st.dataframe(
        summary[["Spend Tier", "Campaigns", "Avg Spend", "Cost / Click", "CTR (%)", "Conversion Rate (%)", "Avg ROI"]],
        hide_index=True,
        column_config={
            **summary_table_config("Spend Tier"),
            "Cost / Click": st.column_config.NumberColumn(format="$%.2f"),
        },
    )


def render_comparison_tab(
    df: pd.DataFrame, left_col: str, right_col: str, metrics: list[str], key: str
) -> None:
    metric = st.segmented_control("Metric", metrics, default="Avg ROI", required=True, key=key)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader(f"By {DIMENSION_LABELS[left_col]}")
        render_bar_chart(summarize_by(df, left_col), left_col, metric, height=245)
    with c2:
        st.subheader(f"By {DIMENSION_LABELS[right_col]}")
        render_bar_chart(summarize_by(df, right_col), right_col, metric, height=245)

    st.subheader(f"{DIMENSION_LABELS[left_col]} × {DIMENSION_LABELS[right_col]} ({metric})")
    render_heatmap(df, left_col, right_col, metric)


def main() -> None:
    st.set_page_config(page_title="Marketing Performance", layout="wide")

    df = load_data()
    baseline = compute_kpis(df)
    filtered = apply_sidebar_filters(df)
    is_filtered = len(filtered) < len(df)

    st.title("Marketing Performance")

    if filtered.empty:
        st.warning("No campaigns match the active filters.")
        st.stop()

    st.caption(
        f"{len(filtered):,} of {len(df):,} campaigns · "
        f"{filtered['Date'].min():%b %d, %Y} – {filtered['Date'].max():%b %d, %Y}"
    )

    render_kpis(filtered, baseline, is_filtered)

    tab_overview, tab_channels, tab_audience, tab_geo, tab_data = st.tabs(
        ["Overview", "Channels & Campaigns", "Audience & Segments", "Geography & Cost", "Data Explorer"]
    )

    with tab_overview:
        trend_metric = st.segmented_control(
            "Monthly Metric",
            TREND_METRICS,
            default="Avg ROI",
            required=True,
            key="overview_trend_metric",
        )
        render_monthly_trend(filtered, trend_metric)

        st.subheader("Channel Summary")
        channel_summary = summarize_by(filtered, "Channel_Used").rename(columns={"Channel_Used": "Channel"})
        channel_summary = channel_summary.sort_values("Avg ROI", ascending=False)
        st.dataframe(channel_summary, hide_index=True, column_config=summary_table_config("Channel"))

    with tab_channels:
        render_comparison_tab(filtered, "Channel_Used", "Campaign_Type", COMPARE_METRICS, "channel_metric")

    with tab_audience:
        render_comparison_tab(filtered, "Customer_Segment", "Target_Audience", TREND_METRICS, "audience_metric")

    with tab_geo:
        geo_metric = st.segmented_control(
            "Metric",
            COMPARE_METRICS,
            default="Avg ROI",
            required=True,
            key="geo_metric",
        )
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("By Location")
            render_bar_chart(summarize_by(filtered, "Location"), "Location", geo_metric, height=240)
        with c2:
            st.subheader("Average Acquisition Cost by Channel")
            render_bar_chart(summarize_by(filtered, "Channel_Used"), "Channel_Used", "Avg Spend", height=240)

        st.subheader("Performance by Spend Tier")
        render_spend_tiers(filtered)

    with tab_data:
        dim_choice = st.selectbox(
            "Aggregate By",
            list(DIMENSION_LABELS.keys()),
            format_func=lambda k: DIMENSION_LABELS[k],
        )
        dim_label = DIMENSION_LABELS[dim_choice]
        dim_summary = summarize_by(filtered, dim_choice).rename(columns={dim_choice: dim_label})
        dim_summary = dim_summary.sort_values("Avg ROI", ascending=False)
        st.dataframe(dim_summary, hide_index=True, column_config=summary_table_config(dim_label))

        st.subheader("Campaign Records (First 200 Rows)")
        st.dataframe(
            filtered.head(200),
            hide_index=True,
            column_config={
                "Campaign_ID": st.column_config.NumberColumn("ID", format="%d"),
                "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                "Conversion_Rate": st.column_config.NumberColumn("Conversion Rate", format="percent"),
                "Acquisition_Cost": st.column_config.NumberColumn("Acquisition Cost", format="$%,.2f"),
                "ROI": st.column_config.NumberColumn("ROI", format="%.2fx"),
                "Clicks": st.column_config.NumberColumn(format="%,d"),
                "Impressions": st.column_config.NumberColumn(format="%,d"),
                "Engagement_Score": st.column_config.NumberColumn("Engagement", format="%d"),
            },
        )


if __name__ == "__main__":
    main()
