import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

BASE = Path(__file__).parent
TB_FILE = BASE / "TB_Population_Merged_Audited_2016_2025.csv"
RISK_FILE = BASE / "TB_Prescriptive_Risk_Alerts_2022_2024.csv"
HH_FILE = BASE / "hh_lq_state.csv"

st.set_page_config(
    page_title="TB Early Warning | Malaysia",
    page_icon="🩷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Pink / Groovy-inspired visual system
# -----------------------------------------------------------------------------
P = {
    "wine": "#6E294A",
    "berry": "#963E68",
    "rose": "#CF5D91",
    "pink": "#E89AB8",
    "blush": "#FFF2F6",
    "pale": "#FBE3EC",
    "white": "#FFFFFF",
    "ink": "#432B39",
    "muted": "#896F7D",
    "line": "#F0D6E1",
    "green": "#3D9970",
    "amber": "#D69A32",
    "red": "#C84D68",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{ font-family: 'DM Sans', sans-serif; }}
    .stApp {{ background: {P['blush']}; color: {P['ink']}; }}
    [data-testid="stSidebar"] {{ background: linear-gradient(180deg,{P['wine']} 0%,#51203A 100%); }}
    [data-testid="stSidebar"] * {{ color: #FFF8FB !important; }}
    [data-testid="stSidebar"] [data-baseweb="select"] * {{ color: {P['ink']} !important; }}
    .block-container {{ padding-top: 1.15rem; padding-bottom: 2.2rem; max-width: 1550px; }}
    .hero {{ background: linear-gradient(112deg,{P['wine']} 0%,{P['berry']} 58%,#C65B8B 100%); border-radius: 22px; padding: 23px 27px; color: white; box-shadow: 0 9px 26px rgba(110,41,74,.16); margin-bottom: 14px; }}
    .hero h1 {{ color: white; font-size: 1.72rem; line-height: 1.2; margin: 0; font-weight: 800; letter-spacing: -.45px; }}
    .hero p {{ color: #FFE7F0; margin: 6px 0 0 0; font-size: .9rem; }}
    .hero-tag {{ display:inline-block; margin-top:10px; padding:4px 10px; border-radius:20px; background:rgba(255,255,255,.14); color:#FFEAF2; font-size:.72rem; font-weight:700; }}
    .section-title {{ color:{P['wine']}; font-weight:800; font-size:1.08rem; margin:8px 0 9px 0; }}
    .section-subtitle {{ color:{P['muted']}; font-size:.78rem; margin-top:-5px; margin-bottom:10px; }}
    .panel {{ background:white; border:1px solid {P['line']}; border-radius:16px; padding:15px 17px; box-shadow:0 4px 15px rgba(110,41,74,.045); }}
    .kpi {{ background:white; border:1px solid {P['line']}; border-radius:16px; padding:15px 17px; min-height:112px; box-shadow:0 4px 15px rgba(110,41,74,.045); }}
    .kpi-label {{ color:{P['muted']}; font-size:.72rem; font-weight:800; text-transform:uppercase; letter-spacing:.55px; }}
    .kpi-value {{ color:{P['wine']}; font-size:1.72rem; line-height:1.25; font-weight:800; margin-top:6px; }}
    .kpi-hint {{ color:#A18492; font-size:.71rem; margin-top:3px; }}
    .info-box {{ background:#FCEAF1; border:1px solid #F0C9D9; color:#713B55; padding:11px 14px; border-radius:12px; font-size:.82rem; margin:8px 0 14px 0; }}
    .warning-box {{ background:#FFF4DF; border:1px solid #F1D6A6; color:#79551D; padding:11px 14px; border-radius:12px; font-size:.82rem; margin:8px 0 14px 0; }}
    .alert-high {{ background:#FCE8ED; border:1px solid #E8B0C0; color:#7C2946; padding:14px 16px; border-radius:14px; }}
    .alert-mid {{ background:#FFF4DF; border:1px solid #F1D6A6; color:#79551D; padding:14px 16px; border-radius:14px; }}
    .alert-low {{ background:#EAF6F0; border:1px solid #BBDDCB; color:#285D43; padding:14px 16px; border-radius:14px; }}
    .flow-step {{ background:#FFFFFF; border:1px solid {P['line']}; border-radius:13px; padding:12px 9px; text-align:center; min-height:88px; }}
    .flow-step b {{ color:{P['wine']}; font-size:.82rem; display:block; }}
    .flow-step span {{ color:{P['muted']}; font-size:.69rem; }}
    .pill {{ display:inline-block; background:#F9E0EA; color:{P['wine']}; border-radius:20px; padding:4px 9px; font-size:.7rem; font-weight:700; }}
    div[data-testid="stMetric"] {{ background:white; border:1px solid {P['line']}; border-radius:14px; padding:11px 14px; }}
    .stTabs [data-baseweb="tab-list"] {{ gap:7px; }}
    .stTabs [data-baseweb="tab"] {{ background:#F9E2EB; border-radius:10px 10px 0 0; padding:8px 14px; color:{P['wine']}; }}
    .stTabs [aria-selected="true"] {{ background:{P['wine']} !important; color:white !important; }}
    div.stButton > button {{ background:{P['berry']}; color:white; border:0; border-radius:10px; font-weight:700; }}
    div.stButton > button:hover {{ background:{P['wine']}; color:white; }}
    footer {{visibility:hidden;}}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data

def load_data():
    tb = pd.read_csv(TB_FILE)
    risk = pd.read_csv(RISK_FILE)
    hh = pd.read_csv(HH_FILE)

    tb["Year"] = pd.to_numeric(tb["Year"], errors="coerce")
    for col in [
        "TB_incidence_per_100k",
        "TB_new_cases",
        "Population_thousand",
        "Population_density_persons_per_km2",
    ]:
        if col in tb.columns:
            tb[col] = pd.to_numeric(tb[col], errors="coerce")

    risk["Year"] = pd.to_numeric(risk["Year"], errors="coerce")
    for col in ["Risk_Probability", "Risk_Probability_Percent", "TB_incidence_per_100k"]:
        risk[col] = pd.to_numeric(risk[col], errors="coerce")
    for col in ["Actual_Risk", "Predicted_Risk"]:
        risk[col] = pd.to_numeric(risk[col], errors="coerce").fillna(0).astype(int)

    hh["year"] = pd.to_datetime(hh["date"], errors="coerce").dt.year
    hh["households"] = pd.to_numeric(hh["households"], errors="coerce")
    hh["living_quarters"] = pd.to_numeric(hh["living_quarters"], errors="coerce")

    pop = tb[["State", "Year", "Population_thousand"]].drop_duplicates()
    pop = pop.rename(columns={"State": "state", "Year": "year"})
    hh2 = hh.merge(pop, on=["state", "year"], how="inner")
    hh2["Average_Household_Size"] = (hh2["Population_thousand"] * 1000) / hh2["households"]
    hh2["Living_Quarters_per_Household"] = hh2["living_quarters"] / hh2["households"]

    tb = tb.merge(
        hh2[["state", "year", "Average_Household_Size", "Living_Quarters_per_Household"]],
        left_on=["State", "Year"],
        right_on=["state", "year"],
        how="left",
    )
    tb = tb.drop(columns=[c for c in ["state", "year"] if c in tb.columns])
    return tb, risk, hh2


try:
    tb, risk, hh_joined = load_data()
except Exception as exc:
    st.error(f"Unable to load the included project datasets: {exc}")
    st.stop()

# -----------------------------------------------------------------------------
# Sidebar: functional filters
# -----------------------------------------------------------------------------
st.sidebar.markdown("## 🩷 TB INTELLIGENCE")
st.sidebar.caption("MALAYSIA · SDG 3 · BIT34503")
page = st.sidebar.radio(
    "DASHBOARD NAVIGATION",
    ["Executive Overview", "Historical & Diagnostic", "Predictive & Prescriptive", "Methodology & Poster"],
)
st.sidebar.markdown("---")
all_states = sorted(tb["State"].dropna().unique().tolist())
selected_states = st.sidebar.multiselect("Geographical filter · State", all_states, default=all_states)
min_year = int(tb["Year"].min())
max_year = int(tb["Year"].max())
year_range = st.sidebar.slider("Time filter · Year range", min_year, max_year, (min_year, max_year), 1)
alert_sensitivity = st.sidebar.slider(
    "Alert sensitivity · probability threshold (%)",
    min_value=50,
    max_value=95,
    value=75,
    step=5,
    help="Display-only threshold for highlighting higher model probabilities. It does not retrain or change the model.",
)
st.sidebar.markdown("---")
st.sidebar.caption("Risk predictions are retrospective held-out test results for 2022–2024. They are not live forecasts.")

filtered = tb[
    tb["State"].isin(selected_states)
    & tb["Year"].between(year_range[0], year_range[1])
].copy()
risk_year_start = max(2022, year_range[0])
risk_year_end = min(2024, year_range[1])
if risk_year_start <= risk_year_end:
    risk_filtered = risk[
        risk["State"].isin(selected_states)
        & risk["Year"].between(risk_year_start, risk_year_end)
    ].copy()
else:
    risk_filtered = risk.iloc[0:0].copy()

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🩷 TB EARLY WARNING &amp; PREDICTIVE ANALYTICS SYSTEM — MALAYSIA</h1>
      <p>Historical surveillance · Population context · Predictive risk assessment · Public-health decision support</p>
      <span class="hero-tag">SDG 3 · GOOD HEALTH AND WELL-BEING</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="info-box"><b>Data coverage:</b> 143 state-year records across 15 geographical units (2016–2025). Coverage is unbalanced: 14 units for 2016–2022 and 15 for 2023–2025. W.P. Kuala Lumpur is available from 2023 onward. Population-density values for 2016–2020 are calculated estimates using 2025 land area; 2021–2025 values use published DOSM density.</div>',
    unsafe_allow_html=True,
)

# Shared chart styling

def style_fig(fig, height=360):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=16, t=35, b=12),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="DM Sans, sans-serif", color=P["ink"], size=11),
        title_font=dict(color=P["wine"], size=15),
        legend_title_font=dict(color=P["wine"]),
    )
    fig.update_xaxes(gridcolor="#F5E7ED", zerolinecolor="#F5E7ED")
    fig.update_yaxes(gridcolor="#F5E7ED", zerolinecolor="#F5E7ED")
    return fig


def panel_title(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def kpi(col, label, value, hint):
    with col:
        st.markdown(
            f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-hint">{hint}</div></div>',
            unsafe_allow_html=True,
        )


# -----------------------------------------------------------------------------
# PAGE 1: Executive overview
# -----------------------------------------------------------------------------
if page == "Executive Overview":
    panel_title("Executive KPI summary", "A national overview of the selected geography and historical period.")
    latest_year = int(filtered["Year"].max()) if not filtered.empty else max_year
    latest = filtered[filtered["Year"] == latest_year] if not filtered.empty else filtered
    mean_incidence = filtered["TB_incidence_per_100k"].mean() if not filtered.empty else np.nan
    historical_baseline = filtered.groupby("Year")["TB_incidence_per_100k"].mean().mean() if not filtered.empty else np.nan
    latest_cases = latest["TB_new_cases"].sum(min_count=1) if not latest.empty and "TB_new_cases" in latest else np.nan
    high_share = (risk_filtered["Predicted_Risk"].eq(1).mean() * 100) if not risk_filtered.empty else np.nan
    high_share_label = f"{high_share:.1f}%" if pd.notna(high_share) else "N/A"
    case_label = f"{latest_cases:,.0f}" if pd.notna(latest_cases) else "Not supplied"

    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Active geography", f"{len(selected_states)} / 15", "Selected Malaysian states / territories")
    kpi(c2, f"Reported TB cases · {latest_year}", case_label, "Sum of supplied state case counts; blank if unavailable")
    kpi(c3, "Historical incidence baseline", f"{historical_baseline:.1f}" if pd.notna(historical_baseline) else "N/A", "Mean of annual state averages · per 100,000")
    kpi(c4, "Retrospective high-risk share", high_share_label, "Predicted high class among held-out 2022–2024 records; not real-time")

    # Longitudinal fever chart with a transparent statistical warning line
    left, right = st.columns([1.45, 1])
    with left:
        panel_title("Longitudinal TB fever chart", "Annual mean TB incidence against a project-defined statistical warning line (mean + 2 SD).")
        if not filtered.empty:
            annual = filtered.groupby("Year", as_index=False)["TB_incidence_per_100k"].mean()
            baseline = annual["TB_incidence_per_100k"].mean()
            sd = annual["TB_incidence_per_100k"].std(ddof=1)
            warning_line = baseline + 2 * sd if pd.notna(sd) else baseline
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=annual["Year"], y=annual["TB_incidence_per_100k"], mode="lines+markers", name="Observed annual mean", line=dict(color=P["rose"], width=3), marker=dict(size=8)))
            fig.add_hline(y=warning_line, line_dash="dash", line_color=P["red"], annotation_text=f"Statistical warning line: {warning_line:.1f}", annotation_position="top left")
            fig.add_hline(y=baseline, line_dash="dot", line_color=P["berry"], annotation_text=f"Historical baseline: {baseline:.1f}", annotation_position="bottom right")
            fig.update_layout(title="Malaysia · annual mean TB incidence", xaxis_title="Year", yaxis_title="Incidence per 100,000", showlegend=False)
            fig.update_xaxes(dtick=1)
            st.plotly_chart(style_fig(fig, 370), use_container_width=True)
        else:
            st.info("No records match the selected filters.")
    with right:
        panel_title("Latest-year state comparison", f"State-level incidence in {latest_year}.")
        if not latest.empty:
            ranked = latest.sort_values("TB_incidence_per_100k", ascending=True)
            fig = px.bar(ranked, x="TB_incidence_per_100k", y="State", orientation="h", text="TB_incidence_per_100k", color_discrete_sequence=[P["rose"]], labels={"TB_incidence_per_100k": "Incidence per 100,000"})
            fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
            fig.update_layout(title=f"TB incidence by state · {latest_year}", xaxis_title="Incidence per 100,000", yaxis_title="")
            st.plotly_chart(style_fig(fig, 370), use_container_width=True)
        else:
            st.info("No latest-year records.")

    st.markdown("---")
    a, b = st.columns(2)
    with a:
        panel_title("Diagnostic relationship · population density", "Explore the association between population density and TB incidence.")
        d = filtered.dropna(subset=["Population_density_persons_per_km2", "TB_incidence_per_100k"])
        if not d.empty:
            fig = px.scatter(d, x="Population_density_persons_per_km2", y="TB_incidence_per_100k", color="Year", hover_name="State", color_continuous_scale="RdPu", labels={"Population_density_persons_per_km2": "Population density (persons/km²)", "TB_incidence_per_100k": "TB incidence per 100,000"})
            st.plotly_chart(style_fig(fig, 330), use_container_width=True)
        st.caption("Density series includes calculated estimates for 2016–2020; interpret cautiously.")
    with b:
        panel_title("Diagnostic relationship · household context", "Average household size is estimated as population divided by households.")
        h = filtered.dropna(subset=["Average_Household_Size", "TB_incidence_per_100k"])
        if not h.empty:
            fig = px.scatter(h, x="Average_Household_Size", y="TB_incidence_per_100k", color="Year", hover_name="State", color_continuous_scale="RdPu", labels={"Average_Household_Size": "Estimated persons per household", "TB_incidence_per_100k": "TB incidence per 100,000"})
            st.plotly_chart(style_fig(fig, 330), use_container_width=True)
        st.caption("Exploratory only: average household size is not a direct overcrowding or shared-bedroom measure.")

    # Executive prescriptive panel
    st.markdown("---")
    panel_title("Executive diagnostic & prescriptive panel", "A concise view of the strongest current retrospective signal and its suggested response.")
    if not risk_filtered.empty:
        top_risk = risk_filtered.sort_values("Risk_Probability", ascending=False).iloc[0]
        level = str(top_risk["Risk_Level"])
        css_class = "alert-high" if "High" in level else ("alert-mid" if "Moderate" in level else "alert-low")
        st.markdown(
            f'<div class="{css_class}"><b>Highest retrospective model probability in selected states: {top_risk["State"]} · {int(top_risk["Year"])} · {top_risk["Risk_Probability_Percent"]:.2f}% ({level})</b><br>{top_risk["Recommended_Action"]}<br><small>Retrospective held-out test result, not a live or official KKM alert.</small></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("No retrospective risk records for the selected states.")

# -----------------------------------------------------------------------------
# PAGE 2: Historical and diagnostic analysis
# -----------------------------------------------------------------------------
elif page == "Historical & Diagnostic":
    panel_title("Historical TB analysis", "Descriptive and diagnostic analytics across the selected Malaysian states and years.")
    tab1, tab2, tab3, tab4 = st.tabs(["Trend & threshold", "State ranking", "Correlation heatmap", "Data explorer"])
    with tab1:
        if not filtered.empty:
            annual = filtered.groupby("Year", as_index=False)["TB_incidence_per_100k"].mean()
            baseline = annual["TB_incidence_per_100k"].mean()
            sd = annual["TB_incidence_per_100k"].std(ddof=1)
            threshold = baseline + 2 * sd if pd.notna(sd) else baseline
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=annual["Year"], y=annual["TB_incidence_per_100k"], mode="lines+markers", name="Observed", line=dict(color=P["rose"], width=3)))
            fig.add_hline(y=threshold, line_dash="dash", line_color=P["red"], annotation_text=f"Upper statistical reference: {threshold:.1f}")
            fig.add_hline(y=baseline, line_dash="dot", line_color=P["berry"], annotation_text=f"Historical mean: {baseline:.1f}")
            fig.update_layout(title="Annual TB incidence fever chart", xaxis_title="Year", yaxis_title="Mean incidence per 100,000")
            fig.update_xaxes(dtick=1)
            st.plotly_chart(style_fig(fig, 450), use_container_width=True)
            st.caption("The mean + 2 SD line is a project-defined statistical reference, not an official KKM outbreak threshold.")
        else:
            st.info("No data for selected filters.")
    with tab2:
        if not filtered.empty:
            ranking_year = st.selectbox("Ranking year", sorted(filtered["Year"].dropna().unique().tolist(), reverse=True), key="ranking_year")
            ranked = filtered[filtered["Year"] == ranking_year].sort_values("TB_incidence_per_100k", ascending=True)
            fig = px.bar(ranked, x="TB_incidence_per_100k", y="State", orientation="h", text="TB_incidence_per_100k", color="TB_incidence_per_100k", color_continuous_scale="RdPu", labels={"TB_incidence_per_100k": "Incidence per 100,000"})
            fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
            fig.update_layout(title=f"State ranking · {ranking_year}", coloraxis_showscale=False, xaxis_title="Incidence per 100,000", yaxis_title="")
            st.plotly_chart(style_fig(fig, 500), use_container_width=True)
        else:
            st.info("No data for selected filters.")
    with tab3:
        diag_cols = ["TB_incidence_per_100k", "Population_density_persons_per_km2", "Average_Household_Size", "Population_thousand"]
        diag = filtered[diag_cols].dropna()
        if len(diag) >= 3:
            corr = diag.corr(method="pearson")
            fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1, colorscale="RdPu", text=np.round(corr.values, 2), texttemplate="%{text}", colorbar_title="r"))
            fig.update_layout(title="Pearson correlation heatmap", height=430, paper_bgcolor="white", font_color=P["ink"])
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Pooled correlations are exploratory. Repeated state-year observations and state/year differences mean correlation does not establish causation.")
        else:
            st.info("Not enough complete observations for a correlation heatmap under the selected filters.")
        if len(diag) >= 3:
            st.markdown("**Correlation coefficients (selected records)**")
            st.dataframe(corr.round(3), use_container_width=True)
            st.markdown("**Regression interpretation from the Colab analysis**")
            st.write("After controlling for state and year indicators, population density (p = 0.277) and average household size (p = 0.433) were not statistically significant in the supplied exploratory regression. Neither variable should be described as an independent confirmed driver of TB incidence.")
    with tab4:
        show_cols = [c for c in ["State", "Year", "TB_new_cases", "TB_incidence_per_100k", "Population_thousand", "Population_density_persons_per_km2", "Average_Household_Size", "Density_source_method"] if c in filtered.columns]
        st.dataframe(filtered[show_cols].sort_values(["Year", "State"], ascending=[False, True]), use_container_width=True, hide_index=True)
        st.download_button("Download filtered historical data", filtered[show_cols].to_csv(index=False).encode("utf-8"), "TB_Historical_Filtered.csv", "text/csv")

# -----------------------------------------------------------------------------
# PAGE 3: Predictive and prescriptive analytics
# -----------------------------------------------------------------------------
elif page == "Predictive & Prescriptive":
    panel_title("Predictive risk assessment", "Logistic Regression retrospective held-out test predictions · 2022–2024.")
    st.markdown('<div class="warning-box"><b>Interpretation:</b> These are retrospective held-out test-set predictions, not live forecasts, current outbreak alerts or official KKM classifications. The 78.32 per 100,000 high-incidence label threshold and the Green / Amber / Red probability bands are project-defined.</div>', unsafe_allow_html=True)

    # Test-set model evaluation is shown on all 42 records, unaffected by state/year dashboard filters.
    y_true = risk["Actual_Risk"].astype(int)
    y_pred = risk["Predicted_Risk"].astype(int)
    y_prob = risk["Risk_Probability"].astype(float)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    auc = roc_auc_score(y_true, y_prob) if y_true.nunique() == 2 else np.nan
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{accuracy*100:.2f}%")
    m2.metric("Precision · high class", f"{precision:.2f}")
    m3.metric("Recall · high class", f"{recall:.2f}")
    m4.metric("F1-score · high class", f"{f1:.2f}")
    m5.metric("ROC-AUC", f"{auc:.4f}" if pd.notna(auc) else "N/A")
    st.caption("Computed from the supplied 42-record held-out prediction CSV: 33 normal and 9 high-incidence observations. Small test sample; independent validation is required before operational use.")

    # Risk filters / gauge selection
    r = risk_filtered.copy()
    if not r.empty:
        g1, g2 = st.columns([1, 1])
        with g1:
            gauge_state = st.selectbox("State for risk gauge", sorted(r["State"].unique()), key="gauge_state")
        with g2:
            years_available = sorted(r[r["State"] == gauge_state]["Year"].dropna().unique().tolist())
            gauge_year = st.selectbox("Assessment year", years_available, index=len(years_available)-1, key="gauge_year")
        selected_risk = r[(r["State"] == gauge_state) & (r["Year"] == gauge_year)].iloc[0]
        prob = float(selected_risk["Risk_Probability"]) * 100
        risk_level = str(selected_risk["Risk_Level"])

        gauge_col, detail_col = st.columns([1, 1.25])
        with gauge_col:
            panel_title("Early warning risk gauge", f"{gauge_state} · {gauge_year} · model probability")
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob,
                number={"suffix": "%", "font": {"size": 34, "color": P["wine"]}},
                title={"text": risk_level, "font": {"size": 15, "color": P["wine"]}},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": P["muted"]},
                    "bar": {"color": P["rose"], "thickness": .25},
                    "bgcolor": "white",
                    "bordercolor": P["line"],
                    "steps": [
                        {"range": [0, 50], "color": "#DCEFE4"},
                        {"range": [50, 75], "color": "#FFF0D1"},
                        {"range": [75, 100], "color": "#F7DCE5"},
                    ],
                    "threshold": {"line": {"color": P["wine"], "width": 4}, "thickness": .8, "value": prob},
                },
            ))
            gauge.update_layout(height=300, margin=dict(l=20, r=20, t=45, b=10), paper_bgcolor="white", font_color=P["ink"])
            st.plotly_chart(gauge, use_container_width=True)
            st.caption("Project-defined probability bands: Green <50%; Amber 50% to <75%; Red ≥75%. Not official KKM thresholds.")
        with detail_col:
            panel_title("Automated prescriptive alert", "Suggested monitoring actions based on the selected retrospective model result.")
            css_class = "alert-high" if "High" in risk_level else ("alert-mid" if "Moderate" in risk_level else "alert-low")
            st.markdown(
                f'<div class="{css_class}"><b>{gauge_state} · {gauge_year} · {risk_level} · {prob:.2f}%</b><br>{selected_risk["Recommended_Action"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("**Public-health decision support**")
            if "High" in risk_level:
                st.write("1. Prioritise review of local surveillance records and verify reporting completeness.\n2. Coordinate with district and state TB teams to review case trends and contact-investigation follow-up.\n3. Review service capacity and continuity of treatment support using current KKM protocols.")
            elif "Moderate" in risk_level:
                st.write("1. Increase review frequency of the next available surveillance update.\n2. Check whether recent case changes are sustained and verify reporting completeness.\n3. Maintain readiness to escalate review if incidence or probability rises.")
            else:
                st.write("1. Continue routine surveillance and treatment follow-up.\n2. Monitor changes in annual incidence and reporting completeness.\n3. Reassess if the next update shows a sustained increase.")
            st.caption("Recommendations are academic decision-support examples. Decisions must be made by authorised public-health professionals using current surveillance information.")
    else:
        st.info("No risk prediction rows match the selected state filter.")

    st.markdown("---")
    panel_title("Risk distribution and alert sensitivity", "Risk bands are project-defined presentation categories; the sensitivity slider affects the highlighted alert share only.")
    if not r.empty:
        p1, p2 = st.columns(2)
        with p1:
            risk_counts = r["Risk_Level"].value_counts().reindex(["Green - Low", "Amber - Moderate", "Red - High"], fill_value=0).reset_index()
            risk_counts.columns = ["Risk level", "Records"]
            fig = px.pie(risk_counts, names="Risk level", values="Records", hole=.62, color="Risk level", color_discrete_map={"Green - Low": P["green"], "Amber - Moderate": P["amber"], "Red - High": P["red"]})
            fig.update_layout(title="Retrospective risk-band distribution", legend_title_text="", paper_bgcolor="white", font_color=P["ink"], height=340)
            st.plotly_chart(fig, use_container_width=True)
        with p2:
            cutoff = alert_sensitivity / 100
            alert_pct = (r["Risk_Probability"] >= cutoff).mean() * 100
            st.metric(f"Predictions at or above {alert_sensitivity}% probability", f"{alert_pct:.1f}%", help="Display-only alert sensitivity; not a clinical risk threshold.")
            show = r[r["Risk_Probability"] >= cutoff].sort_values("Risk_Probability", ascending=False)
            if show.empty:
                st.info("No records meet the selected probability threshold.")
            else:
                st.dataframe(show[["State", "Year", "Risk_Probability_Percent", "Risk_Level", "Recommended_Action"]], use_container_width=True, hide_index=True)

    st.markdown("---")
    panel_title("Machine-learning evaluation", "Confusion matrix and ROC curve are computed from the 42 held-out test predictions.")
    c1, c2 = st.columns(2)
    with c1:
        cm_fig = go.Figure(go.Heatmap(
            z=cm,
            x=["Predicted normal", "Predicted high"],
            y=["Actual normal", "Actual high"],
            text=cm,
            texttemplate="%{text}",
            colorscale=[[0, "#FFF3F7"], [1, P["berry"]]],
            showscale=False,
        ))
        cm_fig.update_layout(title="Logistic Regression · Confusion Matrix", height=350, paper_bgcolor="white", font_color=P["ink"])
        st.plotly_chart(cm_fig, use_container_width=True)
    with c2:
        if y_true.nunique() == 2:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_fig = go.Figure()
            roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Logistic Regression · AUC {auc:.4f}", line=dict(color=P["rose"], width=3), fill="tozeroy", fillcolor="rgba(207,93,145,.10)"))
            roc_fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random classifier", line=dict(color="#B7A4AE", dash="dash")))
            roc_fig.update_layout(title="ROC curve · high-incidence classification", xaxis_title="False positive rate", yaxis_title="True positive rate", height=350, paper_bgcolor="white", plot_bgcolor="white", font_color=P["ink"], legend=dict(orientation="h", y=-.22))
            st.plotly_chart(roc_fig, use_container_width=True)
        else:
            st.info("ROC curve is unavailable because the test data contains only one actual class.")

    st.markdown("#### Retrospective prediction records")
    show_cols = ["State", "Year", "TB_incidence_per_100k", "Actual_Risk", "Predicted_Risk", "Risk_Probability_Percent", "Risk_Level", "Recommended_Action", "Prediction_Context"]
    st.dataframe(r[show_cols].sort_values(["Year", "Risk_Probability_Percent"], ascending=[False, False]), use_container_width=True, hide_index=True)
    st.download_button("Download filtered risk assessment", r[show_cols].to_csv(index=False).encode("utf-8"), "TB_Risk_Assessment_Filtered.csv", "text/csv")

# -----------------------------------------------------------------------------
# PAGE 4: Methodology, architecture, software stack and poster checklist
# -----------------------------------------------------------------------------
else:
    panel_title("Project methodology & data transparency", "The supporting information required to interpret the dashboard and prepare the academic poster.")
    st.markdown("#### Problem statement and project objectives")
    st.markdown("**Problem statement:** Tuberculosis incidence varies across Malaysian states and over time. Public-health stakeholders need clear historical evidence and a transparent way to identify geographical areas with relatively high incidence. The available annual dataset supports state-level historical analysis and retrospective risk classification, but it does not provide weekly outbreak forecasting.")
    st.markdown("**Societal significance:** A state-level analytical view can support surveillance review, awareness of geographical differences and prioritisation of further investigation by authorised public-health teams.")
    st.markdown("**Project objectives:** (1) Describe TB incidence patterns across Malaysian states from 2016–2025; (2) examine associations between TB incidence, population density and household context; (3) develop and evaluate a retrospective high-incidence classification model; and (4) translate model outputs into transparent, non-clinical decision-support recommendations.")

    st.markdown("#### Solution architecture flowchart")
    flow = st.columns(5)
    steps = [
        ("01 · INGESTION", "KKM / DOSM\nTB + context data"),
        ("02 · PREPROCESS", "Cleaning\nState-year matching"),
        ("03 · EDA", "Descriptive\nDiagnostic analysis"),
        ("04 · ML MODEL", "Lag features\nLogistic Regression"),
        ("05 · DECISION", "Risk gauge\nAction guidance"),
    ]
    for col, (title, desc) in zip(flow, steps):
        with col:
            st.markdown(f'<div class="flow-step"><b>{title}</b><span>{desc.replace(chr(10), "<br>")}</span></div>', unsafe_allow_html=True)
    st.caption("End-to-end workflow: Ingestion → Preprocessing → EDA → ML Modelling → Decision Support.")

    s1, s2 = st.columns(2)
    with s1:
        panel_title("Technical software stack")
        stack = pd.DataFrame([
            ["Python", "Main programming language"],
            ["Pandas / NumPy", "Data cleaning, integration and feature preparation"],
            ["Scikit-learn", "Logistic Regression and model evaluation"],
            ["Plotly", "Interactive charts, ROC curve and risk gauge"],
            ["Streamlit", "Interactive dashboard application"],
            ["GitHub / Streamlit Community Cloud", "Version control and public deployment"],
        ], columns=["Software", "Project use"])
        st.dataframe(stack, use_container_width=True, hide_index=True)
    with s2:
        panel_title("Data sources & definitions")
        st.write("**Primary dataset:** Annual TB incidence by Malaysian state / territory, 2016–2025, compiled from the supplied DOSM / KKM source files.")
        st.write("**Secondary dataset:** Population density by state / year from DOSM, including calculated estimates for 2016–2020 using 2025 land area.")
        st.write("**Additional exploratory context:** Household counts and living quarters; average household size is estimated from population ÷ households and is not a direct overcrowding measure.")
        st.write("**Prediction dataset:** Logistic Regression retrospective held-out test predictions for 2022–2024.")

    st.markdown("---")
    panel_title("Dashboard requirement coverage", "The interactive application is designed to include the mandatory functional components in the project brief.")
    dashboard_coverage = pd.DataFrame([
        ["Executive KPI summary cards", "Active geography, latest reported TB cases where supplied, historical baseline and retrospective high-risk share"],
        ["Dynamic user interactivity", "State multi-select, year-range slider and alert-sensitivity control"],
        ["Longitudinal fever chart", "Annual TB incidence trend with a visible project-defined mean + 2 SD statistical reference line"],
        ["Early warning risk gauge", "Interactive model-probability gauge with Green, Amber and Red display zones"],
        ["Diagnostic & prescriptive panel", "Correlation heatmap / scatter plots plus an automated recommended-action panel"],
        ["Model evaluation", "Confusion matrix, ROC curve, ROC-AUC, accuracy, precision, recall and F1-score"],
    ], columns=["Required component", "Included in dashboard"])
    st.dataframe(dashboard_coverage, use_container_width=True, hide_index=True)

    st.markdown("---")
    panel_title("Poster content & submission checklist", "Use this checklist to ensure the A1 academic poster covers the coursework deliverables. The roster and public dashboard URL must be completed by the team.")
    st.markdown("**Project title:** TB Early Warning & Predictive Analytics System — Malaysia")
    st.markdown("**SDG branding:** Insert the official UN SDG 3 logo in the A1 poster. The dashboard's SDG 3 text badge is a label, not a replacement for the official logo artwork.")
    st.text_area("Team roster · maximum five students (name, photo and matric ID details)", placeholder="1. Name — Matric ID\n2. Name — Matric ID\n3. Name — Matric ID\n4. Name — Matric ID\n5. Name — Matric ID", height=120)
    poster_items = [
        "Project title, course section and team roster (maximum five members, photos and matric IDs)",
        "Official UN SDG 3 logo clearly visible on the poster",
        "Problem statement, societal significance and specific objectives",
        "Solution architecture flowchart: Ingestion → Preprocessing → EDA → ML Modelling → Decision Support",
        "Technical software stack summary: Python, Pandas, Scikit-learn, Streamlit and Plotly",
        "Key analytical findings and diagnostic correlation heatmap",
        "Machine-learning evaluation: Confusion Matrix and ROC-AUC",
        "Live dashboard QR code and accessible public web link after deployment",
    ]
    for item in poster_items:
        st.checkbox(item, key="poster_" + str(abs(hash(item))))

    st.markdown("#### Add the deployed dashboard URL to generate a poster QR code")
    dashboard_url = st.text_input("Public Streamlit dashboard URL", placeholder="https://your-app-name.streamlit.app")
    if dashboard_url.strip().startswith("https://"):
        try:
            import qrcode
            qr_img = qrcode.make(dashboard_url.strip())
            qr_buffer = io.BytesIO()
            qr_img.save(qr_buffer, format="PNG")
            st.image(qr_buffer.getvalue(), width=180, caption="QR code for the deployed dashboard")
            st.download_button("Download dashboard QR code", qr_buffer.getvalue(), "TB_Dashboard_QR.png", "image/png")
        except Exception:
            st.info("QR generation requires the qrcode package. The public URL can still be added to the poster.")
    else:
        st.info("The QR code can be generated after the application has been deployed and its public URL is available.")

    st.markdown("---")
    panel_title("Important limitations and responsible interpretation")
    st.markdown("""
    - The historical panel contains 143 state-year records across 15 geographical units. Coverage is unbalanced: 14 units in 2016–2022 and 15 units in 2023–2025.
    - TB case counts are supplied for 2025 only in this merged dataset; earlier annual KPI case volumes are not available from this file.
    - Population-density values for 2016–2020 are calculated estimates using 2025 land area; 2021–2025 values use published DOSM density.
    - Household size is exploratory and is not a direct measurement of overcrowding, shared bedrooms or household TB exposure.
    - The annual dataset cannot support weekly outbreak forecasting.
    - The classification threshold of 78.32 cases per 100,000 is the training-set 75th percentile, a project-defined relative high-incidence label, not an official KKM outbreak threshold.
    - The 42 risk predictions are retrospective held-out test results for 2022–2024, not live or future forecasts. Model metrics should be treated cautiously because the test sample is small.
    - Correlation and regression results are exploratory and do not establish causation.
    - This application is an academic decision-support prototype, not a clinical tool or official KKM surveillance system.
    """)
    st.download_button("Download historical TB dataset", tb.to_csv(index=False).encode("utf-8"), "TB_Historical_Data.csv", "text/csv")
    st.download_button("Download risk prediction dataset", risk.to_csv(index=False).encode("utf-8"), "TB_Risk_Predictions.csv", "text/csv")

st.markdown("---")
st.caption("BIT34503 Data Science Project · SDG 3 · Academic decision-support prototype · Not a clinical or official KKM surveillance system.")
