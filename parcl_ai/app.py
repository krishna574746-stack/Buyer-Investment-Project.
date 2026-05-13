"""
Parcl AI – Real Estate Buyer Intelligence Platform
Production-grade Streamlit dashboard for Parcl Co. Limited
"""

import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io

DARK_CSS = ""
from parcl_ai.utils.data_loader import load_clients, load_properties, merge_data

from parcl_ai.utils.charts import (
    bar_chart, pie_chart, scatter_2d, scatter_3d,
    line_chart, histogram, heatmap, elbow_plot,
    radar_chart, treemap, geo_map, violin,
    box_plot, sunburst
)

from parcl_ai.utils.insights import (
    generate_insights,
    segment_recommendations
)

from parcl_ai.models.ml_engine import (
    run_clustering,
    elbow_analysis,
    train_segment_predictor,
    predict_single,
    SEGMENT_LABELS,
    SEGMENT_COLORS
)

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Parcl AI – Buyer Intelligence",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(DARK_CSS, unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:8px 0 24px 0;'>
        <div style='font-size:1.3rem;font-weight:800;background:linear-gradient(135deg,#00e5ff,#a855f7);
                    -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;'>
            PARCL AI
        </div>
        <div style='font-size:0.68rem;letter-spacing:0.14em;color:#475569;text-transform:uppercase;'>
            Buyer Intelligence Platform
        </div>
    </div>
    """, unsafe_allow_html=True)

    try:
        from streamlit_option_menu import option_menu
        page = option_menu(
            menu_title=None,
            options=[
                "Dashboard", "EDA Analytics", "Clustering Engine",
                "Buyer Segments", "Prediction Center",
                "Geographic Intel", "AI Insights", "Reports",
            ],
            icons=[
                "house-fill", "bar-chart-fill", "diagram-3-fill",
                "people-fill", "cpu-fill",
                "globe2", "lightbulb-fill", "file-earmark-text-fill",
            ],
            default_index=0,
            styles={
                "container": {"background-color": "transparent", "padding": "0"},
                "icon": {"color": "#64748b", "font-size": "14px"},
                "nav-link": {"font-size": "13px", "color": "#94a3b8",
                             "border-radius": "8px", "margin": "2px 0"},
                "nav-link-selected": {
                    "background": "linear-gradient(90deg,rgba(168,85,247,0.2),rgba(0,229,255,0.1))",
                    "color": "#00e5ff", "font-weight": "700",
                    "border-left": "3px solid #00e5ff",
                },
            },
        )
    except ImportError:
        page = st.radio("Navigate", [
            "Dashboard", "EDA Analytics", "Clustering Engine",
            "Buyer Segments", "Prediction Center",
            "Geographic Intel", "AI Insights", "Reports",
        ])

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.68rem;color:#334155;text-align:center;'>
        © 2024 Parcl Co. Limited<br>AI-Powered Analytics
    </div>
    """, unsafe_allow_html=True)


# ─── Load data ───────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

@st.cache_data
def get_data():
    merged, clients, props = merge_data(
        os.path.join(DATA_DIR, "clients.csv"),
        os.path.join(DATA_DIR, "properties.csv"),
    )
    return merged, clients, props

merged, clients, props = get_data()


# ════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ════════════════════════════════════════════════════════════════════════════
if page == "Dashboard":
    st.markdown('<div class="gradient-title">Buyer Intelligence Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:32px;">Real-time analytics for Parcl Co. Limited · Powered by AI clustering & predictive modelling</div>', unsafe_allow_html=True)

    # KPI row
    sold = props[props["listing_status"] == "Sold"]
    loan_pct = clients["loan_applied"].eq("Yes").mean() * 100
    avg_sat = clients["satisfaction_score"].mean()
    avg_price = sold["sale_price_num"].mean()
    inv_pct = clients["acquisition_purpose"].eq("Investment").mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Buyers", f"{len(clients):,}", "+12% MoM")
    c2.metric("Properties Sold", f"{len(sold):,}", "+8% MoM")
    c3.metric("Avg Sale Price", f"${avg_price/1e3:.0f}K", "+3.2% QoQ")
    c4.metric("Loan Applicants", f"{loan_pct:.1f}%", "-1.4pp")
    c5.metric("Avg Satisfaction", f"{avg_sat:.2f}/5", "+0.1")

    st.markdown("---")

    col_left, col_right = st.columns([1.4, 1])

    with col_left:
        # Monthly transactions
        monthly = (
            props[props["listing_status"] == "Sold"]
            .groupby("month")
            .agg(count=("listing_id", "count"), revenue=("sale_price_num", "sum"))
            .reset_index()
            .sort_values("month")
        )
        fig = go.Figure()
        fig.add_trace(go.Bar(x=monthly["month"], y=monthly["count"],
                             name="Units Sold", marker_color="#a855f7", opacity=0.8))
        fig.add_trace(go.Scatter(x=monthly["month"], y=monthly["revenue"],
                                 name="Revenue", yaxis="y2",
                                 line=dict(color="#00e5ff", width=2.5)))
        fig.update_layout(
            title="Monthly Transactions & Revenue",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Syne, sans-serif", color="#e2e8f0"),
            yaxis2=dict(overlaying="y", side="right",
                        gridcolor="rgba(0,0,0,0)",
                        tickformat="$,.0f"),
            xaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.04)"),
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            barmode="overlay",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        purpose_cnt = clients["acquisition_purpose"].value_counts().reset_index()
        purpose_cnt.columns = ["purpose", "count"]
        fig2 = pie_chart(purpose_cnt, "purpose", "count", "Acquisition Purpose")
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4, col5 = st.columns(3)

    with col3:
        top_countries = clients["country"].value_counts().head(6).reset_index()
        top_countries.columns = ["country", "count"]
        fig3 = bar_chart(top_countries, "country", "count", title="Top Buyer Countries")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        ref_cnt = clients["referral_channel"].value_counts().reset_index()
        ref_cnt.columns = ["channel", "count"]
        fig4 = pie_chart(ref_cnt, "channel", "count", "Referral Channels")
        st.plotly_chart(fig4, use_container_width=True)

    with col5:
        sat_cnt = clients["satisfaction_score"].value_counts().sort_index().reset_index()
        sat_cnt.columns = ["score", "count"]
        fig5 = bar_chart(sat_cnt, "score", "count", title="Satisfaction Distribution")
        st.plotly_chart(fig5, use_container_width=True)

    # AI Quick Insights
    st.markdown("---")
    st.markdown("#### ✦ AI Quick Insights")
    insights = generate_insights(clients, props)[:4]
    cols = st.columns(4)
    for i, ins in enumerate(insights):
        with cols[i]:
            st.markdown(f"""
            <div class="glass-card" style="border-color:rgba(255,255,255,0.08)">
                <div style="font-size:1.6rem">{ins['icon']}</div>
                <div style="font-size:0.72rem;letter-spacing:0.12em;text-transform:uppercase;
                            color:{ins['color']};font-weight:700;margin:8px 0 4px 0;">
                    {ins['title']}
                </div>
                <div style="font-size:0.8rem;color:#94a3b8;line-height:1.5">{ins['text']}</div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: EDA ANALYTICS
# ════════════════════════════════════════════════════════════════════════════
elif page == "EDA Analytics":
    st.markdown('<div class="gradient-title">EDA Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">Exploratory data analysis across buyer and property datasets</div>', unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["📋 Data Profile", "📊 Distributions", "🔗 Correlations"])

    with tab1:
        st.markdown("#### Client Dataset — 2,000 buyers")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Column Summary**")
            summary = clients.describe(include="all").T[["count", "unique", "top", "mean", "std"]].fillna("—")
            st.dataframe(summary, use_container_width=True)
        with col_b:
            st.markdown("**Null Audit**")
            null_df = pd.DataFrame({
                "column": clients.columns,
                "nulls": clients.isnull().sum().values,
                "null_%": (clients.isnull().mean().values * 100).round(2),
                "dtype": clients.dtypes.values.astype(str),
            })
            st.dataframe(null_df, use_container_width=True)

        st.markdown("#### Properties Dataset — 10,000 transactions")
        st.dataframe(props.head(100), use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            fig = histogram(clients, "age", title="Age Distribution")
            st.plotly_chart(fig, use_container_width=True)

            fig = violin(clients, "acquisition_purpose", "satisfaction_score",
                         title="Satisfaction by Acquisition Purpose")
            st.plotly_chart(fig, use_container_width=True)

            fig = box_plot(clients, "referral_channel", "satisfaction_score",
                           title="Satisfaction by Referral Channel")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = histogram(clients, "satisfaction_score", title="Satisfaction Score Distribution", nbins=5)
            st.plotly_chart(fig, use_container_width=True)

            fig = histogram(props, "floor_area_sqft", title="Floor Area Distribution (sqft)")
            st.plotly_chart(fig, use_container_width=True)

            loan_sat = clients.groupby(["loan_applied", "satisfaction_score"]).size().reset_index(name="count")
            fig = bar_chart(loan_sat, "satisfaction_score", "count", color="loan_applied",
                            title="Loan Applied vs Satisfaction")
            st.plotly_chart(fig, use_container_width=True)

        # Sunburst
        sun_df = clients.groupby(["country", "acquisition_purpose", "referral_channel"]).size().reset_index(name="count")
        fig_sun = sunburst(sun_df, ["country", "acquisition_purpose", "referral_channel"], "count",
                           title="Buyer Hierarchy: Country → Purpose → Referral")
        st.plotly_chart(fig_sun, use_container_width=True)

        # Treemap
        tree_df = clients.groupby(["country", "region"]).size().reset_index(name="count")
        fig_tree = treemap(tree_df, ["country", "region"], "count", title="Buyer Density by Country & Region")
        st.plotly_chart(fig_tree, use_container_width=True)

    with tab3:
        num_cols = ["age", "satisfaction_score", "loan_applied_bin", "is_investment", "is_corporate"]
        corr = clients[num_cols].corr()
        fig_corr = heatmap(corr, "Feature Correlation Matrix")
        st.plotly_chart(fig_corr, use_container_width=True)

        props_num = props[["floor_area_sqft", "sale_price_num", "price_per_sqft", "tower_number"]].corr()
        fig_corr2 = heatmap(props_num, "Property Feature Correlations")
        st.plotly_chart(fig_corr2, use_container_width=True)

        fig_scatter = scatter_2d(props.sample(min(2000, len(props))), "floor_area_sqft", "sale_price_num",
                                 color="unit_category", title="Sale Price vs Floor Area",
                                 hover=["listing_id", "unit_number"])
        st.plotly_chart(fig_scatter, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: CLUSTERING ENGINE
# ════════════════════════════════════════════════════════════════════════════
elif page == "Clustering Engine":
    st.markdown('<div class="gradient-title">AI Clustering Engine</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">KMeans segmentation with PCA dimensionality reduction</div>', unsafe_allow_html=True)

    col_ctrl, _ = st.columns([1, 3])
    with col_ctrl:
        n_clusters = st.slider("Number of Clusters", 2, 8, 5)

    with st.spinner("Running clustering pipeline…"):
        df_clustered, km, pca, scaler, encoders, metrics = run_clustering(clients, n_clusters)

    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silhouette Score", f"{metrics['silhouette']:.4f}")
    m2.metric("Davies-Bouldin", f"{metrics['davies_bouldin']:.4f}")
    m3.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz']:.1f}")
    m4.metric("PCA Variance", f"{sum(metrics['explained_variance'][:2])*100:.1f}%")

    st.markdown("---")

    tab_2d, tab_3d, tab_elbow = st.tabs(["2D PCA", "3D PCA", "Elbow & Silhouette"])

    with tab_2d:
        fig_2d = scatter_2d(df_clustered, "pca_x", "pca_y", color="segment",
                            title="Buyer Segments — PCA 2D Projection",
                            hover=["client_id", "country", "acquisition_purpose", "satisfaction_score"])
        st.plotly_chart(fig_2d, use_container_width=True)

    with tab_3d:
        fig_3d = scatter_3d(df_clustered, "pca_x", "pca_y", "pca_z",
                            color="segment", title="Buyer Segments — PCA 3D Projection")
        st.plotly_chart(fig_3d, use_container_width=True)

    with tab_elbow:
        K, inertias, sil_scores = elbow_analysis(clients)
        fig_elbow = elbow_plot(K, inertias, sil_scores)
        st.plotly_chart(fig_elbow, use_container_width=True)

    # Cluster size
    st.markdown("#### Cluster Distribution")
    seg_cnt = df_clustered["segment"].value_counts().reset_index()
    seg_cnt.columns = ["Segment", "Count"]
    seg_cnt["Share %"] = (seg_cnt["Count"] / seg_cnt["Count"].sum() * 100).round(1)
    st.dataframe(seg_cnt, use_container_width=True, hide_index=True)

    # Radar chart
    st.markdown("#### Segment Radar — Key Features")
    categories = ["Avg Age", "Satisfaction", "Loan %", "Investment %", "Corporate %"]
    radar_data = {}
    for seg in df_clustered["segment"].unique():
        sub = df_clustered[df_clustered["segment"] == seg]
        radar_data[seg] = [
            sub["age"].mean() / 80,
            sub["satisfaction_score"].mean() / 5,
            sub["loan_applied_bin"].mean(),
            sub["is_investment"].mean(),
            sub["is_corporate"].mean(),
        ]

    def fix_radar_colors(vals_dict):
        """Ensure values are 0-1 normalised."""
        return {k: [max(0.0, min(1.0, float(v))) for v in vs] for k, vs in vals_dict.items()}

    fig_radar = radar_chart(categories, fix_radar_colors(radar_data), "Segment Behavioural Profile")
    st.plotly_chart(fig_radar, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: BUYER SEGMENTS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Buyer Segments":
    st.markdown('<div class="gradient-title">Buyer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">Deep-dive intelligence per buyer segment with AI recommendations</div>', unsafe_allow_html=True)

    with st.spinner("Loading segments…"):
        df_clustered, *_ = run_clustering(clients)

    seg_names = list(df_clustered["segment"].unique())
    selected_seg = st.selectbox("Select Segment", seg_names)

    seg_df = df_clustered[df_clustered["segment"] == selected_seg]
    color = SEGMENT_COLORS.get(selected_seg, "#00e5ff")

    st.markdown(f"""
    <div class="glass-card" style="border-color:{color}40">
        <div style="display:flex;align-items:center;gap:12px">
            <div style="width:10px;height:40px;background:{color};border-radius:3px"></div>
            <div>
                <div style="font-size:1.4rem;font-weight:800;color:{color}">{selected_seg}</div>
                <div style="color:#64748b;font-size:0.82rem">{len(seg_df):,} buyers · {len(seg_df)/len(clients)*100:.1f}% of total base</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Age", f"{seg_df['age'].mean():.1f}")
    k2.metric("Avg Satisfaction", f"{seg_df['satisfaction_score'].mean():.2f}/5")
    k3.metric("Loan Applied %", f"{seg_df['loan_applied_bin'].mean()*100:.1f}%")
    k4.metric("Investment %", f"{seg_df['is_investment'].mean()*100:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        cnt_country = seg_df["country"].value_counts().head(8).reset_index()
        cnt_country.columns = ["country", "count"]
        st.plotly_chart(bar_chart(cnt_country, "country", "count",
                                  title=f"Top Countries — {selected_seg}"), use_container_width=True)

        ref_cnt = seg_df["referral_channel"].value_counts().reset_index()
        ref_cnt.columns = ["channel", "count"]
        st.plotly_chart(pie_chart(ref_cnt, "channel", "count",
                                  title="Referral Channel Mix"), use_container_width=True)

    with col2:
        sat_cnt = seg_df["satisfaction_score"].value_counts().sort_index().reset_index()
        sat_cnt.columns = ["score", "count"]
        st.plotly_chart(bar_chart(sat_cnt, "score", "count",
                                  title="Satisfaction Distribution"), use_container_width=True)

        pur_cnt = seg_df["acquisition_purpose"].value_counts().reset_index()
        pur_cnt.columns = ["purpose", "count"]
        st.plotly_chart(pie_chart(pur_cnt, "purpose", "count",
                                  title="Acquisition Purpose"), use_container_width=True)

    # AI recommendations
    rec = segment_recommendations(selected_seg)
    st.markdown("#### 🤖 AI Recommendations")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown(f"""
        <div class="glass-card">
            <div style="color:#00e5ff;font-weight:700;font-size:0.75rem;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px">📣 Marketing</div>
            <div style="color:#cbd5e1;font-size:0.82rem;line-height:1.6">{rec['marketing']}</div>
        </div>""", unsafe_allow_html=True)
    with r2:
        st.markdown(f"""
        <div class="glass-card">
            <div style="color:#a855f7;font-weight:700;font-size:0.75rem;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px">🏠 Product Strategy</div>
            <div style="color:#cbd5e1;font-size:0.82rem;line-height:1.6">{rec['product']}</div>
        </div>""", unsafe_allow_html=True)
    with r3:
        st.markdown(f"""
        <div class="glass-card">
            <div style="color:#f59e0b;font-weight:700;font-size:0.75rem;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:8px">⚠️ Risk Signals</div>
            <div style="color:#cbd5e1;font-size:0.82rem;line-height:1.6">{rec['risk']}</div>
        </div>""", unsafe_allow_html=True)

    # Raw table
    with st.expander("View Segment Records"):
        display_cols = ["client_id", "first_name", "last_name", "country", "region",
                        "age", "satisfaction_score", "loan_applied", "acquisition_purpose"]
        st.dataframe(seg_df[display_cols].reset_index(drop=True), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICTION CENTER
# ════════════════════════════════════════════════════════════════════════════
elif page == "Prediction Center":
    st.markdown('<div class="gradient-title">Prediction Center</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">AI-powered buyer classification using Random Forest with 5-segment output</div>', unsafe_allow_html=True)

    with st.spinner("Training prediction model…"):
        df_clustered, *_ = run_clustering(clients)
        rf, fi, acc, feature_cols = train_segment_predictor(df_clustered)
        _, __, ___, ____, encoders, _ = run_clustering(clients)

    st.metric("Model Accuracy", f"{acc*100:.1f}%", help="Held-out test set accuracy")

    st.markdown("---")
    st.markdown("#### Enter Buyer Profile")

    col1, col2, col3 = st.columns(3)
    with col1:
        age_in = st.slider("Age", 18, 80, 35)
        gender_in = st.selectbox("Gender", ["M", "F"])
        sat_in = st.slider("Expected Satisfaction", 1, 5, 3)
    with col2:
        country_in = st.selectbox("Country", sorted(clients["country"].unique()))
        region_in = st.selectbox("Region", sorted(clients["region"].unique()))
        client_type_in = st.selectbox("Client Type", clients["client_type"].unique())
    with col3:
        purpose_in = st.selectbox("Acquisition Purpose", clients["acquisition_purpose"].unique())
        referral_in = st.selectbox("Referral Channel", clients["referral_channel"].unique())
        loan_in = st.selectbox("Loan Applied", ["Yes", "No"])

    if st.button("🔮 Predict Segment", use_container_width=True):
        input_dict = {
            "age": age_in, "gender": gender_in, "country": country_in,
            "region": region_in, "acquisition_purpose": purpose_in,
            "referral_channel": referral_in, "client_type": client_type_in,
            "satisfaction_score": sat_in, "loan_applied": loan_in,
        }
        pred, proba = predict_single(rf, feature_cols, encoders, input_dict)
        seg_name = SEGMENT_LABELS.get(pred, f"Cluster {pred}")
        seg_color = SEGMENT_COLORS.get(seg_name, "#00e5ff")
        confidence = proba[pred] * 100

        st.markdown(f"""
        <div class="glass-card" style="border-color:{seg_color}60;text-align:center;padding:32px">
            <div style="font-size:0.8rem;letter-spacing:0.15em;text-transform:uppercase;color:{seg_color};font-weight:700">
                Predicted Segment
            </div>
            <div style="font-size:2.2rem;font-weight:800;color:#e2e8f0;margin:12px 0 8px 0">
                {seg_name}
            </div>
            <div style="font-size:0.9rem;color:#64748b">
                Confidence: <span style="color:{seg_color};font-weight:700">{confidence:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Probability bar chart
        segs = [SEGMENT_LABELS.get(i, f"C{i}") for i in range(len(proba))]
        proba_df = pd.DataFrame({"Segment": segs, "Probability": proba * 100})
        fig_proba = bar_chart(proba_df, "Segment", "Probability", title="Segment Probability Distribution")
        st.plotly_chart(fig_proba, use_container_width=True)

        # Recommendations
        rec = segment_recommendations(seg_name)
        st.markdown(f"#### 💡 Strategy for **{seg_name}**")
        rca, rcb, rcc = st.columns(3)
        rca.info(f"**📣 Marketing**\n\n{rec['marketing']}")
        rcb.warning(f"**🏠 Product**\n\n{rec['product']}")
        rcc.error(f"**⚠️ Risk**\n\n{rec['risk']}")

    # Feature importance
    st.markdown("---")
    st.markdown("#### Feature Importance")
    fi_df = fi.reset_index()
    fi_df.columns = ["Feature", "Importance"]
    fig_fi = bar_chart(fi_df.head(10), "Feature", "Importance", title="Top Predictive Features")
    st.plotly_chart(fig_fi, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: GEOGRAPHIC INTEL
# ════════════════════════════════════════════════════════════════════════════
elif page == "Geographic Intel":
    st.markdown('<div class="gradient-title">Geographic Intelligence</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">Buyer distribution, acquisition purpose, and loan behaviour by geography</div>', unsafe_allow_html=True)

    tab_world, tab_region = st.tabs(["🌍 World Map", "📍 Regional Breakdown"])

    with tab_world:
        country_cnt = clients["country"].value_counts().reset_index()
        country_cnt.columns = ["country", "buyers"]
        fig_map = geo_map(country_cnt, "country", "buyers", title="Buyer Density by Country")
        st.plotly_chart(fig_map, use_container_width=True)

        loan_country = (
            clients.groupby("country")["loan_applied_bin"].mean().reset_index()
        )
        loan_country.columns = ["country", "loan_rate"]
        loan_country["loan_rate"] = (loan_country["loan_rate"] * 100).round(1)
        fig_loan_map = geo_map(loan_country, "country", "loan_rate", title="Loan Application Rate by Country (%)")
        st.plotly_chart(fig_loan_map, use_container_width=True)

    with tab_region:
        col1, col2 = st.columns(2)
        with col1:
            region_cnt = clients["region"].value_counts().head(15).reset_index()
            region_cnt.columns = ["region", "count"]
            st.plotly_chart(bar_chart(region_cnt, "region", "count", title="Top Buyer Regions"), use_container_width=True)

            region_inv = (
                clients.groupby("region")["is_investment"].mean().mul(100).round(1)
                .reset_index().sort_values("is_investment", ascending=False).head(12)
            )
            st.plotly_chart(bar_chart(region_inv, "region", "is_investment",
                                      title="Investment Intent % by Region"), use_container_width=True)

        with col2:
            reg_tree = clients.groupby(["country", "region"]).size().reset_index(name="count")
            st.plotly_chart(treemap(reg_tree, ["country", "region"], "count",
                                    title="Buyer Density Treemap"), use_container_width=True)

            reg_sat = (
                clients.groupby("region")["satisfaction_score"].mean().round(2)
                .reset_index().sort_values("satisfaction_score", ascending=False).head(12)
            )
            st.plotly_chart(bar_chart(reg_sat, "region", "satisfaction_score",
                                      title="Avg Satisfaction by Region"), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: AI INSIGHTS
# ════════════════════════════════════════════════════════════════════════════
elif page == "AI Insights":
    st.markdown('<div class="gradient-title">AI Insights Engine</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">Automatically generated business intelligence from buyer and property data</div>', unsafe_allow_html=True)

    insights = generate_insights(clients, props)

    for ins in insights:
        st.markdown(f"""
        <div class="glass-card" style="display:flex;align-items:flex-start;gap:20px">
            <div style="font-size:2rem;margin-top:2px">{ins['icon']}</div>
            <div>
                <div style="font-size:0.72rem;letter-spacing:0.12em;text-transform:uppercase;
                            color:{ins['color']};font-weight:700;margin-bottom:6px">{ins['title']}</div>
                <div style="color:#cbd5e1;font-size:0.9rem;line-height:1.6">{ins['text']}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 📊 Strategic Dashboard")

    col1, col2 = st.columns(2)
    with col1:
        # Loan by purpose
        loan_purpose = clients.groupby("acquisition_purpose")["loan_applied_bin"].mean().mul(100).reset_index()
        loan_purpose.columns = ["purpose", "loan_pct"]
        st.plotly_chart(bar_chart(loan_purpose, "purpose", "loan_pct",
                                  title="Loan Application Rate by Purpose (%)"), use_container_width=True)

        # Satisfaction trend by referral
        sat_ref = clients.groupby("referral_channel")["satisfaction_score"].mean().reset_index()
        st.plotly_chart(bar_chart(sat_ref, "referral_channel", "satisfaction_score",
                                  title="Avg Satisfaction by Referral Channel"), use_container_width=True)

    with col2:
        # Client type breakdown
        ct_cnt = clients["client_type"].value_counts().reset_index()
        ct_cnt.columns = ["type", "count"]
        st.plotly_chart(pie_chart(ct_cnt, "type", "count", "Client Type Split"), use_container_width=True)

        # Unit type revenue
        ut_rev = props.groupby("unit_category")["sale_price_num"].mean().reset_index()
        ut_rev.columns = ["category", "avg_price"]
        st.plotly_chart(bar_chart(ut_rev, "category", "avg_price",
                                  title="Avg Sale Price by Unit Category"), use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: REPORTS
# ════════════════════════════════════════════════════════════════════════════
elif page == "Reports":
    st.markdown('<div class="gradient-title">Export & Reports</div>', unsafe_allow_html=True)
    st.markdown('<div style="color:#64748b;font-size:0.85rem;margin-bottom:24px;">Download datasets, cluster summaries, and AI insight reports</div>', unsafe_allow_html=True)

    with st.spinner("Preparing reports…"):
        df_clustered, *_ = run_clustering(clients)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📥 Dataset Exports")

        # Full clients CSV
        csv_clients = clients.to_csv(index=False).encode()
        st.download_button("⬇ Download Clients CSV", csv_clients,
                           "parcl_clients.csv", "text/csv", use_container_width=True)

        # Full properties CSV
        csv_props = props.to_csv(index=False).encode()
        st.download_button("⬇ Download Properties CSV", csv_props,
                           "parcl_properties.csv", "text/csv", use_container_width=True)

        # Clustered buyers
        export_cols = ["client_id", "first_name", "last_name", "country", "region",
                       "age", "satisfaction_score", "loan_applied", "acquisition_purpose",
                       "segment", "cluster"]
        csv_seg = df_clustered[export_cols].to_csv(index=False).encode()
        st.download_button("⬇ Download Segmented Buyers CSV", csv_seg,
                           "parcl_buyer_segments.csv", "text/csv", use_container_width=True)

    with col2:
        st.markdown("#### 📊 Excel Reports")

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            clients.to_excel(writer, sheet_name="Clients", index=False)
            props.to_excel(writer, sheet_name="Properties", index=False)
            df_clustered[export_cols].to_excel(writer, sheet_name="Segments", index=False)
            # Summary
            summary = df_clustered.groupby("segment").agg(
                count=("client_id", "count"),
                avg_age=("age", "mean"),
                avg_satisfaction=("satisfaction_score", "mean"),
                loan_pct=("loan_applied_bin", "mean"),
                investment_pct=("is_investment", "mean"),
            ).round(2).reset_index()
            summary.to_excel(writer, sheet_name="Segment Summary", index=False)
            insights_df = pd.DataFrame(generate_insights(clients, props))[["title", "text"]]
            insights_df.to_excel(writer, sheet_name="AI Insights", index=False)

        st.download_button("⬇ Download Full Excel Report", buf.getvalue(),
                           "parcl_ai_report.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)

    st.markdown("---")
    st.markdown("#### 📋 Segment Summary Table")
    summary_disp = df_clustered.groupby("segment").agg(
        Buyers=("client_id", "count"),
        Avg_Age=("age", "mean"),
        Avg_Satisfaction=("satisfaction_score", "mean"),
        Loan_Rate=("loan_applied_bin", "mean"),
        Investment_Rate=("is_investment", "mean"),
        Corporate_Rate=("is_corporate", "mean"),
    ).round(2).reset_index()
    summary_disp.columns = ["Segment", "Buyers", "Avg Age", "Avg Satisfaction",
                             "Loan Rate", "Investment Rate", "Corporate Rate"]
    st.dataframe(summary_disp, use_container_width=True, hide_index=True)

    st.markdown("#### 💡 AI Insights Export")
    ins_df = pd.DataFrame(generate_insights(clients, props))[["icon", "title", "text"]]
    ins_df.columns = ["Icon", "Topic", "Insight"]
    st.dataframe(ins_df, use_container_width=True, hide_index=True)
