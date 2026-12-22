"""Interactive Streamlit web application for Student Performance Prediction System.

Pages:
- Home & Overview
- Exploratory Data Analysis (EDA)
- Predict Student Performance (real-time single prediction + recommendations)
- Model Evaluation & Insights (metrics, comparisons, confusion matrix, feature importance)
- Batch Prediction via CSV Upload
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

TIER_COLORS = {
    "At Risk": "#ef4444",
    "Average": "#f59e0b",
    "Good": "#3b82f6",
    "Excellent": "#10b981",
}
TIER_ORDER = ["At Risk", "Average", "Good", "Excellent"]

PRETTY_LABELS = {
    "Age": "Age (years)",
    "Study_Hours_Per_Week": "Study Hours / Week",
    "Attendance_Rate": "Attendance Rate (%)",
    "Previous_Score": "Previous Exam Score",
    "Sleep_Hours_Per_Night": "Sleep Hours / Night",
    "Assignment_Completion_Rate": "Assignment Completion (%)",
    "Tutoring_Sessions_Per_Month": "Tutoring Sessions / Month",
    "Screen_Time_Hours_Per_Day": "Screen Time / Day (hrs)",
    "Gender": "Gender",
    "Parental_Education": "Parental Education",
    "Internet_Access": "Internet Access",
    "Extracurricular_Activities": "Extracurricular Activities",
    "School_Type": "School Type",
    "Final_Score": "Final Score",
    "Performance_Tier": "Performance Tier",
    "Pass_Status": "Pass Status",
}

PRESETS = {
    "High Achiever": {
        "Age": 18,
        "Gender": "Female",
        "Study_Hours_Per_Week": 24.0,
        "Attendance_Rate": 96.0,
        "Previous_Score": 89.0,
        "Sleep_Hours_Per_Night": 7.8,
        "Assignment_Completion_Rate": 95.0,
        "Tutoring_Sessions_Per_Month": 3,
        "Screen_Time_Hours_Per_Day": 2.0,
        "Parental_Education": "Master's",
        "Internet_Access": "Yes",
        "Extracurricular_Activities": "Yes",
        "School_Type": "Private",
    },
    "Average Student": {
        "Age": 18,
        "Gender": "Male",
        "Study_Hours_Per_Week": 13.0,
        "Attendance_Rate": 80.0,
        "Previous_Score": 65.0,
        "Sleep_Hours_Per_Night": 7.0,
        "Assignment_Completion_Rate": 74.0,
        "Tutoring_Sessions_Per_Month": 2,
        "Screen_Time_Hours_Per_Day": 4.2,
        "Parental_Education": "Some College",
        "Internet_Access": "Yes",
        "Extracurricular_Activities": "No",
        "School_Type": "Public",
    },
    "At-Risk Student": {
        "Age": 19,
        "Gender": "Male",
        "Study_Hours_Per_Week": 4.5,
        "Attendance_Rate": 58.0,
        "Previous_Score": 42.0,
        "Sleep_Hours_Per_Night": 5.2,
        "Assignment_Completion_Rate": 48.0,
        "Tutoring_Sessions_Per_Month": 0,
        "Screen_Time_Hours_Per_Day": 7.5,
        "Parental_Education": "High School",
        "Internet_Access": "No",
        "Extracurricular_Activities": "No",
        "School_Type": "Public",
    },
}

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(135deg, #1e293b 0%, #312e81 55%, #4f46e5 100%);
        color: #f8fafc;
        padding: 2rem 2.2rem;
        border-radius: 16px;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 28px rgba(30, 41, 59, 0.18);
    }
    .hero-card h1 {
        color: #ffffff;
        margin: 0 0 0.5rem 0;
        font-size: 2.05rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-card p {
        color: #e2e8f0;
        margin: 0;
        font-size: 1.02rem;
        line-height: 1.55;
        max-width: 820px;
    }
    .kpi-card {
        background: rgba(99, 102, 241, 0.06);
        border: 1px solid rgba(99, 102, 241, 0.22);
        border-radius: 14px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.80rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.78;
        font-weight: 600;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.82rem;
        opacity: 0.72;
        margin-top: 0.25rem;
    }
    .workflow-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        height: 100%;
        background: rgba(148, 163, 184, 0.05);
    }
    .workflow-step {
        display: inline-block;
        background: #4f46e5;
        color: #ffffff;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.5rem;
    }
    .tier-badge {
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 999px;
        color: #ffffff;
        font-weight: 700;
        font-size: 0.95rem;
        letter-spacing: 0.02em;
    }
    .rec-card {
        border-left: 4px solid #4f46e5;
        background: rgba(79, 70, 229, 0.06);
        padding: 0.75rem 1rem;
        border-radius: 0 10px 10px 0;
        margin-bottom: 0.6rem;
        font-size: 0.94rem;
    }
    .rec-card.warn {
        border-left-color: #f59e0b;
        background: rgba(245, 158, 11, 0.08);
    }
    .rec-card.good {
        border-left-color: #10b981;
        background: rgba(16, 185, 129, 0.08);
    }
    .section-divider {
        border-top: 1px solid rgba(148, 163, 184, 0.25);
        margin: 1.5rem 0 1.25rem 0;
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_dataset(path_str: str) -> pd.DataFrame:
    """Load the CSV dataset from disk with caching."""
    return pd.read_csv(path_str)


@st.cache_resource(show_spinner=False)
def load_model_bundle(path_str: str) -> dict[str, Any]:
    """Load the trained model artifact dictionary from disk with caching."""
    return joblib.load(path_str)


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a styled KPI metric card."""
    sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def score_to_tier(score: float) -> str:
    """Fallback mapping from numeric score to tier label."""
    if score < 50.0:
        return "At Risk"
    if score < 70.0:
        return "Average"
    if score < 85.0:
        return "Good"
    return "Excellent"


def build_recommendations(student: dict[str, Any], predicted_score: float) -> list[tuple[str, str]]:
    """Generate actionable, input-driven recommendations for the student."""
    tips: list[tuple[str, str]] = []

    if student["Attendance_Rate"] < 80:
        tips.append((
            "warn",
            f"**Boost Attendance ({student['Attendance_Rate']:.0f}%):** Aim for at least 85–90%. "
            "Consistent class attendance strongly correlates with higher exam performance.",
        ))
    if student["Study_Hours_Per_Week"] < 12:
        tips.append((
            "warn",
            f"**Increase Focused Study Time ({student['Study_Hours_Per_Week']:.1f} hrs/week):** "
            "Try building up to 14–18 structured hours/week using spaced repetition and active recall.",
        ))
    if student["Assignment_Completion_Rate"] < 78:
        tips.append((
            "warn",
            f"**Improve Assignment Completion ({student['Assignment_Completion_Rate']:.0f}%):** "
            "Completing coursework on time reinforces core concepts and improves exam readiness.",
        ))
    if student["Sleep_Hours_Per_Night"] < 6.5:
        tips.append((
            "warn",
            f"**Prioritize Sleep ({student['Sleep_Hours_Per_Night']:.1f} hrs/night):** "
            "Getting 7–8.5 hours of sleep per night improves memory consolidation and test focus.",
        ))
    elif student["Sleep_Hours_Per_Night"] > 9.3:
        tips.append((
            "info",
            f"**Optimize Daily Routine ({student['Sleep_Hours_Per_Night']:.1f} hrs/night):** "
            "Check if oversleeping is cutting into daytime study or energy levels.",
        ))
    if student["Screen_Time_Hours_Per_Day"] > 5.0:
        tips.append((
            "warn",
            f"**Reduce Recreational Screen Time ({student['Screen_Time_Hours_Per_Day']:.1f} hrs/day):** "
            "Trimming passive screen time below 3–4 hours/day frees up time for rest and revision.",
        ))
    if student["Tutoring_Sessions_Per_Month"] == 0 and predicted_score < 70:
        tips.append((
            "info",
            "**Consider Peer or Tutor Support:** Adding even 2–4 targeted tutoring sessions per month "
            "can help close foundational gaps before exams.",
        ))
    if student["Internet_Access"] == "No":
        tips.append((
            "info",
            "**Leverage Offline / Campus Resources:** Download lecture notes and practice sets while on campus "
            "or use school library hours for consistent access to study materials.",
        ))

    if not tips:
        tips.append((
            "good",
            "**Strong Academic Profile!** Maintain your current balance of study habits, attendance, "
            "sleep, and coursework consistency. Consider mentoring peers or tackling stretch projects.",
        ))
    elif predicted_score >= 85:
        tips.append((
            "good",
            "**On Track for Excellence:** Your overall profile is very strong—fine-tuning the minor area(s) "
            "above will help sustain top-tier results.",
        ))
    return tips


def make_gauge_chart(score: float) -> go.Figure:
    """Create a sleek Plotly gauge chart for the predicted final score."""
    tier = score_to_tier(score)
    bar_color = TIER_COLORS[tier]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 34}},
            title={"text": "Predicted Final Score", "font": {"size": 17}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color, "thickness": 0.30},
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.18)"},
                    {"range": [50, 70], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [70, 85], "color": "rgba(59, 130, 246, 0.18)"},
                    {"range": [85, 100], "color": "rgba(16, 185, 129, 0.20)"},
                ],
                "threshold": {
                    "line": {"color": "#1e293b", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=55, b=10))
    return fig


def make_comparison_chart(student: dict[str, Any], dataset_means: dict[str, float]) -> go.Figure:
    """Compare key student metrics against dataset averages on a normalized 0-100 scale."""
    metrics = [
        ("Previous Score", student["Previous_Score"], dataset_means["Previous_Score"], 100.0),
        ("Attendance %", student["Attendance_Rate"], dataset_means["Attendance_Rate"], 100.0),
        ("Assignments %", student["Assignment_Completion_Rate"], dataset_means["Assignment_Completion_Rate"], 100.0),
        ("Study Hrs (×2.5)", student["Study_Hours_Per_Week"] * 2.5, dataset_means["Study_Hours_Per_Week"] * 2.5, 100.0),
        ("Sleep Hrs (×10)", student["Sleep_Hours_Per_Night"] * 10, dataset_means["Sleep_Hours_Per_Night"] * 10, 100.0),
    ]
    labels = [m[0] for m in metrics]
    student_vals = [min(m[1], m[3]) for m in metrics]
    avg_vals = [min(m[2], m[3]) for m in metrics]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="This Student",
            x=labels,
            y=student_vals,
            marker_color="#4f46e5",
            text=[f"{v:.1f}" for v in student_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Dataset Average",
            x=labels,
            y=avg_vals,
            marker_color="#94a3b8",
            text=[f"{v:.1f}" for v in avg_vals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Student Profile vs. Dataset Average (Normalized Scale 0–100)",
        barmode="group",
        yaxis=dict(range=[0, 112], title="Score / Normalized Index"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=320,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def render_home_page(df: pd.DataFrame, bundle: dict[str, Any]) -> None:
    """Render the Home & Overview page."""
    st.markdown(
        """
        <div class="hero-card">
            <h1>🎓 Student Performance Prediction System</h1>
            <p>
                An end-to-end Machine Learning web application that analyzes academic, behavioral,
                and demographic factors to predict student exam scores, classify performance tiers
                with confidence probabilities, and deliver actionable study recommendations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    reg_metrics = bundle["regression_metrics"]
    cls_metrics = bundle["classification_metrics"]
    pass_rate = (df["Final_Score"] >= 50.0).mean() * 100.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Dataset Records", f"{len(df):,}", f"{len(bundle['feature_columns'])} predictive features")
    with c2:
        render_kpi_card("Avg. Final Score", f"{df['Final_Score'].mean():.1f}", f"Std Dev: ±{df['Final_Score'].std():.1f} pts")
    with c3:
        render_kpi_card("Overall Pass Rate", f"{pass_rate:.1f}%", "Score ≥ 50.0 threshold")
    with c4:
        render_kpi_card(
            "Model Accuracy / R²",
            f"{cls_metrics['accuracy'] * 100:.1f}%",
            f"Regression R² = {reg_metrics['r2']:.3f} | RMSE = {reg_metrics['rmse']:.2f}",
        )

    st.markdown("### 🔄 End-to-End ML Workflow")
    w1, w2, w3, w4 = st.columns(4)
    steps = [
        ("STEP 1", "Data & EDA", "Explore 1,200 student records across attendance, study habits, sleep, and background factors."),
        ("STEP 2", "Model Training", "Compare Ridge, Random Forest, and Gradient Boosting inside leakage-free Scikit-learn pipelines."),
        ("STEP 3", "Live Prediction", "Enter custom student attributes to predict Final Score, Performance Tier, and class probabilities."),
        ("STEP 4", "Actionable Advice", "Receive tailored recommendations and batch-score student rosters via CSV upload."),
    ]
    for col, (tag, title, desc) in zip([w1, w2, w3, w4], steps):
        with col:
            st.markdown(
                f"""
                <div class="workflow-card">
                    <span class="workflow-step">{tag}</span>
                    <div style="font-weight:700;font-size:1.02rem;margin-bottom:0.35rem;">{title}</div>
                    <div style="font-size:0.88rem;opacity:0.82;line-height:1.45;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.15, 1.0])
    with left:
        st.markdown("### 🏆 Selected Best Models")
        st.info(
            f"**Regression (Final Score):** `{bundle['best_regressor_name']}`  \n"
            f"R² = **{reg_metrics['r2']:.4f}** | RMSE = **{reg_metrics['rmse']:.3f}** | MAE = **{reg_metrics['mae']:.3f}**"
        )
        st.success(
            f"**Classification (Performance Tier):** `{bundle['best_classifier_name']}`  \n"
            f"Accuracy = **{cls_metrics['accuracy'] * 100:.2f}%** | F1-Score = **{cls_metrics['f1_score']:.4f}** | "
            f"5-Fold CV = **{cls_metrics['cv_accuracy_mean'] * 100:.2f}%**"
        )
        st.markdown("#### Performance Tier Thresholds")
        st.markdown(
            """
            - **At Risk:** Score `< 50` (early intervention recommended)
            - **Average:** Score `50 – 69.9`
            - **Good:** Score `70 – 84.9`
            - **Excellent:** Score `≥ 85`
            """
        )

    with right:
        st.markdown("### 📊 Tier Distribution in Dataset")
        tier_counts = (
            df["Performance_Tier"]
            .value_counts()
            .reindex(TIER_ORDER, fill_value=0)
            .reset_index()
        )
        tier_counts.columns = ["Performance Tier", "Students"]
        fig = px.pie(
            tier_counts,
            names="Performance Tier",
            values="Students",
            hole=0.52,
            color="Performance Tier",
            color_discrete_map=TIER_COLORS,
            category_orders={"Performance Tier": TIER_ORDER},
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=20, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🗂️ Dataset Preview (First 10 Records)")
    st.dataframe(df.head(10), use_container_width=True, hide_index=True)


def render_eda_page(df: pd.DataFrame) -> None:
    """Render the interactive Exploratory Data Analysis (EDA) page."""
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.caption("Filter the dataset interactively and uncover patterns driving student exam outcomes.")

    with st.expander("🔎 Filter Dataset", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            sel_gender = st.multiselect(
                "Gender",
                options=sorted(df["Gender"].unique()),
                default=sorted(df["Gender"].unique()),
            )
        with f2:
            sel_school = st.multiselect(
                "School Type",
                options=sorted(df["School_Type"].unique()),
                default=sorted(df["School_Type"].unique()),
            )
        with f3:
            sel_internet = st.multiselect(
                "Internet Access",
                options=sorted(df["Internet_Access"].unique()),
                default=sorted(df["Internet_Access"].unique()),
            )
        with f4:
            sel_tiers = st.multiselect(
                "Performance Tier",
                options=TIER_ORDER,
                default=TIER_ORDER,
            )

    filtered = df[
        df["Gender"].isin(sel_gender)
        & df["School_Type"].isin(sel_school)
        & df["Internet_Access"].isin(sel_internet)
        & df["Performance_Tier"].isin(sel_tiers)
    ].copy()

    if filtered.empty:
        st.warning("No records match the current filters. Please broaden at least one filter selection.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Students", f"{len(filtered):,}")
    k2.metric("Mean Final Score", f"{filtered['Final_Score'].mean():.1f}")
    k3.metric("Avg Attendance", f"{filtered['Attendance_Rate'].mean():.1f}%")
    k4.metric("Avg Study Hrs/Wk", f"{filtered['Study_Hours_Per_Week'].mean():.1f}")

    tab_dist, tab_rel, tab_corr, tab_raw = st.tabs(
        ["📈 Distributions", "🔬 Relationships", "🔥 Correlations & Groups", "📋 Raw Data & Stats"]
    )

    numeric_cols = [
        "Final_Score",
        "Previous_Score",
        "Study_Hours_Per_Week",
        "Attendance_Rate",
        "Assignment_Completion_Rate",
        "Sleep_Hours_Per_Night",
        "Screen_Time_Hours_Per_Day",
        "Tutoring_Sessions_Per_Month",
        "Age",
    ]
    cat_cols = [
        "Parental_Education",
        "Gender",
        "Internet_Access",
        "Extracurricular_Activities",
        "School_Type",
        "Performance_Tier",
    ]

    with tab_dist:
        c1, c2 = st.columns(2)
        with c1:
            fig_score = px.histogram(
                filtered,
                x="Final_Score",
                color="Performance_Tier",
                nbins=30,
                marginal="box",
                color_discrete_map=TIER_COLORS,
                category_orders={"Performance_Tier": TIER_ORDER},
                title="Distribution of Final Exam Scores by Performance Tier",
                labels=PRETTY_LABELS,
            )
            fig_score.update_layout(height=400)
            st.plotly_chart(fig_score, use_container_width=True)

        with c2:
            chosen_num = st.selectbox(
                "Explore Feature Distribution",
                options=[c for c in numeric_cols if c != "Final_Score"],
                format_func=lambda c: PRETTY_LABELS.get(c, c),
            )
            fig_feat = px.histogram(
                filtered,
                x=chosen_num,
                nbins=25,
                marginal="rug",
                color_discrete_sequence=["#4f46e5"],
                title=f"Distribution of {PRETTY_LABELS.get(chosen_num, chosen_num)}",
                labels=PRETTY_LABELS,
            )
            fig_feat.update_layout(height=345)
            st.plotly_chart(fig_feat, use_container_width=True)

    with tab_rel:
        r1, r2 = st.columns([1.25, 1.0])
        with r1:
            sc_controls1, sc_controls2 = st.columns(2)
            with sc_controls1:
                x_var = st.selectbox(
                    "X-Axis Feature",
                    options=[c for c in numeric_cols if c != "Final_Score"],
                    index=1,
                    format_func=lambda c: PRETTY_LABELS.get(c, c),
                )
            with sc_controls2:
                y_var = st.selectbox(
                    "Y-Axis Feature",
                    options=numeric_cols,
                    index=0,
                    format_func=lambda c: PRETTY_LABELS.get(c, c),
                )
            fig_scatter = px.scatter(
                filtered,
                x=x_var,
                y=y_var,
                color="Performance_Tier",
                color_discrete_map=TIER_COLORS,
                category_orders={"Performance_Tier": TIER_ORDER},
                hover_data=["Student_ID", "Final_Score", "Study_Hours_Per_Week", "Attendance_Rate"],
                opacity=0.72,
                title=f"{PRETTY_LABELS.get(y_var, y_var)} vs. {PRETTY_LABELS.get(x_var, x_var)}",
                labels=PRETTY_LABELS,
            )
            fig_scatter.update_layout(height=420)
            st.plotly_chart(fig_scatter, use_container_width=True)

        with r2:
            box_cat = st.selectbox(
                "Group Final Score By",
                options=[c for c in cat_cols if c != "Performance_Tier"],
                format_func=lambda c: PRETTY_LABELS.get(c, c),
            )
            fig_box = px.box(
                filtered,
                x=box_cat,
                y="Final_Score",
                color=box_cat,
                points="outliers",
                title=f"Final Score by {PRETTY_LABELS.get(box_cat, box_cat)}",
                labels=PRETTY_LABELS,
            )
            fig_box.update_layout(height=420, showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

    with tab_corr:
        left_c, right_c = st.columns([1.2, 1.0])
        with left_c:
            st.markdown("#### Numeric Feature Correlation Matrix")
            corr_df = filtered[numeric_cols].corr(numeric_only=True)
            corr_df.index = [PRETTY_LABELS.get(c, c).replace(" (%)", "").replace(" (hrs)", "") for c in corr_df.index]
            corr_df.columns = corr_df.index

            fig_hm, ax = plt.subplots(figsize=(8.2, 6.0))
            sns.heatmap(
                corr_df,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0,
                vmin=-1,
                vmax=1,
                square=True,
                linewidths=0.6,
                cbar_kws={"shrink": 0.8},
                ax=ax,
                annot_kws={"size": 8.5},
            )
            plt.xticks(rotation=35, ha="right", fontsize=8.5)
            plt.yticks(rotation=0, fontsize=8.5)
            plt.tight_layout()
            st.pyplot(fig_hm)
            plt.close(fig_hm)

        with right_c:
            st.markdown("#### Average Final Score by Key Factor")
            group_factor = st.selectbox(
                "Select Factor",
                options=["Parental_Education", "Internet_Access", "Extracurricular_Activities", "School_Type", "Tutoring_Sessions_Per_Month"],
                format_func=lambda c: PRETTY_LABELS.get(c, c),
                key="group_factor_corr",
            )
            grouped = filtered.groupby(group_factor, as_index=False, observed=True).agg(
                Mean_Score=("Final_Score", "mean"),
                Count=("Final_Score", "count"),
            )
            if group_factor == "Parental_Education":
                edu_order = ["High School", "Some College", "Bachelor's", "Master's", "PhD"]
                grouped[group_factor] = pd.Categorical(grouped[group_factor], categories=edu_order, ordered=True)
                grouped = grouped.sort_values(group_factor)

            fig_bar = px.bar(
                grouped,
                x=group_factor,
                y="Mean_Score",
                text=grouped["Mean_Score"].round(1),
                color="Mean_Score",
                color_continuous_scale="Viridis",
                hover_data=["Count"],
                title=f"Avg. Final Score by {PRETTY_LABELS.get(group_factor, group_factor)}",
                labels={group_factor: PRETTY_LABELS.get(group_factor, group_factor), "Mean_Score": "Average Score"},
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(height=390, coloraxis_showscale=False, yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig_bar, use_container_width=True)

    with tab_raw:
        st.markdown("#### Descriptive Statistics")
        st.dataframe(filtered[numeric_cols].describe().round(2), use_container_width=True)

        st.markdown("#### Filtered Records")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Download Filtered Dataset (CSV)",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="filtered_student_dataset.csv",
            mime="text/csv",
        )


def render_prediction_page(bundle: dict[str, Any]) -> None:
    """Render the interactive single-student prediction page."""
    st.title("🎯 Predict Student Performance")
    st.caption(
        "Adjust a student's academic habits, prior performance, and background details "
        "to generate real-time score predictions, tier probabilities, and tailored advice."
    )

    if "student_preset" not in st.session_state:
        st.session_state["student_preset"] = PRESETS["Average Student"].copy()

    st.markdown("**Quick Demo Presets:**")
    p1, p2, p3, _ = st.columns([1, 1, 1, 2])
    if p1.button("⭐ High Achiever", use_container_width=True):
        st.session_state["student_preset"] = PRESETS["High Achiever"].copy()
    if p2.button("⚖️ Average Student", use_container_width=True):
        st.session_state["student_preset"] = PRESETS["Average Student"].copy()
    if p3.button("⚠️ At-Risk Student", use_container_width=True):
        st.session_state["student_preset"] = PRESETS["At-Risk Student"].copy()

    defaults = st.session_state["student_preset"]
    cat_opts = bundle["dataset_summary"]["categorical_options"]

    with st.form("prediction_form"):
        st.markdown("#### 📝 Student Input Profile")
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("**Academic & Behavioral Factors**")
            previous_score = st.slider(
                "Previous Exam Score (0–100)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["Previous_Score"]),
                step=0.5,
                help="Most recent cumulative exam score before the final assessment.",
            )
            study_hours = st.slider(
                "Study Hours per Week",
                min_value=0.0,
                max_value=45.0,
                value=float(defaults["Study_Hours_Per_Week"]),
                step=0.5,
                help="Focused self-study hours outside of scheduled class time.",
            )
            attendance_rate = st.slider(
                "Attendance Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["Attendance_Rate"]),
                step=0.5,
            )
            assignment_completion = st.slider(
                "Assignment Completion Rate (%)",
                min_value=0.0,
                max_value=100.0,
                value=float(defaults["Assignment_Completion_Rate"]),
                step=0.5,
            )
            tutoring_sessions = st.slider(
                "Tutoring Sessions per Month",
                min_value=0,
                max_value=12,
                value=int(defaults["Tutoring_Sessions_Per_Month"]),
                step=1,
            )

        with col_right:
            st.markdown("**Lifestyle & Background Factors**")
            sleep_hours = st.slider(
                "Sleep Hours per Night",
                min_value=3.0,
                max_value=11.0,
                value=float(defaults["Sleep_Hours_Per_Night"]),
                step=0.1,
            )
            screen_time = st.slider(
                "Recreational Screen Time (hrs/day)",
                min_value=0.0,
                max_value=12.0,
                value=float(defaults["Screen_Time_Hours_Per_Day"]),
                step=0.1,
            )
            age = st.number_input(
                "Student Age (years)",
                min_value=14,
                max_value=25,
                value=int(defaults["Age"]),
                step=1,
            )

            sub1, sub2 = st.columns(2)
            with sub1:
                gender = st.selectbox(
                    "Gender",
                    options=cat_opts.get("Gender", ["Female", "Male", "Other"]),
                    index=cat_opts.get("Gender", ["Female", "Male", "Other"]).index(defaults["Gender"])
                    if defaults["Gender"] in cat_opts.get("Gender", [])
                    else 0,
                )
                internet_access = st.selectbox(
                    "Internet Access at Home",
                    options=cat_opts.get("Internet_Access", ["No", "Yes"]),
                    index=cat_opts.get("Internet_Access", ["No", "Yes"]).index(defaults["Internet_Access"])
                    if defaults["Internet_Access"] in cat_opts.get("Internet_Access", [])
                    else 0,
                )
                school_type = st.selectbox(
                    "School Type",
                    options=cat_opts.get("School_Type", ["Private", "Public"]),
                    index=cat_opts.get("School_Type", ["Private", "Public"]).index(defaults["School_Type"])
                    if defaults["School_Type"] in cat_opts.get("School_Type", [])
                    else 0,
                )
            with sub2:
                edu_options = ["High School", "Some College", "Bachelor's", "Master's", "PhD"]
                parental_edu = st.selectbox(
                    "Parental Education",
                    options=edu_options,
                    index=edu_options.index(defaults["Parental_Education"])
                    if defaults["Parental_Education"] in edu_options
                    else 0,
                )
                extracurricular = st.selectbox(
                    "Extracurricular Activities",
                    options=cat_opts.get("Extracurricular_Activities", ["No", "Yes"]),
                    index=cat_opts.get("Extracurricular_Activities", ["No", "Yes"]).index(
                        defaults["Extracurricular_Activities"]
                    )
                    if defaults["Extracurricular_Activities"] in cat_opts.get("Extracurricular_Activities", [])
                    else 0,
                )

        submitted = st.form_submit_button("🔮 Predict Final Performance", type="primary", use_container_width=True)

    if submitted:
        student_input = {
            "Age": int(age),
            "Gender": gender,
            "Study_Hours_Per_Week": float(study_hours),
            "Attendance_Rate": float(attendance_rate),
            "Previous_Score": float(previous_score),
            "Sleep_Hours_Per_Night": float(sleep_hours),
            "Assignment_Completion_Rate": float(assignment_completion),
            "Tutoring_Sessions_Per_Month": int(tutoring_sessions),
            "Screen_Time_Hours_Per_Day": float(screen_time),
            "Parental_Education": parental_edu,
            "Internet_Access": internet_access,
            "Extracurricular_Activities": extracurricular,
            "School_Type": school_type,
        }

        # Explicit validation guard before inference
        if any(pd.isna(v) for v in student_input.values()):
            st.error("Invalid input detected: one or more fields are empty. Please review the form and try again.")
            return

        try:
            input_df = pd.DataFrame([student_input])[bundle["feature_columns"]]
            regressor = bundle["best_regressor"]
            classifier = bundle["best_classifier"]

            pred_score = float(np.clip(regressor.predict(input_df)[0], 0.0, 100.0))
            pred_tier = str(classifier.predict(input_df)[0])
            class_probs = classifier.predict_proba(input_df)[0]
            clf_classes = list(classifier.classes_)
            prob_map = {cls: float(p) for cls, p in zip(clf_classes, class_probs)}

            pass_prob = sum(p for cls, p in prob_map.items() if cls != "At Risk") * 100.0
            confidence = prob_map.get(pred_tier, max(prob_map.values())) * 100.0
            tier_color = TIER_COLORS.get(pred_tier, "#4f46e5")
            pass_label = "PASS" if pred_score >= 50.0 else "AT RISK / FAIL"
        except Exception as exc:
            st.error(f"An error occurred while running the prediction: {exc}")
            return

        # Warn subtly if inputs are outside typical training range
        if attendance_rate < 45 or study_hours > 40 or previous_score < 30:
            st.info(
                "ℹ️ Some entered values lie outside the core training range; predictions are extrapolated "
                "and should be interpreted with slightly lower certainty."
            )

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown("## 📌 Prediction Results")

        res_left, res_mid, res_right = st.columns([1.2, 1.0, 1.15])
        with res_left:
            st.plotly_chart(make_gauge_chart(pred_score), use_container_width=True)

        with res_mid:
            st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
            st.markdown("**Predicted Performance Tier**")
            st.markdown(
                f'<span class="tier-badge" style="background:{tier_color};">{pred_tier}</span>',
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
            st.metric("Model Confidence (Tier)", f"{confidence:.1f}%")
            st.metric("Pass Probability (Score ≥ 50)", f"{pass_prob:.1f}%", delta=pass_label)

        with res_right:
            prob_df = pd.DataFrame(
                {
                    "Performance Tier": TIER_ORDER,
                    "Probability (%)": [round(prob_map.get(t, 0.0) * 100.0, 1) for t in TIER_ORDER],
                }
            )
            fig_prob = px.bar(
                prob_df,
                x="Probability (%)",
                y="Performance Tier",
                orientation="h",
                color="Performance Tier",
                color_discrete_map=TIER_COLORS,
                text=prob_df["Probability (%)"].map(lambda v: f"{v:.1f}%"),
                title="Class Probability Breakdown",
                category_orders={"Performance Tier": TIER_ORDER[::-1]},
            )
            fig_prob.update_traces(textposition="outside")
            fig_prob.update_layout(
                height=275,
                showlegend=False,
                xaxis=dict(range=[0, 115]),
                margin=dict(l=10, r=20, t=50, b=10),
            )
            st.plotly_chart(fig_prob, use_container_width=True)

        st.plotly_chart(
            make_comparison_chart(student_input, bundle["dataset_summary"]["numeric_means"]),
            use_container_width=True,
        )

        st.markdown("### 💡 Personalized Study Recommendations")
        for kind, text in build_recommendations(student_input, pred_score):
            css_class = "warn" if kind == "warn" else ("good" if kind == "good" else "")
            st.markdown(f'<div class="rec-card {css_class}">{text}</div>', unsafe_allow_html=True)


def render_model_evaluation_page(bundle: dict[str, Any]) -> None:
    """Render the Model Evaluation & Insights page."""
    st.title("📈 Model Evaluation & Insights")
    st.caption(
        f"Models trained on `{bundle['dataset_summary']['n_rows']:,}` records "
        f"(80/20 stratified split) | Last trained: `{bundle['trained_at']}`"
    )

    tab_reg, tab_cls, tab_imp = st.tabs(
        ["📉 Regression Models", "🏷️ Classification Models", "🔍 Feature Importance"]
    )

    with tab_reg:
        st.markdown(f"#### Best Regressor: `{bundle['best_regressor_name']}`")
        rm = bundle["regression_metrics"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test R² Score", f"{rm['r2']:.4f}")
        m2.metric("Test RMSE", f"{rm['rmse']:.3f}")
        m3.metric("Test MAE", f"{rm['mae']:.3f}")
        m4.metric("5-Fold CV R²", f"{rm['cv_r2_mean']:.4f} ± {rm['cv_r2_std']:.3f}")

        reg_comp_df = pd.DataFrame(bundle["regression_comparison"])
        st.markdown("##### Model Comparison Table")
        st.dataframe(reg_comp_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            tp = bundle["test_predictions"]
            pred_df = pd.DataFrame({"Actual": tp["y_true"], "Predicted": tp["y_pred"]})
            pred_df["Residual"] = pred_df["Actual"] - pred_df["Predicted"]
            fig_ap = px.scatter(
                pred_df,
                x="Actual",
                y="Predicted",
                opacity=0.72,
                color_discrete_sequence=["#4f46e5"],
                title="Actual vs. Predicted Final Scores (Test Set)",
                labels={"Actual": "Actual Score", "Predicted": "Predicted Score"},
            )
            min_v, max_v = 20, 100
            fig_ap.add_trace(
                go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode="lines",
                    name="Ideal Fit (y = x)",
                    line=dict(color="#ef4444", dash="dash", width=2),
                )
            )
            fig_ap.update_layout(height=380)
            st.plotly_chart(fig_ap, use_container_width=True)

        with c2:
            fig_res = px.histogram(
                pred_df,
                x="Residual",
                nbins=28,
                marginal="box",
                color_discrete_sequence=["#0ea5e9"],
                title="Residual Error Distribution (Actual − Predicted)",
                labels={"Residual": "Residual (points)"},
            )
            fig_res.add_vline(x=0, line_dash="dash", line_color="#ef4444")
            fig_res.update_layout(height=380)
            st.plotly_chart(fig_res, use_container_width=True)

    with tab_cls:
        st.markdown(f"#### Best Classifier: `{bundle['best_classifier_name']}`")
        cm_metrics = bundle["classification_metrics"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Test Accuracy", f"{cm_metrics['accuracy'] * 100:.2f}%")
        k2.metric("Weighted Precision", f"{cm_metrics['precision']:.4f}")
        k3.metric("Weighted Recall", f"{cm_metrics['recall']:.4f}")
        k4.metric("Weighted F1-Score", f"{cm_metrics['f1_score']:.4f}")

        cls_comp_df = pd.DataFrame(bundle["classification_comparison"])
        st.markdown("##### Model Comparison Table")
        st.dataframe(cls_comp_df, use_container_width=True, hide_index=True)

        left, right = st.columns([1.05, 1.15])
        with left:
            cm_arr = np.array(bundle["confusion_matrix"])
            classes = bundle["class_names"]
            fig_cm = px.imshow(
                cm_arr,
                text_auto=True,
                x=classes,
                y=classes,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Tier", y="Actual Tier", color="Count"),
                title="Confusion Matrix (Held-Out Test Set)",
            )
            fig_cm.update_layout(height=390)
            st.plotly_chart(fig_cm, use_container_width=True)

        with right:
            st.markdown("##### Per-Class Performance Metrics")
            report = bundle["classification_report"]
            rows = []
            for cls in bundle["class_names"]:
                if cls in report:
                    rows.append(
                        {
                            "Performance Tier": cls,
                            "Precision": round(report[cls]["precision"], 3),
                            "Recall": round(report[cls]["recall"], 3),
                            "F1-Score": round(report[cls]["f1-score"], 3),
                            "Support": int(report[cls]["support"]),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            melted = cls_comp_df.melt(
                id_vars="Model",
                value_vars=["Accuracy", "Precision", "Recall", "F1_Score"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(
                melted,
                x="Model",
                y="Score",
                color="Metric",
                barmode="group",
                title="Classification Metrics Across Candidate Models",
            )
            fig_cmp.update_layout(height=275, yaxis=dict(range=[0.4, 1.0]), margin=dict(t=45, b=10))
            st.plotly_chart(fig_cmp, use_container_width=True)

    with tab_imp:
        st.markdown("#### Which Factors Drive Student Final Scores Most?")
        imp_df = pd.DataFrame(bundle["feature_importances"])
        if imp_df.empty:
            st.info("Feature importances are unavailable for the selected model.")
            return

        imp_df["Feature"] = imp_df["feature"].map(lambda c: PRETTY_LABELS.get(c, c))
        imp_df["Importance (%)"] = (imp_df["importance"] * 100.0).round(2)
        imp_df = imp_df.sort_values("Importance (%)", ascending=True)

        fig_imp = px.bar(
            imp_df,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            text=imp_df["Importance (%)"].map(lambda v: f"{v:.1f}%"),
            color="Importance (%)",
            color_continuous_scale="Indigo" if "indigo" in px.colors.named_colorscales() else "Purp",
            title=f"Normalized Permutation Feature Importance ({bundle['best_regressor_name']})",
        )
        fig_imp.update_traces(textposition="outside")
        fig_imp.update_layout(
            height=460,
            coloraxis_showscale=False,
            xaxis=dict(range=[0, max(imp_df["Importance (%)"].max() * 1.18, 10)]),
        )
        st.plotly_chart(fig_imp, use_container_width=True)


def render_batch_page(df: pd.DataFrame, bundle: dict[str, Any]) -> None:
    """Render the CSV batch prediction page with validation."""
    st.title("📂 Batch Prediction (CSV Upload)")
    st.caption(
        "Upload a CSV file containing multiple student records to generate bulk score predictions, "
        "performance tiers, and pass probabilities."
    )

    required_cols = bundle["feature_columns"]
    sample_df = df[["Student_ID"] + required_cols].head(5).copy()

    st.download_button(
        label="⬇️ Download Sample CSV Template",
        data=sample_df.to_csv(index=False).encode("utf-8"),
        file_name="student_batch_template.csv",
        mime="text/csv",
    )

    with st.expander("Required CSV Columns"):
        st.write(", ".join(f"`{c}`" for c in required_cols))
        st.caption("An optional `Student_ID` column is preserved in the output if present.")

    uploaded = st.file_uploader("Upload student CSV file", type=["csv"])
    if uploaded is None:
        return

    try:
        upload_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    if upload_df.empty:
        st.warning("The uploaded CSV file is empty.")
        return

    missing_cols = [c for c in required_cols if c not in upload_df.columns]
    if missing_cols:
        st.error(
            f"Missing required column(s): {', '.join(f'`{c}`' for c in missing_cols)}. "
            "Please download the sample template and ensure all columns match."
        )
        return

    X_batch = upload_df[required_cols].copy()
    if X_batch.isna().any().any():
        st.warning(
            "Missing values detected in the uploaded CSV. Numeric NaNs will be filled with dataset averages "
            "and categorical NaNs with `'Unknown'` before prediction."
        )
        for col in bundle["numeric_features"]:
            X_batch[col] = pd.to_numeric(X_batch[col], errors="coerce").fillna(
                bundle["dataset_summary"]["numeric_means"][col]
            )
        for col in bundle["categorical_features"]:
            X_batch[col] = X_batch[col].fillna("Unknown").astype(str)

    try:
        pred_scores = np.clip(bundle["best_regressor"].predict(X_batch), 0.0, 100.0).round(1)
        pred_tiers = bundle["best_classifier"].predict(X_batch)
        probs = bundle["best_classifier"].predict_proba(X_batch)
        classes = list(bundle["best_classifier"].classes_)
        max_conf = (probs.max(axis=1) * 100.0).round(1)
        at_risk_idx = classes.index("At Risk") if "At Risk" in classes else None
        pass_probs = (
            ((1.0 - probs[:, at_risk_idx]) * 100.0).round(1)
            if at_risk_idx is not None
            else np.full(len(X_batch), np.nan)
        )
    except Exception as exc:
        st.error(f"Batch prediction failed: {exc}")
        return

    result_df = upload_df.copy()
    result_df["Predicted_Final_Score"] = pred_scores
    result_df["Predicted_Tier"] = pred_tiers
    result_df["Confidence_%"] = max_conf
    result_df["Pass_Probability_%"] = pass_probs
    result_df["Predicted_Status"] = np.where(pred_scores >= 50.0, "Pass", "At Risk / Fail")

    st.success(f"Successfully scored **{len(result_df):,}** student records!")

    b1, b2, b3 = st.columns(3)
    b1.metric("Avg. Predicted Score", f"{pred_scores.mean():.1f}")
    b2.metric("Predicted Pass Rate", f"{(pred_scores >= 50.0).mean() * 100:.1f}%")
    b3.metric("At-Risk Students", f"{int((pred_tiers == 'At Risk').sum())}")

    fig_bt = px.histogram(
        result_df,
        x="Predicted_Tier",
        color="Predicted_Tier",
        color_discrete_map=TIER_COLORS,
        category_orders={"Predicted_Tier": TIER_ORDER},
        title="Predicted Performance Tier Distribution",
    )
    fig_bt.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_bt, use_container_width=True)

    st.dataframe(result_df, use_container_width=True, hide_index=True)
    st.download_button(
        label="⬇️ Download Predictions CSV",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="student_predictions.csv",
        mime="text/csv",
        type="primary",
    )


def main() -> None:
    """Application entrypoint with graceful error handling for missing artifacts."""
    if not DATA_PATH.exists() or not MODEL_PATH.exists():
        st.error(
            "⚠️ Required project files (`dataset.csv` and/or `model.pkl`) were not found."
        )
        st.markdown(
            """
            Run the training script from the project folder first:
            ```bash
            python train_model.py
            ```
            This automatically generates `dataset.csv` (if missing), trains the ML models,
            and saves `model.pkl`.
            """
        )
        st.stop()

    try:
        df = load_dataset(str(DATA_PATH))
        bundle = load_model_bundle(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Failed to load dataset or trained model artifact: {exc}")
        st.stop()

    # Sidebar Navigation
    st.sidebar.markdown("## 🎓 Student Predictor")
    st.sidebar.caption("End-to-End ML Analytics Suite")
    page = st.sidebar.radio(
        "Navigation",
        options=[
            "🏠 Home & Overview",
            "📊 Exploratory Data Analysis",
            "🎯 Predict Student Performance",
            "📈 Model Evaluation & Insights",
            "📂 Batch Prediction (CSV)",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ✅ System Status")
    st.sidebar.caption(f"**Dataset:** `{len(df):,}` rows")
    st.sidebar.caption(f"**Regressor:** `{bundle['best_regressor_name']}`")
    st.sidebar.caption(f"**Test R²:** `{bundle['regression_metrics']['r2']:.3f}`")
    st.sidebar.caption(f"**Classifier:** `{bundle['best_classifier_name']}`")
    st.sidebar.caption(f"**Accuracy:** `{bundle['classification_metrics']['accuracy'] * 100:.1f}%`")
    st.sidebar.markdown("---")
    st.sidebar.caption("Built with Python, Scikit-learn, Plotly & Streamlit")

    if page == "🏠 Home & Overview":
        render_home_page(df, bundle)
    elif page == "📊 Exploratory Data Analysis":
        render_eda_page(df)
    elif page == "🎯 Predict Student Performance":
        render_prediction_page(bundle)
    elif page == "📈 Model Evaluation & Insights":
        render_model_evaluation_page(bundle)
    elif page == "📂 Batch Prediction (CSV)":
        render_batch_page(df, bundle)


if __name__ == "__main__":
    main()
