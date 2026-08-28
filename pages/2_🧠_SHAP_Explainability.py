"""
SHAP Explainability & Feature Interpretability
==============================================
Global feature importances, local decision waterfalls, and interactive
What-If scenario simulation to see how skill adjustments influence career probabilities.
"""

import os
import sys
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import shap

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from predictor import CareerPredictor, CAREER_METADATA

st.set_page_config(
    page_title="SHAP Explainability | CareerAdvisor AI",
    page_icon="🧠",
    layout="wide"
)

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "style.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="badge-tag">🧠 Explainable AI (XAI) Engine</div>
    <div class="hero-title">SHAP Interpretability & Feature Drivers</div>
    <div class="hero-subtitle">
        Understand <em>how</em> and <em>why</em> the Ensemble model generates career trajectories. 
        Explore global model drivers, individual decision waterfalls, and run real-time <strong>"What-If" simulations</strong>.
    </div>
</div>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

try:
    predictor = CareerPredictor()
    explainer = predictor.explainer
    feature_cols = predictor.feature_cols
    classes = list(predictor.label_encoder.classes_)
except Exception as e:
    st.error(f"Error loading models for SHAP: {e}")
    st.stop()

tab_global, tab_local, tab_whatif = st.tabs(["🌐 Global Feature Importance", "🔍 Local Student Explanation", "🔮 Interactive What-If Simulator"])

with tab_global:
    st.subheader("🌐 Global Feature Influence Across All Careers")
    st.markdown("""
    TreeSHAP (SHapley Additive exPlanations) assigns an importance value to each feature by calculating 
    its marginal contribution across all possible feature subsets. Below is the global ranking of the most decisive traits.
    """)
    
    # Load background dataset
    bg_df = pd.read_csv(os.path.join(MODELS_DIR, "shap_background.csv"))
    
    # Calculate mean absolute SHAP values across background sample
    try:
        shap_bg_vals = explainer.shap_values(bg_df)
        
        # If list of arrays (one per class)
        if isinstance(shap_bg_vals, list):
            mean_abs_shap = np.mean([np.abs(c_shap).mean(axis=0) for c_shap in shap_bg_vals], axis=0)
        elif len(shap_bg_vals.shape) == 3:
            mean_abs_shap = np.abs(shap_bg_vals).mean(axis=(0, 2))
        else:
            mean_abs_shap = np.abs(shap_bg_vals).mean(axis=0)

        df_global = pd.DataFrame({
            "feature": [c.replace("_", " ").title() for c in feature_cols],
            "importance": mean_abs_shap
        }).sort_values("importance", ascending=True)

        fig_global = px.bar(
            df_global.tail(15),
            x="importance",
            y="feature",
            orientation="h",
            color="importance",
            color_continuous_scale="Viridis",
            labels={"importance": "Mean |SHAP Value| (Global Impact)", "feature": "Engineered Trait / Skill"},
            title="Top 15 Most Influential Features Driving Career Decisions"
        )
        fig_global.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=480,
            margin=dict(l=20, r=20, t=40, b=20)
        )
        st.plotly_chart(fig_global, use_container_width=True)

    except Exception as e:
        st.warning(f"Could not render full global SHAP chart: {e}")

with tab_local:
    st.subheader("🔍 Class-Specific SHAP Attribution")
    selected_career = st.selectbox("Select Target Career to Inspect Feature Sensitivities:", classes)
    career_idx = classes.index(selected_career)
    
    st.markdown(f"Key drivers that specifically push probabilities toward or away from **{selected_career}**:")
    
    # Extract class SHAP slice
    if isinstance(shap_bg_vals, list):
        class_specific_shap = np.abs(shap_bg_vals[career_idx]).mean(axis=0)
    elif len(shap_bg_vals.shape) == 3:
        class_specific_shap = np.abs(shap_bg_vals[:, :, career_idx]).mean(axis=0)
    else:
        class_specific_shap = np.abs(shap_bg_vals).mean(axis=0)

    df_class = pd.DataFrame({
        "feature": [c.replace("_", " ").title() for c in feature_cols],
        "impact": class_specific_shap
    }).sort_values("impact", ascending=True).tail(12)

    fig_class = px.bar(
        df_class,
        x="impact",
        y="feature",
        orientation="h",
        color="impact",
        color_continuous_scale="Teal",
        labels={"impact": f"Relative Influence on '{selected_career}'", "feature": "Skill / Aptitude"},
        title=f"Top Distinguishing Features for {selected_career}"
    )
    fig_class.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    st.plotly_chart(fig_class, use_container_width=True)

with tab_whatif:
    st.subheader("🔮 Interactive 'What-If' Simulation Sandbox")
    st.markdown("""
    Modify a student's skills below and observe how the ML model shifts career probabilities and SHAP attributions in real time!
    """)

    w_c1, w_c2, w_c3 = st.columns(3)
    with w_c1:
        w_math = st.slider("Math Score (What-if)", 30.0, 100.0, 75.0, step=1.0)
        w_prog = st.slider("Programming Score (What-if)", 30.0, 100.0, 80.0, step=1.0)
        w_stats = st.slider("Statistics Score (What-if)", 30.0, 100.0, 70.0, step=1.0)
    with w_c2:
        w_web = st.slider("Web Dev Score (What-if)", 30.0, 100.0, 75.0, step=1.0)
        w_network = st.slider("Networking Score (What-if)", 30.0, 100.0, 70.0, step=1.0)
        w_design = st.slider("Design Score (What-if)", 30.0, 100.0, 65.0, step=1.0)
    with w_c3:
        w_hackathons = st.slider("Hackathons (What-if)", 0, 10, 2)
        w_internships = st.slider("Internships (What-if)", 0, 5, 1)
        w_github = st.slider("GitHub Projects (What-if)", 0, 25, 6)

    test_input = {
        "student_id": "WHAT-IF-STU",
        "math_score": w_math, "programming_score": w_prog, "algorithms_score": 75.0,
        "database_score": 75.0, "web_dev_score": w_web, "statistics_score": w_stats,
        "logic_reasoning_score": 78.0, "communication_score": 75.0,
        "networking_score": w_network, "design_score": w_design,
        "problem_solving": 7, "creativity": 6, "teamwork": 7,
        "leadership_interest": 6, "research_interest": 7,
        "hackathons_count": w_hackathons, "internships_count": w_internships,
        "certifications_count": 2, "github_projects": w_github
    }

    sim_res = predictor.predict(test_input)
    sim_top3 = sim_res["top3"]

    st.markdown("#### 🎯 Simulated Predictions:")
    sc1, sc2, sc3 = st.columns(3)
    for i, (col, r) in enumerate(zip([sc1, sc2, sc3], sim_top3)):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">Rank #{r['rank']} Match</div>
                <div style="font-size:1.2rem; font-weight:700; color:#f8fafc; margin:4px 0;">{r['icon']} {r['career']}</div>
                <div class="metric-value metric-highlight" style="font-size:1.6rem;">{r['confidence']}%</div>
            </div>
            """, unsafe_allow_html=True)
