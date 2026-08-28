"""
Live Career Recommendation & Inference Interface
=================================================
Allows users to enter academic marks, psychometrics, and practical experience
to receive Top 3 career recommendations with confidence scores, radar skill comparisons,
and SHAP key drivers.
"""

import os
import sys
import json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add src to pythonpath
SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from predictor import CareerPredictor, CAREER_METADATA

st.set_page_config(
    page_title="Career Predictor | CareerAdvisor AI",
    page_icon="🎯",
    layout="wide"
)

# Load CSS
CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "style.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="badge-tag">🎯 Real-Time ML Inference Engine</div>
    <div class="hero-title">Student Profile & Career Recommendation</div>
    <div class="hero-subtitle">
        Enter academic marks, psychometric aptitudes, and practical experience to receive 
        the <strong>Top 3 matched career trajectories</strong> with probability confidence scores.
    </div>
</div>
""", unsafe_allow_html=True)

# Preset Profiles for 1-Click Testing
st.markdown("##### ⚡ Quick Preset Test Profiles")
preset_cols = st.columns(4)

default_vals = {
    "math": 88.0, "prog": 92.0, "algo": 89.0, "db": 80.0, "web": 75.0,
    "stats": 90.0, "logic": 88.0, "comm": 78.0, "network": 72.0, "design": 65.0,
    "prob_solve": 9, "creativity": 7, "teamwork": 8, "leadership": 7, "research": 9,
    "hackathons": 4, "internships": 2, "certifications": 3, "github": 12
}

if preset_cols[0].button("🤖 AI / ML Aspirant", use_container_width=True):
    st.session_state["p_math"] = 94.0; st.session_state["p_prog"] = 92.0
    st.session_state["p_algo"] = 90.0; st.session_state["p_stats"] = 95.0
    st.session_state["p_research"] = 9; st.session_state["p_ps"] = 9
    st.session_state["p_hackathons"] = 4; st.session_state["p_github"] = 14

if preset_cols[1].button("💻 Full-Stack Dev", use_container_width=True):
    st.session_state["p_web"] = 95.0; st.session_state["p_db"] = 90.0
    st.session_state["p_prog"] = 92.0; st.session_state["p_github"] = 18
    st.session_state["p_hackathons"] = 5; st.session_state["p_stats"] = 65.0

if preset_cols[2].button("🛡️ Cyber Security", use_container_width=True):
    st.session_state["p_network"] = 96.0; st.session_state["p_logic"] = 90.0
    st.session_state["p_algo"] = 82.0; st.session_state["p_ps"] = 9
    st.session_state["p_certifications"] = 4; st.session_state["p_math"] = 75.0

if preset_cols[3].button("🧭 Product Manager", use_container_width=True):
    st.session_state["p_comm"] = 96.0; st.session_state["p_lead"] = 10
    st.session_state["p_team"] = 9; st.session_state["p_design"] = 80.0
    st.session_state["p_stats"] = 78.0; st.session_state["p_prog"] = 65.0

st.markdown("<br>", unsafe_allow_html=True)

# Main Input Form
with st.form("career_input_form"):
    tab1, tab2, tab3 = st.tabs(["📚 Academic Grades (0 - 100)", "🧠 Psychometrics & Aptitudes (1 - 10)", "🚀 Experience & Extracurriculars"])
    
    with tab1:
        c1, c2, c3 = st.columns(3)
        with c1:
            math_score = st.slider("Math Score", 30.0, 100.0, float(st.session_state.get("p_math", 85.0)), step=0.5)
            prog_score = st.slider("Programming Score", 30.0, 100.0, float(st.session_state.get("p_prog", 88.0)), step=0.5)
            algo_score = st.slider("Algorithms & Data Structures", 30.0, 100.0, float(st.session_state.get("p_algo", 84.0)), step=0.5)
            db_score = st.slider("Database Systems", 30.0, 100.0, float(st.session_state.get("p_db", 78.0)), step=0.5)
        with c2:
            web_score = st.slider("Web Development Score", 30.0, 100.0, float(st.session_state.get("p_web", 75.0)), step=0.5)
            stats_score = st.slider("Statistics & Probability", 30.0, 100.0, float(st.session_state.get("p_stats", 86.0)), step=0.5)
            logic_score = st.slider("Logical Reasoning", 30.0, 100.0, float(st.session_state.get("p_logic", 82.0)), step=0.5)
            comm_score = st.slider("Communication Skills", 30.0, 100.0, float(st.session_state.get("p_comm", 78.0)), step=0.5)
        with c3:
            network_score = st.slider("Computer Networks", 30.0, 100.0, float(st.session_state.get("p_network", 70.0)), step=0.5)
            design_score = st.slider("UI/UX & Design Basics", 30.0, 100.0, float(st.session_state.get("p_design", 65.0)), step=0.5)

    with tab2:
        p1, p2 = st.columns(2)
        with p1:
            prob_solve = st.slider("Problem Solving Proficiency", 1, 10, int(st.session_state.get("p_ps", 8)))
            creativity = st.slider("Creativity & Ideation", 1, 10, int(st.session_state.get("p_creat", 7)))
            teamwork = st.slider("Teamwork & Collaboration", 1, 10, int(st.session_state.get("p_team", 8)))
        with p2:
            leadership = st.slider("Leadership & Initiative", 1, 10, int(st.session_state.get("p_lead", 7)))
            research = st.slider("Research & Curiosity Interest", 1, 10, int(st.session_state.get("p_research", 8)))

    with tab3:
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            hackathons = st.number_input("Hackathons Participated", min_value=0, max_value=20, value=int(st.session_state.get("p_hackathons", 3)))
        with e2:
            internships = st.number_input("Completed Internships", min_value=0, max_value=10, value=int(st.session_state.get("p_internships", 1)))
        with e3:
            certifications = st.number_input("Technical Certifications", min_value=0, max_value=15, value=int(st.session_state.get("p_certifications", 2)))
        with e4:
            github = st.number_input("Public GitHub Projects", min_value=0, max_value=50, value=int(st.session_state.get("p_github", 8)))

    st.markdown("<br>", unsafe_allow_html=True)
    submit_btn = st.form_submit_button("🚀 Generate Top 3 Career Recommendations", use_container_width=True)

# Run Inference
if submit_btn:
    raw_input = {
        "student_id": "CURRENT-USER",
        "math_score": math_score,
        "programming_score": prog_score,
        "algorithms_score": algo_score,
        "database_score": db_score,
        "web_dev_score": web_score,
        "statistics_score": stats_score,
        "logic_reasoning_score": logic_score,
        "communication_score": comm_score,
        "networking_score": network_score,
        "design_score": design_score,
        "problem_solving": prob_solve,
        "creativity": creativity,
        "teamwork": teamwork,
        "leadership_interest": leadership,
        "research_interest": research,
        "hackathons_count": hackathons,
        "internships_count": internships,
        "certifications_count": certifications,
        "github_projects": github
    }

    try:
        predictor = CareerPredictor()
        results = predictor.predict(raw_input)
        
        st.markdown("---")
        st.markdown("### 🏆 Top 3 Recommended Career Paths")

        top3 = results["top3"]
        rank_classes = ["recommendation-rank-1", "recommendation-rank-2", "recommendation-rank-3"]
        
        rcol1, rcol2, rcol3 = st.columns(3)
        for i, (rec, col, rank_css) in enumerate(zip(top3, [rcol1, rcol2, rcol3], rank_classes)):
            with col:
                st.markdown(f"""
                <div class="recommendation-card {rank_css}">
                    <div style="font-size:0.8rem; text-transform:uppercase; font-weight:700; color:#94a3b8; margin-bottom:4px;">
                        Rank #{rec['rank']} Match
                    </div>
                    <div class="career-title" style="font-size:1.25rem;">
                        <span>{rec['icon']} {rec['career']}</span>
                    </div>
                    <div style="margin: 0.8rem 0;">
                        <span class="career-score-pill" style="font-size:1.1rem; font-weight:800;">
                            {rec['confidence']}% Confidence
                        </span>
                    </div>
                    <p style="font-size:0.88rem; color:#cbd5e1; min-height:60px; line-height:1.5;">
                        {rec['description']}
                    </p>
                    <div style="font-size:0.8rem; color:#94a3b8; margin-top:8px;">
                        <strong>💼 Avg Salary:</strong> {rec['salary']}<br>
                        <strong>📈 Market Demand:</strong> {rec['demand']}
                    </div>
                    <div class="badge-cloud" style="margin-top:12px;">
                        {' '.join([f"<span class='skill-badge'>{s}</span>" for s in rec['skills'][:3]])}
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        
        # Charts Row
        chart_col1, chart_col2 = st.columns([1, 1])

        with chart_col1:
            st.subheader("📊 Probability Breakdown (All Careers)")
            df_probs = pd.DataFrame(results["all_probabilities"])
            fig_bar = px.bar(
                df_probs,
                x="confidence",
                y="career",
                orientation="h",
                color="confidence",
                color_continuous_scale="Purples",
                labels={"confidence": "Confidence Score (%)", "career": "Career Specialization"},
                text="confidence"
            )
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=380,
                margin=dict(l=10, r=10, t=20, b=20),
                yaxis={'categoryorder':'total ascending'}
            )
            fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            st.plotly_chart(fig_bar, use_container_width=True)

        with chart_col2:
            st.subheader("🕸️ Candidate Skill Competency Radar")
            categories = ['Math', 'Programming', 'Algorithms', 'Databases', 'Web', 'Statistics', 'Networks', 'Design', 'Communication']
            values = [math_score, prog_score, algo_score, db_score, web_score, stats_score, network_score, design_score, comm_score]
            
            fig_radar = go.Figure()
            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                fillcolor='rgba(99, 102, 241, 0.35)',
                line=dict(color='#818cf8', width=2),
                name='Student Profile'
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 100], color='#94a3b8'),
                    bgcolor='rgba(15, 23, 42, 0.4)'
                ),
                showlegend=False,
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                height=380,
                margin=dict(l=40, r=40, t=30, b=30)
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # Local SHAP Key Drivers
        st.subheader("🧠 Local SHAP Attribution (Why this Top Match?)")
        st.caption(f"Top feature influences driving the prediction for **{top3[0]['career']}**:")
        
        shap_drivers = results["top_shap_drivers"]
        df_shap = pd.DataFrame(shap_drivers)
        
        colors = ['#10b981' if t == 'Positive' else '#f43f5e' for t in df_shap["impact_type"]]
        fig_shap = go.Figure(go.Bar(
            x=df_shap["shap_value"],
            y=df_shap["feature"],
            orientation='h',
            marker=dict(color=colors),
            text=[f"{val:+.3f}" for val in df_shap["shap_value"]],
            textposition='auto'
        ))
        fig_shap.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=10, r=10, t=20, b=20),
            yaxis={'categoryorder':'total ascending'},
            xaxis_title="SHAP Value (Contribution to Prediction Probability)"
        )
        st.plotly_chart(fig_shap, use_container_width=True)

    except Exception as e:
        st.error(f"Error executing prediction engine: {str(e)}. Ensure training pipeline has completed.")
