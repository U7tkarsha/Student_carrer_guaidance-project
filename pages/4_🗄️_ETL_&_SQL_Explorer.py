"""
ETL Pipeline & SQLite Database Explorer
=======================================
Inspect raw and cleaned tables, explore schemas, and run live interactive SQL queries
against the student career database.
"""

import os
import sqlite3
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="ETL & SQL Explorer | CareerAdvisor AI",
    page_icon="🗄️",
    layout="wide"
)

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "style.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="badge-tag">🗄️ Data Engineering & Pipeline</div>
    <div class="hero-title">ETL Pipeline & SQL Database Console</div>
    <div class="hero-subtitle">
        Inspect the extraction, cleaning, and transformation stages of the student cohort. 
        Execute <strong>live interactive SQL queries</strong> directly against the SQLite database (<code>student_careers.db</code>).
    </div>
</div>
""", unsafe_allow_html=True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "student_careers.db")

if not os.path.exists(DB_PATH):
    st.error("SQLite database not found. Please run the ETL pipeline first.")
    st.stop()

tab_sql, tab_data, tab_fe = st.tabs(["💻 Interactive SQL Console", "📑 Raw vs Cleaned Records", "⚙️ Feature Engineering Specs"])

with tab_sql:
    st.subheader("💻 Interactive SQLite Query Console")
    
    # Preset sample queries
    sample_queries = {
        "1. Average Marks by Career Track": """
SELECT 
    recommended_career,
    ROUND(AVG(math_score), 1) AS avg_math,
    ROUND(AVG(programming_score), 1) AS avg_prog,
    ROUND(AVG(statistics_score), 1) AS avg_stats,
    ROUND(AVG(communication_score), 1) AS avg_comm,
    COUNT(*) AS total_students
FROM cleaned_students
GROUP BY recommended_career
ORDER BY avg_prog DESC;
        """.strip(),
        
        "2. Top Hackathon Performers & Their Careers": """
SELECT 
    student_id,
    recommended_career,
    hackathons_count,
    github_projects,
    programming_score,
    problem_solving
FROM cleaned_students
WHERE hackathons_count >= 4
ORDER BY hackathons_count DESC, github_projects DESC
LIMIT 10;
        """.strip(),
        
        "3. Psychometric Leadership vs Product Management": """
SELECT 
    recommended_career,
    ROUND(AVG(leadership_interest), 2) AS avg_leadership,
    ROUND(AVG(teamwork), 2) AS avg_teamwork,
    ROUND(AVG(communication_score), 1) AS avg_comm
FROM cleaned_students
GROUP BY recommended_career
ORDER BY avg_leadership DESC;
        """.strip()
    }
    
    selected_sample = st.selectbox("⚡ Load Pre-built SQL Query Template:", list(sample_queries.keys()))
    query_text = st.text_area("SQL Query Editor:", value=sample_queries[selected_sample], height=150)
    
    if st.button("▶️ Execute SQL Query", use_container_width=True):
        try:
            conn = sqlite3.connect(DB_PATH)
            df_result = pd.read_sql(query_text, conn)
            conn.close()
            
            st.success(f"Query returned {len(df_result)} row(s) successfully!")
            st.dataframe(df_result, use_container_width=True)
            
            # Auto chart if aggregation
            if len(df_result) > 1 and len(df_result.columns) >= 2 and isinstance(df_result.iloc[0, 1], (int, float, np.number)):
                num_col = df_result.columns[1]
                cat_col = df_result.columns[0]
                fig_sql = px.bar(
                    df_result, x=cat_col, y=num_col, color=num_col,
                    color_continuous_scale="Purples",
                    title=f"Visualized Result: {num_col} by {cat_col}"
                )
                fig_sql.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_sql, use_container_width=True)

        except Exception as e:
            st.error(f"SQL Execution Error: {e}")

with tab_data:
    st.subheader("📑 Database Tables & Schema")
    conn = sqlite3.connect(DB_PATH)
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Table: `raw_students` (Pre-Cleaning)")
        st.caption("Contains raw records with injected missing values and noise.")
        df_raw = pd.read_sql("SELECT * FROM raw_students LIMIT 50", conn)
        st.dataframe(df_raw, height=300, use_container_width=True)

    with c2:
        st.markdown("#### Table: `cleaned_students` (Post-Cleaning)")
        st.caption("Imputed numerical columns, clamped boundaries, validated schemas.")
        df_clean = pd.read_sql("SELECT * FROM cleaned_students LIMIT 50", conn)
        st.dataframe(df_clean, height=300, use_container_width=True)
    
    conn.close()

with tab_fe:
    st.subheader("⚙️ Feature Engineering Mathematical Specifications")
    st.markdown("""
    To maximize signal-to-noise ratio and provide our **RF + XGBoost ensemble** with optimal decision boundaries, 
    the pipeline computes the following high-order feature transformations:
    """)

    st.markdown("""
    1. **AI/ML Aptitude Composite**:
       $$\\text{AI\\_ML\\_Aptitude} = \\left(0.35 \\times \\text{Math} + 0.35 \\times \\text{Stats} + 0.30 \\times \\text{Algo}\\right) / 100 \\times \\frac{\\text{Problem Solving} + \\text{Research}}{2}$$

    2. **Full-Stack Competency Index**:
       $$\\text{FullStack\\_Aptitude} = \\left(0.45 \\times \\text{Web} + 0.35 \\times \\text{DB} + 0.20 \\times \\text{Prog}\\right) / 100 \\times \\sqrt{\\text{GitHub Projects} + 1}$$

    3. **Leadership & Consulting Index**:
       $$\\text{Leadership\\_Index} = \\left(0.50 \\times \\text{Comm} + 0.50 \\times \\text{Logic}\\right) / 100 \\times \\frac{\\text{Leadership} + \\text{Teamwork}}{2}$$

    4. **Cybersecurity & Systems Index**:
       $$\\text{Systems\\_Security} = \\left(0.55 \\times \\text{Networking} + 0.25 \\times \\text{Logic} + 0.20 \\times \\text{Algo}\\right) / 100 \\times \\frac{\\text{Problem Solving}}{10}$$

    5. **Experience Multiplier**:
       $$\\text{Exp\\_Multiplier} = 1.0 + 0.15 \\times \\text{Internships} + 0.08 \\times \\text{Certifications} + 0.05 \\times \\text{Hackathons}$$
    """)
