"""
Career Roadmap, Skill Gap Analyzer & Learning Pathways
======================================================
Provides structured 4-phase learning milestones, targeted certifications,
and actionable skill bridging advice for all career domains.
"""

import os
import sys
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from predictor import CAREER_METADATA

st.set_page_config(
    page_title="Roadmap & Skill Gap | CareerAdvisor AI",
    page_icon="🎓",
    layout="wide"
)

CSS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "style.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="badge-tag">🎓 Career Acceleration & Growth</div>
    <div class="hero-title">Personalized Roadmap & Skill Gap Analyzer</div>
    <div class="hero-subtitle">
        Bridge the gap between your current academic proficiencies and industry expectations. 
        Explore tailored <strong>4-phase roadmaps</strong>, recommended industry certifications, and high-impact projects.
    </div>
</div>
""", unsafe_allow_html=True)

ROADMAP_DATA = {
    "AI & Machine Learning Engineer": {
        "benchmarks": {"Math & Stats": 85, "Python/PyTorch": 90, "Algorithms": 85, "MLOps": 75, "Research": 80},
        "certifications": ["DeepLearning.AI Deep Learning Specialization", "AWS Certified Machine Learning - Specialty", "TensorFlow Developer Certificate"],
        "phases": [
            ("Phase 1: Foundations", "Master Multivariate Calculus, Linear Algebra, Probability, and Python data structures with NumPy/Pandas."),
            ("Phase 2: Core ML & Deep Learning", "Implement classic ML models (Scikit-Learn, XGBoost) and Deep Learning architectures (PyTorch/TensorFlow, CNNs, Transformers)."),
            ("Phase 3: MLOps & LLMs", "Build end-to-end pipelines with Docker, MLflow, FastAPI, LangChain, and fine-tune open-source LLMs."),
            ("Phase 4: Capstone & Portfolio", "Deploy a real-time computer vision or multimodal LLM application with low latency inference.")
        ]
    },
    "Data Scientist / Quantitative Analyst": {
        "benchmarks": {"Statistics & Math": 90, "SQL & Data Wrangling": 88, "Python/R": 85, "Business Acumen": 80, "A/B Testing": 78},
        "certifications": ["Google Advanced Data Analytics", "IBM Data Science Professional", "CQF (Certificate in Quantitative Finance)"],
        "phases": [
            ("Phase 1: Statistical Foundations", "Probability distributions, hypothesis testing, regression analysis, and exploratory data analysis."),
            ("Phase 2: Predictive Modeling", "Time-series forecasting (ARIMA/Prophet), customer segmentation, and feature engineering."),
            ("Phase 3: Big Data & Experimentation", "Distributed SQL querying, PySpark, causal inference, and A/B test experimentation design."),
            ("Phase 4: Business Strategy Capstone", "Deliver data-driven ROI models and executive decision dashboards.")
        ]
    },
    "Full Stack Web Developer": {
        "benchmarks": {"Frontend (React/TS)": 90, "Backend (Node/Python)": 88, "Databases": 82, "System Design": 80, "DevOps Basics": 75},
        "certifications": ["Meta Full-Stack Developer Professional", "AWS Certified Developer - Associate", "MongoDB Certified Developer"],
        "phases": [
            ("Phase 1: Modern Web Core", "HTML5, modern CSS/Tailwind, JavaScript ES6+, and TypeScript fundamentals."),
            ("Phase 2: Full-Stack Architecture", "React/Next.js frontend with Node.js/FastAPI backend, RESTful & GraphQL APIs."),
            ("Phase 3: Database & Auth", "PostgreSQL, Redis caching, authentication (JWT/OAuth2), and state management."),
            ("Phase 4: Production Deployment", "Microservices, Docker containerization, CI/CD automation, and cloud hosting.")
        ]
    },
    "Cybersecurity Specialist": {
        "benchmarks": {"Networking Protocols": 92, "Linux & Scripting": 85, "Ethical Hacking": 82, "Cryptography": 78, "SIEM Tools": 75},
        "certifications": ["CompTIA Security+", "Certified Ethical Hacker (CEH)", "Offensive Security Certified Professional (OSCP)"],
        "phases": [
            ("Phase 1: Networking & OS", "TCP/IP models, packet inspection (Wireshark), Linux administration, and bash/Python scripting."),
            ("Phase 2: Security Assessment", "Vulnerability scanning (Nessus), OWASP Top 10, penetration testing, and access control."),
            ("Phase 3: Incident Response & SIEM", "SOC operations, Splunk/ELK logging, threat intelligence, and digital forensics."),
            ("Phase 4: Advanced Hardening", "Red Team/Blue Team capture the flag (CTF) challenges and cloud security compliance.")
        ]
    },
    "Cloud & DevOps Engineer": {
        "benchmarks": {"Linux & Scripting": 88, "Containerization (Docker/K8s)": 90, "CI/CD & Git": 85, "Terraform/IaC": 82, "Cloud (AWS/GCP)": 88},
        "certifications": ["AWS Certified Solutions Architect", "Certified Kubernetes Administrator (CKA)", "HashiCorp Certified: Terraform Associate"],
        "phases": [
            ("Phase 1: Linux & Networking", "Advanced Linux shell scripting, networking topologies, Git workflow mastery."),
            ("Phase 2: Containers & Kubernetes", "Docker container optimization, multi-node Kubernetes cluster orchestration."),
            ("Phase 3: Infrastructure as Code", "Automated provisioning with Terraform, Ansible configuration, GitHub Actions CI/CD."),
            ("Phase 4: Cloud Reliability & Observability", "Prometheus/Grafana monitoring, disaster recovery, and auto-scaling architectures.")
        ]
    }
}

# Add default fallback for other classes
for c_name in CAREER_METADATA.keys():
    if c_name not in ROADMAP_DATA:
        ROADMAP_DATA[c_name] = {
            "benchmarks": {"Domain Core": 88, "Technical Tools": 85, "Communication": 82, "Problem Solving": 80, "Experience": 75},
            "certifications": ["Industry Professional Certificate", "Google Cloud Associate", "Specialized Domain Credential"],
            "phases": [
                ("Phase 1: Foundations", "Build core academic and analytical competence in the domain."),
                ("Phase 2: Technical Mastery", "Learn modern industry tools, software suites, and frameworks."),
                ("Phase 3: Real-World Applications", "Participate in hackathons, open-source projects, and industry internships."),
                ("Phase 4: Portfolio & Career Placement", "Develop high-visibility portfolio projects and pass technical interviews.")
            ]
        }

selected_career = st.selectbox("🎯 Select Career Path for In-Depth Roadmap:", list(ROADMAP_DATA.keys()))
c_meta = CAREER_METADATA.get(selected_career, {})
c_roadmap = ROADMAP_DATA[selected_career]

# Overview Card
st.markdown(f"""
<div class="recommendation-card recommendation-rank-1">
    <div class="career-title" style="font-size:1.4rem;">
        <span>{c_meta.get('icon', '🎓')} {selected_career}</span>
    </div>
    <p style="color:#cbd5e1; font-size:0.95rem; margin-top:8px;">{c_meta.get('description', '')}</p>
    <div style="font-size:0.85rem; color:#94a3b8; margin-top:8px;">
        <strong>💼 Average Salary Range:</strong> {c_meta.get('salary', '$110,000+')}<br>
        <strong>📈 Market Growth:</strong> {c_meta.get('demand', 'High Growth')}
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 4-Phase Learning Milestones
st.subheader("🗺️ 4-Phase Step-by-Step Learning Pathway")
mcol1, mcol2 = st.columns(2)

for i, (p_title, p_desc) in enumerate(c_roadmap["phases"]):
    target_col = mcol1 if i % 2 == 0 else mcol2
    with target_col:
        st.markdown(f"""
        <div class="metric-card" style="margin-bottom:1rem; border-left:4px solid #6366f1;">
            <div class="metric-label" style="color:#818cf8; font-size:0.9rem;">{p_title}</div>
            <div style="font-size:0.92rem; color:#e2e8f0; line-height:1.6; margin-top:6px;">{p_desc}</div>
        </div>
        """, unsafe_allow_html=True)

# Recommended Certifications & Skills
st.markdown("<br>", unsafe_allow_html=True)
scol1, scol2 = st.columns([1, 1])

with scol1:
    st.subheader("📜 Top Industry Certifications")
    for cert in c_roadmap["certifications"]:
        st.markdown(f"""
        <div style="background:rgba(30,41,59,0.5); padding:10px 14px; border-radius:10px; margin-bottom:8px; border:1px solid rgba(255,255,255,0.06); display:flex; align-items:center; gap:10px;">
            <span style="font-size:1.2rem;">🏅</span>
            <span style="color:#f8fafc; font-weight:600; font-size:0.9rem;">{cert}</span>
        </div>
        """, unsafe_allow_html=True)

with scol2:
    st.subheader("🎯 Target Skill Benchmark Profile")
    b_skills = list(c_roadmap["benchmarks"].keys())
    b_vals = list(c_roadmap["benchmarks"].values())
    
    fig_bench = go.Figure(go.Bar(
        x=b_vals,
        y=b_skills,
        orientation='h',
        marker=dict(color='#6366f1'),
        text=[f"{v}/100" for v in b_vals],
        textposition='auto'
    ))
    fig_bench.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=10, r=10, t=20, b=20),
        xaxis=dict(range=[0, 100], title="Target Proficiency Score")
    )
    st.plotly_chart(fig_bench, use_container_width=True)
