import os
import sys
import json
import joblib
import numpy as np
import pandas as pd

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

try:
    from feature_engineering import build_features, get_feature_column_names
except ImportError:
    from src.feature_engineering import build_features, get_feature_column_names

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

CAREER_METADATA = {
    "AI & Machine Learning Engineer": {
        "icon": "🤖",
        "description": "Architects neural networks, deep learning models, LLMs, and predictive AI systems.",
        "skills": ["Python", "PyTorch/TensorFlow", "Math & Linear Algebra", "MLOps", "Algorithms"],
        "industry_demand": "Extremely High (38% YoY Growth)",
        "avg_salary": "$135,000 - $185,000"
    },
    "Data Scientist / Quantitative Analyst": {
        "icon": "📈",
        "description": "Applies advanced statistical modeling, hypothesis testing, and quantitative research to solve complex problems.",
        "skills": ["Statistics", "R / Python", "SQL", "Predictive Modeling", "Hypothesis Testing"],
        "industry_demand": "High (26% YoY Growth)",
        "avg_salary": "$125,000 - $170,000"
    },
    "Full Stack Web Developer": {
        "icon": "💻",
        "description": "Designs and builds end-to-end modern web applications, scalable APIs, and interactive frontends.",
        "skills": ["JavaScript / React", "Node.js / Python", "REST/GraphQL APIs", "Databases", "System Design"],
        "industry_demand": "Very High (22% YoY Growth)",
        "avg_salary": "$110,000 - $155,000"
    },
    "Cybersecurity Specialist": {
        "icon": "🛡️",
        "description": "Protects critical infrastructure, audits network security, performs threat modeling and vulnerability testing.",
        "skills": ["Network Protocols", "Ethical Hacking", "Cryptography", "Security Information & Event Mgmt", "Linux"],
        "industry_demand": "Critical (32% YoY Growth)",
        "avg_salary": "$120,000 - $165,000"
    },
    "Cloud & DevOps Engineer": {
        "icon": "☁️",
        "description": "Automates CI/CD deployment pipelines, provisions cloud infrastructure (AWS/GCP/Azure), and maintains reliability.",
        "skills": ["Docker / Kubernetes", "Terraform / IaC", "AWS / Azure", "CI/CD Pipelines", "Linux Systems"],
        "industry_demand": "Very High (28% YoY Growth)",
        "avg_salary": "$130,000 - $175,000"
    },
    "Product Manager / Tech Lead": {
        "icon": "🧭",
        "description": "Bridges engineering, user design, and business strategy to define product vision and lead cross-functional teams.",
        "skills": ["Product Strategy", "Agile & Scrum", "User Research", "Communication", "Data Analytics"],
        "industry_demand": "High (20% YoY Growth)",
        "avg_salary": "$125,000 - $180,000"
    },
    "UI/UX & Frontend Designer": {
        "icon": "🎨",
        "description": "Crafts intuitive, responsive user experiences, wireframes, interactive design systems, and frontend interfaces.",
        "skills": ["Figma / Design Systems", "CSS / Tailwind", "User Psychology", "Responsive Layouts", "Prototyping"],
        "industry_demand": "Moderate-High (18% YoY Growth)",
        "avg_salary": "$95,000 - $140,000"
    },
    "Big Data & Systems Engineer": {
        "icon": "⚡",
        "description": "Constructs high-throughput distributed data pipelines, ETL engines, data lakes, and streaming architectures.",
        "skills": ["Spark / Hadoop", "Kafka", "Data Warehousing", "Distributed Systems", "SQL / NoSQL"],
        "industry_demand": "High (24% YoY Growth)",
        "avg_salary": "$128,000 - $172,000"
    },
    "Mobile Applications Developer": {
        "icon": "📱",
        "description": "Builds high-performance native and cross-platform applications for iOS and Android devices.",
        "skills": ["Flutter / React Native", "Swift / Kotlin", "Mobile UI", "Offline Storage", "App Store Deployment"],
        "industry_demand": "High (21% YoY Growth)",
        "avg_salary": "$105,000 - $150,000"
    },
    "Business Intelligence Analyst": {
        "icon": "📊",
        "description": "Translates organizational data into executive dashboards, KPI monitors, and strategic market insights.",
        "skills": ["PowerBI / Tableau", "SQL Querying", "Data Storytelling", "Excel Modeling", "Business Strategy"],
        "industry_demand": "Moderate-High (19% YoY Growth)",
        "avg_salary": "$90,000 - $135,000"
    }
}

class CareerPredictor:
    def __init__(self):
        self.ensemble = joblib.load(os.path.join(MODELS_DIR, "ensemble_model.joblib"))
        self.label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
        self.xgb_model = joblib.load(os.path.join(MODELS_DIR, "xgb_model.joblib"))
        self.explainer = joblib.load(os.path.join(MODELS_DIR, "shap_explainer.joblib"))
        with open(os.path.join(MODELS_DIR, "feature_columns.json"), "r") as f:
            self.feature_cols = json.load(f)

    def predict(self, raw_input_dict: dict) -> dict:
        """
        Executes prediction pipeline on single student record.
        Returns Top 3 recommendations, full class probabilities, and SHAP attributions.
        """
        # Convert input dictionary to DataFrame
        input_df = pd.DataFrame([raw_input_dict])
        
        # Apply Feature Engineering
        feats_df = build_features(input_df)
        X_input = feats_df[self.feature_cols]

        # Ensemble prediction probabilities
        probs = self.ensemble.predict_proba(X_input)[0]
        
        # Sort indices by confidence
        sorted_indices = np.argsort(probs)[::-1]
        
        # Top 3 recommendations
        top3 = []
        for rank, idx in enumerate(sorted_indices[:3], start=1):
            career_name = self.label_encoder.classes_[idx]
            conf = float(probs[idx])
            meta = CAREER_METADATA.get(career_name, {})
            top3.append({
                "rank": rank,
                "career": career_name,
                "confidence": round(conf * 100, 1),
                "icon": meta.get("icon", "💼"),
                "description": meta.get("description", ""),
                "skills": meta.get("skills", []),
                "demand": meta.get("industry_demand", "High"),
                "salary": meta.get("avg_salary", "$100,000+")
            })

        # All classes probability list
        all_probs = []
        for idx in sorted_indices:
            all_probs.append({
                "career": self.label_encoder.classes_[idx],
                "confidence": round(float(probs[idx]) * 100, 1)
            })

        # Local SHAP Explanation for Top-1 Career
        top1_class_idx = sorted_indices[0]
        shap_values_raw = self.explainer(X_input)
        
        # Extract SHAP contributions for the top class
        if len(shap_values_raw.values.shape) == 3:
            # (1, num_features, num_classes)
            class_shap = shap_values_raw.values[0, :, top1_class_idx]
        else:
            class_shap = shap_values_raw.values[0]

        # Create sorted feature impacts
        feature_impacts = []
        for col_name, shap_val, feat_val in zip(self.feature_cols, class_shap, X_input.iloc[0]):
            feature_impacts.append({
                "feature": col_name.replace("_", " ").title(),
                "shap_value": round(float(shap_val), 4),
                "feature_value": round(float(feat_val), 2),
                "impact_type": "Positive" if shap_val > 0 else "Negative"
            })
        
        # Sort by absolute SHAP magnitude
        feature_impacts.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

        return {
            "top3": top3,
            "all_probabilities": all_probs,
            "top_shap_drivers": feature_impacts[:8],
            "engineered_features": feats_df.to_dict(orient="records")[0]
        }
