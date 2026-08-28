"""
Feature Engineering Module for Student Career Recommendation
============================================================
Creates composite domain competencies, skill ratios, and interaction metrics.
"""

import os
import numpy as np
import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transforms clean student records into feature-engineered tabular data.
    """
    feat_df = df.copy()

    # 1. Domain Aptitude Composite Indices
    feat_df["ai_ml_aptitude"] = (
        (0.35 * feat_df["math_score"] + 0.35 * feat_df["statistics_score"] + 0.30 * feat_df["algorithms_score"]) / 100.0
    ) * (feat_df["problem_solving"] + feat_df["research_interest"]) / 2.0

    feat_df["fullstack_aptitude"] = (
        (0.45 * feat_df["web_dev_score"] + 0.35 * feat_df["database_score"] + 0.20 * feat_df["programming_score"]) / 100.0
    ) * np.sqrt(feat_df["github_projects"] + 1.0)

    feat_df["leadership_consulting_index"] = (
        (0.50 * feat_df["communication_score"] + 0.50 * feat_df["logic_reasoning_score"]) / 100.0
    ) * (feat_df["leadership_interest"] + feat_df["teamwork"]) / 2.0

    feat_df["systems_security_index"] = (
        (0.55 * feat_df["networking_score"] + 0.25 * feat_df["logic_reasoning_score"] + 0.20 * feat_df["algorithms_score"]) / 100.0
    ) * (feat_df["problem_solving"] / 10.0)

    feat_df["ui_ux_creative_index"] = (
        (feat_df["design_score"] / 100.0) * (feat_df["creativity"] / 10.0)
    )

    feat_df["quant_analytics_index"] = (
        (0.60 * feat_df["statistics_score"] + 0.40 * feat_df["math_score"]) / 100.0
    ) * (feat_df["research_interest"] / 10.0)

    # 2. Aggregations & Ratios
    feat_df["stem_avg_score"] = feat_df[[
        "math_score", "programming_score", "algorithms_score",
        "database_score", "statistics_score", "networking_score"
    ]].mean(axis=1)

    feat_df["soft_skill_avg"] = (
        feat_df["communication_score"] + 
        feat_df["problem_solving"] * 10.0 + 
        feat_df["teamwork"] * 10.0 + 
        feat_df["leadership_interest"] * 10.0
    ) / 4.0

    feat_df["tech_to_creative_ratio"] = (
        (feat_df["programming_score"] + feat_df["algorithms_score"] + 1.0) /
        (feat_df["design_score"] + feat_df["creativity"] * 10.0 + 1.0)
    )

    feat_df["experience_multiplier"] = (
        1.0 + 
        0.15 * feat_df["internships_count"] + 
        0.08 * feat_df["certifications_count"] + 
        0.05 * feat_df["hackathons_count"]
    )

    return feat_df

def get_feature_column_names():
    """
    Returns the list of final model input feature names.
    """
    return [
        "math_score", "programming_score", "algorithms_score", "database_score",
        "web_dev_score", "statistics_score", "logic_reasoning_score",
        "communication_score", "networking_score", "design_score",
        "problem_solving", "creativity", "teamwork", "leadership_interest", "research_interest",
        "hackathons_count", "internships_count", "certifications_count", "github_projects",
        "ai_ml_aptitude", "fullstack_aptitude", "leadership_consulting_index",
        "systems_security_index", "ui_ux_creative_index", "quant_analytics_index",
        "stem_avg_score", "soft_skill_avg", "tech_to_creative_ratio", "experience_multiplier"
    ]

if __name__ == "__main__":
    from etl_pipeline import run_etl_pipeline, DATA_DIR
    df = run_etl_pipeline()
    feats = build_features(df)
    processed_csv = os.path.join(DATA_DIR, "processed_students.csv")
    feats.to_csv(processed_csv, index=False)
    print(f"✨ [Feature Engineering] Extracted {len(get_feature_column_names())} features across {len(feats)} records.")
