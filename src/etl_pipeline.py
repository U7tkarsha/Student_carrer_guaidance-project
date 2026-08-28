"""
ETL Pipeline for Student Career Recommendation System
======================================================
Extracts, Cleans, Transforms, and Loads student records into SQLite and CSV formats.
"""

import os
import sys
import sqlite3
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DB_PATH = os.path.join(DATA_DIR, "student_careers.db")
RAW_CSV = os.path.join(DATA_DIR, "raw_students.csv")
CLEANED_CSV = os.path.join(DATA_DIR, "cleaned_students.csv")

CAREER_CLASSES = [
    "AI & Machine Learning Engineer",
    "Data Scientist / Quantitative Analyst",
    "Full Stack Web Developer",
    "Cybersecurity Specialist",
    "Cloud & DevOps Engineer",
    "Product Manager / Tech Lead",
    "UI/UX & Frontend Designer",
    "Big Data & Systems Engineer",
    "Mobile Applications Developer",
    "Business Intelligence Analyst"
]

def generate_synthetic_student_data(num_records=1250, random_state=42):
    """
    Generates realistic, multi-dimensional student academic, psychometric,
    and extracurricular records with distinct domain correlations.
    """
    np.random.seed(random_state)
    records = []

    for i in range(1, num_records + 1):
        student_id = f"STU-{1000 + i}"
        
        # Choose a dominant persona with noise to establish ground-truth correlations
        persona_idx = np.random.choice(len(CAREER_CLASSES))
        target_career = CAREER_CLASSES[persona_idx]
        
        # Base scores (45 to 95)
        math = np.clip(np.random.normal(68, 10), 35, 98)
        prog = np.clip(np.random.normal(68, 10), 35, 98)
        algo = np.clip(np.random.normal(65, 10), 35, 98)
        db = np.clip(np.random.normal(66, 10), 35, 98)
        web = np.clip(np.random.normal(65, 10), 30, 98)
        stats = np.clip(np.random.normal(66, 10), 35, 98)
        logic = np.clip(np.random.normal(68, 10), 35, 98)
        comm = np.clip(np.random.normal(68, 10), 35, 98)
        network = np.clip(np.random.normal(65, 10), 30, 98)
        design = np.clip(np.random.normal(62, 10), 30, 98)

        # Psychometrics (1 to 10)
        prob_solve = np.clip(int(np.random.normal(7, 1.2)), 1, 10)
        creativity = np.clip(int(np.random.normal(6, 1.3)), 1, 10)
        teamwork = np.clip(int(np.random.normal(7, 1.2)), 1, 10)
        leadership = np.clip(int(np.random.normal(6, 1.4)), 1, 10)
        research = np.clip(int(np.random.normal(6, 1.4)), 1, 10)

        # Practical stats
        hackathons = np.clip(int(np.random.poisson(2)), 0, 8)
        internships = np.clip(int(np.random.poisson(1)), 0, 3)
        certifications = np.clip(int(np.random.poisson(2)), 0, 6)
        github_projects = np.clip(int(np.random.poisson(5)), 0, 20)

        # Domain boost based on persona
        if persona_idx == 0:  # AI & ML
            math += 24; prog += 22; algo += 24; stats += 26; research += 4; prob_solve += 3
        elif persona_idx == 1:  # Data Science / Quant
            stats += 28; math += 26; logic += 22; db += 16; research += 4
        elif persona_idx == 2:  # Full Stack Dev
            web += 30; db += 24; prog += 24; github_projects += 8; hackathons += 3
        elif persona_idx == 3:  # Cybersecurity
            network += 32; logic += 24; prob_solve += 4; algo += 16
        elif persona_idx == 4:  # Cloud & DevOps
            network += 26; db += 24; prog += 18; hackathons += 3; internships += 2
        elif persona_idx == 5:  # Product Manager
            comm += 30; leadership += 5; teamwork += 4; design += 16
        elif persona_idx == 6:  # UI/UX Designer
            design += 34; creativity += 5; web += 20; comm += 16
        elif persona_idx == 7:  # Big Data & Systems
            db += 30; algo += 26; prog += 20; network += 18
        elif persona_idx == 8:  # Mobile App Dev
            prog += 28; web += 18; design += 20; github_projects += 7
        elif persona_idx == 9:  # Business Intelligence
            stats += 24; comm += 24; db += 24; leadership += 3; math += 16

        # Inject realistic minor noise and clamp
        record = {
            "student_id": student_id,
            "math_score": round(min(100.0, max(30.0, math)), 1),
            "programming_score": round(min(100.0, max(30.0, prog)), 1),
            "algorithms_score": round(min(100.0, max(30.0, algo)), 1),
            "database_score": round(min(100.0, max(30.0, db)), 1),
            "web_dev_score": round(min(100.0, max(30.0, web)), 1),
            "statistics_score": round(min(100.0, max(30.0, stats)), 1),
            "logic_reasoning_score": round(min(100.0, max(30.0, logic)), 1),
            "communication_score": round(min(100.0, max(30.0, comm)), 1),
            "networking_score": round(min(100.0, max(30.0, network)), 1),
            "design_score": round(min(100.0, max(30.0, design)), 1),
            "problem_solving": min(10, max(1, prob_solve)),
            "creativity": min(10, max(1, creativity)),
            "teamwork": min(10, max(1, teamwork)),
            "leadership_interest": min(10, max(1, leadership)),
            "research_interest": min(10, max(1, research)),
            "hackathons_count": hackathons,
            "internships_count": internships,
            "certifications_count": certifications,
            "github_projects": github_projects,
            "recommended_career": target_career
        }
        records.append(record)

    df = pd.DataFrame(records)
    
    # Inject a few missing values into raw data to demonstrate ETL cleaning capabilities
    missing_indices = np.random.choice(df.index, size=int(num_records * 0.03), replace=False)
    for idx in missing_indices:
        col = np.random.choice(["hackathons_count", "internships_count", "design_score", "networking_score"])
        df.loc[idx, col] = np.nan

    return df

def run_etl_pipeline():
    """
    Executes Extraction, Cleaning, SQLite Database Loading, and Transformation.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    print("🚀 [ETL Pipeline] Step 1: Generating Raw Synthetic Student Records...")
    raw_df = generate_synthetic_student_data(num_records=1250)
    raw_df.to_csv(RAW_CSV, index=False)
    print(f"   ✓ Saved {len(raw_df)} raw records to: {RAW_CSV}")

    # SQLite Load
    print(f"🗄️ [ETL Pipeline] Step 2: Loading Raw Records into SQLite ({DB_PATH})...")
    conn = sqlite3.connect(DB_PATH)
    raw_df.to_sql("raw_students", conn, if_exists="replace", index=False)

    # Cleaning & Imputation
    print("🧹 [ETL Pipeline] Step 3: Cleaning Data (Imputation, Outlier Handling, Validation)...")
    cleaned_df = raw_df.copy()
    
    # Numerical Score Imputations (Median for robustness)
    score_cols = [
        "math_score", "programming_score", "algorithms_score", "database_score",
        "web_dev_score", "statistics_score", "logic_reasoning_score",
        "communication_score", "networking_score", "design_score"
    ]
    for col in score_cols:
        cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())
        cleaned_df[col] = cleaned_df[col].clip(0.0, 100.0)

    count_cols = ["hackathons_count", "internships_count", "certifications_count", "github_projects"]
    for col in count_cols:
        cleaned_df[col] = cleaned_df[col].fillna(0).astype(int)

    cleaned_df.to_csv(CLEANED_CSV, index=False)
    cleaned_df.to_sql("cleaned_students", conn, if_exists="replace", index=False)
    conn.commit()
    conn.close()
    
    print(f"   ✓ Cleaned dataset saved to: {CLEANED_CSV}")
    print(f"   ✓ Cleaned records synced to SQLite table 'cleaned_students'.")
    print("✨ [ETL Pipeline] ETL Pipeline completed successfully!")
    return cleaned_df

if __name__ == "__main__":
    run_etl_pipeline()
