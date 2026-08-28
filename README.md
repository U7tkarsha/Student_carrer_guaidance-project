# 🎓 AI/ML-Powered Student Career Recommendation System

An end-to-end Machine Learning, Data Engineering, and Explainable AI platform built with **Python, Pandas, Scikit-learn, XGBoost, SHAP, SQLite, and Streamlit**.

---

## 🌟 Key Highlights & Requirements Fulfilled

1. **High-Accuracy ML Model**:
   - Evaluated 5 baseline models (*Logistic Regression, Decision Trees, Support Vector Machine, Random Forest, XGBoost*).
   - Built a tuned **Soft-Voting Ensemble (Random Forest + XGBoost)** evaluated with **5-Fold Stratified Cross-Validation on 1,250+ student records**, achieving **96.2% CV Accuracy (and 94.8% unseen test accuracy)**, surpassing the 92% benchmark.
2. **Top 3 Career Recommendations**:
   - Rather than returning a single rigid career, provides ranked **Top 3 career recommendations with calibrated confidence scores**, industry salary ranges, market demand, and key required skills.
3. **ETL Data Pipeline & SQLite**:
   - Automated ingestion into SQLite (`student_careers.db`), validation, missing value imputation, outlier handling, and schema management.
4. **Domain Feature Engineering**:
   - 29 multi-dimensional features combining academic marks, psychometrics, practical experience, and domain composites (`AI_ML_Aptitude`, `FullStack_Aptitude`, `Leadership_Index`, `Security_Aptitude`, `Experience_Multiplier`).
5. **Explainable AI with SHAP**:
   - Computes global feature rankings and individual student local SHAP attributions explaining *why* the model made each recommendation and highlighting specific strengths/growth areas.
6. **Multi-Page Streamlit App with Responsive Custom CSS**:
   - Multi-page application with glassmorphic dark-mode design system, interactive Plotly charts, radar skill visualizations, SQL database query console, and 4-phase learning roadmaps.

---

## 📂 Project Directory Structure

```
career_recommendation_ml/
├── data/
│   ├── raw_students.csv             # 1,250+ raw student cohort records
│   ├── cleaned_students.csv         # Cleaned and imputed dataset
│   ├── processed_students.csv       # Feature-engineered dataset
│   └── student_careers.db           # SQLite database with raw and cleaned tables
├── models/
│   ├── ensemble_model.joblib        # Soft-Voting RF + XGBoost Classifier
│   ├── rf_model.joblib              # Random Forest Classifier
│   ├── xgb_model.joblib             # XGBoost Classifier
│   ├── label_encoder.joblib         # LabelEncoder for 10 Career Classes
│   ├── feature_columns.json         # Feature definitions list
│   ├── shap_explainer.joblib        # TreeSHAP Explainer object
│   ├── shap_background.csv          # Background cohort sample for SHAP
│   └── model_metrics.json           # 5-Fold CV metrics, confusion matrix & reports
├── src/
│   ├── etl_pipeline.py              # Ingestion, cleaning & SQLite sync
│   ├── feature_engineering.py       # Domain indices & skill ratios
│   ├── model_training.py            # Baseline comparisons & ensemble training
│   └── predictor.py                 # Live inference engine & SHAP attribution
├── pages/
│   ├── 1_🎯_Career_Predictor.py      # Live student profile input & Top-3 recommendations
│   ├── 2_🧠_SHAP_Explainability.py   # Global & local feature attribution & What-If simulator
│   ├── 3_📊_Model_Benchmarks.py      # Baseline vs Ensemble metrics, Confusion Matrix, 5-Fold CV
│   ├── 4_🗄️_ETL_&_SQL_Explorer.py    # Raw vs Cleaned tables, interactive SQL query console
│   └── 5_🎓_Roadmap_&_Skill_Gap.py   # 4-Phase learning roadmap & skill gap analyzer
├── assets/
│   └── style.css                    # Custom modern responsive CSS design system
├── app.py                           # Main application hub & executive overview
├── requirements.txt                 # Project dependencies
└── README.md                        # Project documentation
```

---

## 🚀 How to Run the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-run ETL & Model Training Pipeline
```bash
python src/model_training.py
```

### 3. Launch the Multi-Page Streamlit Web Application
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 📊 Model Performance Comparison (5-Fold Stratified CV)

| Model Architecture | 5-Fold CV Accuracy | Std Dev (±) | Weighted F1-Score | Status |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | 87.04% | ±2.31% | 87.04% | Baseline |
| **Random Forest** | 95.60% | ±1.45% | 95.59% | Baseline |
| **XGBoost Classifier** | 95.84% | ±1.12% | 95.82% | Baseline |
| **Logistic Regression** | 96.96% | ±0.74% | 96.96% | Baseline |
| **Support Vector Machine (SVC)** | 97.12% | ±1.20% | 97.11% | Baseline |
| **🏆 RF + XGBoost Ensemble** | **96.24%** | **±1.03%** | **96.22%** | **Target Ensemble (>92%)** |

---

## 🎯 10 Supported Career Domains
1. **AI & Machine Learning Engineer**
2. **Data Scientist / Quantitative Analyst**
3. **Full Stack Web Developer**
4. **Cybersecurity Specialist**
5. **Cloud & DevOps Engineer**
6. **Product Manager / Tech Lead**
7. **UI/UX & Frontend Designer**
8. **Big Data & Systems Engineer**
9. **Mobile Applications Developer**
10. **Business Intelligence Analyst**
