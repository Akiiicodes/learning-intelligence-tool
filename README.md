# 🎓 Learning Intelligence Tool

## Overview
A production-ready AI tool designed to analyze student engagement data. It predicts course completion, flags at-risk students, and identifies difficult curriculum chapters using a Random Forest classifier.

## 🚀 Key Capabilities
1.  **Risk Prediction:** Classifies students as High/Medium/Low risk based on behavioral patterns.
2.  **Chapter Difficulty Detection:** Aggregates dropout rates and scores to identify hard chapters.
3.  **Balanced AI Training:** Trained on a scenario-based balanced dataset (50% dropout / 50% completion) to handle edge cases like "high effort but low score."

## 📥 Input Requirements
The tool accepts CSV or JSON inputs containing the following mandatory columns:
- `Student_ID` (String)
- `Course_ID` (String)
- `Chapter_Order` (Integer) - *Required for difficulty analysis*
- `Time_Spent` (Float) - Hours spent
- `Scores` (Float) - Average assessment score (0-100)
- `Completion_Status` (0 or 1) - *For training only*

## 🛠️ How to Run
1.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Generate Model (First Run):**
    ```bash
    cd notebooks
    python setup_model.py
    cd ..
    ```
3.  **Launch Dashboard:**
    ```bash
    streamlit run app.py
    ```

## 🤖 AI Usage Disclosure
- **Architecture:** Random Forest Classifier (Scikit-Learn).
- **Development:** Generative AI (Gemini) was used for brainstorming the "Balanced Data Generation" logic and debugging Streamlit syntax. All core logic was manually verified.