import os
from typing import List, Dict, Any

import joblib
import numpy as np
import pandas as pd


class LearningIntelligence:
    """
    Core AI engine for the Learning Intelligence Tool.

    - Loads trained completion model.
    - Validates and preprocesses input data.
    - Generates completion probabilities and risk flags.
    - Computes chapter difficulty scores.
    - Produces summary insights for mentors/admins.
    """

    def __init__(
        self,
        model_path: str = "models/completion_model.pkl",
        feature_cols: List[str] = None,
    ) -> None:
        self.features = feature_cols or ["Chapter_Order", "Time_Spent", "Scores"]

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model file not found at '{model_path}'. "
                "Train the model first (scripts/train_completion_model.py)."
            )

        self.model = joblib.load(model_path)

        if not hasattr(self.model, "predict_proba"):
            raise TypeError(
                "Loaded model does not support 'predict_proba'. "
                "Use a classifier with probability estimates enabled."
            )

    # -------------------------
    # Preprocessing
    # -------------------------
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None.")

        missing_cols = [col for col in self.features if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Input missing required columns: {missing_cols}")

        processed = df[self.features].copy()
        for col in self.features:
            processed[col] = pd.to_numeric(processed[col], errors="coerce")

        if processed.isna().any().any():
            processed = processed.fillna(processed.median(numeric_only=True))

        return processed

    # -------------------------
    # Main analysis
    # -------------------------
    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate:
        - Completion predictions (0/1)
        - Completion probabilities
        - Risk flags (High / Medium / Low)
        """
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None.")

        data = df.copy()
        processed_data = self.preprocess(data)

        proba = self.model.predict_proba(processed_data)[:, 1]
        preds = self.model.predict(processed_data)

        data["Completion_Probability"] = proba
        data["Predicted_Status"] = preds

        # Risk thresholds (tuned to create all 3 buckets)
        data["Risk_Flag"] = np.where(
            proba < 0.30,
            "High Risk",
            np.where(proba < 0.85, "Medium Risk", "Low Risk"),
        )

        return data

    # -------------------------
    # Chapter difficulty
    # -------------------------
    def calculate_chapter_difficulty(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify difficult chapters using:
        - Low average scores
        - High average time spent
        """
        if df is None or df.empty:
            raise ValueError("Input DataFrame is empty or None.")

        required_cols = ["Chapter_Order", "Scores", "Time_Spent", "Student_ID"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"Input missing required columns for chapter difficulty: {missing}"
            )

        difficulty = (
            df.groupby("Chapter_Order")
            .agg(
                {
                    "Scores": "mean",
                    "Time_Spent": "mean",
                    "Student_ID": "count",
                }
            )
            .reset_index()
            .rename(columns={"Student_ID": "Student_Count"})
        )

        max_time = difficulty["Time_Spent"].max()
        if max_time == 0 or np.isnan(max_time):
            time_norm = np.zeros(len(difficulty))
        else:
            time_norm = difficulty["Time_Spent"] / max_time

        difficulty["Difficulty_Score"] = (
            (100 - difficulty["Scores"]) * 0.7 + time_norm * 30
        )

        difficulty = difficulty.sort_values(
            "Difficulty_Score", ascending=False
        ).reset_index(drop=True)

        return difficulty

    # -------------------------
    # Summary insights
    # -------------------------
    def generate_insights(
        self, results: pd.DataFrame, chapter_stats: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Generate human-readable summary insights:
        - Overall completion & risk distribution
        - Top high-risk students
        - Hardest chapters
        - Short text summary
        """
        insights: Dict[str, Any] = {}

        # Completion rate
        if "Predicted_Status" in results.columns:
            completion_rate = (results["Predicted_Status"] == 1).mean()
            insights["completion_rate"] = round(completion_rate * 100, 1)
        else:
            insights["completion_rate"] = None

        # Risk distribution
        if "Risk_Flag" in results.columns:
            risk_counts = results["Risk_Flag"].value_counts().to_dict()
        else:
            risk_counts = {}
        insights["risk_distribution"] = risk_counts

        # Top high-risk students
        if {"Student_ID", "Risk_Flag", "Completion_Probability"}.issubset(results.columns):
            high_risk_students = (
                results[results["Risk_Flag"] == "High Risk"]
                .sort_values("Completion_Probability")
                .head(10)[["Student_ID", "Scores", "Time_Spent", "Completion_Probability"]]
                .to_dict(orient="records")
            )
        else:
            high_risk_students = []
        insights["high_risk_students"] = high_risk_students

        # Hardest chapters
        if {"Chapter_Order", "Difficulty_Score"}.issubset(chapter_stats.columns):
            hardest_chapters = (
                chapter_stats.sort_values("Difficulty_Score", ascending=False)
                .head(5)[["Chapter_Order", "Difficulty_Score", "Scores", "Time_Spent"]]
                .to_dict(orient="records")
            )
        else:
            hardest_chapters = []
        insights["hardest_chapters"] = hardest_chapters

        # Short natural language summary
        summary_lines = []

        if insights["completion_rate"] is not None:
            summary_lines.append(
                f"Overall predicted completion rate is {insights['completion_rate']}%."
            )

        if risk_counts:
            hr = risk_counts.get("High Risk", 0)
            mr = risk_counts.get("Medium Risk", 0)
            lr = risk_counts.get("Low Risk", 0)
            summary_lines.append(
                f"Risk distribution: {hr} high-risk, {mr} medium-risk, {lr} low-risk learners."
            )

        if hardest_chapters:
            hardest = hardest_chapters[0]
            summary_lines.append(
                f"Chapter {hardest['Chapter_Order']} appears most difficult with a difficulty score of "
                f"{round(hardest['Difficulty_Score'], 1)}."
            )

        insights["summary_text"] = " ".join(summary_lines) if summary_lines else ""

        return insights
