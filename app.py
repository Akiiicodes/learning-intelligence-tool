import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.model_engine import LearningIntelligence

# -----------------------------------------
# PAGE CONFIG & THEME
# -----------------------------------------
st.set_page_config(
    page_title="Student Success AI Dashboard",
    page_icon="🎓",
    layout="wide",
)

# Optional: subtle custom styling
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #6c757d;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        padding: 0.75rem 1rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(200, 200, 200, 0.4);
        background-color: rgba(248, 249, 250, 0.7);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="main-title">Student Success AI Dashboard</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Predict completion, detect at-risk learners, and identify difficult chapters at a glance.</div>',
    unsafe_allow_html=True,
)

# -----------------------------------------
# INITIALIZE ENGINE
# -----------------------------------------
try:
    engine = LearningIntelligence()
except Exception as e:
    st.error(f"System Error: {e}")
    st.stop()

# -----------------------------------------
# LAYOUT: SIDEBAR (INPUT & SETTINGS)
# -----------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    input_method = st.radio(
        "Input Data Source",
        ["Upload CSV", "Use Sample / Simulated"],
    )
    st.markdown("---")

df = None

if input_method == "Upload CSV":
    with st.sidebar:
        uploaded_file = st.file_uploader("Upload Dataset (.csv)", type=["csv"])
        st.caption("Expected columns: Student_ID, Course_ID, Chapter_Order, Time_Spent, Scores, Completion_Status.")
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("CSV loaded successfully.")
        except Exception as e:
            st.sidebar.error(f"Error reading CSV: {e}")
elif input_method == "Use Sample / Simulated":
    with st.sidebar:
        st.info("Using the bundled sample dataset from `data/student_data.csv`.")
    try:
        df = pd.read_csv("data/student_data.csv")
    except FileNotFoundError:
        st.error("Sample dataset 'data/student_data.csv' not found.")
        st.stop()

# If nothing loaded yet, fallback
if df is None:
    st.warning("No dataset loaded. Please upload a CSV or use the sample dataset.")
    st.stop()

# -----------------------------------------
# DATA PREVIEW (TOP SECTION)
# -----------------------------------------
preview_col1, preview_col2 = st.columns([2, 1])

with preview_col1:
    st.markdown("#### 📂 Dataset Preview")
    st.dataframe(df.head(15), use_container_width=True)

with preview_col2:
    st.markdown("#### ℹ️ Dataset Summary")
    st.write(f"**Rows**: {len(df)}")
    st.write(f"**Columns**: {len(df.columns)}")
    st.write("**Key Fields**: `Student_ID`, `Chapter_Order`, `Time_Spent`, `Scores`, `Completion_Status`")

# -----------------------------------------
# ACTION BUTTON
# -----------------------------------------
st.markdown("---")
center_col = st.columns([1, 1, 1])[1]
with center_col:
    run_clicked = st.button("🚀 Run Analysis", use_container_width=True)

# -----------------------------------------
# EXECUTION
# -----------------------------------------
if run_clicked:
    with st.spinner("Analyzing learner data and generating insights..."):

        try:
            results = engine.analyze(df)
            chapter_stats = engine.calculate_chapter_difficulty(df)
            insights = engine.generate_insights(results, chapter_stats)
        except Exception as e:
            st.error(f"Analysis Error: {e}")
            st.stop()

        # Top KPIs row
        st.markdown("### 📊 Key Indicators")
        kpi_col1, kpi_col2, kpi_col3, kpi_col4 = st.columns(4)

        # Completion rate
        completion_rate = insights.get("completion_rate")
        risk_dist = insights.get("risk_distribution", {})
        hr = risk_dist.get("High Risk", 0)
        mr = risk_dist.get("Medium Risk", 0)
        lr = risk_dist.get("Low Risk", 0)

        with kpi_col1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Predicted Completion Rate", f"{completion_rate}%" if completion_rate is not None else "N/A")
            st.markdown("</div>", unsafe_allow_html=True)

        with kpi_col2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("High-Risk Learners", hr, delta="Needs Attention", delta_color="inverse")
            st.markdown("</div>", unsafe_allow_html=True)

        with kpi_col3:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Medium-Risk Learners", mr)
            st.markdown("</div>", unsafe_allow_html=True)

        with kpi_col4:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Low-Risk Learners", lr)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")

        # Tabs for deeper views
        tab1, tab2, tab3, tab4 = st.tabs(
            ["⚠️ Risk Analysis", "📚 Chapter Difficulty", "💾 Export Data", "🧠 Summary Insights"]
        )

        # ----------------- TAB 1: Risk & Predictions -----------------
        with tab1:
            left, right = st.columns([3, 2])

            with left:
                st.subheader("Risk Distribution")
                fig, ax = plt.subplots(figsize=(6, 3))
                sns.countplot(
                    y=results["Risk_Flag"],
                    palette="coolwarm",
                    order=["High Risk", "Medium Risk", "Low Risk"],
                    ax=ax,
                )
                ax.set_xlabel("Number of Learners")
                ax.set_ylabel("Risk Level")
                st.pyplot(fig)

            with right:
                st.subheader("Top High-Risk Learners")
                expected_cols = [
                    "Student_ID",
                    "Scores",
                    "Time_Spent",
                    "Risk_Flag",
                    "Completion_Probability",
                ]
                missing = [c for c in expected_cols if c not in results.columns]
                if missing:
                    st.warning(
                        f"Some expected columns are missing in results: {missing}. "
                        "Showing full results instead."
                    )
                    st.dataframe(results.head(20), use_container_width=True)
                else:
                    high_risk = results[results["Risk_Flag"] == "High Risk"].copy()
                    high_risk = high_risk.sort_values("Completion_Probability").head(15)
                    st.dataframe(high_risk[expected_cols], use_container_width=True)

        # ----------------- TAB 2: Chapter Difficulty -----------------
        with tab2:
            st.subheader("Chapter Difficulty Overview")
            st.write("Chapters with high **difficulty score** are likely to cause confusion or dropout.")

            upper, lower = st.columns([2, 3])

            with upper:
                if "Difficulty_Score" in chapter_stats.columns:
                    st.markdown("##### Difficulty Table")
                    st.dataframe(
                        chapter_stats.style.background_gradient(
                            subset=["Difficulty_Score"], cmap="Reds"
                        ),
                        use_container_width=True,
                    )
                else:
                    st.error("Column 'Difficulty_Score' missing in chapter_stats.")

            with lower:
                if {"Chapter_Order", "Difficulty_Score"}.issubset(chapter_stats.columns):
                    st.markdown("##### Difficulty by Chapter Order")
                    fig2, ax2 = plt.subplots(figsize=(7, 3))
                    sns.barplot(
                        data=chapter_stats,
                        x="Chapter_Order",
                        y="Difficulty_Score",
                        color="salmon",
                        ax=ax2,
                    )
                    ax2.set_title("Difficulty Score per Chapter")
                    st.pyplot(fig2)
                else:
                    st.warning("Required columns for difficulty chart are missing.")

        # ----------------- TAB 3: Export Data -----------------
        with tab3:
            st.subheader("Export Model Outputs")

            st.markdown("Download the processed predictions and a sample API-style JSON response.")

            csv = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Risk Report (CSV)",
                data=csv,
                file_name="student_risk_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

            json_str = results.head(50).to_json(orient="records")
            st.download_button(
                "📥 Download API Response (JSON)",
                data=json_str,
                file_name="api_response.json",
                mime="application/json",
                use_container_width=True,
            )

            with st.expander("Preview API JSON Response"):
                st.json(json_str)

        # ----------------- TAB 4: Summary Insights -----------------
        with tab4:
            st.subheader("Key Insights for Mentors")

            # Text summary
            st.markdown("##### Overall Summary")
            if insights.get("summary_text"):
                st.write(insights["summary_text"])
            else:
                st.write("No summary insights available.")

            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("##### High-Risk Learners (Top 10)")
                if insights.get("high_risk_students"):
                    st.table(pd.DataFrame(insights["high_risk_students"]))
                else:
                    st.write("No high-risk students identified in this dataset.")

            with col_b:
                st.markdown("##### Hardest Chapters")
                if insights.get("hardest_chapters"):
                    st.table(pd.DataFrame(insights["hardest_chapters"]))
                else:
                    st.write("No chapter difficulty information available.")
