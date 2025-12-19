import os
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# -----------------------------------------
# DIRECTORIES
# -----------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.join(BASE_DIR, "..")

DATA_DIR = os.path.join(ROOT_DIR, "data")
MODELS_DIR = os.path.join(ROOT_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


# -----------------------------------------
# SYNTHETIC DATA GENERATION
# -----------------------------------------
def generate_balanced_data(n_samples: int = 1200) -> pd.DataFrame:
    """
    Generate synthetic data for course completion with:
    - A: Ideal (high time, high scores, complete)
    - B: Strugglers (high time, low scores, dropout)
    - C: Speedrunners (low time, high scores, complete)
    - D: Disengaged (low time, low scores, dropout)
    - E: Borderline (medium time, medium scores, mixed completion)
    """
    np.random.seed(42)

    # Make n_samples divisible by 5
    n_samples = (n_samples // 5) * 5
    group_size = n_samples // 5

    # Group A: Ideal students – complete
    df_a = pd.DataFrame({
        "Student_ID": [f"STU_A_{i}" for i in range(group_size)],
        "Course_ID": "CSE_401",
        "Chapter_Order": np.random.randint(5, 10, group_size),
        "Time_Spent": np.random.normal(30, 5, group_size),
        "Scores": np.random.normal(85, 5, group_size),
        "Completion_Status": 1,
    })

    # Group B: Strugglers – high effort, low score – dropout
    df_b = pd.DataFrame({
        "Student_ID": [f"STU_B_{i}" for i in range(group_size)],
        "Course_ID": "CSE_401",
        "Chapter_Order": np.random.randint(2, 6, group_size),
        "Time_Spent": np.random.normal(25, 5, group_size),
        "Scores": np.random.normal(45, 10, group_size),
        "Completion_Status": 0,
    })

    # Group C: Speedrunners – low time, high score – complete
    df_c = pd.DataFrame({
        "Student_ID": [f"STU_C_{i}" for i in range(group_size)],
        "Course_ID": "CSE_401",
        "Chapter_Order": np.random.randint(8, 10, group_size),
        "Time_Spent": np.random.normal(10, 3, group_size),
        "Scores": np.random.normal(90, 5, group_size),
        "Completion_Status": 1,
    })

    # Group D: Disengaged – low time, low score – dropout
    df_d = pd.DataFrame({
        "Student_ID": [f"STU_D_{i}" for i in range(group_size)],
        "Course_ID": "CSE_401",
        "Chapter_Order": np.random.randint(1, 4, group_size),
        "Time_Spent": np.random.normal(5, 2, group_size),
        "Scores": np.random.normal(30, 10, group_size),
        "Completion_Status": 0,
    })

    # Group E: Borderline – medium time, medium score – mixed completion
    df_e = pd.DataFrame({
        "Student_ID": [f"STU_E_{i}" for i in range(group_size)],
        "Course_ID": "CSE_401",
        "Chapter_Order": np.random.randint(3, 7, group_size),
        "Time_Spent": np.random.normal(18, 4, group_size),   # medium time
        "Scores": np.random.normal(65, 7, group_size),       # medium score
        "Completion_Status": np.random.choice([0, 1], size=group_size, p=[0.5, 0.5]),
    })

    df = pd.concat([df_a, df_b, df_c, df_d, df_e], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    df["Time_Spent"] = df["Time_Spent"].clip(lower=0)
    df["Scores"] = df["Scores"].clip(0, 100)

    return df


def main():
    # --- Generate Data ---
    df = generate_balanced_data(n_samples=1200)

    # Check class balance
    print("Dataset Balance Check (Completion_Status):")
    print(df["Completion_Status"].value_counts())

    # Save for app usage
    data_path = os.path.join(DATA_DIR, "student_data.csv")
    df.to_csv(data_path, index=False)
    print(f"✅ Balanced dataset saved to {data_path}")

    # --- Train Model ---
    features = ["Chapter_Order", "Time_Spent", "Scores"]
    X = df[features]
    y = df["Completion_Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nModel Performance on Synthetic Data:")
    print(classification_report(y_test, y_pred))

    model_path = os.path.join(MODELS_DIR, "completion_model.pkl")
    joblib.dump(model, model_path)
    print(f"✅ Model saved to {model_path}")


if __name__ == "__main__":
    main()
