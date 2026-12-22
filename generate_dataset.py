"""Synthetic dataset generator for the Student Performance Prediction System.

Generates a clean, realistic, reproducible dataset of 1,200 student records
saved as ``dataset.csv`` in the project directory.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_ROWS = 1200
DEFAULT_SEED = 42
OUTPUT_PATH = Path(__file__).resolve().parent / "dataset.csv"


def assign_performance_tier(score: float) -> str:
    """Map a numeric final score (0-100) to a categorical performance tier."""
    if score < 50.0:
        return "At Risk"
    if score < 70.0:
        return "Average"
    if score < 85.0:
        return "Good"
    return "Excellent"


def generate_student_dataset(
    n_rows: int = DEFAULT_ROWS,
    seed: int = DEFAULT_SEED,
    output_path: Path | str | None = OUTPUT_PATH,
) -> pd.DataFrame:
    """Create a synthetic yet statistically realistic student dataset.

    Parameters
    ----------
    n_rows : int
        Number of student records to generate.
    seed : int
        Random seed for full reproducibility.
    output_path : Path | str | None
        If provided, writes the generated DataFrame to CSV at this path.

    Returns
    -------
    pd.DataFrame
        Generated student performance dataset.
    """
    rng = np.random.default_rng(seed)

    # Latent academic motivation factor drives realistic feature correlations
    motivation = rng.normal(loc=0.0, scale=1.0, size=n_rows)

    student_ids = [f"STU{idx:04d}" for idx in range(1001, 1001 + n_rows)]
    age = rng.integers(15, 23, size=n_rows)
    gender = rng.choice(["Female", "Male", "Other"], size=n_rows, p=[0.49, 0.48, 0.03])

    parental_edu_levels = ["High School", "Some College", "Bachelor's", "Master's", "PhD"]
    parental_edu = rng.choice(
        parental_edu_levels,
        size=n_rows,
        p=[0.24, 0.23, 0.30, 0.16, 0.07],
    )
    internet_access = rng.choice(["Yes", "No"], size=n_rows, p=[0.84, 0.16])
    extracurricular = rng.choice(["Yes", "No"], size=n_rows, p=[0.54, 0.46])
    school_type = rng.choice(["Public", "Private"], size=n_rows, p=[0.68, 0.32])

    # Numeric behavioral & historical features correlated with latent motivation
    previous_score = np.clip(
        66.0 + 10.5 * motivation + rng.normal(0.0, 9.5, size=n_rows),
        30.0,
        100.0,
    ).round(1)

    study_hours = np.clip(
        14.0 + 5.2 * motivation + rng.normal(0.0, 4.8, size=n_rows),
        1.0,
        40.0,
    ).round(1)

    attendance_rate = np.clip(
        81.0 + 8.5 * motivation + rng.normal(0.0, 8.0, size=n_rows),
        45.0,
        100.0,
    ).round(1)

    assignment_completion = np.clip(
        77.0 + 9.0 * motivation + 0.18 * (attendance_rate - 81.0) + rng.normal(0.0, 7.5, size=n_rows),
        35.0,
        100.0,
    ).round(1)

    sleep_hours = np.clip(
        7.1 + 0.2 * motivation + rng.normal(0.0, 1.15, size=n_rows),
        4.0,
        10.0,
    ).round(1)

    tutoring_sessions = np.clip(
        np.round(rng.poisson(lam=2.4, size=n_rows) + 0.5 * np.clip(motivation, -1, 2)),
        0,
        10,
    ).astype(int)

    screen_time = np.clip(
        4.2 - 0.9 * motivation + rng.normal(0.0, 1.45, size=n_rows),
        0.5,
        10.0,
    ).round(1)

    # Encode domain effects on final exam score
    parental_effect_map = {
        "High School": 0.0,
        "Some College": 1.0,
        "Bachelor's": 2.1,
        "Master's": 3.0,
        "PhD": 3.8,
    }
    parental_effect = np.array([parental_effect_map[lvl] for lvl in parental_edu])
    internet_effect = np.where(internet_access == "Yes", 2.4, -1.2)
    extra_effect = np.where(extracurricular == "Yes", 1.2, 0.0)
    school_effect = np.where(school_type == "Private", 1.6, 0.0)

    # Diminishing returns for excessive study hours and inverted-U sleep effect
    study_effect = 3.5 * np.sqrt(study_hours)
    sleep_penalty = -0.95 * (sleep_hours - 7.8) ** 2
    screen_penalty = -1.15 * np.maximum(0.0, screen_time - 2.5)
    tutoring_effect = 0.72 * tutoring_sessions

    # Combine linear, nonlinear, and random noise terms
    raw_score = (
        1.5
        + 0.37 * previous_score
        + 0.17 * attendance_rate
        + 0.15 * assignment_completion
        + study_effect
        + sleep_penalty
        + screen_penalty
        + tutoring_effect
        + parental_effect
        + internet_effect
        + extra_effect
        + school_effect
        + rng.normal(0.0, 3.8, size=n_rows)
    )

    final_score = np.clip(raw_score, 0.0, 100.0).round(1)
    performance_tier = [assign_performance_tier(s) for s in final_score]
    pass_status = np.where(final_score >= 50.0, "Pass", "Fail")

    df = pd.DataFrame(
        {
            "Student_ID": student_ids,
            "Age": age,
            "Gender": gender,
            "Study_Hours_Per_Week": study_hours,
            "Attendance_Rate": attendance_rate,
            "Previous_Score": previous_score,
            "Sleep_Hours_Per_Night": sleep_hours,
            "Assignment_Completion_Rate": assignment_completion,
            "Tutoring_Sessions_Per_Month": tutoring_sessions,
            "Screen_Time_Hours_Per_Day": screen_time,
            "Parental_Education": parental_edu,
            "Internet_Access": internet_access,
            "Extracurricular_Activities": extracurricular,
            "School_Type": school_type,
            "Final_Score": final_score,
            "Performance_Tier": performance_tier,
            "Pass_Status": pass_status,
        }
    )

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


if __name__ == "__main__":
    dataset = generate_student_dataset()
    print(f"Generated dataset saved to: {OUTPUT_PATH}")
    print(f"Shape: {dataset.shape}")
    print("\nFinal Score summary:")
    print(dataset["Final_Score"].describe().round(2))
    print("\nPerformance Tier distribution:")
    print(dataset["Performance_Tier"].value_counts())
    print("\nPass Status distribution:")
    print(dataset["Pass_Status"].value_counts())
