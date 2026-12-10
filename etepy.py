
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Student Performance Dashboard",
    layout="wide"
)

st.title("Student Performance Analytics and Management Dashboard")

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "student_performance.db"

csv_files = list(BASE_DIR.glob("StudentPerformanceFactors*.csv"))

if not csv_files:
    st.error("CSV file not found in the project folder.")
    st.stop()

CSV_PATH = csv_files[0]


# ==================================================
# 2. MODULE 1: NUMPY AND PANDAS
# ==================================================

@st.cache_data
def load_data():

    data = pd.read_csv(CSV_PATH)

    # Handle missing values
    for col in data.columns:

        if data[col].isnull().any():

            if pd.api.types.is_numeric_dtype(data[col]):
                data[col] = data[col].fillna(data[col].median())

            else:
                data[col] = data[col].fillna(data[col].mode()[0])

    # NumPy calculations
    exam_mean = np.mean(data["Exam_Score"])
    exam_median = np.median(data["Exam_Score"])
    exam_std = np.std(data["Exam_Score"])

    min_hours = np.min(data["Hours_Studied"])
    max_hours = np.max(data["Hours_Studied"])

    above_80 = np.sum(data["Exam_Score"].to_numpy() > 80)

    # Study Efficiency
    data["Study_Efficiency"] = np.where(
        data["Hours_Studied"] != 0,
        data["Exam_Score"] / data["Hours_Studied"],
        0
    )

    # Performance Category
    data["Performance_Category"] = np.select(
        [
            data["Exam_Score"] >= 80,
            data["Exam_Score"] >= 60
        ],
        [
            "Excellent",
            "Good"
        ],
        default="Needs Improvement"
    )

    return (
        data,
        exam_mean,
        exam_median,
        exam_std,
        min_hours,
        max_hours,
        above_80
    )


df, exam_mean, exam_median, exam_std, min_hours, max_hours, above_80 = load_data()


# ==================================================
# DISPLAY MODULE 1
# ==================================================

with st.expander("Module 1: NumPy and Pandas Analysis"):

    st.subheader("First 10 Records")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Dataset Information")

    info_col1, info_col2 = st.columns(2)
    info_col1.metric("Rows", f"{len(df):,}")
    info_col2.metric("Columns", len(df.columns))

    dataset_info = pd.DataFrame({
        "Column": df.columns,
        "Non-null values": df.notna().sum().values,
        "Missing values": df.isna().sum().values,
        "Data type": df.dtypes.astype(str).values
    })
    st.dataframe(
        dataset_info,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Missing Values")

    st.dataframe(
        df.isnull().sum().reset_index().rename(
            columns={
                "index": "Column",
                0: "Missing Values"
            }
        ),
        use_container_width=True
    )

    st.subheader("NumPy Statistical Calculations")

    c1, c2, c3 = st.columns(3)

    c1.metric("Mean Exam Score", f"{exam_mean:.2f}")
    c2.metric("Median Exam Score", f"{exam_median:.2f}")
    c3.metric("Standard Deviation", f"{exam_std:.2f}")

    c4, c5, c6 = st.columns(3)

    c4.metric("Minimum Study Hours", min_hours)
    c5.metric("Maximum Study Hours", max_hours)
    c6.metric("Students Scoring Above 80", int(above_80))

    st.subheader("New Columns")

    st.dataframe(
        df[
            [
                "Hours_Studied",
                "Exam_Score",
                "Study_Efficiency",
                "Performance_Category"
            ]
        ].head(10),
        use_container_width=True
    )


# ==================================================
# 3. MODULE 2: SQLITE DATABASE
# ==================================================

DATA_COLUMNS = df.columns.drop(
    ["Study_Efficiency", "Performance_Category"]
).tolist()

NUMERIC_COLUMNS = [
    col for col in DATA_COLUMNS
    if pd.api.types.is_numeric_dtype(df[col])
]

CATEGORICAL_COLUMNS = [
    col for col in DATA_COLUMNS
    if col not in NUMERIC_COLUMNS
]

SYNTHETIC_AGE_MIN = 15
SYNTHETIC_AGE_MAX = 18


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    conn = get_connection()
    try:
        cursor = conn.cursor()

        column_definitions = []

        for col in DATA_COLUMNS:

            if col in NUMERIC_COLUMNS:
                column_definitions.append(f'"{col}" REAL')
            else:
                column_definitions.append(f'"{col}" TEXT')

        columns_sql = ", ".join(column_definitions)

        cursor.execute(f"""
            CREATE TABLE IF NOT EXISTS student (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                Age INTEGER,
                {columns_sql}
            )
        """)

        table_names = {
            row[0]
            for row in cursor.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

        if "students" in table_names:
            student_columns = [
                row[1] for row in cursor.execute("PRAGMA table_info(student)")
            ]
            legacy_columns = [
                row[1] for row in cursor.execute("PRAGMA table_info(students)")
            ]

            if student_columns != legacy_columns:
                raise RuntimeError(
                    "Cannot migrate 'students': its schema differs from 'student'."
                )

            columns_sql = ", ".join(f'"{col}"' for col in student_columns)
            differences = " OR ".join(
                f'target."{col}" IS NOT legacy."{col}"'
                for col in student_columns
            )
            conflicts = cursor.execute(f"""
                SELECT COUNT(*)
                FROM student AS target
                JOIN students AS legacy USING (student_id)
                WHERE {differences}
            """).fetchone()[0]

            if conflicts:
                raise RuntimeError(
                    "Cannot migrate 'students': records conflict with 'student'."
                )

            cursor.execute(f"""
                INSERT INTO student ({columns_sql})
                SELECT {columns_sql}
                FROM students
                WHERE student_id NOT IN (
                    SELECT student_id FROM student
                )
            """)
            cursor.execute("DROP TABLE students")

        imported = cursor.execute("PRAGMA user_version").fetchone()[0] >= 1
        if "app_meta" in table_names:
            imported = imported or cursor.execute("""
                SELECT 1
                FROM app_meta
                WHERE meta_key = 'csv_imported'
            """).fetchone() is not None

        if not imported:
            record_count = cursor.execute(
                "SELECT COUNT(*) FROM student"
            ).fetchone()[0]

            if record_count == 0:
                column_names = ", ".join(
                    f'"{col}"' for col in DATA_COLUMNS
                )
                placeholders = ", ".join(["?"] * len(DATA_COLUMNS))
                records = []

                for _, row in df[DATA_COLUMNS].iterrows():
                    values = []

                    for col in DATA_COLUMNS:
                        value = row[col]

                        if pd.isna(value):
                            value = None
                        elif isinstance(value, np.generic):
                            value = value.item()

                        values.append(value)

                    records.append(tuple(values))

                cursor.executemany(
                    f"""
                    INSERT INTO student ({column_names})
                    VALUES ({placeholders})
                    """,
                    records
                )

        missing_age_ids = [
            row[0]
            for row in cursor.execute(
                "SELECT student_id FROM student WHERE Age IS NULL ORDER BY student_id"
            )
        ]
        if missing_age_ids:
            generated_ages = np.random.default_rng(42).integers(
                SYNTHETIC_AGE_MIN,
                SYNTHETIC_AGE_MAX + 1,
                size=len(missing_age_ids)
            )
            cursor.executemany(
                "UPDATE student SET Age = ? WHERE student_id = ?",
                [
                    (int(age), student_id)
                    for student_id, age in zip(missing_age_ids, generated_ages)
                ]
            )

        cursor.execute("PRAGMA user_version = 1")

        if "app_meta" in table_names:
            cursor.execute("DROP TABLE app_meta")

        conn.commit()
    finally:
        conn.close()


initialize_database()


# ==================================================
# DATABASE READ FUNCTION
# ==================================================

def get_student_records():

    conn = get_connection()

    records = pd.read_sql_query(
        "SELECT * FROM student ORDER BY student_id",
        conn
    )

    conn.close()

    return records


def display_student_records(records):

    display_records = records.copy()

    if "Age" in display_records.columns:
        display_records["Age"] = display_records["Age"].map(
            lambda age: "Not provided" if pd.isna(age) else int(age)
        )

    return display_records


# ==================================================
# 4. STUDENT PERFORMANCE DASHBOARD
# ==================================================

st.divider()
st.header("Student Performance Dashboard")


# ==================================================
# INTERACTIVE FILTERS
# ==================================================

st.subheader("Filter Student Records")

c1, c2, c3, c4 = st.columns(4)

with c1:

    gender_filter = st.multiselect(
        "Gender",
        sorted(df["Gender"].unique()),
        default=sorted(df["Gender"].unique())
    )

with c2:

    motivation_filter = st.multiselect(
        "Motivation Level",
        sorted(df["Motivation_Level"].unique()),
        default=sorted(df["Motivation_Level"].unique())
    )

with c3:

    parental_filter = st.multiselect(
        "Parental Involvement",
        sorted(df["Parental_Involvement"].unique()),
        default=sorted(df["Parental_Involvement"].unique())
    )

with c4:

    resources_filter = st.multiselect(
        "Access to Resources",
        sorted(df["Access_to_Resources"].unique()),
        default=sorted(df["Access_to_Resources"].unique())
    )


# Apply filters

filtered_df = df[
    (df["Gender"].isin(gender_filter)) &
    (df["Motivation_Level"].isin(motivation_filter)) &
    (df["Parental_Involvement"].isin(parental_filter)) &
    (df["Access_to_Resources"].isin(resources_filter))
]


# ==================================================
# STUDENT STATISTICS
# ==================================================

st.subheader("Student Statistics")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Average Exam Score",
    f"{filtered_df['Exam_Score'].mean():.2f}"
    if not filtered_df.empty else "N/A"
)

c2.metric(
    "Average Attendance",
    f"{filtered_df['Attendance'].mean():.2f}"
    if not filtered_df.empty else "N/A"
)

c3.metric(
    "Average Study Hours",
    f"{filtered_df['Hours_Studied'].mean():.2f}"
    if not filtered_df.empty else "N/A"
)

st.write("Total Students:", len(filtered_df))


# ==================================================
# 5. DATA VISUALIZATION
# ==================================================

st.divider()
st.header("Performance Visualizations")

# Minimal chart palette
PIE_COLORS = {
    "Excellent": "#1f77b4",
    "Good": "#1F4E83",
    "Needs Improvement": "#7f7f7f"
}
BAR_COLOR = "#1f77b4"
HISTOGRAM_COLOR = "#1f77b4"
SCATTER_COLOR = "#1f77b4"

if filtered_df.empty:

    st.warning("No records available for the selected filters.")

else:

    # ----------------------------------------------
    # PIE CHART
    # ----------------------------------------------

    st.subheader("Performance Category Distribution")

    fig, ax = plt.subplots(figsize=(5, 3))

    category_counts = filtered_df[
        "Performance_Category"
    ].value_counts()

    colors = [
        PIE_COLORS[category]
        for category in category_counts.index
    ]

    def show_percentage(pct):
        if pct < 2:
            return ""
        return f"{pct:.1f}%"

    wedges, texts, autotexts = ax.pie(
        category_counts,
        labels=None,
        autopct=show_percentage,
        startangle=90,
        colors=colors[:len(category_counts)],
        textprops={"fontsize": 8}
    )

    ax.legend(
        wedges,
        category_counts.index,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=1,
        fontsize=8,
        frameon=False
    )

    ax.axis("equal")

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


    # ----------------------------------------------
    # BAR CHART
    # ----------------------------------------------

    st.subheader("Average Exam Scores Based on Gender")

    fig, ax = plt.subplots(figsize=(5, 3))

    gender_scores = filtered_df.groupby(
        "Gender"
    )["Exam_Score"].mean()

    ax.bar(
        gender_scores.index,
        gender_scores.values,
        color=BAR_COLOR,
        width=0.5
    )

    ax.set_xlabel("Gender", fontsize=9)
    ax.set_ylabel("Average Exam Score", fontsize=9)
    ax.set_title("Average Exam Scores by Gender", fontsize=10)

    ax.tick_params(labelsize=8)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


    # ----------------------------------------------
    # HISTOGRAM
    # ----------------------------------------------

    st.subheader("Distribution of Examination Scores")

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.hist(
        filtered_df["Exam_Score"],
        bins=10,
        color=HISTOGRAM_COLOR,
        edgecolor="white"
    )

    ax.set_xlabel("Exam Score", fontsize=9)
    ax.set_ylabel("Number of Students", fontsize=9)
    ax.set_title("Examination Score Distribution", fontsize=10)

    ax.tick_params(labelsize=8)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


    # ----------------------------------------------
    # SCATTER PLOT
    # ----------------------------------------------

    st.subheader("Study Hours vs Examination Scores")

    fig, ax = plt.subplots(figsize=(5, 3))

    ax.scatter(
        filtered_df["Hours_Studied"],
        filtered_df["Exam_Score"],
        color=SCATTER_COLOR,
        alpha=0.4,
        s=10,
        marker="."
    )

    ax.set_xlabel("Hours Studied", fontsize=9)
    ax.set_ylabel("Exam Score", fontsize=9)
    ax.set_title("Study Hours vs Exam Scores", fontsize=10)

    ax.tick_params(labelsize=8)

    fig.tight_layout()

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


# ==================================================
# 6. COMPARATIVE SUMMARY TABLE
# ==================================================

st.divider()

st.subheader("Average Exam Scores Based on Parental Involvement")

if not filtered_df.empty:

    parental_summary = (
        filtered_df.groupby("Parental_Involvement")["Exam_Score"]
        .mean()
        .reset_index()
    )

    parental_summary.columns = [
        "Parental Involvement",
        "Average Exam Score"
    ]

    st.dataframe(
        parental_summary.round(2),
        use_container_width=True
    )

else:

    st.info("No records available.")


# ==================================================
# 7. DOWNLOAD FILTERED RECORDS
# ==================================================

st.divider()

st.subheader("Download Filtered Student Records")

csv_data = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Filtered Records as CSV",
    data=csv_data,
    file_name="filtered_student_records.csv",
    mime="text/csv"
)


# ==================================================
# 8. DATABASE MANAGEMENT: READ
# ==================================================

st.divider()

st.header("Student Database Management")

st.subheader("All Student Records")
st.caption(
    "The CSV has no Age column. Missing ages are synthetic values generated "
    f"between {SYNTHETIC_AGE_MIN} and {SYNTHETIC_AGE_MAX}; replace them with "
    "actual ages when available."
)

db_records = get_student_records()

st.dataframe(
    display_student_records(db_records),
    use_container_width=True,
    hide_index=True
)

st.write("Total Database Records:", len(db_records))


# ==================================================
# 9. CREATE: ADD NEW STUDENT
# ==================================================

st.divider()

st.subheader("Add New Student Record")

with st.form("add_student_form"):

    gender = st.selectbox(
        "Gender",
        sorted(df["Gender"].unique())
    )

    age = st.number_input(
        "Age",
        min_value=1,
        max_value=100,
        value=20
    )

    hours = st.number_input(
        "Hours Studied",
        min_value=0,
        max_value=100,
        value=5
    )

    attendance = st.number_input(
        "Attendance",
        min_value=0,
        max_value=100,
        value=80
    )

    exam_score = st.number_input(
        "Exam Score",
        min_value=0,
        max_value=100,
        value=70
    )

    motivation = st.selectbox(
        "Motivation Level",
        sorted(df["Motivation_Level"].unique())
    )

    parental = st.selectbox(
        "Parental Involvement",
        sorted(df["Parental_Involvement"].unique())
    )

    resources = st.selectbox(
        "Access to Resources",
        sorted(df["Access_to_Resources"].unique())
    )

    add_button = st.form_submit_button("Add Student")

    if add_button:

        new_record = df[DATA_COLUMNS].median(
            numeric_only=True
        ).to_dict()

        for col in CATEGORICAL_COLUMNS:
            new_record[col] = df[col].mode()[0]

        new_record.update({
            "Gender": gender,
            "Hours_Studied": hours,
            "Attendance": attendance,
            "Exam_Score": exam_score,
            "Motivation_Level": motivation,
            "Parental_Involvement": parental,
            "Access_to_Resources": resources
        })

        column_names = ", ".join(
            f'"{col}"' for col in DATA_COLUMNS
        )

        placeholders = ", ".join(
            ["?"] * (len(DATA_COLUMNS) + 1)
        )

        values = [age] + [
            None if pd.isna(new_record[col])
            else new_record[col]
            for col in DATA_COLUMNS
        ]

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            f"""
            INSERT INTO student (Age, {column_names})
            VALUES ({placeholders})
            """,
            values
        )

        new_id = cursor.lastrowid

        conn.commit()
        conn.close()

        st.success(
            f"Student added successfully! Student ID: {new_id}"
        )

        st.rerun()


# ==================================================
# 10. UPDATE: MODIFY STUDENT
# ==================================================

st.divider()

st.subheader("Update Student Record")

with st.form("update_student_form"):

    update_id = st.number_input(
        "Enter Student ID to Update",
        min_value=1,
        step=1
    )

    new_gender = st.selectbox(
        "Updated Gender",
        sorted(df["Gender"].unique()),
        key="update_gender"
    )

    new_age = st.number_input(
        "Updated Age",
        min_value=1,
        max_value=100,
        value=20,
        key="update_age"
    )

    new_hours = st.number_input(
        "Updated Hours Studied",
        min_value=0,
        max_value=100,
        value=5,
        key="update_hours"
    )

    new_attendance = st.number_input(
        "Updated Attendance",
        min_value=0,
        max_value=100,
        value=80,
        key="update_attendance"
    )

    new_score = st.number_input(
        "Updated Exam Score",
        min_value=0,
        max_value=100,
        value=70,
        key="update_score"
    )

    update_button = st.form_submit_button("Update Student")

    if update_button:

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            UPDATE student
            SET Gender = ?,
                Age = ?,
                Hours_Studied = ?,
                Attendance = ?,
                Exam_Score = ?
            WHERE student_id = ?
            """,
            (
                new_gender,
                new_age,
                new_hours,
                new_attendance,
                new_score,
                update_id
            )
        )

        updated = cursor.rowcount

        conn.commit()
        conn.close()

        if updated > 0:
            st.success("Student record updated successfully!")

        else:
            st.error("Student ID not found.")

        st.rerun()


# ==================================================
# 11. SEARCH: STUDENT BY ID
# ==================================================

st.divider()

st.subheader("Search Student by ID")

search_id = st.number_input(
    "Enter Student ID",
    min_value=1,
    step=1,
    key="search_id"
)

if st.button("Search Student"):

    conn = get_connection()

    search_result = pd.read_sql_query(
        "SELECT * FROM student WHERE student_id = ?",
        conn,
        params=(search_id,)
    )

    conn.close()

    if not search_result.empty:

        st.success("Student Record Found")

        st.dataframe(
            display_student_records(search_result),
            use_container_width=True
        )

    else:

        st.error("Student ID not found.")


# ==================================================
# 12. DELETE: STUDENT BY ID
# ==================================================

st.divider()

st.subheader("Delete Student Record")

with st.form("delete_student_form"):

    delete_id = st.number_input(
        "Enter Student ID to Delete",
        min_value=1,
        step=1
    )

    delete_button = st.form_submit_button("Delete Student")

    if delete_button:

        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute(
            "DELETE FROM student WHERE student_id = ?",
            (delete_id,)
        )

        deleted = cursor.rowcount

        conn.commit()
        conn.close()

        if deleted > 0:

            st.success("Student record deleted successfully!")

        else:

            st.error("Student ID not found.")

        st.rerun()


# ==================================================
# 13. LATEST DATABASE RECORDS
# ==================================================

st.divider()

st.subheader("Latest Student Database Records")

latest_records = get_student_records()

st.dataframe(
    display_student_records(latest_records),
    use_container_width=True,
    hide_index=True
)

st.caption("Student Performance Analytics and Management Dashboard")
