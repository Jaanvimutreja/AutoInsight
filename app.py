import streamlit as st
import pandas as pd

from core.pipeline import (
    ApprovalStatus,
    approve_generated_code,
    approve_plan,
    create_analysis_session,
    execute_approved_analysis,
    generate_code_for_approved_plan,
    reject_generated_code,
    reject_plan,
    repair_failed_analysis,
    validate_generated_analysis,
)

# ============================================================
# AUTOINSIGHT — Sleek sequential Streamlit frontend
# ============================================================

st.set_page_config(
    page_title="AutoInsight",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- State ----------------------------

DEFAULTS = {
    "page": "New Analysis",
    "dark_mode": True,
    "dataframe": None,
    "profile": None,
    "uploaded_filename": "",
    "uploaded_size": 0,
    "question": "",
    "session": None,
    "show_plan": False,
    "show_code": False,
    "history": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ------------------------- Theme ----------------------------

if st.session_state.dark_mode:
    BG = "#080A12"
    SIDEBAR = "#0B0E18"
    CARD = "#101420"
    CARD_2 = "#14182A"
    TEXT = "#F4F2FF"
    MUTED = "#8E91A6"
    BORDER = "#272B3F"
    PURPLE = "#8B5CF6"
    PURPLE_2 = "#A855F7"
    SUCCESS = "#34D399"
    WARNING = "#FBBF24"
else:
    BG = "#F7F7FB"
    SIDEBAR = "#FFFFFF"
    CARD = "#FFFFFF"
    CARD_2 = "#F5F3FF"
    TEXT = "#171321"
    MUTED = "#686579"
    BORDER = "#DDD9EA"
    PURPLE = "#7C3AED"
    PURPLE_2 = "#9333EA"
    SUCCESS = "#059669"
    WARNING = "#B7791F"

# -------------------------- CSS -----------------------------

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{
    font-family: Inter, sans-serif;
}}

.stApp {{
    background: {BG};
    color: {TEXT};
}}

.stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    opacity: .25;
    background:
        radial-gradient(circle at 78% 12%, rgba(139,92,246,.16), transparent 30%),
        radial-gradient(circle at 12% 88%, rgba(168,85,247,.08), transparent 28%);
}}

.stApp::after {{
    content: "";
    position: fixed;
    width: 900px;
    height: 320px;
    left: 18%;
    bottom: -70px;
    pointer-events: none;
    z-index: 0;
    border-top: 1px solid rgba(139,92,246,.18);
    border-radius: 50%;
    transform: rotate(-7deg);
    animation: purpleWave 9s ease-in-out infinite alternate;
}}

@keyframes purpleWave {{
    from {{ transform: rotate(-7deg) translateX(-25px); }}
    to {{ transform: rotate(-3deg) translateX(35px); }}
}}

[data-testid="stAppViewContainer"],
[data-testid="stSidebar"],
[data-testid="stHeader"] {{
    position: relative;
    z-index: 1;
}}

.main .block-container {{
    max-width: 1120px;
    padding-top: 28px;
    padding-bottom: 80px;
}}

[data-testid="stSidebar"] {{
    background: {SIDEBAR};
    border-right: 1px solid {BORDER};
}}

[data-testid="stSidebar"] .block-container {{
    padding: 28px 18px;
}}

.brand {{
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1.2px;
}}

.brand-accent {{
    color: {PURPLE_2};
}}

.tagline {{
    margin-top: 6px;
    color: {MUTED};
    font-size: 9px;
    letter-spacing: 1.8px;
    font-weight: 700;
}}

.page-title {{
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -1.1px;
    margin-bottom: 2px;
}}

.page-subtitle {{
    color: {MUTED};
    font-size: 13px;
    margin-bottom: 24px;
}}

.step-marker {{
    color: {PURPLE_2};
    font-weight: 800;
    font-size: 12px;
}}

.status-good {{
    color: {SUCCESS};
    font-weight: 700;
}}

.status-warn {{
    color: {WARNING};
    font-weight: 700;
}}

div.stButton > button {{
    border-radius: 9px;
    min-height: 42px;
    font-weight: 650;
    border: 1px solid {BORDER};
}}

div.stButton > button[kind="primary"] {{
    color: white;
    border: 0;
    background: linear-gradient(135deg, {PURPLE}, {PURPLE_2});
    box-shadow: 0 8px 24px rgba(139,92,246,.20);
}}

div.stButton > button[kind="primary"]:hover {{
    box-shadow: 0 10px 30px rgba(139,92,246,.34);
    border: 0;
}}

[data-testid="stFileUploader"] {{
    background: {CARD_2};
    border: 1px dashed {PURPLE};
    border-radius: 12px;
    padding: 8px;
}}

textarea, input {{
    background: {CARD_2} !important;
    color: {TEXT} !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid {BORDER};
    border-radius: 10px;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
    border-color: {BORDER};
    background: rgba(16,20,32,.72);
    border-radius: 14px;
}}

[data-testid="stMetric"] {{
    background: {CARD_2};
    border: 1px solid {BORDER};
    border-radius: 10px;
    padding: 12px;
}}

hr {{
    border-color: {BORDER};
}}

.section-space {{
    height: 10px;
}}

.timeline {{
    border-left: 2px solid rgba(139,92,246,.35);
    margin-left: 16px;
    padding-left: 22px;
}}

.complete-dot {{
    color: {SUCCESS};
}}

.active-dot {{
    color: {PURPLE_2};
}}

.pending-dot {{
    color: {MUTED};
}}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------- Helpers --------------------------

def profile_dataframe(df: pd.DataFrame) -> dict:
    columns = []
    for name in df.columns:
        series = df[name]
        columns.append(
            {
                "name": str(name),
                "dtype": str(series.dtype),
                "missing_count": int(series.isna().sum()),
                "unique_count": int(series.nunique()),
                "sample_values": [
                    str(v) for v in series.dropna().head(5)
                ],
            }
        )

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "column_names": [str(c) for c in df.columns],
        "columns": columns,
        "numeric_columns": [
            str(c) for c in df.select_dtypes(include="number").columns
        ],
        "categorical_columns": [
            str(c) for c in df.select_dtypes(exclude="number").columns
        ],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def reset_analysis():
    st.session_state.dataframe = None
    st.session_state.profile = None
    st.session_state.uploaded_filename = ""
    st.session_state.uploaded_size = 0
    st.session_state.question = ""
    st.session_state.session = None
    st.session_state.show_plan = False
    st.session_state.show_code = False


def workflow_state(index: int):
    session = st.session_state.session

    if index == 1:
        return (
            st.session_state.dataframe is not None,
            st.session_state.dataframe is None,
        )

    if session is None:
        return False, False

    if index == 2:
        done = session.plan_approval == ApprovalStatus.APPROVED
        active = session.plan is not None and not done
        return done, active

    if index == 3:
        done = session.generated_code is not None
        active = (
            session.plan_approval == ApprovalStatus.APPROVED
            and not done
        )
        return done, active

    if index == 4:
        done = (
            session.security_result is not None
            and session.security_result.safe
        )
        active = session.generated_code is not None and not done
        return done, active

    if index == 5:
        done = (
            session.execution_result is not None
            and session.execution_result.success
        )
        active = (
            session.code_approval == ApprovalStatus.APPROVED
            and session.execution_result is None
        )
        return done, active

    if index == 6:
        done = (
            session.execution_result is not None
            and session.execution_result.success
        )
        return done, False

    return False, False

# ============================================================
# Intelligent Visualization Engine
# ============================================================

import re
import matplotlib.pyplot as plt


def find_date_columns(df: pd.DataFrame) -> list[str]:
    """Find columns that are likely to contain dates."""

    date_columns = []

    for column in df.columns:
        name = str(column).lower()

        if any(
            word in name
            for word in [
                "date",
                "time",
                "month",
                "year",
                "day",
                "quarter",
            ]
        ):
            try:
                converted = pd.to_datetime(
                    df[column],
                    errors="coerce"
                )

                if converted.notna().mean() >= 0.6:
                    date_columns.append(str(column))

            except Exception:
                pass

    return date_columns


def find_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Find useful categorical columns."""

    categorical = []

    for column in df.columns:
        series = df[column]

        if (
            series.dtype == "object"
            or str(series.dtype).startswith("category")
            or str(series.dtype) == "bool"
        ):
            unique_count = series.nunique(dropna=True)

            if 2 <= unique_count <= min(30, len(df)):
                categorical.append(str(column))

    return categorical


def find_numeric_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric columns."""

    return [
        str(column)
        for column in df.select_dtypes(
            include="number"
        ).columns
    ]


def detect_question_intent(question: str) -> str:
    """
    Detect the likely visualization intent from the user's question.
    """

    question = (question or "").lower()

    if any(
        word in question
        for word in [
            "trend",
            "over time",
            "over the years",
            "over months",
            "monthly",
            "yearly",
            "quarterly",
            "change over time",
            "how did",
            "growth",
            "decline",
            "increase",
            "decrease",
        ]
    ):
        return "trend"

    if any(
        word in question
        for word in [
            "percentage",
            "percent",
            "proportion",
            "share",
            "distribution of sales",
            "contribution",
        ]
    ):
        return "proportion"

    if any(
        word in question
        for word in [
            "relationship",
            "correlation",
            "related",
            "association",
            "impact",
            "affect",
            "vs",
            "versus",
            "compared with",
        ]
    ):
        return "relationship"

    if any(
        word in question
        for word in [
            "distribution",
            "spread",
            "range",
            "frequency",
            "how many",
        ]
    ):
        return "distribution"

    if any(
        word in question
        for word in [
            "highest",
            "lowest",
            "top",
            "bottom",
            "best",
            "worst",
            "compare",
            "comparison",
            "by region",
            "by product",
            "by category",
        ]
    ):
        return "comparison"

    return "comparison"


def choose_visualization(
    df: pd.DataFrame,
    question: str = "",
) -> dict:
    """
    Decide which visualization is most appropriate.

    Returns a configuration describing the chart and the
    columns that should be used.
    """

    if df is None or df.empty:
        return {
            "type": "none",
            "title": "No data available",
        }

    numeric_columns = find_numeric_columns(df)
    categorical_columns = find_categorical_columns(df)
    date_columns = find_date_columns(df)

    intent = detect_question_intent(question)

    # --------------------------------------------------------
    # 1. Explicit trend / time-series question
    # --------------------------------------------------------

    if intent == "trend" and date_columns and numeric_columns:
        return {
            "type": "line",
            "x": date_columns[0],
            "y": numeric_columns[0],
            "title": f"{numeric_columns[0]} over time",
        }

    # --------------------------------------------------------
    # 2. Relationship / correlation
    # --------------------------------------------------------

    if intent == "relationship" and len(numeric_columns) >= 2:
        return {
            "type": "scatter",
            "x": numeric_columns[0],
            "y": numeric_columns[1],
            "title": (
                f"{numeric_columns[1]} vs "
                f"{numeric_columns[0]}"
            ),
        }

    # --------------------------------------------------------
    # 3. Distribution
    # --------------------------------------------------------

    if intent == "distribution" and numeric_columns:
        return {
            "type": "histogram",
            "column": numeric_columns[0],
            "title": f"Distribution of {numeric_columns[0]}",
        }

    # --------------------------------------------------------
    # 4. Proportion / share
    # --------------------------------------------------------

    if (
        intent == "proportion"
        and categorical_columns
        and numeric_columns
    ):
        category = categorical_columns[0]

        if df[category].nunique() <= 8:
            return {
                "type": "pie",
                "category": category,
                "value": numeric_columns[0],
                "title": (
                    f"{numeric_columns[0]} by {category}"
                ),
            }

    # --------------------------------------------------------
    # 5. Generic trend if dataset has dates
    # --------------------------------------------------------

    if date_columns and numeric_columns:
        return {
            "type": "line",
            "x": date_columns[0],
            "y": numeric_columns[0],
            "title": f"{numeric_columns[0]} over time",
        }

    # --------------------------------------------------------
    # 6. Category + numeric → bar
    # --------------------------------------------------------

    if categorical_columns and numeric_columns:
        return {
            "type": "bar",
            "category": categorical_columns[0],
            "value": numeric_columns[0],
            "title": (
                f"{numeric_columns[0]} by "
                f"{categorical_columns[0]}"
            ),
        }

    # --------------------------------------------------------
    # 7. Two numeric columns → scatter
    # --------------------------------------------------------

    if len(numeric_columns) >= 2:
        return {
            "type": "scatter",
            "x": numeric_columns[0],
            "y": numeric_columns[1],
            "title": (
                f"{numeric_columns[1]} vs "
                f"{numeric_columns[0]}"
            ),
        }

    # --------------------------------------------------------
    # 8. One numeric column → histogram
    # --------------------------------------------------------

    if numeric_columns:
        return {
            "type": "histogram",
            "column": numeric_columns[0],
            "title": (
                f"Distribution of "
                f"{numeric_columns[0]}"
            ),
        }

    return {
        "type": "none",
        "title": "No suitable visualization available",
    }


def render_visualization(
    df: pd.DataFrame,
    question: str = "",
):
    """
    Render the visualization selected by AutoInsight.
    """

    config = choose_visualization(
        df,
        question,
    )

    chart_type = config["type"]

    if chart_type == "none":
        st.info(
            "There is not enough structured data "
            "for an automatic visualization."
        )
        return

    # ========================================================
    # LINE
    # ========================================================

    if chart_type == "line":

        x = config["x"]
        y = config["y"]

        chart_df = df[[x, y]].copy()

        chart_df[x] = pd.to_datetime(
            chart_df[x],
            errors="coerce"
        )

        chart_df[y] = pd.to_numeric(
            chart_df[y],
            errors="coerce"
        )

        chart_df = (
            chart_df
            .dropna()
            .sort_values(x)
        )

        if chart_df.empty:
            st.info("Not enough valid data for this chart.")
            return

        chart_df = (
            chart_df
            .set_index(x)
            [[y]]
        )

        st.caption(config["title"])

        st.line_chart(
            chart_df,
            use_container_width=True,
            height=300,
        )

        return

    # ========================================================
    # BAR
    # ========================================================

    if chart_type == "bar":

        category = config["category"]
        value = config["value"]

        chart_df = df[[category, value]].copy()

        chart_df[value] = pd.to_numeric(
            chart_df[value],
            errors="coerce"
        )

        chart_df = chart_df.dropna()

        chart_df = (
            chart_df
            .groupby(category)[value]
            .sum()
            .sort_values(ascending=False)
            .head(10)
            .sort_values()
        )

        if chart_df.empty:
            st.info("Not enough valid data for this chart.")
            return

        st.caption(config["title"])

        st.bar_chart(
            chart_df,
            use_container_width=True,
            height=300,
        )

        return

    # ========================================================
    # PIE
    # ========================================================

    if chart_type == "pie":

        category = config["category"]
        value = config["value"]

        chart_df = df[[category, value]].copy()

        chart_df[value] = pd.to_numeric(
            chart_df[value],
            errors="coerce"
        )

        chart_df = chart_df.dropna()

        chart_df = (
            chart_df
            .groupby(category)[value]
            .sum()
            .sort_values(ascending=False)
        )

        if chart_df.empty:
            st.info("Not enough valid data for this chart.")
            return

        fig, ax = plt.subplots(
            figsize=(6, 4)
        )

        ax.pie(
            chart_df.values,
            labels=chart_df.index.astype(str),
            autopct="%1.1f%%",
            startangle=90,
        )

        ax.set_title(
            config["title"]
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)

        return

    # ========================================================
    # SCATTER
    # ========================================================

    if chart_type == "scatter":

        x = config["x"]
        y = config["y"]

        chart_df = df[[x, y]].copy()

        chart_df[x] = pd.to_numeric(
            chart_df[x],
            errors="coerce"
        )

        chart_df[y] = pd.to_numeric(
            chart_df[y],
            errors="coerce"
        )

        chart_df = chart_df.dropna()

        if chart_df.empty:
            st.info("Not enough valid data for this chart.")
            return

        fig, ax = plt.subplots(
            figsize=(7, 4)
        )

        ax.scatter(
            chart_df[x],
            chart_df[y],
            alpha=0.65,
        )

        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.set_title(config["title"])

        ax.grid(
            alpha=0.15
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)

        return

    # ========================================================
    # HISTOGRAM
    # ========================================================

    if chart_type == "histogram":

        column = config["column"]

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        ).dropna()

        if values.empty:
            st.info("Not enough valid data for this chart.")
            return

        fig, ax = plt.subplots(
            figsize=(7, 4)
        )

        ax.hist(
            values,
            bins=20,
        )

        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
        ax.set_title(config["title"])

        ax.grid(
            axis="y",
            alpha=0.15,
        )

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)
# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.markdown(
        '<div class="brand">Auto<span class="brand-accent">Insight</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="tagline">AI DATA ANALYSIS ENGINE</div>',
        unsafe_allow_html=True,
    )

    st.write("")

    pages = [
        ("⌂", "Dashboard"),
        ("✦", "New Analysis"),
        ("↺", "History"),
        ("▤", "Datasets"),
        ("◌", "Insights"),
        ("⚙", "Settings"),
    ]

    for icon, name in pages:
        if st.button(
            f"{icon}  {name}",
            key=f"side_{name}",
            use_container_width=True,
            type="primary" if st.session_state.page == name else "secondary",
        ):
            st.session_state.page = name
            st.rerun()

    st.write("")
    st.divider()

    st.markdown("**System Status**")
    st.markdown(
        '<span class="status-good">● All systems operational</span>',
        unsafe_allow_html=True,
    )

    st.write("")

    dark = st.toggle(
        "Dark mode",
        value=st.session_state.dark_mode,
        key="sidebar_dark",
    )
    if dark != st.session_state.dark_mode:
        st.session_state.dark_mode = dark
        st.rerun()


# ============================================================
# Top bar
# ============================================================

top1, top2 = st.columns([5, 1])

with top1:
    st.markdown(
        '<div class="brand">Auto<span class="brand-accent">Insight</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="tagline">AI DATA ANALYSIS ENGINE</div>',
        unsafe_allow_html=True,
    )

with top2:
    st.markdown(
        '<div style="text-align:right; padding-top:8px;">'
        '<span class="status-good">● Operational</span>'
        '</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# Settings
# ============================================================

if st.session_state.page == "Settings":
    st.markdown('<div class="page-title">Settings</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Keep the workspace simple and configured to your preference.</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Appearance")
        st.write("Choose how AutoInsight looks.")
        setting_dark = st.toggle(
            "Dark mode",
            value=st.session_state.dark_mode,
            key="settings_dark",
        )
        if setting_dark != st.session_state.dark_mode:
            st.session_state.dark_mode = setting_dark
            st.rerun()

    with st.container(border=True):
        st.subheader("Security")
        st.write(
            "AI-generated analysis code is validated before execution "
            "and execution requires explicit approval."
        )

    with st.container(border=True):
        st.subheader("Current analysis")
        st.write(
            "Reset the current dataset, question, plan and execution state."
        )
        if st.button("Reset Current Analysis", use_container_width=True):
            reset_analysis()
            st.success("Current analysis reset.")

    st.stop()


# ============================================================
# History
# ============================================================

if st.session_state.page == "History":
    st.markdown('<div class="page-title">History</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Your completed AutoInsight analyses.</div>',
        unsafe_allow_html=True,
    )

    if not st.session_state.history:
        st.info("No completed analyses yet.")
    else:
        for item in reversed(st.session_state.history):
            with st.container(border=True):
                st.write(item["filename"])
                st.caption(item["question"])
                st.success(item["status"])

    st.stop()


# ============================================================
# Datasets
# ============================================================

if st.session_state.page == "Datasets":
    st.markdown('<div class="page-title">Datasets</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Inspect the dataset currently loaded in this session.</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.dataframe is None:
        st.info("No dataset is loaded.")
    else:
        df = st.session_state.dataframe
        st.write(st.session_state.uploaded_filename)
        st.caption(f"{len(df):,} rows · {len(df.columns)} columns")
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            height=600,
        )

    st.stop()


# ============================================================
# Insights
# ============================================================

if st.session_state.page == "Insights":
    st.markdown('<div class="page-title">Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Results from your completed analysis.</div>',
        unsafe_allow_html=True,
    )

    session = st.session_state.session

    if session is None or session.execution_result is None:
        st.info("Complete an analysis to see results here.")
    elif session.execution_result.success:
        st.success("Analysis completed successfully.")
        if session.execution_result.stdout:
            st.code(session.execution_result.stdout, language="text")
    else:
        st.error("The analysis execution failed.")
        if session.execution_result.stderr:
            st.code(session.execution_result.stderr, language="text")

    st.stop()


# ============================================================
# Dashboard
# ============================================================

if st.session_state.page == "Dashboard":
    st.markdown('<div class="page-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">A quiet overview of the dataset you are working with.</div>',
        unsafe_allow_html=True,
    )

    df = st.session_state.dataframe

    if df is None:
        st.info("No active dataset. Start a new analysis.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", len(df.columns))
        c3.metric("Missing Values", int(df.isna().sum().sum()))
        c4.metric("Duplicates", int(df.duplicated().sum()))

        numeric = df.select_dtypes(include="number")

        if not numeric.empty:
            with st.container(border=True):
                st.subheader("Automatic data view")
                chart_columns = list(numeric.columns[:2])
                st.line_chart(
                    numeric[chart_columns].head(100),
                    use_container_width=True,
                    height=280,
                )

        with st.container(border=True):
            st.subheader("Recent data")
            st.dataframe(
                df.head(10),
                use_container_width=True,
                hide_index=True,
            )

    st.stop()


# ============================================================
# New Analysis — sequential workspace
# ============================================================

st.markdown(
    '<div class="page-title">Let’s uncover insights from your data</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="page-subtitle">Upload your dataset, ask a question, and let AutoInsight guide the analysis.</div>',
    unsafe_allow_html=True,
)

# ----------------------- Workflow ----------------------------

workflow = [
    ("1", "Upload", "Load your dataset"),
    ("2", "Overview", "Understand the data"),
    ("3", "Question", "Tell AI what you need"),
    ("4", "Plan", "Review AI’s approach"),
    ("5", "Code", "Validate before execution"),
    ("6", "Results", "See the answer"),
]

for index, (number, title, description) in enumerate(workflow, start=1):
    done, active = workflow_state(index)

    with st.container(border=True):
        marker = "✓" if done else number
        state = "completed" if done else "current" if active else "pending"

        st.markdown(
            f"**{marker}  {title}**  ·  {description}"
        )

        # ------------------------------------------------------
        # 1. Upload
        # ------------------------------------------------------
        if index == 1:
            uploaded = st.file_uploader(
                "Dataset",
                type=["csv", "xlsx", "xls"],
                key="dataset_upload",
                label_visibility="collapsed",
                help="Maximum file size: 50 MB",
            )

            if uploaded is not None:
                if uploaded.size > 50 * 1024 * 1024:
                    st.error("Maximum file size is 50 MB.")
                else:
                    try:
                        if uploaded.name.lower().endswith(".csv"):
                            df = pd.read_csv(uploaded)
                        else:
                            df = pd.read_excel(uploaded)

                        if df.empty:
                            st.error("The uploaded dataset is empty.")
                        elif uploaded.name != st.session_state.uploaded_filename:
                            st.session_state.dataframe = df
                            st.session_state.profile = profile_dataframe(df)
                            st.session_state.uploaded_filename = uploaded.name
                            st.session_state.uploaded_size = uploaded.size
                            st.session_state.session = None
                            st.session_state.question = ""
                            st.session_state.show_plan = False
                            st.session_state.show_code = False
                            st.rerun()

                    except Exception as error:
                        st.error(f"Unable to read dataset: {error}")

            if st.session_state.dataframe is None:
                st.caption("CSV and Excel files · Maximum 50 MB")
            else:
                st.success(
                    f"{st.session_state.uploaded_filename} loaded successfully."
                )

        # ------------------------------------------------------
        # 2. Overview
        # ------------------------------------------------------
        if index == 2:
            df = st.session_state.dataframe

            if df is None:
                st.caption("Upload a dataset to see its overview.")
            else:
                missing = int(df.isna().sum().sum())
                quality = (1 - missing / max(int(df.size), 1)) * 100

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Rows", f"{len(df):,}")
                c2.metric("Columns", len(df.columns))
                c3.metric("Quality", f"{quality:.1f}%")
                c4.metric(
                    "File size",
                    f"{st.session_state.uploaded_size / 1024 / 1024:.1f} MB",
                )

                preview, chart = st.columns([1.45, 1])

                with preview:
                    st.dataframe(
                        df.head(6),
                        use_container_width=True,
                        hide_index=True,
                    )

                with chart:
                    numeric = df.select_dtypes(include="number")
                    if not numeric.empty:
                        st.line_chart(
                            numeric.head(60).iloc[:, :2],
                            use_container_width=True,
                            height=220,
                        )
                    else:
                        st.caption(
                            "No numeric columns available for a default chart."
                        )

        # ------------------------------------------------------
        # 3. Question
        # ------------------------------------------------------
        if index == 3:
            if st.session_state.dataframe is None:
                st.caption("Upload a dataset before asking a question.")
            else:
                question = st.text_area(
                    "Question",
                    value=st.session_state.question,
                    placeholder="For example: Which region generated the highest revenue?",
                    height=105,
                    label_visibility="collapsed",
                    key="analysis_question_box",
                )
                st.session_state.question = question

                examples = [
                    "Which region generated the highest revenue?",
                    "What trends can be identified over time?",
                    "Which products have the highest profit?",
                    "What factors are associated with lower sales?",
                ]

                st.caption("Example questions")
                selected_example = st.selectbox(
                    "Example",
                    ["Choose an example..."] + examples,
                    label_visibility="collapsed",
                )

                if selected_example != "Choose an example...":
                    if st.button(
                        "Use Example Question",
                        key="use_example",
                    ):
                        st.session_state.question = selected_example
                        st.rerun()

                if st.button(
                    "Generate Analysis Plan",
                    type="primary",
                    use_container_width=True,
                    key="generate_plan",
                ):
                    if not st.session_state.question.strip():
                        st.warning("Enter a question first.")
                    else:
                        try:
                            with st.spinner("Creating your analysis plan..."):
                                st.session_state.session = create_analysis_session(
                                    question=st.session_state.question,
                                    dataframe=st.session_state.dataframe,
                                    profile=st.session_state.profile,
                                )
                            st.session_state.show_plan = True
                            st.session_state.show_code = False
                            st.rerun()
                        except Exception as error:
                            st.error(
                                f"Unable to create analysis plan: {error}"
                            )

        # ------------------------------------------------------
        # 4. Plan
        # ------------------------------------------------------
        if index == 4:
            session = st.session_state.session

            if session is None or session.plan is None:
                st.caption(
                    "Generate an analysis plan to see the AI’s approach."
                )
            else:
                st.write("Objective")
                st.info(session.plan.objective)

                left, right = st.columns(2)

                with left:
                    st.write("Proposed steps")
                    for n, step in enumerate(session.plan.steps, start=1):
                        st.write(f"{n}. {step}")

                    st.write("Columns to be used")
                    if session.plan.columns:
                        st.write(
                            " · ".join(session.plan.columns)
                        )
                    else:
                        st.caption("No specific columns required.")

                with right:
                    st.write("Reasoning")
                    st.write(session.plan.reasoning)

                if session.plan_approval == ApprovalStatus.PENDING:
                    p1, p2 = st.columns(2)

                    with p1:
                        if st.button(
                            "Reject Plan",
                            key="reject_plan",
                            use_container_width=True,
                        ):
                            try:
                                reject_plan(session)
                                st.session_state.show_plan = False
                                st.rerun()
                            except Exception as error:
                                st.error(str(error))

                    with p2:
                        if st.button(
                            "Approve Plan",
                            type="primary",
                            key="approve_plan",
                            use_container_width=True,
                        ):
                            try:
                                approve_plan(session)
                                st.session_state.show_plan = True
                                st.rerun()
                            except Exception as error:
                                st.error(str(error))
                
                elif session.plan_approval == ApprovalStatus.APPROVED:
                    st.success("Plan approved.")

                elif session.plan_approval == ApprovalStatus.REJECTED:
                    st.error("Plan rejected.")
                    st.caption("Generate a new analysis plan from the Question step.")

                # ------------------------------------------------------
        # 5. Code + Security
        # ------------------------------------------------------
        if index == 5:
            session = st.session_state.session

            # No analysis session exists
            if session is None:
                st.caption(
                    "The approved analysis will appear here."
                )

            # Plan has not been approved
            elif session.plan_approval != ApprovalStatus.APPROVED:
                st.caption(
                    "Approve the analysis plan first."
                )

            # No generated code exists
            elif session.generated_code is None:
                if st.button(
                    "Generate Analysis Code",
                    type="primary",
                    use_container_width=True,
                    key="generate_code",
                ):
                    try:
                        with st.spinner(
                            "Generating and validating analysis code..."
                        ):
                            generate_code_for_approved_plan(session)
                            validate_generated_analysis(session)

                        # New code is waiting for human approval
                        session.code_approval = ApprovalStatus.PENDING

                        st.session_state.show_code = True
                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Unable to generate analysis code: {error}"
                        )

            # Generated code exists
            else:

                # ----------------------------------------------
                # Display generated code
                # ----------------------------------------------
                if st.session_state.show_code:
                    st.write("Generated analysis code")

                    st.code(
                        session.generated_code.code,
                        language="python",
                    )

                # ----------------------------------------------
                # Security validation status
                # ----------------------------------------------
                if session.security_result is None:

                    st.warning(
                        "Security validation is pending."
                    )

                elif session.security_result.safe:

                    st.success(
                        "Security validation passed."
                    )

                else:

                    st.error(
                        "Security validation failed."
                    )

                    if session.security_result.reason:
                        st.caption(
                            session.security_result.reason
                        )

                # ----------------------------------------------
                # CODE IS WAITING FOR HUMAN APPROVAL
                # ----------------------------------------------
                if (
                    session.security_result is not None
                    and session.security_result.safe
                    and session.code_approval
                    == ApprovalStatus.PENDING
                ):

                    c1, c2 = st.columns(2)

                    # ------------------------------------------
                    # REJECT CODE
                    # ------------------------------------------
                    with c1:

                        if st.button(
                            "Reject Code",
                            key="reject_code",
                            use_container_width=True,
                        ):

                            try:

                                reject_generated_code(session)

                                # Remove rejected code
                                session.generated_code = None

                                # Remove old validation result
                                session.security_result = None

                                # Remove any previous execution result
                                session.execution_result = None

                                # Reset approval state
                                session.code_approval = (
                                    ApprovalStatus.PENDING
                                )

                                st.session_state.show_code = False

                                st.rerun()

                            except Exception as error:

                                st.error(
                                    f"Unable to reject code: {error}"
                                )

                    # ------------------------------------------
                    # APPROVE & EXECUTE
                    # ------------------------------------------
                    with c2:

                        if st.button(
                            "Approve & Execute",
                            type="primary",
                            key="execute_code",
                            use_container_width=True,
                        ):

                            try:

                                # Mark code as approved
                                approve_generated_code(session)

                                with st.spinner(
                                    "Running the approved analysis..."
                                ):
                                    execute_approved_analysis(
                                        session
                                    )

                                # Store execution history
                                st.session_state.history.append(
                                    {
                                        "filename": (
                                            st.session_state.uploaded_filename
                                        ),
                                        "question": (
                                            st.session_state.question
                                        ),
                                        "status": (
                                            "Completed"
                                            if (
                                                session.execution_result
                                                and session.execution_result.success
                                            )
                                            else "Failed"
                                        ),
                                    }
                                )

                                st.rerun()

                            except Exception as error:

                                st.error(
                                    f"Execution failed: {error}"
                                )

                # ----------------------------------------------
                # CODE APPROVED
                # ----------------------------------------------
                elif (
                    session.code_approval
                    == ApprovalStatus.APPROVED
                ):

                    if (
                        session.execution_result is not None
                        and session.execution_result.success
                    ):

                        st.success(
                            "Code approved and executed."
                        )

                    else:

                        st.info(
                            "Code approved."
                        )

                # ----------------------------------------------
                # CODE REJECTED
                # ----------------------------------------------
                elif (
                    session.code_approval
                    == ApprovalStatus.REJECTED
                ):

                    st.error(
                        "Code rejected."
                    )

                    st.caption(
                        "The rejected code will not be executed."
                    )

                    if st.button(
                        "Generate New Analysis Code",
                        type="primary",
                        key="regenerate_code",
                        use_container_width=True,
                    ):

                        try:

                            # Clear rejected code
                            session.generated_code = None

                            # Clear old security result
                            session.security_result = None

                            # Clear previous execution result
                            session.execution_result = None

                            # Start a fresh approval cycle
                            session.code_approval = (
                                ApprovalStatus.PENDING
                            )

                            st.session_state.show_code = False

                            st.rerun()

                        except Exception as error:

                            st.error(
                                f"Unable to restart code generation: {error}"
                            )
        # ------------------------------------------------------
        # 6. Results
        # ------------------------------------------------------
        if index == 6:
            session = st.session_state.session

            if session is None or session.execution_result is None:
                st.caption(
                    "Results will appear after approved execution."
                )
            elif session.execution_result.success:
                st.success("Analysis completed successfully.")

                output = session.execution_result.stdout

                if output:
                    st.code(output, language="text")

                df = st.session_state.dataframe
                numeric = (
                    df.select_dtypes(include="number")
                    if df is not None
                    else pd.DataFrame()
                )

                if not numeric.empty:
                    st.subheader("Data view")
                    st.line_chart(
                        numeric.head(100).iloc[:, :2],
                        use_container_width=True,
                        height=280,
                    )
            else:
                st.error("Analysis execution failed.")

                if session.execution_result.stderr:
                    st.code(
                        session.execution_result.stderr,
                        language="text",
                    )

                if session.repair_attempts < 3:
                    if st.button(
                        "Repair Failed Analysis",
                        type="primary",
                        use_container_width=True,
                        key="repair_analysis",
                    ):
                        try:
                            with st.spinner("Repairing the failed analysis..."):
                                repair_failed_analysis(session)
                                validate_generated_analysis(session)

                            st.session_state.show_code = True
                            st.rerun()
                        except Exception as error:
                            st.error(str(error))
                else:
                    st.warning(
                        "Maximum repair attempts reached."
                    )