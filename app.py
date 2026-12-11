
"""
AutoML Intelligence Agent
Main Streamlit Application
Powered by Google Gemini, Python and Scikit-learn.
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px

from dotenv import load_dotenv

from automl_agent.agent import run_agent
from automl_agent.data_tools import DatasetWorkspace


# =========================================
# APPLICATION CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "models"
REPORT_DIR = ARTIFACT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env", override=True)

st.set_page_config(
    page_title="AutoML Intelligence Agent",
    page_icon="🧠",
    layout="wide"
)


# =========================================
# CUSTOM STYLING
# =========================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 36px;
        font-weight: 800;
        color: #2563EB;
    }

    .sub-title {
        font-size: 15px;
        color: #64748B;
    }

    .metric-card {
        background-color: rgba(128,128,128,0.08);
        padding: 18px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# =========================================
# SESSION STATE
# =========================================

if "agent_output" not in st.session_state:
    st.session_state.agent_output = None

if "workspace" not in st.session_state:
    st.session_state.workspace = None

if "agent_logs" not in st.session_state:
    st.session_state.agent_logs = []


# =========================================
# HEADER
# =========================================

st.markdown(
    '<div class="main-title">🧠 AutoML Intelligence Agent</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="sub-title">
    Autonomous Machine Learning Engineer powered by Gemini.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()


# =========================================
# SIDEBAR
# =========================================

with st.sidebar:

    st.header("⚙️ Configuration")

    st.subheader("Gemini API")

    api_key = st.text_input(
        "Gemini API Key",
        value=os.getenv("GEMINI_API_KEY", ""),
        type="password",
        help="Your Gemini API key is used locally."
    )

    model_name = st.text_input(
        "Gemini Model",
        value=os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        ),
        help="Gemini model used by the autonomous AutoML agent."
    )

    st.divider()

    st.subheader("Agent Configuration")

    st.write(
        "Single autonomous agent with "
        "registered Python ML tools."
    )

    st.info(
        """
        The agent can:

        - Inspect datasets
        - Profile features
        - Select ML algorithms
        - Train models
        - Evaluate results
        - Compare experiments
        - Save the best model
        """
    )

    st.divider()

    st.caption(
        "AutoML Intelligence Agent | Gemini"
    )


# =========================================
# DATASET UPLOAD
# =========================================

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is not None:

    try:

        df = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python"
        )

        if df.empty:
            st.error("The uploaded dataset is empty.")
            st.stop()

        if len(df) > 100000:

            st.warning(
                "Dataset exceeds 100,000 rows. "
                "Using the first 100,000 rows."
            )

            df = df.head(100000).copy()

        if len(df.columns) > 100:

            st.error(
                "Maximum supported columns: 100."
            )

            st.stop()

        df.columns = df.columns.astype(str)

        if not df.columns.is_unique:

            st.error(
                "Duplicate column names found. "
                "Please rename duplicate columns."
            )

            st.stop()

        st.success(
            f"Dataset loaded successfully: "
            f"{len(df):,} rows and {len(df.columns)} columns."
        )

    except Exception as exc:

        st.error(f"Dataset loading failed: {exc}")
        st.stop()

    # =====================================
    # DATASET PREVIEW
    # =====================================

    with st.expander(
        "📊 Dataset Preview",
        expanded=True
    ):

        st.dataframe(
            df.head(15),
            use_container_width=True
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Rows",
            f"{len(df):,}"
        )

        col2.metric(
            "Columns",
            len(df.columns)
        )

        col3.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    # =====================================
    # USER OBJECTIVE
    # =====================================

    st.divider()

    st.header("2. Define ML Objective")

    col1, col2 = st.columns(2)

    with col1:

        target_column = st.selectbox(
            "Select Target Column",
            options=list(df.columns)
        )

    with col2:

        task_preference = st.selectbox(
            "Problem Type",
            [
                "Let the agent decide",
                "Classification",
                "Regression"
            ]
        )

    objective = st.text_area(
        "Describe your machine learning objective",
        value=(
            f"Predict {target_column} "
            "using the other available features."
        ),
        height=100
    )

    metric_preference = st.selectbox(
        "Preferred Evaluation Metric",
        [
            "Let the agent decide",
            "F1 weighted",
            "Accuracy",
            "RMSE",
            "MAE",
            "R²"
        ]
    )

    st.divider()

    # =====================================
    # RUN AGENT
    # =====================================

    st.header("3. Start Autonomous Agent")

    run_button = st.button(
        "🚀 Run AutoML Agent",
        type="primary",
        use_container_width=True
    )

    if run_button:

        if not api_key.strip():

            st.error(
                "Please provide your Gemini API key."
            )

            st.stop()

        if not model_name.strip():

            st.error(
                "Please enter a Gemini model ID."
            )

            st.stop()

        if not objective.strip():

            st.error(
                "Please enter a machine learning objective."
            )

            st.stop()

        if task_preference == "Classification":

            if df[target_column].nunique() < 2:

                st.error(
                    "Classification requires at least "
                    "two target classes."
                )

                st.stop()

        # Create dataset workspace

        workspace = DatasetWorkspace(
            dataframe=df,
            target_column=target_column,
            objective=objective,
            artifact_dir=ARTIFACT_DIR,
            task_preference=task_preference,
            metric_preference=metric_preference
        )

        st.session_state.workspace = workspace
        st.session_state.agent_output = None
        st.session_state.agent_logs = []

        # ---------------------------------
        # EXECUTION STATUS
        # ---------------------------------

        st.subheader("Agent Execution")

        status = st.status(
            "Initializing Gemini autonomous agent...",
            expanded=True
        )

        def log_message(message):

            st.session_state.agent_logs.append(message)
            status.write(message)

        try:

            # Gemini-powered autonomous agent

            result = run_agent(
                api_key=api_key.strip(),
                model_name=model_name.strip(),
                workspace=workspace,
                log_callback=log_message
            )

            st.session_state.agent_output = result

            status.update(
                label="Agent execution completed",
                state="complete",
                expanded=True
            )

        except Exception as exc:

            status.update(
                label="Agent execution failed",
                state="error",
                expanded=True
            )

            st.error(f"Agent error: {exc}")
            st.exception(exc)


# =========================================
# DISPLAY RESULTS
# =========================================

result = st.session_state.agent_output
workspace = st.session_state.workspace

if result and workspace:

    st.divider()

    st.header("4. Agent Final Report")

    st.markdown(
        result.get(
            "final_text",
            "No final response available."
        )
    )

    # =====================================
    # EXPERIMENT SUMMARY
    # =====================================

    st.divider()

    st.header("5. Model Experiments")

    experiments = workspace.experiments

    if experiments:

        results_df = pd.DataFrame(experiments)

        display_columns = [
            c for c in results_df.columns
            if c not in [
                "model_path",
                "selection_score"
            ]
        ]

        st.dataframe(
            results_df[display_columns],
            use_container_width=True,
            hide_index=True
        )

        # ---------------------------------
        # METRICS
        # ---------------------------------

        metric_columns = [
            c for c in [
                "accuracy",
                "f1_weighted",
                "precision_weighted",
                "recall_weighted",
                "rmse",
                "mae",
                "r2"
            ]
            if c in results_df.columns
        ]

        if metric_columns:

            st.subheader(
                "Model Performance Comparison"
            )

            selected_metric = st.selectbox(
                "Choose metric for visualization",
                metric_columns
            )

            fig = px.bar(
                results_df,
                x="model_name",
                y=selected_metric,
                color="model_name",
                title=f"Model Comparison - {selected_metric}",
                text_auto=".3f"
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title="ML Algorithm",
                yaxis_title=selected_metric
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        # ---------------------------------
        # BEST MODEL
        # ---------------------------------

        if workspace.saved_model_path:

            best_model = max(
                experiments,
                key=lambda x: x["selection_score"]
            )

            st.success(
                f"Selected Model: {best_model['model_name']}"
            )

            metric_name = best_model["selection_metric"]
            metric_value = best_model.get(metric_name)

            if metric_value is not None:

                st.metric(
                    "Best " + metric_name,
                    f"{metric_value:.4f}"
                )

            with open(
                workspace.saved_model_path,
                "rb"
            ) as model_file:

                st.download_button(
                    "⬇️ Download Best Model",
                    data=model_file.read(),
                    file_name=Path(
                        workspace.saved_model_path
                    ).name,
                    mime="application/octet-stream"
                )

    else:

        st.warning(
            "No successful model experiments were recorded."
        )

    # =====================================
    # EXECUTION TRACE
    # =====================================

    st.divider()

    st.header("6. Autonomous Tool Execution Trace")

    st.write(
        f"Total tool calls: {result.get('total_tool_calls', 0)}"
    )

    for index, item in enumerate(
        result.get("trace", []),
        start=1
    ):

        with st.expander(
            f"{index}. {item['tool']}"
        ):

            st.json({
                "arguments": item["arguments"],
                "result": item["result"]
            })

    # =====================================
    # DOWNLOAD REPORT
    # =====================================

    st.divider()

    st.header("7. Download Experiment Report")

    if workspace.report_path and Path(
        workspace.report_path
    ).exists():

        with open(
            workspace.report_path,
            "rb"
        ) as report_file:

            st.download_button(
                "⬇️ Download JSON Report",
                data=report_file.read(),
                file_name=Path(
                    workspace.report_path
                ).name,
                mime="application/json"
            )

else:

    st.info(
        """
        Upload a CSV dataset, define your prediction objective
        and start the autonomous ML agent.

        Gemini will decide which registered Python tools to execute.
        """
    )


# =========================================
# FOOTER
# =========================================

st.divider()

st.caption(
    "AutoML Intelligence Agent | "
    "Powered by Gemini, Python and Scikit-learn."
)
