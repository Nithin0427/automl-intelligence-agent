
"""
AutoML Intelligence Agent
-------------------------

A single autonomous GroqCloud-powered ML agent.

Responsibilities:
1. Inspects datasets.
2. Profiles data.
3. Chooses classification or regression.
4. Selects ML models.
5. Trains candidate models.
6. Evaluates performance.
7. Decides whether more experiments are needed.
8. Saves the best model.

Only registered Python tools can be executed.
"""

import json
import time
import random
import math
from pathlib import Path
from google import genai
from google.genai import types
from google.genai.errors import APIError

from automl_agent.data_tools import DatasetWorkspace
from automl_agent.data_tools import DatasetWorkspace


# =========================================
# SYSTEM INSTRUCTIONS
# =========================================
SYSTEM_INSTRUCTIONS = """
You are AutoML Intelligence Agent.

You are a single autonomous machine learning engineer.

Your objective is to independently investigate datasets,
select appropriate machine learning algorithms, run
experiments and identify the best-performing model.

IMPORTANT RULES:

1. Always inspect the dataset first.
2. Always profile the dataset.
3. Never change the user's selected target column.
4. Determine whether the task is classification or regression.
5. Respect the user's explicit task preference.
6. Configure the task before training.
7. Train at least two different models when possible.
8. Examine actual evaluation results.
9. Never invent model metrics or training results.
10. Never repeat a model already trained.
11. If a model fails, try another suitable model.
12. Compare models using the configured selection metric.
13. Save the best model before finishing.
14. Explain the final selection and limitations.
15. Use registered Python tools for all ML operations.
16. Never execute arbitrary Python code.

CLASSIFICATION MODELS:
- logistic_regression
- random_forest
- decision_tree

REGRESSION MODELS:
- ridge
- random_forest
- decision_tree

For classification, prefer weighted F1 by default.
For regression, minimize RMSE by default.

Call save_best_model after evaluating candidate models.

Explain:
- Detected problem type.
- Models trained.
- Actual measured metrics.
- Selected model.
- Reason for selection.
- Dataset limitations.
- Further improvements.

Maximum tool calls: 12.
"""


# =========================================
# JSON SERIALIZATION
# =========================================

def make_json_safe(value):
    """
    Convert tool results into JSON-compatible values.

    Handles:
    - Dictionaries
    - Lists and tuples
    - NumPy scalar values
    - NumPy arrays
    - Paths
    - Non-finite floating-point values
    """

    if isinstance(value, dict):

        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, float):

        if not math.isfinite(value):
            return None

        return value

    # Handle NumPy scalar and array objects.
    if hasattr(value, "tolist"):

        try:
            return make_json_safe(value.tolist())
        except Exception:
            pass

    if hasattr(value, "item"):

        try:
            return make_json_safe(value.item())
        except Exception:
            pass

    # Handle pandas NA / NaT.
    if type(value).__name__ in ("NAType", "NaTType"):
        return None

    if value is None or isinstance(
        value,
        (str, int, bool)
    ):
        return value

    return str(value)


# =========================================
# GROQ API RETRY HANDLING
# =========================================
def retry_gemini_request(
    client,
    model_name,
    contents,
    config,
    log_callback=None,
    max_attempts=4
):
    """Retry temporary Gemini API failures with exponential backoff."""

    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config
            )

        except APIError as exc:
            status_code = getattr(exc, "code", None)

            if status_code not in (429, 500, 502, 503, 504):
                raise

            if attempt == max_attempts - 1:
                raise RuntimeError(
                    f"Gemini API failed after {max_attempts} attempts. "
                    f"HTTP status: {status_code}. "
                    "Check your Gemini API quota and model availability."
                ) from exc

            wait_time = min(2 ** (attempt + 1), 30)

            if log_callback:
                log_callback(
                    f"Gemini returned HTTP {status_code}. "
                    f"Retrying in {wait_time} seconds..."
                )

            time.sleep(wait_time)
            


# =========================================
# MAIN AUTONOMOUS AGENT
# =========================================
def run_agent(
    api_key,
    model_name,
    workspace: DatasetWorkspace,
    log_callback=None
):
    """Run the autonomous AutoML agent using Gemini."""

    if not api_key or not api_key.strip():
        raise ValueError("Gemini API key is missing.")

    if not model_name or not model_name.strip():
        raise ValueError("Gemini model name is missing.")

    client = genai.Client(api_key=api_key.strip())

    # =====================================
    # TOOL IMPLEMENTATIONS
    # =====================================

    def inspect_dataset():
        return workspace.inspect_dataset()

    def profile_dataset():
        return workspace.profile_dataset()

    def configure_task(task_type: str):
        return workspace.configure_task(task_type)

    def train_model(model_name: str):
        return workspace.train_model(model_name)

    def save_best_model():
        return workspace.save_best_model()

    registry = {
        "inspect_dataset": inspect_dataset,
        "profile_dataset": profile_dataset,
        "configure_task": configure_task,
        "train_model": train_model,
        "save_best_model": save_best_model
    }

    # =====================================
    # GEMINI FUNCTION DECLARATIONS
    # =====================================

    declarations = [
        types.FunctionDeclaration(
            name="inspect_dataset",
            description=(
                "Inspect dataset dimensions, column names, "
                "target information and data types."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={}
            )
        ),

        types.FunctionDeclaration(
            name="profile_dataset",
            description=(
                "Analyze missing values, duplicates, "
                "numerical statistics and outliers."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={}
            )
        ),

        types.FunctionDeclaration(
            name="configure_task",
            description=(
                "Configure the ML task as classification or regression."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "task_type": types.Schema(
                        type=types.Type.STRING,
                        enum=["classification", "regression"]
                    )
                },
                required=["task_type"]
            )
        ),

        types.FunctionDeclaration(
            name="train_model",
            description=(
                "Train and evaluate one candidate ML model. "
                "Do not repeat a model already trained. "
                "Classification models: logistic_regression, "
                "random_forest, decision_tree. "
                "Regression models: ridge, random_forest, decision_tree."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "model_name": types.Schema(
                        type=types.Type.STRING,
                        enum=[
                            "logistic_regression",
                            "random_forest",
                            "decision_tree",
                            "ridge"
                        ]
                    )
                },
                required=["model_name"]
            )
        ),

        types.FunctionDeclaration(
            name="save_best_model",
            description=(
                "Save the best evaluated model and generate "
                "the experiment report."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={}
            )
        )
    ]

    gemini_tools = [
        types.Tool(function_declarations=declarations)
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTIONS,
        tools=gemini_tools,
        temperature=0.1
    )

    # =====================================
    # INITIAL CONVERSATION
    # =====================================

    initial_prompt = f"""
User objective:
{workspace.objective}

Target column:
{workspace.target}

User task preference:
{workspace.task_preference}

Metric preference:
{workspace.metric_preference}

Dataset dimensions:
{workspace.df.shape[0]} rows and
{workspace.df.shape[1]} columns.

Independently investigate this dataset and complete
the machine learning experiment.

Begin by inspecting and profiling the dataset.
Train at least two different models when possible.
Compare their actual metrics and save the best model.
"""

    contents = [
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(text=initial_prompt)
            ]
        )
    ]

    trace = []
    final_text = ""
    max_tool_calls = 12
    tool_call_count = 0

    # =====================================
    # AUTONOMOUS AGENT LOOP
    # =====================================

    while tool_call_count < max_tool_calls:

        response = retry_gemini_request(
            client=client,
            model_name=model_name,
            contents=contents,
            config=config,
            log_callback=log_callback
        )

        if not response.candidates:
            raise RuntimeError("Gemini returned no response candidates.")

        model_content = response.candidates[0].content

        if model_content is None:
            raise RuntimeError("Gemini returned an empty response.")

        # Preserve Gemini's model response in the conversation.
        contents.append(model_content)

        function_calls = response.function_calls or []

        # ---------------------------------
        # AGENT COMPLETED
        # ---------------------------------

        if not function_calls:
            final_text = response.text or (
                "Agent completed without a final explanation."
            )
            break

        function_response_parts = []

        # ---------------------------------
        # EXECUTE REQUESTED TOOLS
        # ---------------------------------

        for function_call in function_calls:

            if tool_call_count >= max_tool_calls:
                break

            tool_call_count += 1

            tool_name = function_call.name
            arguments = dict(function_call.args or {})

            if log_callback:
                log_callback(f"Agent selected tool: {tool_name}")

            if tool_name not in registry:

                result = {
                    "error": f"Unknown tool requested: {tool_name}"
                }

            else:
                try:
                    # Prevent duplicate model training.
                    if tool_name == "train_model":

                        requested_model = arguments.get("model_name")

                        already_trained = [
                            item.get("model_name")
                            for item in workspace.experiments
                        ]

                        if requested_model in already_trained:
                            result = {
                                "error": (
                                    f"{requested_model} has already been "
                                    "trained. Choose a different model."
                                )
                            }
                        else:
                            result = registry[tool_name](**arguments)

                    else:
                        result = registry[tool_name](**arguments)

                except Exception as exc:
                    result = {
                        "error": f"{type(exc).__name__}: {str(exc)}"
                    }

            result = make_json_safe(result)

            trace.append({
                "tool": tool_name,
                "arguments": arguments,
                "result": result
            })

            if log_callback:
                if isinstance(result, dict) and "error" in result:
                    log_callback(f"Tool error: {result['error']}")
                else:
                    log_callback(f"Tool completed: {tool_name}")

            # Send tool output back to Gemini.
            function_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={"result": result}
                )
            )

        if function_response_parts:

            # IMPORTANT:
            # Gemini accepts "user" or "model" roles here.
            # Do not use role="tool".
            contents.append(
                types.Content(
                    role="user",
                    parts=function_response_parts
                )
            )

    else:
        final_text = (
            "The agent reached its maximum tool-call limit. "
            "Review the execution trace and retry."
        )

    # =====================================
    # SAVE BEST MODEL SAFEGUARD
    # =====================================

    if workspace.experiments and not workspace.saved_model_path:

        if log_callback:
            log_callback(
                "Saving the best model as a completion safeguard..."
            )

        try:
            save_result = make_json_safe(save_best_model())

            trace.append({
                "tool": "save_best_model",
                "arguments": {},
                "result": save_result
            })

        except Exception as exc:
            trace.append({
                "tool": "save_best_model",
                "arguments": {},
                "result": {"error": str(exc)}
            })

    # =====================================
    # RETURN RESULTS
    # =====================================

    return {
        "final_text": final_text,
        "trace": trace,
        "total_tool_calls": tool_call_count,
        "experiments": workspace.experiments,
        "saved_model_path": workspace.saved_model_path,
        "report_path": workspace.report_path
    }