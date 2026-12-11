
# AutoML Intelligence Agent

An autonomous machine learning application powered by
Gemini AI, Python, Streamlit and Scikit-learn.

The system behaves like an autonomous machine learning
engineer. It inspects datasets, identifies prediction tasks,
selects ML algorithms, trains models, evaluates results
and saves the best-performing model.

## 1. Project Overview

AutoML Intelligence Agent is a single-agent system that
automates machine learning experimentation.

Users upload CSV datasets and provide a prediction objective.

The Gemini-powered agent independently decides which
registered Python tools to execute.

## 2. Key Features

- Automatic dataset inspection
- Dataset quality analysis
- Missing value identification
- Numerical and categorical feature detection
- Automatic task identification
- Classification and regression support
- Autonomous ML algorithm selection
- Automated model training
- Model performance evaluation
- Experiment comparison
- Best model selection
- Model serialization using Joblib
- Downloadable experiment reports
- Gemini API retry handling

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Frontend | Streamlit |
| AI Agent | Gemini API |
| Agent framework | Custom function-calling loop |
| Machine Learning | Scikit-learn |
| Data processing | Pandas, NumPy |
| Visualization | Plotly |
| Model storage | Joblib |
| Configuration | Python-dotenv |

## 4. Architecture

The application uses a single autonomous AI agent.

The agent receives a user objective and selects tools
according to the current dataset and experiment results.

Execution workflow:

1. User uploads a CSV dataset.
2. Agent inspects dataset structure.
3. Agent profiles data quality.
4. Agent identifies the ML task.
5. Agent chooses candidate algorithms.
6. Python tools train the models.
7. Evaluation tools calculate performance.
8. Agent compares experiment results.
9. Agent selects and saves the best model.
10. Application displays the final report.

## 5. Supported Machine Learning Algorithms

### Classification

- Logistic Regression
- Random Forest Classifier
- Decision Tree Classifier

### Regression

- Ridge Regression
- Random Forest Regressor
- Decision Tree Regressor

## 6. Evaluation Metrics

### Classification

- Accuracy
- Weighted Precision
- Weighted Recall
- Weighted F1-score

### Regression

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R-squared (R2)

## 7. Project Structure

automl_intelligence_agent/

    app.py
    requirements.txt
    .env
    .env.example
    .gitignore
    README.md

    automl_agent/
        __init__.py
        agent.py
        preprocessing.py
        model_trainer.py
        evaluator.py
        data_tools.py

    artifacts/
        models/
        reports/

## 8. Installation

### Requirements

- Python 3.10 or newer
- Gemini API key
- Internet connection for Gemini API
- VS Code or another Python IDE

### Step 1: Clone or download the project

### Step 2: Create virtual environment

Windows PowerShell:

    py -3.11 -m venv .venv

### Step 3: Activate environment

    .\.venv\Scripts\Activate.ps1

### Step 4: Install dependencies

    pip install -r requirements.txt

### Step 5: Configure API key

Create a .env file in the project root.

    GEMINI_API_KEY=your_api_key
    GEMINI_MODEL=your_available_model_id

Never publish your actual API key.

### Step 6: Run application

    streamlit run app.py

Open:

    http://localhost:8501

## 9. Dataset Selection

The application supports CSV datasets containing
numerical and categorical features.

Recommended datasets:

- UCI Student Performance
- UCI Adult Income
- UCI Bank Marketing

Dataset repository:

https://archive.ics.uci.edu/

## 10. Agent Tools

The Gemini agent has access to six registered tools:

1. inspect_dataset
2. profile_dataset
3. configure_task
4. train_model
5. get_experiment_results
6. save_best_model

The agent can choose and sequence these tools
based on actual tool results.

Generated Python code is never executed.

## 11. Generated Artifacts

Trained models are stored in:

    artifacts/models/

Experiment reports are stored in:

    artifacts/reports/

Models are serialized using Joblib.

Reports are generated in JSON format.

## 12. Future Enhancements

- Cross-validation
- Hyperparameter optimization
- SHAP model explainability
- Automated data leakage detection
- Feature selection
- Model prediction interface
- Experiment history
- Advanced data visualization
- Cloud deployment
- Model monitoring

## 13. Limitations

The current implementation uses a single held-out
train/test split.

Model performance should be validated using
cross-validation and external datasets before
production deployment.

The system is intended as an educational and
portfolio demonstration.

## 14. Project Title

AutoML Intelligence Agent:
An Autonomous AI System for Intelligent Data Analysis,
Model Selection and Predictive Analytics.

## 15. Author

Developed using Python, Gemini AI and Scikit-learn.
