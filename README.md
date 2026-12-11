
# 🧠 AutoML Intelligence Agent

An AI-powered Autonomous Machine Learning Agent built using **Python, Google Gemini, Streamlit, and Scikit-learn**.

The system acts as an intelligent machine learning engineer that independently analyzes datasets, identifies machine learning tasks, selects suitable algorithms, trains multiple models, evaluates their performance, compares experiments, and saves the best-performing model.

## 🚀 Project Overview

The AutoML Intelligence Agent simplifies the machine learning workflow by combining Large Language Models (LLMs) with traditional machine learning tools.

Users can upload a CSV dataset, define their prediction objective, select a target column, and let the Gemini-powered agent handle the machine learning experimentation process.

Unlike a conventional AutoML pipeline, the agent uses Gemini function calling to decide which registered Python tools to execute during the workflow.

## ✨ Key Features

- **CSV Dataset Upload:** Upload and analyze custom CSV datasets.
- **Dataset Inspection:** Automatically examines dataset dimensions, columns, and data types.
- **Data Profiling:** Identifies missing values, duplicate records, numerical statistics, and outliers.
- **Intelligent Task Detection:** Determines whether the problem is classification or regression.
- **AI-Powered Decision Making:** Uses Google Gemini to select and execute registered machine learning tools.
- **Automated Model Training:** Trains multiple machine learning algorithms.
- **Model Evaluation:** Evaluates models using appropriate performance metrics.
- **Experiment Comparison:** Compares model performance and identifies the best candidate.
- **Best Model Selection:** Selects the best-performing model based on the configured evaluation metric.
- **Model Saving:** Saves the selected trained model.
- **Experiment Reports:** Generates downloadable JSON experiment reports.
- **Interactive Dashboard:** Displays execution logs, model metrics, comparisons, and results through Streamlit.

## 🏗️ System Architecture

```text
                 User
                  |
                  v
          Streamlit Web Interface
                  |
                  v
             CSV Upload
                  |
                  v
         DatasetWorkspace
                  |
                  v
        Google Gemini AI Agent
                  |
          Function Calling
                  |
                  v
          Registered ML Tools
                  |
       +----------+----------+
       |          |          |
       v          v          v
    Inspect    Profile    Configure
    Dataset    Dataset      Task
       |          |          |
       +----------+----------+
                  |
                  v
           Model Training
                  |
       +----------+----------+
       |          |          |
       v          v          v
    Logistic   Decision   Random
    Regression  Tree      Forest
       |          |          |
       +----------+----------+
                  |
                  v
           Model Evaluation
                  |
                  v
          Compare Experiments
                  |
                  v
          Select Best Model
                  |
                  v
           Save Model & Report
                  |
                  v
          Display Final Results
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Generative AI | Google Gemini API |
| AI Integration | Google GenAI SDK |
| Web Framework | Streamlit |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Plotly |
| Model Serialization | Joblib |
| Environment Management | Python Virtual Environment |
| Version Control | Git and GitHub |

## 🤖 Machine Learning Algorithms

### Classification

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

### Regression

- Ridge Regression
- Decision Tree Regressor
- Random Forest Regressor

The agent selects algorithms according to the configured machine learning task.

## 📊 Evaluation Metrics

### Classification Metrics

- Accuracy
- Weighted Precision
- Weighted Recall
- Weighted F1 Score

### Regression Metrics

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- R² Score

## 📁 Project Structure

```text
automl-intelligence-agent/
│
├── app.py
│
├── automl_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── data_tools.py
│   ├── preprocessing.py
│   ├── model_trainer.py
│   └── evaluator.py
│
├── artifacts/
│   ├── models/
│   └── reports/
│
├── screenshots/
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nithin0427/automl-intelligence-agent.git
```

### 2. Navigate to the Project Directory

```bash
cd automl-intelligence-agent
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure Gemini API

Create a `.env` file in the project root directory.

Add the following configuration:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_available_gemini_model
```

Replace the placeholder values with your Gemini API key and an available Gemini model that supports function calling.

Get your API key from:

https://aistudio.google.com/apikey

**Important:** Never commit your `.env` file or expose your API key publicly.

### 7. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 🔄 Application Workflow

1. Upload a CSV dataset.
2. Preview the uploaded dataset.
3. Select the target column.
4. Describe the machine learning objective.
5. Choose a problem type or allow the agent to determine it.
6. Select an evaluation metric or allow the agent to decide.
7. Start the autonomous agent.
8. Gemini analyzes the dataset and invokes registered Python tools.
9. The system trains and evaluates multiple candidate models.
10. The agent compares experiment results.
11. The best-performing model is saved.
12. View and download the experiment report and trained model.

## 🧪 Sample Experiment

The project was tested using a Bank Marketing dataset (`bank.csv`).

**Dataset Information:**
- Total Records: 4,521
- Total Features: 17
- Target Column: `y`
- Problem Type: Classification

### Model Comparison

| Algorithm | Accuracy | Weighted F1 |
|---|---:|---:|
| Logistic Regression | 82.32% | 84.77% |
| Decision Tree | 79.67% | 82.54% |
| Random Forest | 86.96% | 88.25% |

**Best Performing Model:** Random Forest

**Weighted F1 Score:** 0.8825

*Note: These are results from one experimental run and test split, not a guarantee of performance on other datasets.*

## 🔒 Security and Execution

- Gemini is responsible for reasoning and selecting registered tools.
- Machine learning operations are executed by predefined Python functions.
- The agent does not execute arbitrary Python code generated by the LLM.
- API credentials are stored in environment variables.
- Uploaded datasets and generated artifacts should be handled securely.

## 🔮 Future Enhancements

- Hyperparameter optimization.
- Cross-validation.
- Confusion matrix and detailed classification reports.
- ROC-AUC and PR-AUC evaluation.
- Feature importance and explainable AI.
- Support for additional machine learning algorithms.
- Advanced feature engineering.
- Support for larger datasets.
- Cloud deployment.
- Model prediction interface for new datasets.

## 🎯 Project Objective

The primary objective of this project is to simplify and automate the machine learning lifecycle using Generative AI.

By combining LLM-based decision-making with deterministic machine learning tools, the system demonstrates how an autonomous AI agent can assist users in performing machine learning experiments with minimal manual intervention.

## 👨‍💻 Author

**Nithin Sai Narayana Vardhineedi**

GitHub: [@Nithin0427](https://github.com/Nithin0427)

## 📄 License

This project is licensed under the MIT License. See the `LICENSE` file for details.
