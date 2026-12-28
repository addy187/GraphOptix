# GraphOptix

### Orchestrate. Optimize. Explain.

**An Agentic AI-Powered Automated Data Science Platform** that automates the end-to-end machine learning workflow — from dataset understanding and preprocessing to model optimization, evaluation, and explainability.

## Overview

GraphOptix is an AI-powered AutoML platform designed to simplify and automate the machine learning lifecycle. It uses a multi-agent architecture powered by LangGraph to coordinate data analysis, preprocessing, feature engineering, model optimization, and evaluation.

The platform combines automated machine learning with interactive data intelligence and an AI-powered assistant to make model development more efficient, transparent, and accessible.

## Key Features

- **Multi-Agent AI Orchestration:** Coordinates specialized AI agents using LangGraph.
- **Dataset Intelligence:** Automatically profiles datasets and identifies data-quality issues.
- **Interactive Data Cleaning:** Handles missing values and duplicate records with configurable strategies.
- **Automated EDA:** Generates insights into dataset characteristics, distributions, and patterns.
- **Feature Engineering:** Automates feature preparation for machine learning.
- **Hyperparameter Optimization:** Uses Optuna to optimize machine learning models.
- **Model Evaluation:** Evaluates models using relevant classification and regression metrics.
- **SHAP Explainability:** Helps interpret model predictions through feature importance.
- **AI Data Scientist Assistant:** Integrates Google Gemini to answer questions about datasets and experiment results.
- **Experiment Tracking:** Stores experiment reports and intermediate pipeline artifacts.
- **Pipeline Monitoring:** Tracks workflow progress and displays intermediate pipeline outputs.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Languages | Python, JavaScript |
| Backend | FastAPI |
| Frontend | React.js, Vite |
| Agent Orchestration | LangGraph |
| AI Assistant | Google Gemini API |
| Data Processing | Pandas, NumPy, SciPy |
| Machine Learning | Scikit-learn |
| Hyperparameter Optimization | Optuna |
| Model Explainability | SHAP |
| Visualization | Matplotlib, Seaborn, Recharts |

## How It Works

GraphOptix follows an automated machine learning workflow:

1. **Dataset Intelligence** – Profiles the uploaded dataset and identifies its characteristics.
2. **Data Cleaning** – Handles missing values and duplicate records.
3. **Exploratory Data Analysis** – Analyzes distributions, correlations, and patterns.
4. **Feature Engineering** – Prepares and transforms features.
5. **Strategy Generation** – Determines the model optimization strategy.
6. **Hyperparameter Optimization** – Uses Optuna to find promising model configurations.
7. **Experiment Management** – Tracks optimization experiments and artifacts.
8. **Model Evaluation** – Evaluates the selected model using appropriate metrics.
9. **SHAP Explainability** – Explains feature contributions to model predictions.

## Project Structure

```text
GraphOptix/
├── backend/
│   ├── agents/
│   ├── api/
│   ├── automl/
│   ├── data_engine/
│   ├── llm/
│   ├── orchestration/
│   ├── tools/
│   └── main.py
├── frontend/
│   ├── public/
│   ├── src/
│   └── package.json
├── datasets/             # Local data, excluded from Git
├── experiments/          # Generated experiments, excluded from Git
├── models/               # Generated models, excluded from Git
├── reports/              # Generated reports, excluded from Git
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12
- Node.js and npm
- Conda (recommended)
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone https://github.com/addy187/GraphOptix.git
cd GraphOptix
```

### 2. Create and Activate a Conda Environment

```bash
conda create -n graphoptix python=3.12 -y
conda activate graphoptix
```

### 3. Install Backend Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root using `.env.example` as a template.

Add your Gemini API credentials:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=your_model_name
```

Keep your actual API key private.

### 5. Start the Backend

```bash
uvicorn backend.main:app --reload
```

Backend: `http://127.0.0.1:8000`

API Documentation: `http://127.0.0.1:8000/docs`

### 6. Start the Frontend

Open a new terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend: `http://localhost:5173`

## Security

- Keep your Gemini API key private.
- Never commit your `.env` file.
- Use `.env.example` as a template for environment configuration.
- Generated datasets, models, reports, and experiment artifacts are excluded from version control.

## Project Status

GraphOptix is an actively developed project. Features and workflows may evolve as development continues.

## Author

**Aditya Garg**

Built as an exploration of Agentic AI, automated machine learning, and explainable AI.