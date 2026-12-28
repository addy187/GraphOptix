# GraphOptix

### Orchestrate. Optimize. Explain.

An Agentic AI-Powered Automated Data Science Platform that automates the end-to-end machine learning workflow — from dataset understanding and preprocessing to model optimization, evaluation, and explainability.

## Overview

GraphOptix is an AI-powered AutoML platform designed to simplify and automate the machine learning lifecycle. It uses a multi-agent architecture powered by LangGraph to coordinate data analysis, preprocessing, feature engineering, model optimization, and evaluation.

The platform combines automated machine learning with interactive data intelligence and an AI-powered assistant to make model development more efficient, transparent, and accessible.

## Key Features

- **Multi-Agent AI Orchestration:** Coordinates specialized AI agents using LangGraph.
- **Dataset Intelligence:** Automatically profiles datasets and identifies data-quality issues.
- **Interactive Data Cleaning:** Handles missing values and duplicate records with configurable strategies.
- **Automated EDA:** Generates insights into dataset characteristics and patterns.
- **Feature Engineering:** Automates feature preparation for machine learning.
- **Hyperparameter Optimization:** Uses Optuna to tune machine learning models.
- **Model Evaluation:** Evaluates models using relevant classification or regression metrics.
- **SHAP Explainability:** Helps interpret model predictions through feature importance.
- **AI Data Scientist Assistant:** Integrates Gemini to answer questions about datasets and experiment results.
- **Experiment Tracking:** Stores experiment reports and intermediate pipeline artifacts.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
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
7. **Experiment Management** – Tracks optimization experiments.
8. **Model Evaluation** – Evaluates the selected model.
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
│   ├── src/
│   ├── public/
│   └── package.json
├── datasets/
├── experiments/
├── models/
├── reports/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md