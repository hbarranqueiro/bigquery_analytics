# COVID-19 Data Analysis with Apache Spark

This repository contains an academic project focused on evaluating how dataset size affects machine learning performance in a binary classification problem (death vs non-death) for COVID-19 cases in Curitiba, Brazil.

## Project Goal

Compare model performance when training with:
- a reduced sample (5,000 records)
- the full dataset (about 645,000 records)

The project uses a `DecisionTreeClassifier` from Spark ML and evaluates results with Accuracy, F1-score, and AUC.

## Dataset

Source: Curitiba Open Data Portal (Municipal Health Department)

The dataset includes demographic and clinical attributes such as age, sex, neighborhood, hospitalization status, and outcome.

> Note: Raw data files are not committed to this repository. Download data from the official portal before running the notebook.

## Repository Structure

```
bigquery_analytics/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── covid19_spark_dataset_size_analysis.ipynb
├── .gitignore
├── requirements.txt
└── README.md
```

## Main Steps in the Notebook

1. Load and inspect data
2. Clean columns and cast data types
3. Build target variable from death date field
4. Perform exploratory analysis
5. Train two Spark ML decision tree models (5k vs full)
6. Compare performance and discuss class imbalance effects

## Key Findings

- The 5k model reached high accuracy but failed to identify death cases (trivial majority prediction).
- The full dataset model achieved strong discrimination (`AUC ~ 0.95`) and identified true positives.
- Dataset size had a clear impact on model robustness and generalization.

## How to Run

### 1) Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Start Jupyter

```bash
jupyter notebook
```

Then open `notebooks/covid19_spark_dataset_size_analysis.ipynb`.

## Portfolio Context

This project was originally developed in Google Colab and later reorganized and translated to English for portfolio presentation.
