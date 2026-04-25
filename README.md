# GCP Machine Learning Pipeline: Churn Prediction

## Problem Statement
High customer churn impacts revenue. Identifying at-risk customers early allows businesses to take proactive retention measures.

## Solution
An end-to-end Machine Learning pipeline that extracts data from BigQuery, engineers features, trains an XGBoost classifier, and serves the model via a RESTful API (FastAPI) for real-time predictions.

## Architecture
BigQuery (Data Storage) → Scikit-Learn (Preprocessing) → XGBoost (Model Training) → FastAPI (Inference Endpoint)

## Tech Stack
- Python
- Google Cloud BigQuery
- XGBoost & Scikit-Learn
- FastAPI & Uvicorn

## How to Run Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the training pipeline to generate model artifacts:
   ```bash
   python -m training.train_model
   ```
3. Start the FastAPI server:
   ```bash
   uvicorn app:app --reload
   ```
4. Access the interactive API documentation at: `http://localhost:8000/docs`

## Future Improvements
- Orchestrate pipeline using **Vertex AI Pipelines** or **Apache Airflow**.
- Containerize the API with **Docker** and deploy to **Google Cloud Run**.
