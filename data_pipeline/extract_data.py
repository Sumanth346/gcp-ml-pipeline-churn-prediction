from google.cloud import bigquery
import pandas as pd

def extract_from_bq(project_id, dataset, table):
    """Simulates extracting raw data from Google BigQuery."""
    # In a real environment, you would authenticate and run:
    # client = bigquery.Client(project=project_id)
    # query = f"SELECT * FROM `{project_id}.{dataset}.{table}`"
    # df = client.query(query).to_dataframe()
    
    print(f"Extracting data from {project_id}.{dataset}.{table}...")
    
    # Simulating the extracted data for this dummy project
    data = {
        'customer_id': [1, 2, 3, 4, 5, 6],
        'tenure_months': [12, 48, 2, 72, 1, 60],
        'monthly_charges': [50.5, 120.0, 70.0, 105.5, 30.0, 95.0],
        'contract_type': ['Month-to-month', 'Two year', 'Month-to-month', 'Two year', 'Month-to-month', 'One year'],
        'churn': [1, 0, 1, 0, 1, 0]
    }
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = extract_from_bq('your-gcp-project', 'analytics_dataset', 'customer_churn')
    print(df.head())
