import xgboost as xgb
import joblib
import os
import sys

# Add parent directory to python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import accuracy_score, precision_score
from data_pipeline.extract_data import extract_from_bq
from features.build_features import engineer_features

def train_and_save_model():
    """End-to-end training pipeline."""
    # 1. Extract Data
    df = extract_from_bq('gcp-project', 'dataset', 'table')
    
    # 2. Build Features
    X, y, encoder, scaler = engineer_features(df)
    
    # 3. Train Model
    print("Training XGBoost model...")
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    model.fit(X, y)
    
    # 4. Evaluate (Normally you'd split train/test)
    predictions = model.predict(X)
    print(f"Accuracy: {accuracy_score(y, predictions):.2f}")
    
    # 5. Save Artifacts
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    models_dir = os.path.join(base_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    joblib.dump(model, os.path.join(models_dir, 'xgb_model.joblib'))
    joblib.dump(encoder, os.path.join(models_dir, 'label_encoder.joblib'))
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.joblib'))
    print(f"Model and preprocessors saved to {models_dir}.")

if __name__ == "__main__":
    train_and_save_model()
