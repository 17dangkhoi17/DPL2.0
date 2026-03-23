import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import joblib
import json
from utils.plot import *
from tensorflow.keras.models import load_model
from utils.data_loader import *

def evaluate(model_path, save_path):
    print("Loading test data...")
    _, X_test, _, y_test = load_data()

    print(f"Loading model from: {model_path}")
    model = load_model(model_path)

    print("Predicting...")
    y_pred_probs = model.predict(X_test)

    # Load label encoder
    le_path = r"D:\Code\DPL2.0\datasets\processed\labels\label_encoder.pkl"
    if os.path.exists(le_path):
        le = joblib.load(le_path)
    else:
        print("label_encoder.pkl not found.")
        le = None

    # Evaluate and visualize
    evaluate_and_plot(
        y_true=y_test,
        y_pred_probs=y_pred_probs,
        label_encoder=le,
        save_path=os.path.join(save_path, 'confusion_matrix.png'),
        title_prefix="SER Evaluation"
    )

    history_path = os.path.join(os.path.dirname(model_path), 'train_history.json')
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            history = json.load(f)
        plot_training_history(history, save_path=os.path.join(save_path, 'train_history.png'))
    else:
        print("train_history.json not found.")

if __name__ == "__main__":
    # Path to the log file
    log_file = r"D:\Code\DPL2.0\logs\training_log.txt"

    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            first_line = f.readline().strip()
            if first_line.startswith("["): # Check if the first line is a timestamped log entry
                model_path = first_line.split("] ")[1]
            else:
                model_path = first_line
    
        try:
            timestamp = os.path.basename(os.path.dirname(model_path))
        except Exception:
            timestamp = "unknown"

        # Create results/{timestamp}/ if not exists
        result_dir = os.path.join("results", timestamp)
        os.makedirs(result_dir, exist_ok=True)
        evaluate(model_path, result_dir)
    else:
        print("training_log.txt not found. Run train.py first.")