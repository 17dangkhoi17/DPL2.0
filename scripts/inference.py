import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import os
import glob
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from scripts.preprocess import *

def infer(audio_path, model_path):
    print(f"Loading model from: {model_path}")
    model = load_model(model_path)

    # Load label encoder
    le_path = r"D:\Code\DPL2.0\datasets\processed\labels\label_encoder.pkl"
    if not os.path.exists(le_path):
        print("label_encoder.pkl not found.")
        return
    le = joblib.load(le_path)

    # Extract features
    print(f"Extracting features from: {audio_path}")
    features = extract_enhanced_features(audio_path)
    if features is None:
        print("Failed to extract features.")
        return

    # Load scaler
    scaler_path = r"D:\Code\DPL2.0\datasets\processed\features\scaler.pkl"
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        features = scaler.transform([features])  # shape: (1, n_features)
    else:
        features = np.expand_dims(features, axis=0)

    # Predict
    probs = model.predict(features)
    pred_index = np.argmax(probs)
    pred_label = le.inverse_transform([pred_index])[0]
    confidence = probs.flatten()[pred_index]

    print(f"Predicted Emotion: {pred_label} ({confidence:.2%} confidence)")

    return pred_label

if __name__ == "__main__":
    log_file = r"D:\Code\DPL2.0\logs\training_log.txt"
    sample_path = r"D:\Code\DPL2.0\datasets\samples"
    
    audio_files = glob.glob(os.path.join(sample_path, "*.wav"))

    if not audio_files:
        print(f"No .wav files found in: {sample_path}")
        exit()

    if not os.path.exists(log_file):
        print("training_log.txt not found.")
        exit()

    with open(log_file, "r") as f:
        first_line = f.readline().strip()
        model_path = first_line.split("] ")[-1] if "] " in first_line else first_line

    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        exit()

    for audio_path in audio_files:
        print(f"\n Processing: {os.path.basename(audio_path)}")
        infer(audio_path, model_path)
