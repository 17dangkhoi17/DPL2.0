import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
from scripts.preprocess import *

ravdess_path = r"D:\Code\DPL2.0\datasets\RAVDESS\audio_speech_actors_01-24"
emodb_path = r"D:\Code\DPL2.0\datasets\EMODB\wav"

emotion_map_ravdess = {
    '01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad',
    '05': 'angry', '06': 'fearful', '07': 'disgust', '08': 'surprised'
}
emotion_map_emodb = {
    'W': 'anger', 'L': 'boredom', 'E': 'disgust', 'A': 'anxiety',
    'F': 'happiness', 'T': 'sadness', 'N': 'neutral'
}

features_list = []

# RAVDESS
print("Processing RAVDESS dataset...")
for actor in os.listdir(ravdess_path):
    for file in os.listdir(os.path.join(ravdess_path, actor)):
        code = file.split("-")[2]
        label = emotion_map_ravdess.get(code)
        if label:
            features = extract_enhanced_features(os.path.join(ravdess_path, actor, file))
            if features is not None:
                features_list.append([*features, label])

# EmoDB
print("Processing EmoDB dataset...")
for file in os.listdir(emodb_path):
    letter = file[5]
    label = emotion_map_emodb.get(letter)
    if label:
        features = extract_enhanced_features(os.path.join(emodb_path, file))
        if features is not None:
            features_list.append([*features, label])

print(f"Extracted features from {len(features_list)} audio files")

# Create DataFrame
feature_dim = len(features_list[0]) - 1
columns = [f'feat_{i}' for i in range(feature_dim)] + ['label']
df = pd.DataFrame(features_list, columns=columns)

# Emotion mapping and cleaning
label_map = {
    'angry': 'angry', 'anger': 'angry', 'happy': 'happy', 'happiness': 'happy',
    'sad': 'sad', 'sadness': 'sad', 'anxiety': 'fear', 'fearful': 'fear',
    'calm': 'calm', 'boredom': 'boredom', 'disgust': 'disgust',
    'neutral': 'neutral', 'surprised': 'surprised'
}

df['label'] = df['label'].map(label_map)
df = df.dropna()

# Advanced preprocessing
X = df.drop('label', axis=1).values
y = df['label'].values

# Handle class imbalance with SMOTE
smote = SMOTE(random_state=42, k_neighbors=3)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)

# Label encoding
le = LabelEncoder()
y_encoded = le.fit_transform(y_resampled)

# Save processed data
os.makedirs("datasets/processed/features", exist_ok=True)
os.makedirs("datasets/processed/labels", exist_ok=True)
np.save("datasets/processed/features/X_scaled.npy", X_scaled)
np.save("datasets/processed/labels/y_encoded.npy", y_encoded)

# Save the label encoder and scaler
joblib.dump(le, "datasets/processed/labels/label_encoder.pkl")
joblib.dump(scaler, "datasets/processed/features/scaler.pkl")