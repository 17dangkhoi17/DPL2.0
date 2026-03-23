import numpy as np
from sklearn.model_selection import train_test_split

def load_data(x_path=r"D:\Code\DPL2.0\datasets\processed\features\X_scaled.npy",
               y_path=r"D:\Code\DPL2.0\datasets\processed\labels\y_encoded.npy",
                 test_size=0.15, random_state=42):
    
    X_scaled = np.load(x_path)
    y_encoded = np.load(y_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    return X_train, X_test, y_train, y_test
