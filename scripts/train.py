import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import numpy as np
import json
from datetime import datetime
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from utils.data_loader import *
from models.model import *

def train():
    # Load data
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data()

    # Model parameters
    input_dim = X_train.shape[1]
    n_classes = len(np.unique(y_train))
    print(f"Number of classes: {n_classes}")
    print("\nTraining final model on dataset...")

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    output_dir = f"D:/Code/DPL2.0/models/{timestamp}"
    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, 'final_SER_model.h5')
    history_path = os.path.join(output_dir, 'train_history.json')

    final_model = SERModel(input_dim, n_classes)
    optimizer = Adam(learning_rate=0.001, beta_1=0.9, beta_2=0.999)
    final_model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    callbacks = [
        EarlyStopping(monitor='val_accuracy', patience=30, restore_best_weights=True, mode='max'),
        ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=10, min_lr=1e-7),
        ModelCheckpoint(model_path, monitor='val_accuracy',
                        save_best_only=True, mode='max')
    ]

    # Train the model
    history = final_model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=150,
        batch_size=32,
        callbacks=callbacks,
        verbose=1
    )

    with open(history_path, "w") as f:
        json.dump(history.history, f)
    print(f"Saved best model to: {model_path}")
    print(f"Training history saved to {history_path}")

    log_entry = f"[{timestamp_str}] {model_path}\n"
    log_file = r"D:\Code\DPL2.0\logs\training_log.txt"

    # Read existing logs
    if os.path.exists(log_file):
        with open(log_file, "r") as f:
            old_logs = f.readlines()
    else:
        old_logs = []

    # Append new log entry
    with open(log_file, "w") as f:
        f.write(log_entry)
        f.writelines(old_logs)

    print(f"Appended model path to: training_log.txt")

if __name__ == "__main__":
    train()
