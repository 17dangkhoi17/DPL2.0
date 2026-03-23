import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def evaluate_and_plot(y_true, y_pred_probs, label_encoder=None, save_path=None, title_prefix="Confusion Matrix"):

    y_pred = np.argmax(y_pred_probs, axis=1)

    # Accuracy
    acc = accuracy_score(y_true, y_pred)
    print(f"\nFinal Test Accuracy: {acc:.4f}")

    target_names = label_encoder.classes_ if label_encoder else None

    # Classification report
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=target_names))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f"{title_prefix} - Accuracy: {acc:.4f}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"Confusion matrix saved to: {save_path}")
    plt.show()

def plot_training_history(history, save_path=None):

    acc = history.get('accuracy')
    val_acc = history.get('val_accuracy')
    loss = history.get('loss')
    val_loss = history.get('val_loss')

    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(14, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, color='blue', marker='o', label='Training Accuracy',
             linewidth=1.5, markersize=4)
    plt.plot(epochs, val_acc, color='orange', marker='s', label='Validation Accuracy',
             linewidth=1.5, markersize=4)
    plt.title('Training vs Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.grid(True)
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, color='green', marker='o', label='Training Loss',
             linewidth=1.5, markersize=4)
    plt.plot(epochs, val_loss, color='red', marker='s', label='Validation Loss',
             linewidth=1.5, markersize=4)
    plt.title('Training vs Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
    plt.show()
