# evaluate.py

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)
from tensorflow.keras.models import load_model

from config import MODEL_SAVE_DIR
from data_loader import load_and_preprocess


def _binary_specificity(y_true, y_pred, pos_label=1):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def evaluate():
    _, x_test, _, y_test = load_and_preprocess()
    y_test = np.asarray(y_test).ravel()

    model = load_model(MODEL_SAVE_DIR + "best_model.h5")
    y_prob = np.ravel(model.predict(x_test))
    y_pred = (y_prob >= 0.5).astype(int)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Confused", "Confused"],
                yticklabels=["Not Confused", "Confused"])
    plt.title("Confusion Matrix")
    plt.ylabel("Gerçek")
    plt.xlabel("Tahmin")
    plt.tight_layout()
    plt.savefig(MODEL_SAVE_DIR + "confusion_matrix.png", dpi=150)
    plt.show()

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    spec = _binary_specificity(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_test, y_pred)
    try:
        roc_auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        roc_auc = float("nan")
    pr_auc = average_precision_score(y_test, y_prob)

    
    print("\n--- Metrics (positive class = Confused) ---")
    print(f"Accuracy:            {acc:.4f}")
    print(f"Balanced accuracy:    {bal_acc:.4f}")
    print(f"Precision:            {prec:.4f}")
    print(f"Recall (sensitivity): {rec:.4f}")
    print(f"Specificity:          {spec:.4f}")
    print(f"F1-score:             {f1:.4f}")
    print(f"MCC:                  {mcc:.4f}")
    print(f"ROC-AUC:              {roc_auc:.4f}")
    print(f"PR-AUC (avg prec.):   {pr_auc:.4f}")

    
    if len(np.unique(y_test)) > 1:
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"ROC (AUC = {roc_auc:.4f})")
        plt.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(MODEL_SAVE_DIR + "roc_curve.png", dpi=150)
        plt.show()

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)
        plt.figure(figsize=(6, 5))
        plt.plot(rec_curve, prec_curve, label=f"PR (AP = {pr_auc:.4f})")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision–Recall Curve")
        plt.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(MODEL_SAVE_DIR + "pr_curve.png", dpi=150)
        plt.show()

    print("\n--- Classification report ---")
    print(classification_report(
        y_test, y_pred,
        target_names=["Not Confused", "Confused"],
        zero_division=0,
    ))


if __name__ == "__main__":
    evaluate()