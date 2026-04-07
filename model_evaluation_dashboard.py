import os
import json
import joblib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "filtered_disease_dataset.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "evaluation_outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_N_CLASSES_CM = 15


def load_dataset():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    disease_col = df.columns[0]
    X = df.drop(columns=[disease_col])
    y = df[disease_col]
    return df, disease_col, X, y


def load_artifacts():
    label_encoder = joblib.load(MODELS_DIR / "label_encoder.pkl")
    best_model = joblib.load(MODELS_DIR / "best_model.pkl")
    feature_columns = joblib.load(MODELS_DIR / "feature_columns.pkl")

    best_model_name = "best_model"
    best_name_txt = MODELS_DIR / "best_model_name.txt"
    if best_name_txt.exists():
        best_model_name = best_name_txt.read_text(encoding="utf-8").strip()

    return label_encoder, best_model, feature_columns, best_model_name


def rebuild_test_split(X, y, label_encoder):
    y_encoded = label_encoder.transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )
    return X_train, X_test, y_train, y_test


def get_top_k_metrics(model, X_test, y_test, num_classes, k_values=(1, 3, 5)):
    metrics = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        all_labels = np.arange(num_classes)

        for k in k_values:
            metrics[f"top_{k}_accuracy"] = float(
                top_k_accuracy_score(
                    y_test,
                    probs,
                    k=k,
                    labels=all_labels
                )
            )
    else:
        for k in k_values:
            metrics[f"top_{k}_accuracy"] = None
    return metrics

def save_bar_chart(results_df):
    plt.figure(figsize=(10, 6))
    plot_df = results_df.dropna(subset=["accuracy"]).sort_values("accuracy", ascending=False)
    plt.bar(plot_df["model"], plot_df["accuracy"])
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    plt.tight_layout()
    out = OUTPUT_DIR / "model_accuracy_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def save_time_chart(results_df):
    plt.figure(figsize=(10, 6))
    plot_df = results_df.sort_values("time_seconds", ascending=False)
    plt.bar(plot_df["model"], plot_df["time_seconds"])
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Time (seconds)")
    plt.title("Model Training Time Comparison")
    plt.tight_layout()
    out = OUTPUT_DIR / "model_training_time_comparison.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def save_confidence_histogram(model, X_test):
    if not hasattr(model, "predict_proba"):
        return None
    probs = model.predict_proba(X_test)
    top_conf = np.max(probs, axis=1)
    plt.figure(figsize=(8, 5))
    plt.hist(top_conf, bins=20)
    plt.xlabel("Predicted Confidence")
    plt.ylabel("Number of Test Samples")
    plt.title("Best Model Confidence Distribution")
    plt.tight_layout()
    out = OUTPUT_DIR / "best_model_confidence_distribution.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def save_top_classes_chart(y):
    class_counts = y.value_counts().head(15)
    plt.figure(figsize=(11, 6))
    plt.bar(class_counts.index, class_counts.values)
    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Number of Samples")
    plt.title("Top 15 Most Frequent Disease Classes")
    plt.tight_layout()
    out = OUTPUT_DIR / "top_15_disease_classes.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    return out


def save_confusion_matrix_plot(y_true, y_pred, label_encoder):
    unique, counts = np.unique(y_true, return_counts=True)
    freq_df = pd.DataFrame({"label": unique, "count": counts}).sort_values("count", ascending=False)
    top_labels = freq_df["label"].head(TOP_N_CLASSES_CM).tolist()

    mask = np.isin(y_true, top_labels)
    y_true_small = y_true[mask]
    y_pred_small = y_pred[mask]

    cm = confusion_matrix(y_true_small, y_pred_small, labels=top_labels)
    class_names = label_encoder.inverse_transform(top_labels)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix (Top {TOP_N_CLASSES_CM} Frequent Classes)")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=90)
    plt.yticks(tick_marks, class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    out = OUTPUT_DIR / "best_model_confusion_matrix_top_classes.png"
    plt.savefig(out, dpi=220, bbox_inches="tight")
    plt.close()
    return out


def main():
    print("Loading data and artifacts...")

    df, disease_col, X, y = load_dataset()
    label_encoder, best_model, feature_columns, best_model_name = load_artifacts()
    X_train, X_test, y_train, y_test = rebuild_test_split(X, y, label_encoder)

    print(f"Dataset shape: {df.shape}")
    print(f"Number of disease classes: {y.nunique()}")
    print(f"Number of symptom features: {X.shape[1]}")
    print(f"Best model loaded: {best_model_name}")

    y_pred = best_model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    topk = get_top_k_metrics(best_model, X_test, y_test, len(label_encoder.classes_))
    results_csv = MODELS_DIR / "model_results.csv"
    results_df = pd.read_csv(results_csv) if results_csv.exists() else pd.DataFrame()

    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0,
        output_dict=True,
    )
    report_df = pd.DataFrame(report).transpose()
    report_csv_path = OUTPUT_DIR / "best_model_classification_report.csv"
    report_df.to_csv(report_csv_path)

    summary_lines = [
        "MODEL EVALUATION SUMMARY",
        "=" * 40,
        f"Best model: {best_model_name}",
        f"Accuracy: {accuracy:.4f}",
    ]
    for k, v in topk.items():
        if v is not None:
            summary_lines.append(f"{k.replace('_', ' ').title()}: {v:.4f}")

    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba(X_test)
        avg_conf = float(np.mean(np.max(probs, axis=1)))
        summary_lines.append(f"Average prediction confidence: {avg_conf:.4f}")

    summary_lines.extend([
        f"Test samples: {len(y_test)}",
        f"Number of classes: {len(label_encoder.classes_)}",
        f"Number of features: {X.shape[1]}",
        "",
        "Interpretation:",
        "- Accuracy shows exact-match top-1 performance.",
        "- Top-3 and Top-5 accuracy are useful because this is a large multi-class problem.",
        "- Confidence may look moderate because many diseases share overlapping symptoms.",
    ])

    summary_txt_path = OUTPUT_DIR / "evaluation_summary.txt"
    summary_txt_path.write_text("\n".join(summary_lines), encoding="utf-8")

    generated_files = []
    if not results_df.empty:
        generated_files.append(save_bar_chart(results_df))
        generated_files.append(save_time_chart(results_df))

    generated_files.append(save_top_classes_chart(y))
    generated_files.append(save_confusion_matrix_plot(y_test, y_pred, label_encoder))
    conf_hist = save_confidence_histogram(best_model, X_test)
    if conf_hist is not None:
        generated_files.append(conf_hist)

    json_summary = {
        "best_model": best_model_name,
        "accuracy": accuracy,
        "top_k_metrics": topk,
        "num_classes": int(len(label_encoder.classes_)),
        "num_features": int(X.shape[1]),
        "num_test_samples": int(len(y_test)),
        "generated_files": [p.name for p in generated_files],
    }
    json_path = OUTPUT_DIR / "evaluation_summary.json"
    json_path.write_text(json.dumps(json_summary, indent=2), encoding="utf-8")

    print("\nDone.")
    print(f"Summary text: {summary_txt_path}")
    print(f"Classification report CSV: {report_csv_path}")
    print(f"JSON summary: {json_path}")
    print("\nGenerated plots:")
    for f in generated_files:
        print(f" - {f}")


if __name__ == "__main__":
    main()
