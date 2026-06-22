"""
Creditworthiness Prediction
Predicts credit score classification (Low / Average / High) from financial history.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).parent / "Credit Score Classification Dataset.csv"
OUTPUT_DIR = Path(__file__).parent / "outputs"
TARGET = "Credit Score"
RANDOM_STATE = 42

EDUCATION_ORDER = {
    "High School Diploma": 1,
    "Associate's Degree": 2,
    "Bachelor's Degree": 3,
    "Master's Degree": 4,
    "Doctorate": 5,
}


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive financial-history features from raw demographics."""
    engineered = df.copy()

    engineered["Income_per_Dependent"] = engineered["Income"] / (
        engineered["Number of Children"] + 1
    )
    engineered["Education_Level"] = engineered["Education"].map(EDUCATION_ORDER)
    engineered["Is_Homeowner"] = (engineered["Home Ownership"] == "Owned").astype(int)
    engineered["Is_Married"] = (engineered["Marital Status"] == "Married").astype(int)
    engineered["Income_per_Age"] = engineered["Income"] / engineered["Age"]
    engineered["Family_Burden"] = engineered["Number of Children"] / (
        engineered["Income"] / 10000
    )
    engineered["Financial_Stability"] = (
        engineered["Education_Level"] * 0.2
        + engineered["Is_Homeowner"] * 2
        + engineered["Is_Married"] * 0.5
        + np.log1p(engineered["Income"]) * 0.3
        - engineered["Family_Burden"] * 0.5
    )

    engineered["Age_Group"] = pd.cut(
        engineered["Age"],
        bins=[0, 30, 40, 50, 100],
        labels=["Young", "Mid-Career", "Established", "Senior"],
    )
    engineered["Income_Bracket"] = pd.cut(
        engineered["Income"],
        bins=[0, 40000, 70000, 100000, float("inf")],
        labels=["Low", "Lower-Mid", "Upper-Mid", "High"],
    )

    return engineered


def build_preprocessor(feature_df: pd.DataFrame) -> tuple[list[str], list[str], ColumnTransformer]:
    numeric_features = [
        "Age",
        "Income",
        "Number of Children",
        "Income_per_Dependent",
        "Education_Level",
        "Is_Homeowner",
        "Is_Married",
        "Income_per_Age",
        "Family_Burden",
        "Financial_Stability",
    ]
    categorical_features = [
        "Gender",
        "Education",
        "Marital Status",
        "Home Ownership",
        "Age_Group",
        "Income_Bracket",
    ]

    numeric_features = [c for c in numeric_features if c in feature_df.columns]
    categorical_features = [c for c in categorical_features if c in feature_df.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )
    return numeric_features, categorical_features, preprocessor


def get_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=3,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(name, model, X_test, y_test, label_encoder) -> dict:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    classes = label_encoder.classes_

    metrics = {
        "Model": name,
        "Precision (macro)": precision_score(y_test, y_pred, average="macro"),
        "Recall (macro)": recall_score(y_test, y_pred, average="macro"),
        "F1-Score (macro)": f1_score(y_test, y_pred, average="macro"),
        "ROC-AUC (OvR, macro)": roc_auc_score(
            y_test, y_proba, multi_class="ovr", average="macro"
        ),
    }

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(classification_report(y_test, y_pred, target_names=classes))

    return metrics, y_pred, y_proba


def plot_confusion_matrix(y_test, y_pred, classes, model_name, output_dir: Path):
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=classes, cmap="Blues", ax=ax
    )
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(output_dir / f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png", dpi=150)
    plt.close(fig)


def plot_roc_curves(y_test, y_proba, classes, model_name, output_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 6))
    for idx, cls in enumerate(classes):
        binary = (y_test == idx).astype(int)
        RocCurveDisplay.from_predictions(
            binary, y_proba[:, idx], name=f"{cls} (OvR)", ax=ax
        )
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_title(f"ROC Curves (One-vs-Rest) — {model_name}")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / f"roc_curve_{model_name.replace(' ', '_').lower()}.png", dpi=150)
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, output_dir: Path):
    metric_cols = [
        "Precision (macro)",
        "Recall (macro)",
        "F1-Score (macro)",
        "ROC-AUC (OvR, macro)",
    ]
    plot_df = results_df.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Model", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Comparison — Classification Metrics")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names, model_name, output_dir: Path):
    if not hasattr(model.named_steps["classifier"], "feature_importances_"):
        return

    importances = model.named_steps["classifier"].feature_importances_
    indices = np.argsort(importances)[::-1][:15]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in indices[::-1]],
        importances[indices[::-1]],
        color="steelblue",
    )
    ax.set_xlabel("Importance")
    ax.set_title(f"Top Feature Importances — {model_name}")
    fig.tight_layout()
    fig.savefig(
        output_dir / f"feature_importance_{model_name.replace(' ', '_').lower()}.png",
        dpi=150,
    )
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading dataset...")
    df = load_data(DATA_PATH)
    print(f"  Records: {len(df)}  |  Features: {len(df.columns) - 1}")
    print(f"  Target distribution:\n{df[TARGET].value_counts().to_string()}\n")

    df = engineer_features(df)

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[TARGET])

    feature_cols = [c for c in df.columns if c != TARGET]
    X = df[feature_cols]

    _, _, preprocessor = build_preprocessor(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    all_metrics = []
    best_f1 = -1
    best_model_name = None
    best_pipeline = None

    for name, classifier in get_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )
        pipeline.fit(X_train, y_train)
        metrics, y_pred, y_proba = evaluate_model(
            name, pipeline, X_test, y_test, label_encoder
        )
        all_metrics.append(metrics)

        plot_confusion_matrix(
            y_test, y_pred, label_encoder.classes_, name, OUTPUT_DIR
        )
        plot_roc_curves(y_test, y_proba, label_encoder.classes_, name, OUTPUT_DIR)

        try:
            feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
            plot_feature_importance(pipeline, feature_names, name, OUTPUT_DIR)
        except Exception:
            pass

        if metrics["F1-Score (macro)"] > best_f1:
            best_f1 = metrics["F1-Score (macro)"]
            best_model_name = name
            best_pipeline = pipeline

    results_df = pd.DataFrame(all_metrics)
    print(f"\n{'=' * 60}")
    print("  SUMMARY — All Models")
    print(f"{'=' * 60}")
    print(results_df.to_string(index=False, float_format="%.4f"))

    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)
    plot_model_comparison(results_df, OUTPUT_DIR)

    print(f"\nBest model by macro F1-Score: {best_model_name} ({best_f1:.4f})")
    print(f"Results and plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
