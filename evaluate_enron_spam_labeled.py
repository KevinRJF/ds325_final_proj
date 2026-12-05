import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

import evaluate_ham_paraphrases as ham_evaluation


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
INPUT_PATH = PROCESSED_DIR / "Enron_paraphrased.csv"
OUTPUT_PATH = PROCESSED_DIR / "Enron_paraphrased_label1_predictions.csv"
SUMMARY_PATH = PROCESSED_DIR / "Enron_paraphrased_label1_summary.csv"
RANDOM_STATE = 42


def load_spam_rows():
    frame = pd.read_csv(INPUT_PATH)
    frame.columns = [column.strip().lower() for column in frame.columns]
    required = {"subject", "body", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {', '.join(sorted(missing))}")

    frame["record_id"] = frame.index
    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Input labels must contain only numeric 0/1 values.")
    frame["category"] = labels.map({0: "ham", 1: "spam"})
    for column in ["subject", "body"]:
        frame[column] = frame[column].fillna("").astype(str).str.strip()

    frame = frame[frame["body"].str.len() >= 20].copy()
    frame["_norm_body"] = frame["body"].str.lower().str.replace(
        r"\s+", " ", regex=True
    )
    frame = frame.drop_duplicates(subset=["subject", "_norm_body"])
    conflicts = frame.groupby("_norm_body")["category"].nunique()
    conflicting_bodies = conflicts[conflicts > 1].index
    frame = frame[~frame["_norm_body"].isin(conflicting_bodies)].drop(
        columns="_norm_body"
    )
    return frame.loc[frame["category"].eq("spam")].reset_index(drop=True)


def create_models():
    outer = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    class_weight="balanced_subsample",
                    max_depth=20,
                    n_estimators=400,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    inner = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    class_weight="balanced",
                    learning_rate=0.2,
                    max_iter=200,
                    max_leaf_nodes=63,
                    min_samples_leaf=50,
                    l2_regularization=0.1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return outer, inner


def main():
    features = pd.read_csv(PROCESSED_DIR / "features.csv")
    selected = json.loads(
        (PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8")
    )
    outer_cols, inner_cols = selected["outer"], selected["inner"]
    train_outer = ham_evaluation.load_indices("train_idx_outer.csv")
    test_outer = ham_evaluation.load_indices("test_idx_outer.csv")
    train_inner = ham_evaluation.load_indices("train_idx_inner.csv")

    spam = load_spam_rows()
    if spam.empty:
        raise ValueError("No unique label-1 spam messages remain after cleaning.")

    model_input = pd.DataFrame(
        {
            "subject": spam["subject"],
            "body": spam["body"],
            "sender": "",
            "urls": np.nan,
        }
    )
    build_features = ham_evaluation.load_feature_builder()
    spam_features = build_features(model_input)

    outer_model, inner_model = create_models()
    outer_model.fit(
        features.iloc[train_outer][outer_cols],
        features.iloc[train_outer]["is_abnormal"].astype(int),
    )
    inner_model.fit(
        features.iloc[train_inner][inner_cols],
        features.iloc[train_inner]["is_phishing"].astype(int),
    )

    saved_test = pd.read_csv(
        PROCESSED_DIR / "pipeline_test_predictions.csv"
    ).set_index("row")
    _, _, reproduced_test = ham_evaluation.pipeline_prediction(
        outer_model, inner_model, features.iloc[test_outer], outer_cols, inner_cols
    )
    baseline_agreement = float(
        np.mean(reproduced_test == saved_test.loc[test_outer, "pred"].to_numpy())
    )

    _, _, spam_predictions = ham_evaluation.pipeline_prediction(
        outer_model, inner_model, spam_features, outer_cols, inner_cols
    )
    outer_probability = outer_model.predict_proba(spam_features[outer_cols])[:, 1]
    conditional_phishing_probability = np.full(len(spam), np.nan)
    abnormal = outer_probability >= ham_evaluation.OUTER_THRESHOLD
    if abnormal.any():
        conditional_phishing_probability[abnormal] = inner_model.predict_proba(
            spam_features.loc[abnormal, inner_cols]
        )[:, 1]

    predictions = spam[["record_id", "label"]].copy()
    predictions["prediction"] = spam_predictions
    predictions["outer_abnormal_probability"] = outer_probability
    predictions["conditional_phishing_probability"] = conditional_phishing_probability
    predictions.to_csv(OUTPUT_PATH, index=False)

    true_spam = len(predictions)
    predicted_spam = int(predictions["prediction"].eq("spam").sum())
    predicted_ham = int(predictions["prediction"].eq("ham").sum())
    predicted_phishing = int(predictions["prediction"].eq("phishing").sum())

    original_test = features.iloc[test_outer]
    original_enron_spam = original_test[
        original_test["source"].eq("Enron")
        & original_test["category"].eq("spam")
    ]
    _, _, original_predictions = ham_evaluation.pipeline_prediction(
        outer_model, inner_model, original_enron_spam, outer_cols, inner_cols
    )
    original_count = len(original_enron_spam)
    original_correct = int(np.sum(original_predictions == "spam"))
    summary = pd.DataFrame(
        [
            {
                "evaluation_set": "Enron_paraphrased_label1_deduplicated",
                "messages": true_spam,
                "correctly_predicted_spam": predicted_spam,
                "predicted_ham": predicted_ham,
                "predicted_phishing": predicted_phishing,
                "spam_recall": predicted_spam / true_spam,
            },
            {
                "evaluation_set": "heldout_original_Enron_spam",
                "messages": original_count,
                "correctly_predicted_spam": original_correct,
                "predicted_ham": int(np.sum(original_predictions == "ham")),
                "predicted_phishing": int(np.sum(original_predictions == "phishing")),
                "spam_recall": original_correct / original_count,
            },
        ]
    )
    summary.to_csv(SUMMARY_PATH, index=False)

    print(
        f"Scored {true_spam} unique label-1 messages "
        f"({predicted_spam} predicted spam, {predicted_ham} ham, "
        f"{predicted_phishing} phishing)."
    )
    print(f"Recreated baseline class-label agreement: {baseline_agreement:.4%}.")
    print(f"Compared with {original_count} held-out original Enron spam messages.")
    print("Comparison is unpaired: the input file has no message-family or version IDs.")
    print(summary.to_string(index=False))
    print(f"Saved predictions: {OUTPUT_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
