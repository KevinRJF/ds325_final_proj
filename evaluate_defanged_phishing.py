import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_enron_spam_labeled as model_settings
import evaluate_ham_paraphrases as ham_evaluation
from spam_safety import defang_text


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_PATH = ROOT / "data" / "raw" / "Nazario.csv"
INPUT_PATH = PROCESSED_DIR / "Nazario_phishing_200_defanged.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "Nazario_phishing_200_defanged_predictions.csv"
SUMMARY_PATH = PROCESSED_DIR / "Nazario_phishing_200_defanged_summary.csv"


def load_defanged_phishing():
    raw = pd.read_csv(RAW_PATH)
    labels = pd.to_numeric(raw["label"], errors="coerce")
    if labels.isna().any() or not labels.eq(1).all():
        raise ValueError("Nazario source is expected to contain only label=1 records.")

    defanged = pd.read_csv(INPUT_PATH)
    required = {"orig_id", "label", "version", "text", "source_row"}
    missing = required - set(defanged.columns)
    if missing:
        raise ValueError(
            f"Defanged input is missing columns: {', '.join(sorted(missing))}"
        )
    if (
        len(defanged) != 200
        or defanged["orig_id"].nunique() != 200
        or not defanged["label"].astype(str).eq("phishing").all()
        or not defanged["version"].astype(str).eq("defanged_original").all()
    ):
        raise ValueError("Expected 200 unique defanged phishing source records.")

    source_rows = pd.to_numeric(defanged["source_row"], errors="coerce")
    if source_rows.isna().any() or source_rows.duplicated().any():
        raise ValueError("Defanged phishing input has invalid source-row IDs.")
    if not defanged["orig_id"].astype(str).eq(
        "nazario_" + source_rows.astype(int).astype(str)
    ).all():
        raise ValueError("Phishing family IDs do not match their source-row IDs.")

    metadata = raw.loc[source_rows.astype(int)].copy()
    if not pd.to_numeric(metadata["label"], errors="coerce").eq(1).all():
        raise ValueError("A selected source row is not labeled phishing.")
    metadata["source_row"] = metadata.index
    metadata["safe_subject"] = metadata["subject"].map(
        lambda value: defang_text(value, "")
    )
    metadata["safe_body"] = metadata["body"].map(
        lambda value: defang_text("", value)
    )
    metadata["combined_defanged"] = metadata.apply(
        lambda row: defang_text(row["subject"], row["body"]), axis=1
    )
    metadata = metadata.reset_index(drop=True)
    defanged = defanged.copy()
    defanged["source_row"] = source_rows.astype(int)
    messages = defanged.merge(
        metadata[
            ["source_row", "safe_subject", "safe_body", "combined_defanged"]
        ],
        on="source_row",
        how="left",
        validate="one_to_one",
    )
    if messages["safe_subject"].isna().any():
        raise ValueError("Could not match every defanged phishing row to its source.")
    if not messages["text"].astype(str).equals(
        messages["combined_defanged"].astype(str)
    ):
        raise ValueError("Defanged input does not match the selected Nazario source rows.")
    return messages


def summarize_predictions(predictions):
    count = len(predictions)
    if not count:
        raise ValueError("No phishing predictions were produced.")
    predicted = predictions["prediction"]
    return pd.DataFrame(
        [
            {
                "evaluation_set": "Nazario_defanged_phishing_200",
                "messages": count,
                "predicted_ham": int(predicted.eq("ham").sum()),
                "predicted_spam": int(predicted.eq("spam").sum()),
                "predicted_phishing": int(predicted.eq("phishing").sum()),
                "exact_phishing_recall": float(predicted.eq("phishing").mean()),
                "abnormal_detection_rate": float(predicted.ne("ham").mean()),
            }
        ]
    )


def main():
    messages = load_defanged_phishing()
    features = pd.read_csv(PROCESSED_DIR / "features.csv")
    selected = json.loads(
        (PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8")
    )
    outer_cols, inner_cols = selected["outer"], selected["inner"]
    sampled_rows = ham_evaluation.reconstruct_sampled_rows()
    if len(sampled_rows) != len(features) or not np.array_equal(
        sampled_rows["category"].to_numpy(), features["category"].to_numpy()
    ):
        raise ValueError("Reconstructed sample does not align with features.csv.")

    selected_source_rows = set(messages["source_row"].astype(int))
    model_rows = sampled_rows.reset_index(names="model_row")
    selected_model_rows = set(
        model_rows.loc[
            model_rows["source"].eq("Nazario")
            & model_rows["source_row"].isin(selected_source_rows),
            "model_row",
        ].astype(int)
    )
    train_outer = ham_evaluation.load_indices("train_idx_outer.csv")
    test_outer = ham_evaluation.load_indices("test_idx_outer.csv")
    train_inner = ham_evaluation.load_indices("train_idx_inner.csv")
    fit_outer_rows = [row for row in train_outer if row not in selected_model_rows]
    fit_inner_rows = [row for row in train_inner if row not in selected_model_rows]
    if not fit_outer_rows or not fit_inner_rows:
        raise ValueError("No training rows remain after excluding the selected sample.")

    model_input = pd.DataFrame(
        {
            "subject": messages["safe_subject"],
            "body": messages["safe_body"],
            "sender": "",
            "urls": np.nan,
        }
    )
    build_features = ham_evaluation.load_feature_builder()
    new_features = build_features(model_input)
    expected_feature_cols = [
        column
        for column in features.columns
        if column not in {"category", "source", "is_abnormal", "is_phishing"}
    ]
    if list(new_features.columns) != expected_feature_cols:
        raise ValueError("Notebook feature definitions do not match features.csv.")

    full_outer, full_inner = model_settings.create_models()
    full_outer.fit(
        features.iloc[train_outer][outer_cols],
        features.iloc[train_outer]["is_abnormal"].astype(int),
    )
    full_inner.fit(
        features.iloc[train_inner][inner_cols],
        features.iloc[train_inner]["is_phishing"].astype(int),
    )
    saved_test = pd.read_csv(
        PROCESSED_DIR / "pipeline_test_predictions.csv"
    ).set_index("row")
    _, _, reproduced_test = ham_evaluation.pipeline_prediction(
        full_outer,
        full_inner,
        features.iloc[test_outer],
        outer_cols,
        inner_cols,
    )
    baseline_agreement = float(
        np.mean(reproduced_test == saved_test.loc[test_outer, "pred"].to_numpy())
    )

    outer_model, inner_model = model_settings.create_models()
    outer_model.fit(
        features.iloc[fit_outer_rows][outer_cols],
        features.iloc[fit_outer_rows]["is_abnormal"].astype(int),
    )
    inner_model.fit(
        features.iloc[fit_inner_rows][inner_cols],
        features.iloc[fit_inner_rows]["is_phishing"].astype(int),
    )
    outer_probability, conditional_probability, predicted = (
        ham_evaluation.pipeline_prediction(
            outer_model, inner_model, new_features, outer_cols, inner_cols
        )
    )

    predictions = messages[
        ["orig_id", "source_row", "label", "version"]
    ].copy()
    predictions["outer_abnormal_probability"] = outer_probability
    predictions["conditional_phishing_probability"] = conditional_probability
    predictions["prediction"] = predicted
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    summary = summarize_predictions(predictions)
    summary.to_csv(SUMMARY_PATH, index=False)

    print(f"Scored {len(predictions)} defanged Nazario phishing records.")
    print(
        f"Excluded {len(set(train_outer) & selected_model_rows)} selected records "
        "from outer training and "
        f"{len(set(train_inner) & selected_model_rows)} from inner training."
    )
    print(f"Recreated baseline class-label agreement: {baseline_agreement:.4%}.")
    print(summary.to_string(index=False))
    print("This is a defanged-source score, not a paraphrase evaluation.")
    print(f"Saved predictions: {PREDICTIONS_PATH}")
    print(f"Saved summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
