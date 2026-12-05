import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_enron_spam_labeled as spam_evaluation
import evaluate_ham_paraphrases as ham_evaluation
from spam_safety import defang_text


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_PATH = ROOT / "data" / "raw" / "Enron.csv"
SAMPLE_PATH = PROCESSED_DIR / "Enron_spam_200.csv"
DEFANGED_PATH = PROCESSED_DIR / "Enron_spam_200_defanged.csv"
SUMMARIES_PATH = PROCESSED_DIR / "Enron_spam_200_defanged_summaries.csv"
PREDICTIONS_PATH = PROCESSED_DIR / "Enron_spam_200_defanged_summary_predictions.csv"
SUMMARY_PATH = PROCESSED_DIR / "Enron_spam_200_defanged_summary_model_summary.csv"
PAIRED_PATH = PROCESSED_DIR / "Enron_spam_200_defanged_summary_paired_changes.csv"
VERSIONS = ("defanged_original", "light", "heavy", "shortened", "formal")


def validate_summaries(frame, expected_families=200):
    required = {"orig_id", "label", "version", "text", "source", "source_row"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Summary input is missing columns: {', '.join(sorted(missing))}")
    if set(frame["label"].dropna().astype(str)) != {"spam"}:
        raise ValueError("Summary input must contain only label='spam' records.")
    if frame["orig_id"].nunique() != expected_families:
        raise ValueError(f"Expected {expected_families} distinct spam families.")
    if set(frame["version"].dropna().astype(str)) != set(VERSIONS):
        raise ValueError("Summary input has unexpected or missing versions.")

    for orig_id, group in frame.groupby("orig_id"):
        if (
            len(group) != len(VERSIONS)
            or set(group["version"].astype(str)) != set(VERSIONS)
            or group["text"].fillna("").astype(str).str.strip().eq("").any()
            or group["version"].duplicated().any()
        ):
            raise ValueError(f"Incomplete or invalid version group: {orig_id}")
    if frame["source_row"].isna().any():
        raise ValueError("Summary input has missing source-row identifiers.")


def summarize_predictions(predictions):
    rows = []
    for version in VERSIONS:
        subset = predictions.loc[predictions["version"].eq(version)]
        count = len(subset)
        if not count:
            raise ValueError(f"No predictions found for version '{version}'.")
        rows.append(
            {
                "version": version,
                "messages": count,
                "predicted_ham": int(subset["prediction"].eq("ham").sum()),
                "predicted_spam": int(subset["prediction"].eq("spam").sum()),
                "predicted_phishing": int(subset["prediction"].eq("phishing").sum()),
                "exact_spam_recall": float(subset["prediction"].eq("spam").mean()),
                "abnormal_detection_rate": float(subset["prediction"].ne("ham").mean()),
            }
        )
    return pd.DataFrame(rows)


def paired_changes(predictions):
    pivot = predictions.pivot(
        index="orig_id", columns="version", values="prediction"
    )
    baseline = pivot["defanged_original"]
    rows = []
    for version in VERSIONS[1:]:
        current = pivot[version]
        rows.append(
            {
                "version": version,
                "messages": len(pivot),
                "changed_prediction": int(current.ne(baseline).sum()),
                "changed_to_ham": int((baseline.ne("ham") & current.eq("ham")).sum()),
                "changed_to_spam": int((baseline.ne("spam") & current.eq("spam")).sum()),
                "changed_to_phishing": int(
                    (baseline.ne("phishing") & current.eq("phishing")).sum()
                ),
                "exact_spam_recall_change": float(
                    current.eq("spam").mean() - baseline.eq("spam").mean()
                ),
                "abnormal_detection_rate_change": float(
                    current.ne("ham").mean() - baseline.ne("ham").mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def load_source_rows():
    raw = pd.read_csv(RAW_PATH)
    labels = pd.to_numeric(raw["label"], errors="coerce")
    spam = raw.loc[labels.eq(1)].copy()
    spam["raw_source_row"] = spam.index
    sampled = spam.sample(n=200, random_state=42).sort_index().reset_index(drop=True)

    saved_sample = pd.read_csv(SAMPLE_PATH)
    for column in ("subject", "body"):
        expected = sampled[column].fillna("").astype(str).str.strip()
        actual = saved_sample[column].fillna("").astype(str).str.strip()
        if not expected.equals(actual):
            raise ValueError(
                "Enron_spam_200.csv no longer matches the original deterministic sample."
            )

    sampled["sample_row"] = np.arange(len(sampled))
    sampled["safe_subject"] = sampled["subject"].map(
        lambda value: defang_text(value, "")
    )
    sampled["safe_body"] = sampled["body"].map(
        lambda value: defang_text("", value)
    )
    sampled["combined_defanged"] = sampled.apply(
        lambda row: defang_text(row["subject"], row["body"]), axis=1
    )

    defanged = pd.read_csv(DEFANGED_PATH)
    source_by_row = defanged.set_index("source_row")["text"]
    aligned = sampled["sample_row"].map(source_by_row)
    if aligned.isna().any() or not aligned.reset_index(drop=True).equals(
        sampled["combined_defanged"].reset_index(drop=True)
    ):
        raise ValueError(
            "Defanged input does not match the selected original Enron spam rows."
        )
    return sampled


def validate_feature_alignment(features, sampled_rows):
    if len(sampled_rows) != len(features):
        raise ValueError("Reconstructed sample does not align with features.csv.")
    if not np.array_equal(
        sampled_rows["category"].to_numpy(), features["category"].to_numpy()
    ):
        raise ValueError("Reconstructed labels/order do not align with features.csv.")


def main():
    summaries = pd.read_csv(SUMMARIES_PATH)
    validate_summaries(summaries)
    source_rows = load_source_rows()
    metadata = source_rows[
        ["sample_row", "raw_source_row", "safe_subject", "safe_body"]
    ].rename(columns={"sample_row": "source_row"})
    messages = summaries.merge(
        metadata, on="source_row", how="left", validate="many_to_one"
    )
    if messages["raw_source_row"].isna().any():
        raise ValueError("Could not match every summary to its source Enron row.")

    features = pd.read_csv(PROCESSED_DIR / "features.csv")
    selected = json.loads(
        (PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8")
    )
    outer_cols, inner_cols = selected["outer"], selected["inner"]
    sampled_rows = ham_evaluation.reconstruct_sampled_rows()
    validate_feature_alignment(features, sampled_rows)

    selected_source_rows = set(source_rows["raw_source_row"].astype(int))
    model_rows = sampled_rows.reset_index(names="model_row")
    selected_model_rows = set(
        model_rows.loc[
            model_rows["source"].eq("Enron")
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
            "body": messages["text"].fillna("").astype(str),
            "sender": "",
            "urls": np.nan,
        }
    )
    original = messages["version"].eq("defanged_original")
    model_input.loc[original, "body"] = messages.loc[original, "safe_body"]
    build_features = ham_evaluation.load_feature_builder()
    new_features = build_features(model_input)
    expected_feature_cols = [
        column
        for column in features.columns
        if column not in {"category", "source", "is_abnormal", "is_phishing"}
    ]
    if list(new_features.columns) != expected_feature_cols:
        raise ValueError("Notebook feature definitions do not match features.csv.")

    full_outer, full_inner = spam_evaluation.create_models()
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

    outer_model, inner_model = spam_evaluation.create_models()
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
        ["orig_id", "source_row", "raw_source_row", "version", "label"]
    ].copy()
    predictions["outer_abnormal_probability"] = outer_probability
    predictions["conditional_phishing_probability"] = conditional_probability
    predictions["prediction"] = predicted
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    summary = summarize_predictions(predictions)
    paired = paired_changes(predictions)
    summary.to_csv(SUMMARY_PATH, index=False)
    paired.to_csv(PAIRED_PATH, index=False)

    print(
        f"Scored {len(predictions)} rows across "
        f"{predictions['orig_id'].nunique()} spam families."
    )
    print(
        f"Excluded {len(set(train_outer) & selected_model_rows)} selected messages "
        "from outer training and "
        f"{len(set(train_inner) & selected_model_rows)} from inner training."
    )
    print(f"Recreated baseline class-label agreement: {baseline_agreement:.4%}.")
    print("Interpret these as scores on defanged summaries, not spam paraphrases.")
    print(summary.to_string(index=False))
    print(f"Saved predictions: {PREDICTIONS_PATH}")
    print(f"Saved version summary: {SUMMARY_PATH}")
    print(f"Saved paired changes: {PAIRED_PATH}")


if __name__ == "__main__":
    main()
