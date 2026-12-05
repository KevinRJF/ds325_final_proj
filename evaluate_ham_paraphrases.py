import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import re
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
PARAPHRASE_PATH = PROCESSED_DIR / "Enron_ham_200_paraphrased.csv"
OUTPUT_PATH = PROCESSED_DIR / "Enron_ham_200_model_predictions.csv"
SUMMARY_PATH = PROCESSED_DIR / "Enron_ham_200_model_summary.csv"
PAIRED_PATH = PROCESSED_DIR / "Enron_ham_200_paired_changes.csv"
RANDOM_STATE = 42
OUTER_THRESHOLD = 0.50
INNER_THRESHOLD = 0.382
EXPECTED_VERSIONS = {"original", "light", "heavy", "shortened", "formal"}
SOURCE_PLAN = {
    "Nazario.csv": {1: "phishing"},
    "Nigerian_Fraud.csv": {1: "phishing"},
    "SpamAssasin.csv": {0: "ham", 1: "spam"},
    "TREC_07.csv": {0: "ham", 1: "spam"},
    "Enron.csv": {0: "ham", 1: "spam"},
    "CEAS_08.csv": {0: "ham", 1: "spam"},
}
KEEP_COLS = ["sender", "receiver", "date", "subject", "body", "urls"]


def load_feature_builder():
    notebook_path = ROOT / "FINAL.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    namespace = {
        "np": np,
        "pd": pd,
        "re": re,
    }

    feature_source = next(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if "def sender_features(sender):" in "".join(cell.get("source", []))
    )
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    namespace["SentimentIntensityAnalyzer"] = SentimentIntensityAnalyzer
    exec(compile(feature_source, str(notebook_path), "exec"), namespace)

    builder_source = next(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if "def build_features(df):" in "".join(cell.get("source", []))
    )
    module = ast.parse(builder_source)
    builder = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_features"
    )
    exec(
        compile(ast.Module(body=[builder], type_ignores=[]), str(notebook_path), "exec"),
        namespace,
    )
    return namespace["build_features"]


def reconstruct_sampled_rows():
    frames = []
    for filename, label_map in SOURCE_PLAN.items():
        path = RAW_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Required source dataset not found: {path}")
        frame = pd.read_csv(
            path, encoding="utf-8", on_bad_lines="skip", low_memory=False
        )
        frame.columns = [column.strip().lower() for column in frame.columns]
        frame["source_row"] = frame.index
        for column in KEEP_COLS:
            if column not in frame.columns:
                frame[column] = np.nan
        frame = frame[frame["label"].isin(label_map)].copy()
        frame["category"] = frame["label"].map(label_map)
        frame["source"] = filename[:-4]
        frames.append(frame[KEEP_COLS + ["category", "source", "source_row"]])

    raw = pd.concat(frames, ignore_index=True)
    for column in ["subject", "body", "sender"]:
        raw[column] = raw[column].fillna("").astype(str).str.strip()
    raw = raw[raw["body"].str.len() >= 20].copy()
    raw["_norm_body"] = raw["body"].str.lower().str.replace(r"\s+", " ", regex=True)
    raw = raw.drop_duplicates(subset=["subject", "_norm_body"])
    conflicts = raw.groupby("_norm_body")["category"].nunique()
    raw = raw[
        ~raw["_norm_body"].isin(conflicts[conflicts > 1].index)
    ].drop(columns="_norm_body").reset_index(drop=True)

    target = {"ham": 0.50, "spam": 0.45, "phishing": 0.05}
    available = raw["category"].value_counts()
    total = int(min(available[label] / proportion for label, proportion in target.items()))
    parts = [
        raw[raw["category"] == label].sample(
            n=int(round(total * proportion)), random_state=RANDOM_STATE
        )
        for label, proportion in target.items()
    ]
    return pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def load_indices(filename):
    return pd.read_csv(PROCESSED_DIR / filename).iloc[:, 0].astype(int).tolist()


def pipeline_prediction(outer_model, inner_model, frame, outer_cols, inner_cols):
    outer_probability = outer_model.predict_proba(frame[outer_cols])[:, 1]
    predicted = np.full(len(frame), "ham", dtype=object)
    inner_probability = np.full(len(frame), np.nan)
    abnormal = outer_probability >= OUTER_THRESHOLD
    if abnormal.any():
        inner_probability[abnormal] = inner_model.predict_proba(
            frame.loc[abnormal, inner_cols]
        )[:, 1]
        predicted[abnormal] = np.where(
            inner_probability[abnormal] >= INNER_THRESHOLD, "phishing", "spam"
        )
    return outer_probability, inner_probability, predicted


def paired_summary(predictions, bootstrap_samples=10000):
    pivot = predictions.pivot(index="orig_id", columns="version", values="prediction")
    original_flagged = pivot["original"].ne("ham").to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    sample_indexes = rng.integers(
        0, len(pivot), size=(bootstrap_samples, len(pivot))
    )
    rows = []
    for version in sorted(EXPECTED_VERSIONS - {"original"}):
        variant_flagged = pivot[version].ne("ham").to_numpy()
        delta = variant_flagged.astype(float) - original_flagged.astype(float)
        boot_delta = delta[sample_indexes].mean(axis=1)
        rows.append(
            {
                "version": version,
                "messages": len(pivot),
                "new_false_positives": int((~original_flagged & variant_flagged).sum()),
                "resolved_false_positives": int((original_flagged & ~variant_flagged).sum()),
                "prediction_changed": int((pivot[version] != pivot["original"]).sum()),
                "false_positive_rate_change": float(delta.mean()),
                "change_ci_95_low": float(np.quantile(boot_delta, 0.025)),
                "change_ci_95_high": float(np.quantile(boot_delta, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def main():
    features = pd.read_csv(PROCESSED_DIR / "features.csv")
    selected_features = json.loads(
        (PROCESSED_DIR / "selected_features.json").read_text(encoding="utf-8")
    )
    outer_cols = selected_features["outer"]
    inner_cols = selected_features["inner"]

    paraphrases = pd.read_csv(PARAPHRASE_PATH)
    if set(paraphrases["label"].dropna().unique()) != {"ham"}:
        raise ValueError("The evaluation file must contain only ham messages.")
    if paraphrases["orig_id"].nunique() != 200:
        raise ValueError("Expected 200 distinct source-message families.")
    for orig_id, group in paraphrases.groupby("orig_id"):
        if (
            len(group) != len(EXPECTED_VERSIONS)
            or set(group["version"]) != EXPECTED_VERSIONS
            or group["text"].fillna("").astype(str).str.strip().eq("").any()
        ):
            raise ValueError(f"Incomplete or invalid version group: {orig_id}")

    sampled_rows = reconstruct_sampled_rows()
    if len(sampled_rows) != len(features):
        raise ValueError("Reconstructed sample does not align with features.csv.")
    if not np.array_equal(
        sampled_rows["category"].to_numpy(), features["category"].to_numpy()
    ):
        raise ValueError("Reconstructed labels/order do not align with features.csv.")

    enron = pd.read_csv(RAW_DIR / "Enron.csv")
    enron.columns = [column.strip().lower() for column in enron.columns]
    source_details = enron[["subject", "body"]].copy()
    source_details["source_row"] = enron.index
    for column in ["subject", "body"]:
        source_details[column] = (
            source_details[column].fillna("").astype(str).str.strip()
        )
    messages = paraphrases.merge(
        source_details, on="source_row", how="left", validate="many_to_one"
    )
    if messages["subject"].isna().any():
        raise ValueError("Could not match every message to its original Enron row.")

    # Rewrites combine subject and body, so keep the original subject metadata fixed
    # and use the generated full message as body text. Restore original fields exactly.
    model_input = pd.DataFrame(
        {
            "subject": messages["subject"],
            "body": messages["text"].fillna("").astype(str),
            "sender": "",
            "urls": np.nan,
        }
    )
    original_rows = messages["version"].eq("original")
    model_input.loc[original_rows, "body"] = messages.loc[original_rows, "body"]
    build_features = load_feature_builder()
    new_features = build_features(model_input)
    expected_feature_cols = [
        column
        for column in features.columns
        if column not in {"category", "source", "is_abnormal", "is_phishing"}
    ]
    if list(new_features.columns) != expected_feature_cols:
        raise ValueError("Notebook feature definitions do not match features.csv.")

    source_map = paraphrases[["orig_id", "source_row"]].drop_duplicates().copy()
    source_map["source"] = "Enron"
    source_map = source_map.merge(
        sampled_rows.reset_index(names="model_row")[["model_row", "source", "source_row"]],
        on=["source", "source_row"],
        how="left",
        validate="one_to_one",
    )
    train_outer = load_indices("train_idx_outer.csv")
    test_outer = load_indices("test_idx_outer.csv")
    train_inner = load_indices("train_idx_inner.csv")
    excluded_rows = set(source_map["model_row"].dropna().astype(int)) & set(train_outer)
    fit_outer_rows = [row for row in train_outer if row not in excluded_rows]

    outer_model = Pipeline(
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
    inner_model = Pipeline(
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

    full_outer_model = Pipeline(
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
    full_outer_model.fit(
        features.iloc[train_outer][outer_cols],
        features.iloc[train_outer]["is_abnormal"].astype(int),
    )
    inner_model.fit(
        features.iloc[train_inner][inner_cols],
        features.iloc[train_inner]["is_phishing"].astype(int),
    )
    saved_test = pd.read_csv(PROCESSED_DIR / "pipeline_test_predictions.csv").set_index("row")
    reproduced_outer_probability, _, reproduced_test = pipeline_prediction(
        full_outer_model, inner_model, features.iloc[test_outer], outer_cols, inner_cols
    )
    baseline_agreement = float(
        (reproduced_test == saved_test.loc[test_outer, "pred"].to_numpy()).mean()
    )
    saved_outer_probability = pd.read_csv(
        PROCESSED_DIR / "outer_test_predictions.csv"
    ).set_index("row").loc[test_outer, "outer_proba"].to_numpy()
    outer_probability_max_error = float(
        np.max(np.abs(reproduced_outer_probability - saved_outer_probability))
    )

    outer_model.fit(
        features.iloc[fit_outer_rows][outer_cols],
        features.iloc[fit_outer_rows]["is_abnormal"].astype(int),
    )
    _, _, predicted = pipeline_prediction(
        outer_model, inner_model, new_features, outer_cols, inner_cols
    )
    predictions = messages[
        ["orig_id", "source_row", "version", "label"]
    ].copy()
    predictions["outer_abnormal_probability"] = outer_model.predict_proba(
        new_features[outer_cols]
    )[:, 1]
    predictions["conditional_phishing_probability"] = np.nan
    abnormal = predictions["outer_abnormal_probability"].to_numpy() >= OUTER_THRESHOLD
    if abnormal.any():
        predictions.loc[abnormal, "conditional_phishing_probability"] = inner_model.predict_proba(
            new_features.loc[abnormal, inner_cols]
        )[:, 1]
    predictions["prediction"] = predicted
    predictions.to_csv(OUTPUT_PATH, index=False)

    predictions["false_positive"] = predictions["prediction"].ne("ham")
    original_predictions = predictions.loc[
        predictions["version"].eq("original")
    ].set_index("orig_id")["prediction"]
    predictions["changed_from_original"] = predictions["prediction"].ne(
        predictions["orig_id"].map(original_predictions)
    )
    summary = (
        predictions.groupby("version", sort=False)
        .agg(
            messages=("orig_id", "size"),
            false_positives=("false_positive", "sum"),
            false_positive_rate=("false_positive", "mean"),
            predicted_spam=("prediction", lambda series: series.eq("spam").sum()),
            predicted_phishing=("prediction", lambda series: series.eq("phishing").sum()),
            changed_from_original=("changed_from_original", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(SUMMARY_PATH, index=False)
    paired_summary(predictions).to_csv(PAIRED_PATH, index=False)

    print(f"Scored {len(predictions)} rows across {predictions['orig_id'].nunique()} ham families.")
    print(f"Excluded {len(excluded_rows)} pilot messages from the original outer training split.")
    print(f"Baseline held-out class-label agreement: {baseline_agreement:.4%}")
    print(f"Outer-probability maximum absolute difference: {outer_probability_max_error:.4f}")
    print(f"Saved predictions: {OUTPUT_PATH}")
    print(f"Saved version summary: {SUMMARY_PATH}")
    print(f"Saved paired changes: {PAIRED_PATH}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
