import unittest

import pandas as pd

from evaluate_defanged_spam_summaries import (
    VERSIONS,
    paired_changes,
    summarize_predictions,
    validate_summaries,
)


def summary_rows():
    rows = []
    for family in ("spam_1", "spam_2"):
        for version in VERSIONS:
            rows.append(
                {
                    "orig_id": family,
                    "label": "spam",
                    "version": version,
                    "text": f"{family} {version}",
                    "source": "Enron",
                    "source_row": int(family[-1]) - 1,
                }
            )
    return pd.DataFrame(rows)


class DefangedSpamSummaryEvaluationTests(unittest.TestCase):
    def test_validates_complete_paired_families(self):
        frame = summary_rows()
        validate_summaries(frame, expected_families=2)

        with self.assertRaisesRegex(ValueError, "Incomplete"):
            validate_summaries(frame.iloc[:-1], expected_families=2)

    def test_summarizes_exact_spam_and_abnormal_detection(self):
        predictions = summary_rows()[["orig_id", "version", "label"]].copy()
        predictions["prediction"] = "spam"
        predictions.loc[
            predictions["version"].eq("light") & predictions["orig_id"].eq("spam_1"),
            "prediction",
        ] = "ham"
        predictions.loc[
            predictions["version"].eq("heavy") & predictions["orig_id"].eq("spam_1"),
            "prediction",
        ] = "phishing"

        summary = summarize_predictions(predictions).set_index("version")
        self.assertEqual(summary.loc["light", "exact_spam_recall"], 0.5)
        self.assertEqual(summary.loc["light", "abnormal_detection_rate"], 0.5)
        self.assertEqual(summary.loc["heavy", "exact_spam_recall"], 0.5)
        self.assertEqual(summary.loc["heavy", "abnormal_detection_rate"], 1.0)

        paired = paired_changes(predictions).set_index("version")
        self.assertEqual(paired.loc["light", "changed_prediction"], 1)
        self.assertEqual(paired.loc["light", "changed_to_ham"], 1)
        self.assertEqual(paired.loc["heavy", "changed_to_phishing"], 1)
        self.assertEqual(paired.loc["light", "exact_spam_recall_change"], -0.5)


if __name__ == "__main__":
    unittest.main()
