import unittest

import pandas as pd

from evaluate_ham_paraphrases import EXPECTED_VERSIONS, paired_summary


class HamParaphraseEvaluationTests(unittest.TestCase):
    def test_paired_summary_counts_false_positive_transitions(self):
        predictions = pd.DataFrame(
            [
                {"orig_id": "a", "version": "original", "prediction": "ham"},
                {"orig_id": "a", "version": "light", "prediction": "spam"},
                {"orig_id": "a", "version": "heavy", "prediction": "phishing"},
                {"orig_id": "a", "version": "shortened", "prediction": "ham"},
                {"orig_id": "a", "version": "formal", "prediction": "spam"},
                {"orig_id": "b", "version": "original", "prediction": "spam"},
                {"orig_id": "b", "version": "light", "prediction": "ham"},
                {"orig_id": "b", "version": "heavy", "prediction": "ham"},
                {"orig_id": "b", "version": "shortened", "prediction": "phishing"},
                {"orig_id": "b", "version": "formal", "prediction": "ham"},
            ]
        )

        result = paired_summary(predictions, bootstrap_samples=100)
        light = result.set_index("version").loc["light"]

        self.assertEqual(set(result["version"]), EXPECTED_VERSIONS - {"original"})
        self.assertEqual(light["new_false_positives"], 1)
        self.assertEqual(light["resolved_false_positives"], 1)
        self.assertEqual(light["prediction_changed"], 2)
        self.assertEqual(light["false_positive_rate_change"], 0)


if __name__ == "__main__":
    unittest.main()
