import unittest

import pandas as pd

from evaluate_defanged_phishing import summarize_predictions


class DefangedPhishingEvaluationTests(unittest.TestCase):
    def test_summary_separates_exact_phishing_from_abnormal_detection(self):
        predictions = pd.DataFrame(
            {
                "prediction": ["phishing", "spam", "ham", "phishing"],
            }
        )
        summary = summarize_predictions(predictions).iloc[0]
        self.assertEqual(summary["messages"], 4)
        self.assertEqual(summary["predicted_phishing"], 2)
        self.assertEqual(summary["predicted_spam"], 1)
        self.assertEqual(summary["predicted_ham"], 1)
        self.assertEqual(summary["exact_phishing_recall"], 0.5)
        self.assertEqual(summary["abnormal_detection_rate"], 0.75)

    def test_summary_rejects_empty_predictions(self):
        with self.assertRaisesRegex(ValueError, "No phishing predictions"):
            summarize_predictions(pd.DataFrame({"prediction": []}))


if __name__ == "__main__":
    unittest.main()
