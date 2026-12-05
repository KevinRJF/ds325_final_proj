import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import evaluate_enron_spam_labeled as evaluation


class EnronSpamSubsetTests(unittest.TestCase):
    def test_load_spam_rows_keeps_unique_label_one_messages(self):
        frame = pd.DataFrame(
            [
                {"subject": "Offer", "body": "A unique spam message with enough text.", "label": 1},
                {"subject": "Offer", "body": "A unique spam message with enough text.", "label": 1},
                {"subject": "Meeting", "body": "A legitimate ham message with enough text.", "label": 0},
                {"subject": "Short", "body": "Too short", "label": 1},
            ]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            frame.to_csv(path, index=False)
            with patch.object(evaluation, "INPUT_PATH", path):
                result = evaluation.load_spam_rows()

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["category"], "spam")
        self.assertEqual(result.iloc[0]["record_id"], 0)


if __name__ == "__main__":
    unittest.main()
