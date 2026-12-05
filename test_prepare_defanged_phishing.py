import tempfile
import unittest
from pathlib import Path

import pandas as pd

from prepare_defanged_phishing import prepare


class PrepareDefangedPhishingTests(unittest.TestCase):
    def test_prepares_reproducible_phishing_sample_with_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "nazario.csv"
            output = Path(directory) / "defanged.csv"
            pd.DataFrame(
                {
                    "subject": ["Notice", "Account", "Message"],
                    "body": [
                        "A plain message.",
                        "Visit https://example.com and verify your account.",
                        "A second plain message.",
                    ],
                    "label": [1, 1, 1],
                    "sender": ["a@example.com", "b@example.com", "c@example.com"],
                }
            ).to_csv(source, index=False)

            count = prepare(source, output, sample_size=2, random_state=4)
            result = pd.read_csv(output)

        self.assertEqual(count, 2)
        self.assertEqual(len(result), 2)
        self.assertTrue(result["label"].eq("phishing").all())
        self.assertTrue(result["orig_id"].str.startswith("nazario_").all())
        self.assertNotIn("sender", result.columns)
        self.assertTrue(result["source_row"].isin([0, 1, 2]).all())

    def test_rejects_non_phishing_input(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "mixed.csv"
            output = Path(directory) / "defanged.csv"
            pd.DataFrame(
                {
                    "subject": ["A"],
                    "body": ["B"],
                    "label": [0],
                }
            ).to_csv(source, index=False)

            with self.assertRaisesRegex(ValueError, "label=1 phishing"):
                prepare(source, output, sample_size=1)


if __name__ == "__main__":
    unittest.main()
