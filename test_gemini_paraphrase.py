import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from gemini_paraphrase import (
    DEFAULT_MODEL,
    completed_ids,
    generate_variants,
    load_defanged_phishing_sample,
    load_defanged_spam_sample,
    load_enron_sample,
    validate_variants,
)


class EnronParaphraseTests(unittest.TestCase):
    def test_sample_contains_only_ham_and_preserves_source_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enron.csv"
            pd.DataFrame(
                {
                    "subject": ["Meeting", "Offer", "Schedule", "Notice"],
                    "body": ["At noon.", "Buy now.", "At one.", "Read this."],
                    "label": [0, 1, 0, 1],
                }
            ).to_csv(path, index=False)
            sample = load_enron_sample(path, sample_size=2, random_state=1)

        self.assertEqual(len(sample), 2)
        self.assertEqual(set(sample["label"]), {"ham"})
        self.assertEqual(set(sample["source_row"]), {0, 2})
        self.assertTrue(sample["orig_id"].str.startswith("enron_").all())

    def test_sample_rejects_non_binary_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "enron.csv"
            pd.DataFrame(
                {"subject": ["A"], "body": ["B"], "label": [2]}
            ).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "numeric 0/1"):
                load_enron_sample(path, sample_size=1)

    def test_defanged_spam_loader_preserves_family_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "defanged.csv"
            pd.DataFrame(
                {
                    "orig_id": ["spam_001"],
                    "label": ["spam"],
                    "version": ["defanged_original"],
                    "text": ["A message mentions [TARGET] and [ACTION]."],
                    "source": ["Enron"],
                    "source_row": [1],
                }
            ).to_csv(path, index=False)
            sample = load_defanged_spam_sample(path)

        self.assertEqual(len(sample), 1)
        self.assertEqual(sample.loc[0, "orig_id"], "spam_001")
        self.assertEqual(sample.loc[0, "version"], "defanged_original")

    def test_defanged_phishing_loader_accepts_only_phishing_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "defanged.csv"
            pd.DataFrame(
                {
                    "orig_id": ["nazario_17"],
                    "label": ["phishing"],
                    "version": ["defanged_original"],
                    "text": ["A message mentions [TARGET] and [ACTION]."],
                    "source": ["Nazario"],
                    "source_row": [17],
                }
            ).to_csv(path, index=False)
            sample = load_defanged_phishing_sample(path)

        self.assertEqual(len(sample), 1)
        self.assertEqual(sample.loc[0, "orig_id"], "nazario_17")
        self.assertEqual(sample.loc[0, "label"], "phishing")

    def test_completed_ids_requires_all_nonempty_versions(self):
        rows = []
        for version in ("original", "light", "heavy", "shortened", "formal"):
            rows.append(
                {
                    "orig_id": "complete",
                    "label": "ham",
                    "version": version,
                    "text": f"{version} text",
                    "source": "Enron",
                    "source_row": 4,
                }
            )
        rows.extend(
            [
                {
                    "orig_id": "partial",
                    "label": "ham",
                    "version": "original",
                    "text": "source text",
                    "source": "Enron",
                    "source_row": 8,
                },
                {
                    "orig_id": "partial",
                    "label": "ham",
                    "version": "light",
                    "text": "",
                    "source": "Enron",
                    "source_row": 8,
                },
            ]
        )
        self.assertEqual(completed_ids(pd.DataFrame(rows)), {"complete"})

    def test_completed_ids_supports_defanged_original_version(self):
        rows = [
            {
                "orig_id": "spam_001",
                "label": "spam",
                "version": version,
                "text": f"{version} text",
                "source": "Enron",
                "source_row": 1,
            }
            for version in (
                "defanged_original",
                "light",
                "heavy",
                "shortened",
                "formal",
            )
        ]
        self.assertEqual(
            completed_ids(pd.DataFrame(rows), "defanged_original"),
            {"spam_001"},
        )

    def test_validate_variants_rejects_incomplete_and_duplicate_outputs(self):
        incomplete = json.dumps(
            {"light": "One", "heavy": "Two", "short": "Three"}
        )
        duplicate = json.dumps(
            {"light": "Same", "heavy": "Same", "short": "Short", "formal": "Formal"}
        )
        with self.assertRaises(ValueError):
            validate_variants(incomplete)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_variants(duplicate)

    def test_default_model_is_current_free_tier_flash_lite(self):
        self.assertEqual(DEFAULT_MODEL, "gemini-3.5-flash-lite")

    def test_model_not_found_is_not_retried(self):
        class NotFoundError(Exception):
            code = 404

        class Model:
            calls = 0

            def generate_content(self, **kwargs):
                self.calls += 1
                raise NotFoundError("404 NOT_FOUND")

        class Client:
            models = Model()

        with patch("time.sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "not found"):
                generate_variants(Client(), "retired-model", "A benign message.")

        self.assertEqual(Client.models.calls, 1)
        sleep.assert_not_called()

    def test_duplicate_variants_are_retried(self):
        duplicate = json.dumps(
            {"light": "Same", "heavy": "Same", "short": "Short", "formal": "Formal"}
        )
        valid = json.dumps(
            {
                "light": "A light rewrite.",
                "heavy": "A substantially different rewrite.",
                "short": "A concise rewrite.",
                "formal": "A formal rewrite.",
            }
        )

        class Model:
            calls = 0

            def generate_content(self, **kwargs):
                self.calls += 1
                result = duplicate if self.calls == 1 else valid
                return SimpleNamespace(text=result)

        class Client:
            models = Model()

        with patch("time.sleep"):
            result = generate_variants(Client(), "test-model", "A benign message.")

        self.assertEqual(Client.models.calls, 2)
        self.assertEqual(result["short"], "A concise rewrite.")


if __name__ == "__main__":
    unittest.main()
