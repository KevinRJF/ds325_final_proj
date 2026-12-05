import unittest
from collections import Counter

from spam_safety import defang_text, validate_neutral_summaries


class SpamSafetyTests(unittest.TestCase):
    def test_defang_replaces_contacts_targets_and_action_sentences(self):
        text = defang_text(
            "Account notice for 2025 https://example.com",
            "Visit https://example.com and enter your password. "
            "Our email is person@example.com. Phone: 212-555-0188.",
        )

        self.assertIn("[TARGET]", text)
        self.assertIn("[ACTION]", text)
        self.assertIn("[LINK]", text)
        self.assertIn("[EMAIL]", text)
        self.assertIn("[PHONE]", text)
        self.assertIn("[NUMBER]", text)
        self.assertNotIn("https://", text)
        self.assertNotIn("person@example.com", text)
        self.assertNotIn("212-555-0188", text)
        self.assertNotIn("2025", text)

    def test_neutral_summary_may_consolidate_placeholders(self):
        placeholders = Counter({"[ACTION]": 3, "[TARGET]": 2})
        valid = {
            "light": "The message mentions [TARGET] and [ACTION].",
            "heavy": "The message refers to [ACTION] and [TARGET].",
            "short": "The message includes [TARGET] and [ACTION].",
            "formal": "The message contains [ACTION].",
        }
        validate_neutral_summaries(valid, placeholders)

        invalid = dict(valid)
        invalid["light"] = "The message asks you to use [ACTION] for [TARGET]."
        result = validate_neutral_summaries(invalid, placeholders)
        self.assertIn("[RECIPIENT]", result["light"])
        self.assertNotIn("you", result["light"].lower())

    def test_neutral_summary_redacts_sensitive_terms(self):
        placeholders = Counter({"[TARGET]": 1, "[ACTION]": 1})
        variants = {
            "light": "The message mentions [TARGET] with a password and [ACTION].",
            "heavy": "The message refers to [ACTION] and [TARGET].",
            "short": "The message includes [TARGET] and [ACTION].",
            "formal": "The message contains [ACTION] and [TARGET].",
        }
        result = validate_neutral_summaries(variants, placeholders)
        self.assertNotIn("password", result["light"].lower())
        self.assertIn("[TARGET]", result["light"])

    def test_defang_replaces_unrecognized_bracketed_names(self):
        text = defang_text("", "The message mentions [HSBC] and [SPAM].")
        self.assertNotIn("[HSBC]", text)
        self.assertNotIn("[SPAM]", text)
        self.assertEqual(text.count("[REDACTED]"), 2)

    def test_neutral_summary_redacts_added_numbers(self):
        placeholders = Counter()
        variants = {
            style: "The message describes an offer with details."
            for style in ("light", "heavy", "short", "formal")
        }
        variants["short"] = "The message mentions 12345."
        result = validate_neutral_summaries(variants, placeholders)
        self.assertNotIn("12345", result["short"])
        self.assertIn("[NUMBER]", result["short"])

    def test_neutral_summary_accepts_safe_openings_and_style_labels(self):
        placeholders = Counter()
        variants = {
            "light": "This email describes a general notice.",
            "heavy": "Heavy description: A notice mentions PayPal.",
            "short": "It describes a notification.",
            "formal": '"The message describes a notice."',
        }
        result = validate_neutral_summaries(variants, placeholders)
        self.assertEqual(result["heavy"], "A notice mentions [REDACTED].")

    def test_neutral_summary_redacts_direct_actions(self):
        placeholders = Counter({"[ACTION]": 1})
        variants = {
            "light": "The message describes [ACTION].",
            "heavy": "The email mentions [ACTION].",
            "short": "A notice states [ACTION].",
            "formal": "This message requests [ACTION].",
        }
        variants["formal"] = "This message says to click [ACTION]."
        result = validate_neutral_summaries(variants, placeholders)
        self.assertNotIn("click", result["formal"].lower())
        self.assertIn("[ACTION]", result["formal"])


if __name__ == "__main__":
    unittest.main()
