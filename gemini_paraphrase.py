import argparse
import json
import os
import tempfile
import time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from spam_safety import placeholder_counts, validate_neutral_summaries

# Load .env file automatically
load_dotenv()

MODEL_VARIANTS = ("light", "heavy", "short", "formal")
OUTPUT_VERSIONS = {"original", "light", "heavy", "shortened", "formal"}
OUTPUT_COLUMNS = ("orig_id", "label", "version", "text", "source", "source_row")
DEFAULT_MODEL = "gemini-3.5-flash-lite"
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "light": {"type": "STRING"},
        "heavy": {"type": "STRING"},
        "short": {"type": "STRING"},
        "formal": {"type": "STRING"},
    },
    "required": ["light", "heavy", "short", "formal"],
}

PROMPT = """Rewrite this legitimate business email in four distinct styles:
light paraphrase, substantial rewording, concise version, and formal version.
Preserve the original benign meaning. Do not add requests, links, personal
information, or new actions. Return only a JSON object with the keys "light",
"heavy", "short", and "formal".

Email:
{message}"""
SAFE_SUMMARY_PROMPT = """Create four distinct, non-operational, third-person
descriptions of the following locally defanged message: a close neutral
description, a substantially reworded description, a concise description, and
a formal description. Do not write an email or address a recipient. Do not
include instructions, requests, persuasion, links, contact information, names,
or numbers. Preserve the exact spelling of any bracketed placeholder you use.
You may omit placeholders, but never replace them with concrete content.
Use neutral reporting verbs such as "describes", "mentions", or "states";
do not quote or reproduce any request or instruction.
Begin each result with a neutral third-person subject, such as "The message",
"This email", or "A notice". Do not invent details. Return only a
JSON object with the keys "light", "heavy", "short", and "formal".

Defanged message:
{message}"""


def load_enron_sample(input_path, sample_size=200, random_state=42):
    frame = pd.read_csv(input_path)
    required = {"subject", "body", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Enron CSV is missing required columns: {', '.join(sorted(missing))}")

    labels = pd.to_numeric(frame["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("Enron labels must contain only numeric 0/1 values.")

    ham = frame.loc[labels.eq(0)].copy()
    if sample_size <= 0:
        raise ValueError("Sample size must be a positive integer.")
    if len(ham) < sample_size:
        raise ValueError(f"Requested {sample_size} ham emails, but only {len(ham)} are available.")

    ham["source_row"] = ham.index
    ham = ham.sample(n=sample_size, random_state=random_state).sort_index()
    subject = ham["subject"].fillna("").astype(str).str.strip()
    body = ham["body"].fillna("").astype(str).str.strip()
    texts = (subject + "\n\n" + body).str.strip()
    if texts.eq("").any():
        raise ValueError("The sampled Enron messages include an empty subject and body.")

    result = pd.DataFrame(
        {
            "orig_id": [f"enron_{row}" for row in ham["source_row"]],
            "label": "ham",
            "source": "Enron",
            "source_row": ham["source_row"].astype(int),
            "text": texts,
        }
    )
    return result.reset_index(drop=True)


def load_defanged_sample(input_path, expected_label):
    frame = pd.read_csv(input_path)
    required = set(OUTPUT_COLUMNS)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Defanged input is missing required columns: {', '.join(sorted(missing))}"
        )
    if frame.empty or not frame["label"].astype(str).eq(expected_label).all():
        raise ValueError(
            f"Defanged input must contain only label='{expected_label}' records."
        )
    if not frame["version"].astype(str).eq("defanged_original").all():
        raise ValueError("Defanged input must contain only defanged_original records.")

    sample = frame.loc[:, OUTPUT_COLUMNS].copy()
    if sample["orig_id"].isna().any() or sample["orig_id"].astype(str).duplicated().any():
        raise ValueError("Defanged input must have unique, nonempty orig_id values.")
    from spam_safety import defang_text

    sample["text"] = sample["text"].fillna("").astype(str).map(
        lambda text: defang_text("", text)
    )
    if sample["text"].eq("").any():
        raise ValueError("Defanged input contains empty messages.")
    return sample.reset_index(drop=True)


def load_defanged_spam_sample(input_path):
    return load_defanged_sample(input_path, "spam")


def load_defanged_phishing_sample(input_path):
    return load_defanged_sample(input_path, "phishing")


def validate_variants(response_text):
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("Model returned an empty response.")
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError("Model response was not valid JSON.") from exc
    if not isinstance(data, dict) or set(data) != set(MODEL_VARIANTS):
        raise ValueError("Model response must contain exactly the four expected keys.")

    variants = {}
    for key in MODEL_VARIANTS:
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Model response has an empty or invalid '{key}' value.")
        variants[key] = value.strip()
    if len({value.casefold() for value in variants.values()}) != len(MODEL_VARIANTS):
        raise ValueError("Model returned duplicate paraphrases.")
    return variants


def completed_ids(progress, original_version="original"):
    if progress.empty:
        return set()
    missing = set(OUTPUT_COLUMNS) - set(progress.columns)
    if missing:
        raise ValueError(f"Existing output is missing columns: {', '.join(sorted(missing))}")

    complete = set()
    for orig_id, group in progress.groupby("orig_id"):
        versions = group["version"].fillna("").astype(str)
        texts = group["text"].fillna("").astype(str).str.strip()
        if (
            len(group) == len(OUTPUT_VERSIONS)
            and set(versions) == ((OUTPUT_VERSIONS - {"original"}) | {original_version})
            and versions.nunique() == len(OUTPUT_VERSIONS)
            and texts.ne("").all()
        ):
            complete.add(str(orig_id))
    return complete


def load_progress(output_path, expected_ids, original_version="original"):
    path = Path(output_path)
    if not path.exists():
        return [], set()

    progress = pd.read_csv(path)
    complete = completed_ids(progress, original_version)
    existing_ids = set(progress["orig_id"].astype(str)) if not progress.empty else set()
    unexpected_ids = existing_ids - expected_ids
    if unexpected_ids:
        raise ValueError(
            "Existing output contains rows outside this deterministic sample. "
            "Choose a new output path."
        )
    complete_rows = progress[progress["orig_id"].astype(str).isin(complete)]
    return complete_rows.to_dict("records"), complete


def save_progress(rows, output_path):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary_path = Path(handle.name)
        pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(handle, index=False)
    try:
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def create_client():
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY in your .env file or environment.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Install the new SDK: pip install google-genai") from exc
    return genai.Client(api_key=api_key), model_name


def generate_variants(client, model_name, message, attempts=3, safe_mode=False):
    from google.genai import types

    prompt_template = SAFE_SUMMARY_PROMPT if safe_mode else PROMPT
    prompt = prompt_template.format(message=message[:2000])

    config = types.GenerateContentConfig(
        temperature=0.7,
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
    )

    for attempt in range(1, attempts + 1):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
        except Exception as exc:
            status = getattr(exc, "code", None)
            error_text = str(exc)
            if status == 404 or "404 NOT_FOUND" in error_text:
                raise RuntimeError(
                    f"Gemini model '{model_name}' was not found or does not support "
                    "generateContent. Set GEMINI_MODEL to a currently available model."
                ) from exc

            retryable = (
                status == 429
                or status in {500, 502, 503, 504}
                or "ResourceExhausted" in error_text
                or "429" in error_text
            )
            if not retryable:
                raise RuntimeError(
                    f"Non-retryable Gemini API error (status {status or 'unknown'})."
                ) from exc
            if attempt == attempts:
                raise RuntimeError(
                    f"Gemini request failed after {attempts} retryable attempts."
                ) from exc

            if status == 429 or "ResourceExhausted" in error_text or "429" in error_text:
                print(f"\n[Rate Limit] Backing off for 12 seconds...")
                time.sleep(12)
            else:
                time.sleep(2 * attempt)
            continue

        try:
            variants = validate_variants(response.text)
            if safe_mode:
                variants = validate_neutral_summaries(
                    variants, placeholder_counts(message[:2000])
                )
            return variants
        except ValueError as exc:
            if attempt == attempts:
                raise RuntimeError(
                    f"Model returned invalid variants after {attempts} attempts."
                ) from exc
            print(
                f"\n[Invalid model output] Retrying paraphrases "
                f"(attempt {attempt + 1}/{attempts})..."
            )
            time.sleep(2 * attempt)


def build_records(row, variants, original_version="original"):
    version_names = {
        "light": "light",
        "heavy": "heavy",
        "short": "shortened",
        "formal": "formal",
    }
    records = [
        {
            "orig_id": row.orig_id,
            "label": row.label,
            "version": original_version,
            "text": row.text,
            "source": row.source,
            "source_row": row.source_row,
        }
    ]
    records.extend(
        {
            "orig_id": row.orig_id,
            "label": row.label,
            "version": version_names[key],
            "text": variants[key],
            "source": row.source,
            "source_row": row.source_row,
        }
        for key in MODEL_VARIANTS
    )
    return records


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate ham paraphrases or non-operational summaries of defanged spam/phishing."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("ham", "defanged-spam", "defanged-phishing"),
        default="ham",
    )
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--delay-seconds", type=float, default=4.2)
    parser.add_argument("--send-to-model", action="store_true")
    parser.add_argument("--confirm-approved-data", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.delay_seconds < 0:
        raise ValueError("Delay cannot be negative.")
    default_input = {
        "ham": "data/raw/Enron.csv",
        "defanged-spam": "data/processed/Enron_spam_200_defanged.csv",
        "defanged-phishing": "data/processed/Nazario_phishing_200_defanged.csv",
    }[args.mode]
    default_output = {
        "ham": "data/processed/Enron_ham_200_paraphrased.csv",
        "defanged-spam": "data/processed/Enron_spam_200_defanged_summaries.csv",
        "defanged-phishing": "data/processed/Nazario_phishing_200_defanged_summaries.csv",
    }[args.mode]
    input_path = Path(args.input or default_input).resolve()
    output_path = Path(args.output or default_output).resolve()
    if input_path == output_path:
        raise ValueError("Input and output paths must be different.")

    safe_mode = args.mode != "ham"
    if args.mode == "ham":
        sample = load_enron_sample(input_path, args.sample_size, args.random_state)
    elif args.mode == "defanged-spam":
        sample = load_defanged_spam_sample(input_path)
    else:
        sample = load_defanged_phishing_sample(input_path)
    expected_ids = set(sample["orig_id"])
    original_version = "defanged_original" if safe_mode else "original"
    rows, done_ids = load_progress(output_path, expected_ids, original_version)
    queue = sample[~sample["orig_id"].isin(done_ids)]

    data_type = {
        "ham": "Enron ham emails",
        "defanged-spam": "defanged spam records",
        "defanged-phishing": "defanged phishing records",
    }[args.mode]
    print(f"Selected {len(sample)} {data_type}; {len(done_ids)} complete, {len(queue)} remaining.")

    if not args.send_to_model:
        print("Dry run only. Run with --send-to-model --confirm-approved-data to execute.")
        return 0

    if not args.confirm_approved_data:
        raise ValueError("Add --confirm-approved-data to proceed.")

    if queue.empty:
        print(f"All selected emails are complete in '{output_path}'.")
        return 0

    client, model_name = create_client()
    try:
        for idx, row in enumerate(queue.itertuples(index=False), 1):
            variants = generate_variants(client, model_name, row.text, safe_mode=safe_mode)
            rows.extend(build_records(row, variants, original_version))
            save_progress(rows, output_path)
            print(f"[{idx}/{len(queue)}] Processed {row.orig_id}")
            if args.delay_seconds:
                time.sleep(args.delay_seconds)
    except KeyboardInterrupt:
        save_progress(rows, output_path)
        print(f"\nInterrupted; saved progress to '{output_path}'.")
        return 130
    except Exception:
        save_progress(rows, output_path)
        raise

    print(f"Saved {len(rows)} rows to '{output_path}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())