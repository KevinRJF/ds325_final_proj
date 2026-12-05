import argparse
from pathlib import Path

import pandas as pd

from spam_safety import defang_text


OUTPUT_COLUMNS = ("orig_id", "label", "version", "text", "source", "source_row")


def prepare(input_path, output_path):
    source = pd.read_csv(input_path)
    required = {"subject", "body", "label"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Spam CSV is missing required columns: {', '.join(sorted(missing))}")

    labels = pd.to_numeric(source["label"], errors="coerce")
    if labels.isna().any() or not labels.eq(1).all():
        raise ValueError("Input must contain only numeric label=1 spam records.")
    if source.empty:
        raise ValueError("Input contains no spam records.")

    rows = []
    for source_row, row in source.iterrows():
        text = defang_text(row["subject"], row["body"])
        if not text:
            raise ValueError(f"Spam record at input row {source_row} is empty after defanging.")
        rows.append(
            {
                "orig_id": f"enron_spam_sample_{source_row:03d}",
                "label": "spam",
                "version": "defanged_original",
                "text": text,
                "source": "Enron",
                "source_row": int(source_row),
            }
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(destination, index=False)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Create a local, defanged Enron spam file for instructor-reviewed research."
    )
    parser.add_argument("--input", default="data/processed/Enron_spam_200.csv")
    parser.add_argument(
        "--output",
        default="data/processed/Enron_spam_200_defanged.csv",
    )
    args = parser.parse_args()
    count = prepare(args.input, args.output)
    print(f"Saved {count} defanged spam records to {args.output}.")
    print("Review for residual personal information before any external processing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
