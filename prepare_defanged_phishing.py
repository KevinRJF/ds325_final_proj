import argparse
from pathlib import Path

import pandas as pd

from spam_safety import defang_text


OUTPUT_COLUMNS = ("orig_id", "label", "version", "text", "source", "source_row")


def prepare(input_path, output_path, sample_size=200, random_state=42):
    source = pd.read_csv(input_path)
    required = {"subject", "body", "label"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(
            f"Nazario CSV is missing required columns: {', '.join(sorted(missing))}"
        )
    labels = pd.to_numeric(source["label"], errors="coerce")
    if labels.isna().any() or not labels.eq(1).all():
        raise ValueError("Nazario input must contain only numeric label=1 phishing records.")
    if sample_size <= 0 or len(source) < sample_size:
        raise ValueError(
            f"Requested {sample_size} phishing records, but only {len(source)} are available."
        )

    source["source_row"] = source.index
    sample = source.sample(n=sample_size, random_state=random_state).sort_index()
    rows = []
    for source_row, row in sample.iterrows():
        text = defang_text(row["subject"], row["body"])
        if not text:
            raise ValueError(
                f"Phishing record at source row {source_row} is empty after defanging."
            )
        rows.append(
            {
                "orig_id": f"nazario_{source_row}",
                "label": "phishing",
                "version": "defanged_original",
                "text": text,
                "source": "Nazario",
                "source_row": int(source_row),
            }
        )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=OUTPUT_COLUMNS).to_csv(destination, index=False)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Create a local defanged sample of Nazario phishing messages."
    )
    parser.add_argument("--input", default="data/raw/Nazario.csv")
    parser.add_argument(
        "--output",
        default="data/processed/Nazario_phishing_200_defanged.csv",
    )
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    count = prepare(args.input, args.output, args.sample_size, args.random_state)
    print(f"Saved {count} defanged phishing records to {args.output}.")
    print("Sender, receiver, date, and URLs columns are excluded; review for residual PII.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
