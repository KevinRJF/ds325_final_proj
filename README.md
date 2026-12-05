# AI paraphrasing and email-classifier robustness

**Research question:** How does AI-based paraphrasing affect the ability of
machine learning models to detect phishing messages, and which modeling
approach remains most reliable after messages are rewritten?

The paired Enron ham experiment is a complementary robustness test: it
measures prediction stability and false alarms on legitimate messages. It
does not directly measure phishing recall after paraphrasing. The findings
still inform the broader reliability question by showing that rewrites can
change classifier decisions and increase false positives.

## Current status

`FINAL.ipynb` contains data preparation, feature engineering, model selection,
threshold analysis, and the original-message baseline. It compares a two-stage
classifier with a single three-class HistGradientBoosting model.

The Enron ham rewrite evaluation is complete. In this 200-message sample, the
two-stage classifier's false-positive rate rose from 10% on originals to
55%–84% across four rewrite types. This is complementary evidence about
rewrite-related classifier instability, not a direct measure of phishing
detection.

## Existing baseline

The processed feature table contains 96,720 messages, with class proportions
of 50% ham, 45% spam, and 5% phishing. The saved pipeline test report gives
94.37% accuracy and 92.97% phishing recall. In the saved pipeline-versus-single
comparison, the single three-class model has 95.04% phishing recall and 92.76%
macro F1, versus 92.97% and 92.27% for the two-stage pipeline. This comparison
is preliminary: the single model uses default settings and plain argmax, while
the pipeline uses tuned thresholds.

See [FINAL_REPORT.md](FINAL_REPORT.md) for the interpretation and limitations.

## Reproducing the current notebook

1. Open `FINAL.ipynb` from the repository root in the project's Python/Jupyter
   environment.
2. Keep the six expected raw source CSVs in `data/raw/` using the filenames
   and schema expected by the notebook's data-loading cells. The folder is
   ignored by Git and is local to this workspace.
3. Run the notebook from top to bottom. It writes feature tables, model
   predictions, and plots under `data/processed/` and `figures/`.

The raw datasets and trained `.joblib` models are not committed. The expected
local files are `CEAS_08.csv`, `Enron.csv`, `SpamAssasin.csv`, `TREC_07.csv`,
`Nazario.csv`, and `Nigerian_Fraud.csv` under `data/raw/`. The exact upstream
release URLs and versions were not retained, so add them from the dataset
documentation before public submission. The observed local environment used
Python 3.12, NumPy 1.26.4, pandas 2.1.2, scikit-learn 1.9.1, Matplotlib 3.8.1,
and vaderSentiment 3.3.2. These versions are documented for reproducibility
but are not pinned in a dependency lockfile.

## Enron ham paraphrase experiment

`data/processed/Enron_ham_200_paraphrased.csv` contains 200 original legitimate
Enron emails and four rewrites per email. Run the offline evaluation with:

```powershell
python evaluate_ham_paraphrases.py
```

The evaluation reuses the feature functions in `FINAL.ipynb` and the notebook's
two-stage model settings. Because trained model files are not present, it
reconstructs the models; on the saved baseline test set, its class labels agree
with the notebook output for 99.61% of rows, though outer probabilities are
not identical. It excludes the 127 paraphrase sample messages that otherwise
appeared in the outer model's training split.

The result files are:

- `data/processed/Enron_ham_200_model_predictions.csv`
- `data/processed/Enron_ham_200_model_summary.csv`
- `data/processed/Enron_ham_200_paired_changes.csv`
- [HAM_PARAPHRASE_FINDINGS.ipynb](HAM_PARAPHRASE_FINDINGS.ipynb), an executed notebook with tables and charts

In this sample, the false-positive rate was 10% for originals, compared with
55% for light, 60% for shortened, and 84% for both heavy and formal rewrites.
These are ham-only results and must not be presented as phishing recall or
as proof that rewritten phishing becomes harder to detect. The generation
script sent at most the first 2,000 characters of each combined subject/body
to Gemini; 35 of the 200 source emails exceeded that cap. Thus, some generated
versions may reflect truncation as well as rewriting. `FINAL_REPORT.md`
discusses this limitation and provides an anonymized error analysis.

The deterministic Enron sample uses `label=0` and `random_state=42`. The
recorded model identifier was `gemini-3.5-flash-lite` at temperature 0.7; the
prompt asks for light, substantial, concise, and formal rewrites while
preserving benign meaning and not adding requests, links, personal information,
or new actions. See `gemini_paraphrase.py` for the exact prompt. The API
response date and provider-side model revision were not saved.

The paraphrase export combines subject and body. For scoring, original
subjects are held fixed across each family; original bodies are restored from
the raw Enron data, while generated full text is passed through the notebook's
body features. Treat this input-format difference as a limitation.

## Defanged spam robustness exercise

`prepare_defanged_spam.py` creates
`data/processed/Enron_spam_200_defanged.csv` from the 200-row spam sample. It
redacts contact details, links, numeric details, sensitive-target terms,
and sentences containing common calls to action. Review the resulting file
for residual personal information before considering any external processing.

The optional `gemini_paraphrase.py --mode defanged-spam` workflow sends only
that defanged file to Gemini and asks for neutral, third-person descriptions,
not email drafts. It preserves family IDs and checks for placeholders,
actionable language, contact details, and numbers. This is a deliberately
non-operational, exploratory benchmark; its results are not directly comparable
to paraphrased email bodies. It has been run, but it does not test the effect
of AI paraphrasing on spam detection. Use it only after instructor approval
for the specific data and provider:

```powershell
python prepare_defanged_spam.py
python gemini_paraphrase.py --mode defanged-spam
python gemini_paraphrase.py --mode defanged-spam --send-to-model --confirm-approved-data
```

The first two commands are local/dry-run only. The final command sends
defanged text to Gemini and writes
`data/processed/Enron_spam_200_defanged_summaries.csv`. The existing default
mode remains ham-only.

Run `python evaluate_defanged_spam_summaries.py` to score the 200 paired
families. The classifier predicts exact spam for 61.5% of defanged source
messages and 72.5%–83.5% of their neutral summaries; abnormal detection
(spam or phishing) ranges from 86.0% to 100.0%. These are scores on redacted
summaries, not spam paraphrases, so the differences cannot be attributed to
paraphrasing. The script writes:

- `data/processed/Enron_spam_200_defanged_summary_predictions.csv`
- `data/processed/Enron_spam_200_defanged_summary_model_summary.csv`
- `data/processed/Enron_spam_200_defanged_summary_paired_changes.csv`

The executed `HAM_PARAPHRASE_FINDINGS.ipynb` includes this separate exploratory
analysis and its charts.

The same constrained workflow can use 200 records sampled deterministically
from `data/raw/Nazario.csv`, which contains 1,565 phishing-labeled records:

```powershell
python prepare_defanged_phishing.py
python gemini_paraphrase.py --mode defanged-phishing
python gemini_paraphrase.py --mode defanged-phishing --send-to-model --confirm-approved-data
```

The preparation step uses only subject and body, excludes sender/receiver/date
and URL metadata columns, and preserves each selected source-row ID for pairing.
The Gemini step is opt-in and requests non-operational descriptions, not
phishing emails. Review the defanged file for residual personal information and
obtain instructor approval before external processing. The results are an
exploratory text-description benchmark, not a realistic phishing rewrite test.

## Exploratory spam-labelled subset

`data/processed/Enron_paraphrased.csv` has 79 rows with `label=1`. After
removing duplicate subject/body pairs, 64 unique spam-labelled rows remain.
The same two-stage classifier predicted 44 as spam (68.8%), 20 as phishing,
and none as ham. Held-out original Enron spam in the project test split had
85.4% exact spam recall (1,591/1,863).

Run `python evaluate_enron_spam_labeled.py` to reproduce this comparison.
This input has no message-family IDs or rewrite-type labels, so it is unpaired;
the 16.6-point difference cannot be attributed to paraphrasing. Its provenance
and possible overlap with training messages are unknown. Treat it as
exploratory, not as the paired spam experiment. The script saves predictions
and summary rows to `data/processed/Enron_paraphrased_label1_predictions.csv`
and `data/processed/Enron_paraphrased_label1_summary.csv`. The findings
notebook includes charts for this exploratory comparison.

## Reproducing the paraphrase data

By default, `gemini_paraphrase.py` selects a deterministic sample of 200 Enron
rows with `label=0` (ham); spam rows are excluded from this default mode. It
writes the original plus four paraphrases while preserving the Enron source-row
ID. The explicit `defanged-spam` and `defanged-phishing` modes instead request
neutral descriptions of defanged messages. A dry run sends no email text. To
use any Gemini mode, the school must approve the specific data and provider;
set `GEMINI_API_KEY` and run the mode-specific command above.

```powershell
python gemini_paraphrase.py --send-to-model --confirm-approved-data
```

The default model is `gemini-3.5-flash-lite`; override `GEMINI_MODEL` only with
a currently supported model approved by the school. The script requires
Google's `google-genai` SDK and checkpoints complete records atomically.

## Next step for the phishing-focused question

The results establish that rewrites affected predictions and increased false
alarms in the tested legitimate-email cohort. They do not determine the size
or direction of the effect on phishing detection, nor which model remains
reliable after phishing messages are rewritten. A paired, held-out phishing
rewrite cohort and a comparably tuned evaluation of both model approaches
would extend the evidence directly to those parts of the research question.
Do not infer phishing outcomes from ham rewrites or defanged spam summaries.
