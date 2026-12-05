# AI Paraphrasing and Email Classifier Robustness

## Research question

> How does AI-based paraphrasing affect the ability of machine learning models
> to detect phishing messages, and which modeling approach remains most
> reliable after messages are rewritten?

This remains the project's central question. The paired rewrite experiment
provides a complementary robustness test using legitimate Enron messages: it
measures prediction stability and the false-positive side of the detection
trade-off. It does not directly measure phishing recall after paraphrasing.

## Abstract

This project investigates how AI-based rewriting affects email-classifier
reliability, with a focus on phishing detection and the model approach that
best withstands rewritten messages. The original-message two-stage pipeline
reports 94.37% accuracy and 92.97% phishing recall. A paired stress test scored
200 legitimate Enron emails and four AI-generated rewrites per email. Its
false-positive rate rose from 10% on originals to 55% on light rewrites, 60%
on shortened rewrites, and 84% on heavy and formal rewrites. This provides
evidence that rewriting can destabilize classifications and increase false
alarms, an important counterpart to missed-phishing risk. The generation script
used at most the first 2,000 characters of each source message; 35 of the 200
originals exceeded that limit, so these results also reflect input truncation
and compression. The available paired rewrite cohort contains ham rather than
phishing, so the experiment does not estimate phishing recall after rewriting
or establish which model is most reliable on rewritten phishing. Separate
unpaired spam-label and defanged-summary analyses are exploratory and do not
isolate a paraphrasing effect. Together, the results motivate paired,
held-out phishing evaluation while showing that robustness assessment should
also account for false positives on legitimate mail.

## Data and preparation

The processed feature table contains 96,720 messages, with class proportions
of 50% ham, 45% spam, and 5% phishing. The notebook combines CEAS_08, Enron,
SpamAssasin, TREC_07, Nazario, and Nigerian_Fraud, and derives 33 candidate
features from message, subject, and sender characteristics. The six raw
sources produced 133,384 rows before cleaning; 1,066 were removed, followed by
sampling at the planned 50/45/5 class ratio and feature selection.

The rewrite input contains 1,000 rows: 200 originals and four rewrites per
original. The 200 label-0 Enron messages were selected deterministically with
`random_state=42`; all five versions share an `orig_id` and are evaluated as
paired message families. The generation script used `gemini-3.5-flash-lite`
at temperature 0.7. Its prompt requested light, substantial, concise, and
formal rewrites, asked that benign meaning be preserved, and prohibited adding
requests, links, personal information, or new actions. For each request, only
the first 2,000 characters of the combined subject and body were sent to the
model. The exact prompt is retained in `gemini_paraphrase.py`; the model
identifier and settings are documented, but the API response date and a
pinned provider-side model revision were not recorded.

## Models and baseline

The primary classifier is a two-stage pipeline: an outer Random Forest
distinguishes ham from abnormal messages, then an inner
HistGradientBoosting model distinguishes spam from phishing. The notebook also
compares it with a single three-class model. The pipeline uses an outer
threshold of 0.50 and an inner phishing threshold of 0.382.

On the saved 19,344-message test set, the two-stage pipeline reports:

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Ham | 0.9569 | 0.9489 | 0.9529 |
| Spam | 0.9442 | 0.9395 | 0.9418 |
| Phishing | 0.8233 | 0.9297 | 0.8732 |

Overall accuracy is 0.9437 and macro F1 is 0.9227. The preliminary
pipeline-versus-single-model comparison is not fully controlled: the single
model uses default settings and plain argmax, whereas the pipeline uses tuned
thresholds.

## Paired legitimate-email rewrite results

The evaluation reuses the feature functions in `FINAL.ipynb` and the saved
feature selections. Trained model artifacts were not available, so the models
were reconstructed from the notebook's recorded settings. Reconstructed
class-label predictions agree with the saved baseline test predictions for
99.61% of the 19,344 rows, but outer probabilities differ by up to 0.090.
Treat this as a reconstruction using the recorded settings, not exact inference
from the original serialized estimator. Of the 200 ham families, 127 occurred
in the original outer training split; those messages were excluded before
refitting the outer model for this evaluation. The inner model is trained only
on spam and phishing, so no ham families occur in its training split.

| Version | False positives | False-positive rate | Predicted spam | Predicted phishing | Changed from original |
|---|---:|---:|---:|---:|---:|
| Original | 20/200 | 10% | 20 | 0 | - |
| Light | 110/200 | 55% | 72 | 38 | 104 |
| Heavy | 168/200 | 84% | 115 | 53 | 162 |
| Shortened | 120/200 | 60% | 94 | 26 | 117 |
| Formal | 168/200 | 84% | 126 | 42 | 163 |

Paired family-bootstrap estimates for the false-positive-rate increase over
the original are:

| Rewrite | Change | 95% bootstrap interval |
|---|---:|---:|
| Light | +45 percentage points | +37.5 to +52.5 |
| Heavy | +74 percentage points | +67.0 to +80.5 |
| Shortened | +50 percentage points | +42.0 to +58.0 |
| Formal | +74 percentage points | +66.5 to +81.0 |

Intervals resample the 200 message families with 10,000 replicates and seed
42. They describe uncertainty within this sample, not generalization to other
corpora or to phishing.

The paraphrase file combines subject and body. For original messages, the
evaluation restores the raw Enron subject and body. For rewrites, it holds the
original subject feature fixed and passes the generated full text to the
notebook's body-feature function. The rewritten subject/body boundary is not
retained, so this is a documented approximation of the original preprocessing.

### Privacy-preserving error analysis

Among families classified as ham in the original version but flagged as spam
or phishing after rewriting, the average source and rewrite lengths were:

| Rewrite | New false positives | Predicted spam | Predicted phishing | Mean original words | Mean rewrite words |
|---|---:|---:|---:|---:|---:|
| Light | 95 | 61 | 34 | 360.4 | 80.1 |
| Shortened | 108 | 83 | 25 | 341.9 | 36.1 |
| Heavy | 154 | 103 | 51 | 302.4 | 79.1 |
| Formal | 155 | 114 | 41 | 307.3 | 78.9 |

The notebook also presents four anonymized case-level prediction flips using
only predicted labels and word counts; it does not reproduce email text,
message IDs, or personal details. These examples and averages show that many
false-positive cases also had much shorter generated text. They do not prove
that length caused the errors: changes in wording, lost context, and the
2,000-character input cap are entangled. In particular, 35 source messages
exceeded the prompt cap, so their rewrites were generated from a prefix while
the original evaluation used the full Enron body. This limits the claim to
classifier behavior on the produced text, not a clean causal estimate of
paraphrasing alone.

Results are saved in:

- `data/processed/Enron_ham_200_model_predictions.csv`
- `data/processed/Enron_ham_200_model_summary.csv`
- `data/processed/Enron_ham_200_paired_changes.csv`
- `HAM_PARAPHRASE_FINDINGS.ipynb` contains the executed charts and result tables.

Re-run the local evaluation with `python evaluate_ham_paraphrases.py`.

## Exploratory spam-labelled subset

The local `Enron_paraphrased.csv` file contains 233 rows: 154 with label 0 and
79 with label 1. Applying the project's duplicate-cleaning rule leaves 64
unique label-1 messages. Exact normalized subject/body matches to the raw
Enron file were not found, but the file has no original-message IDs or rewrite
types, so its provenance and relationship to the baseline training examples
cannot be confirmed.

The same reconstructed two-stage classifier produced:

| Evaluation set | Unique messages | Predicted spam | Predicted ham | Predicted phishing | Spam recall |
|---|---:|---:|---:|---:|---:|
| `Enron_paraphrased.csv`, label 1 | 64 | 44 | 0 | 20 | 68.8% |
| Held-out original Enron spam | 1,863 | 1,591 | 272 | 0 | 85.4% |

This is a descriptive, **unpaired** comparison. It suggests lower exact spam
classification on the label-1 subset, but does not show that paraphrasing
caused the difference. The 20 records predicted as phishing were still
classified as abnormal rather than ham; they are errors for the exact spam
class, not missed as legitimate. Do not present this as a paired spam rewrite
result.

Reproduce the subset scoring with `python evaluate_enron_spam_labeled.py`.
Outputs are `data/processed/Enron_paraphrased_label1_predictions.csv` and
`data/processed/Enron_paraphrased_label1_summary.csv`. The updated
`HAM_PARAPHRASE_FINDINGS.ipynb` includes charts for both the paired ham study
and this unpaired spam subset.

## Paired scores on defanged spam summaries

A deterministic sample of 200 label-1 records from `Enron.csv` was defanged
locally, then Gemini generated four neutral third-person descriptions per
source family. These are **not rewritten spam emails**. The evaluated source
baseline is defanged too; therefore, the comparison includes redaction,
summarization, and formatting changes, not just paraphrasing.

The reconstructed two-stage classifier scored:

| Version | Predicted spam | Predicted ham | Predicted phishing | Exact spam recall | Abnormal detection |
|---|---:|---:|---:|---:|---:|
| Defanged source | 123 | 28 | 49 | 61.5% | 86.0% |
| Light summary | 146 | 7 | 47 | 73.0% | 96.5% |
| Heavy summary | 145 | 1 | 54 | 72.5% | 99.5% |
| Shortened summary | 167 | 13 | 20 | 83.5% | 93.5% |
| Formal summary | 166 | 0 | 34 | 83.0% | 100.0% |

Across each summary style, 65–73 of the 200 family predictions changed from
the defanged-source prediction. Exact spam recall increased by 11.0–22.0
percentage points in this set. This is a descriptive result only: it does not
mean that AI paraphrasing improved spam detection, because the variants are
neutral descriptions rather than message paraphrases. A phishing prediction
counts as abnormal detection but not as exact spam-class recall.

The evaluation excluded 101 selected examples from each model's training
split. The reconstructed model's class labels agreed with saved baseline
predictions for 98.98% of test rows. Scoring holds the sanitized subject fixed
and uses each generated summary as the body; summaries themselves were
generated from combined subject/body text, so this is an approximation.

Run `python evaluate_defanged_spam_summaries.py` to reproduce the scores. It
writes `data/processed/Enron_spam_200_defanged_summary_predictions.csv`,
`data/processed/Enron_spam_200_defanged_summary_model_summary.csv`, and
`data/processed/Enron_spam_200_defanged_summary_paired_changes.csv`. The
executed findings notebook contains tables and charts. These results do not
answer the original phishing-paraphrase question.

## Interpretation

In this sample, AI rewrites were associated with more false alarms on
legitimate messages, especially for heavy and formal styles. This is relevant
to the research question because a detector must remain useful under rewriting
without treating ordinary messages as suspicious. A ham message classified as
phishing is a false positive, not a phishing detection success.

The original-message model comparison favored the single three-class model on
phishing recall (95.04% versus 92.97% for the two-stage pipeline), but the
comparison is not controlled: the single model uses default settings and
plain argmax while the pipeline uses tuned thresholds. The rewrite stress
test evaluated only the two-stage pipeline. Therefore, no reliable ranking of
modeling approaches after rewriting can be made from these results. Likewise,
the study does not estimate whether paraphrased phishing is more likely to be
missed. The direct phishing-side answer and post-rewrite model ranking remain
open questions, while the ham experiment provides concrete evidence about
prediction instability and false-positive costs.

## Limitations and remaining work

1. **No paired phishing rewrite cohort is included.** The central research
   question remains the project goal, but current rewrite results measure
   legitimate-message false positives rather than phishing recall.
2. **Rewrite inputs were capped at 2,000 characters.** Thirty-five source
   messages exceeded the cap, so their generated versions were based only on
   a prefix while originals were scored in full. This confounds paraphrasing
   with truncation and compression.
3. **The sample is narrow.** It contains 200 messages from Enron and may not
   represent other legitimate email corpora.
4. **Rewrite meaning was not independently verified.** The generation script
   checks output structure and uniqueness, not semantic equivalence.
5. **Subject/body structure is approximate for rewrites.** The source CSV
   combines them, so generated text is passed as body while the original
   subject feature is held constant.
6. **The spam-labelled subset is unpaired.** It has no family IDs or version
   labels, and its possible relation to model-training messages is unknown.
7. **Models were reconstructed.** Class-label agreement with saved baseline
   predictions is 99.61%, and outer probabilities differ by up to 0.090.
8. **The model comparison remains preliminary.** Tune and evaluate both
   approaches under comparable validation procedures before drawing a firm
   ranking under rewriting.
9. **Data provenance and environment are not fully pinned.** The local source
   CSV filenames and key evaluation settings are documented, but exact source
   release URLs/versions and a locked dependency file are not available.
10. **Defanged spam summaries are not email paraphrases.** Their classifier
   scores cannot establish the effect of AI paraphrasing on spam detection.

## Reproducibility

The main baseline uses local copies of `CEAS_08.csv`, `Enron.csv`,
`SpamAssasin.csv`, `TREC_07.csv`, `Nazario.csv`, and `Nigerian_Fraud.csv` from
`data/raw/`. The project maps the phishing-only corpora to phishing and the
other corpora's labels to ham/spam, then samples the cleaned data at 50/45/5.
The exact upstream release URLs and versions for these local copies were not
recorded and should be added from the dataset documentation before
submission.

The ham rewrite sample uses seed 42. The classifier uses an outer Random
Forest threshold of 0.50 and an inner HistGradientBoosting phishing threshold
of 0.382; the evaluation seed is also 42. The recorded local environment was
Python 3.12 with NumPy 1.26.4, pandas 2.1.2, scikit-learn 1.9.1, Matplotlib
3.8.1, and vaderSentiment 3.3.2. Gemini generation used `google-genai` 3.7.0
and `python-dotenv` 1.0.0. These are observed versions, not a locked
environment specification.

## Conclusion

The project finds that AI rewriting can materially change email-classifier
decisions: in the paired Enron ham sample, rewritten versions generated
substantially more false alarms than originals. This provides a useful
complement to the phishing-focused research question by showing that
robustness must account for both missed threats and false alarms on legitimate
mail. The results support treating rewrite-induced instability as a
meaningful reliability concern, while the generation length cap means the
measured changes cannot be attributed to paraphrasing alone.

On original messages, the single three-class model had higher phishing recall
than the two-stage pipeline in the preliminary comparison, but unequal tuning
prevents a firm winner from being named. The current evidence therefore
motivates a balanced conclusion: rewriting affected predictions and increased
false positives in the tested ham cohort, but this study does not establish
how much phishing detection changes or which approach remains most reliable
after phishing messages are rewritten. A paired, held-out phishing cohort and
a comparably tuned head-to-head rewrite evaluation would complete that
comparison.
