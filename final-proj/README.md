# Efficient Hallucination Detection in Retrieval-Augmented Generation

DATASCI 507 final project. The project compares cheap lexical detectors with a compact NLI verifier
(`cross-encoder/nli-deberta-v3-small`) for flagging RAG answers that their evidence does not support.
It uses RAGTruth (`wandb/RAGTruth-processed`) and asks how detection quality and CPU latency change
with the number of evidence chunks the verifier sees (k = 1, 3, 5, all). It also asks **why** the
verifier flags an answer: did the retrieval step miss the supporting passage, or did the verifier
misread a passage it saw?

The report is in `report/report.pdf`, with LaTeX source in `report/report.tex` (IEEE conference template).

## Layout

```
src/
  common.py     paths, constants, sentence splitting and evidence chunking
  prepare.py    download RAGTruth, data-quality checks, source-grouped splits
  lexical.py    lexical features, TF-IDF retrieval, lexical + length-only logistic regressions
  nli.py        exhaustive (answer sentence x evidence chunk) NLI scoring, cached and resumable
  nli_concat.py variant: top-3 chunks concatenated into one premise
  evaluate.py   top-k aggregation, thresholds chosen on validation, test metrics, grouped bootstrap
  budget.py     recall when every detector flags the same 30% of test responses
  diagnose.py   retrieval miss / split evidence / misread analysis of flagged answers + worked examples
  latency.py    end-to-end per-response wall-clock latency on CPU
  figures.py    report figures
outputs/
  tables/       metrics.csv, bootstrap.json, diagnosis*.csv, latency.csv, data_checks.json, ...
  figures/      fig_tradeoff.pdf, fig_diagnosis.pdf
report/         report.tex, refs.bib, report.pdf (IEEEtran; compile with pdflatex + bibtex)
data/           cached NLI scores and features (responses.pkl is rebuilt by prepare.py)
```

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh          # about 1.5 h on a 20-thread CPU; no GPU needed
```

Each script can also be run on its own from `src/`, in the order listed in `run_all.sh`. The NLI
step caches its scores in `data/nli_scores.pkl` and resumes if it is interrupted. All random choices
use seed 507.

## Headline results (594 held-out test responses, 100 documents)

| Detector | ms/response (CPU) | AUPRC [95% CI] | Recall at 30% budget |
|---|---|---|---|
| Length only | 11 | 0.384 [0.29, 0.50] | 0.493 |
| Lexical (TF-IDF + LR) | 11 | **0.499** [0.39, 0.61] | 0.559 |
| NLI k=1 / 3 / 5 / all | 742 / 1878 / 3044 / 4139 | 0.357 / 0.329 / 0.350 / 0.377 | 0.485 / 0.463 / 0.485 / 0.493 |
| NLI concat top-3 | 1466 | 0.319 | 0.404 |
| Lexical + NLI (LR) | 5615 | **0.499** [0.39, 0.60] | **0.588** |

Of the NLI verifier's false positives, retrieval misses account for only 8% at k=1 and almost none at k≥3.
Most are misread claims (50–59%) or boilerplate non-claim sentences (24–29%).

## Design notes

* **Source-grouped splits.** RAGTruth has no explicit source id, so the MD5 hash of the evidence text
  is used. The six responses (one per generator) that share a document always land in the same split,
  and validation sources come only from the published training split.
* **Scope.** QA and summarization only. Truncated responses and incorrect refusals are excluded.
  NLI is run on 50 validation sources and 100 test sources (883 responses, about 57k sentence-chunk
  pairs). The lexical baseline is trained on the remaining 1,581 training sources.
* **No leakage.** Human span annotations are used only for labels and for the diagnosis, never as
  detector inputs. All thresholds are chosen on validation.
* **Grounding, not truth.** A claim that is true but absent from the evidence counts as unsupported,
  following the RAGTruth annotation guidelines.
