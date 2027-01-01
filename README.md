# Electricity Complaint Research Assistant

Ask a question in plain English about Pakistan's electricity rules and get a
short report in which **every point cites the exact sentence, document and page
it came from**.

**This produces information, not legal advice.**

## About

Pakistan's electricity consumers are governed by NEPRA's Consumer Service
Manual and a body of published complaint decisions. The rules that matter -
when supply may be disconnected, what notice is required, what happens while a
billing dispute is pending - are scattered across a 100-page manual and dozens
of individual case decisions. Finding the clause that applies to a given
situation means knowing where to look.

This project is a research assistant for that problem. It searches a fixed
collection of NEPRA documents, pulls out the sentences that answer the
question, checks each one against its source, and returns a report with the
evidence attached. Nothing is paraphrased and nothing is generated: if a claim
appears in the report, it exists verbatim in a PDF, and the citation tells you
where to verify it.

### How it works

Five stages, each inspectable on its own:

1. **Ingest** - PDFs are parsed with PyMuPDF into overlapping ~180-word chunks.
   Every chunk keeps the document name and page it came from, because that
   citation is the whole point. Preprocessing detects scanned PDFs with no text
   layer, and strips repeated headers, footers and digital signature stamps
   that would otherwise pollute half the corpus.
2. **Retrieve** - the question and every chunk are embedded with
   `intfloat/multilingual-e5-small` and compared with FAISS, so the system
   matches *meaning* rather than keywords: a question about a "power cut"
   reaches a clause about "disconnection of supply". A TF-IDF keyword baseline
   runs alongside it for comparison.
3. **Extract** - retrieved chunks are split into sentences and scored
   individually, narrowing the answer from the right page to the right line.
4. **Verify** - each candidate finding is checked against its own source
   passage with a natural-language-inference model and labelled *supported*,
   *contradicted* or *not enough evidence*. This catches the failure mode
   embeddings cannot: similarity treats "shall be disconnected" and "shall
   **not** be disconnected" as nearly identical, because they are about the
   same thing. Entailment does not.
5. **Report** - surviving findings are grouped by source document and written
   out with their evidence.

A Streamlit interface exposes the output of every stage, so the reasoning is
auditable rather than a black box.

### Design constraints

Free and open-source tools throughout, no paid APIs, and no web access at query
time - the document collection is fixed and downloaded in advance. Everything
runs on CPU on an ordinary laptop. The models are deliberately small: the point
is a pipeline whose behaviour can be explained and defended, not the largest
model that fits.

### Scope

The output is information, not legal advice. It reports what NEPRA's documents
say; it does not interpret them, weigh them, or apply them to a particular
dispute.

This is a university NLP course project.

## Status
- [x] Day 1 - project structure, dependencies, ingest (stage 0)
- [x] Day 2 - retriever + TF-IDF baseline (stage 1)
- [x] Day 3 - extractor + report writer (stages 2 and 4)
- [ ] Day 4 - verifier (stage 3)
- [ ] Day 5 - Streamlit interface
- [ ] Day 6 - evaluation: 20 questions, results table, 3+ failure cases
- [ ] Day 7 - written report, demo rehearsal, viva prep

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
python -m pip install -r requirements.txt
```

Day 1 only needs PyMuPDF; the rest of `requirements.txt` is for later stages.

## Run stage 0 (ingest)

1. Put the NEPRA PDFs in `data/pdfs/` (see `data/SOURCES.md`).
2. Run:

```bash
python src/ingest.py
```

Outputs:
- `data/processed/chunks.jsonl` - one JSON object per chunk:
  `chunk_id`, `doc`, `page_start`, `page_end`, `n_words`, `text`
- `data/processed/pdf_quality.csv` - per-PDF text-quality check; any PDF flagged
  `looks_scanned=True` has no usable text layer and must be replaced or OCR'd.

Chunk size and the quality thresholds live in `src/config.py`.

## Run stage 1 (retrieval)

```bash
python src/search.py "When is disconnecting a customer's electricity wrongful?"
```

Prints the top 5 chunks from each method - E5+FAISS and the TF-IDF baseline -
with document name, page and similarity score. The first run downloads the
embedding model (~470 MB) and builds the FAISS index; later runs reuse the
cached index in `data/processed/chunks.faiss`. Pass `--rebuild` to force a
fresh index after re-running ingest.

## Run the whole pipeline

```bash
python src/ask.py "When is disconnecting a customer's electricity wrongful?"
python src/ask.py --stages "..."     # also show what each stage produced
```

Retrieves chunks, extracts the best sentences, writes a Markdown report to
`reports/` with document and page under every point.

## Layout

```
data/pdfs/        the fixed document collection (not committed)
data/processed/   chunks + quality report produced by stage 0
src/config.py     paths and tuning numbers, shared by all stages
src/ingest.py     stage 0: PDF -> cleaned, page-tagged chunks
src/retriever.py  stage 1: E5+FAISS retriever and TF-IDF baseline
src/search.py     CLI that compares both retrievers on one question
src/extract.py    stage 2: retrieved chunks -> key finding sentences
src/report.py     stage 4: findings -> grouped Markdown report with citations
src/ask.py        runs the whole pipeline end to end
eval/             test questions and results (day 6)
reports/          generated reports
```

## Licence

MIT - see [LICENSE](LICENSE).

## AI tools used
Claude Code (Anthropic) was used to help write and explain the code. Every
design choice is documented in `src/config.py` comments and the written report.
