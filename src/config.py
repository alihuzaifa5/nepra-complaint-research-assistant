"""Shared settings for every stage of the pipeline.

Keeping paths and numbers in one file means no stage has to guess where
another stage put its output.
"""

from pathlib import Path

# --- Folders ---------------------------------------------------------------
# config.py lives in src/, so the project root is one level up.
ROOT = Path(__file__).resolve().parent.parent

PDF_DIR = ROOT / "data" / "pdfs"            # input: the NEPRA documents
PROCESSED_DIR = ROOT / "data" / "processed"  # output of stage 0
EVAL_DIR = ROOT / "eval"                     # test questions + results
REPORTS_DIR = ROOT / "reports"               # generated reports

CHUNKS_FILE = PROCESSED_DIR / "chunks.jsonl"
QUALITY_FILE = PROCESSED_DIR / "pdf_quality.csv"

# --- Chunking --------------------------------------------------------------
# Chunks are measured in words, not characters, because the retrieval model
# has a token limit (512 tokens, roughly 350-400 English words).
CHUNK_WORDS = 180      # target size of one chunk
CHUNK_OVERLAP = 40     # words repeated from the previous chunk, so a sentence
                       # sitting on a chunk boundary is not lost
MIN_CHUNK_WORDS = 25   # drop scraps shorter than this (page headers, etc.)

# --- Boilerplate removal ---------------------------------------------------
# Headers, footers and digital signature stamps repeat on page after page.
# Any short line appearing on at least this fraction of a document's pages is
# treated as boilerplate and dropped. 0.30 is deliberately cautious: real
# content almost never repeats on a third of the pages of a document.
BOILERPLATE_PAGE_FRACTION = 0.30
BOILERPLATE_MAX_CHARS = 120   # never drop a long line, however often it repeats

# Only run the detection on documents of at least this many pages. On a 3-page
# complaint decision "repeats on 30% of pages" means "appears twice", which is
# true of the case title and the SUBJECT: heading - real content. Short
# documents carry little boilerplate anyway, so skipping them costs almost
# nothing and removes the risk of deleting what we came for.
BOILERPLATE_MIN_PAGES = 10

# --- PDF quality thresholds -----------------------------------------------
# A page of a normal text PDF has hundreds of characters. A scanned page that
# has no text layer returns almost nothing, so a low average is the signal
# that we are looking at images rather than text.
MIN_CHARS_PER_PAGE = 200       # below this average -> warn
MAX_EMPTY_PAGE_RATIO = 0.30    # more than 30% blank pages -> warn

# --- Stage 1: retrieval -----------------------------------------------------
# multilingual-e5-small: 384-dimensional vectors, 512-token limit, ~470 MB.
# "multilingual" is deliberate - it leaves the door open for Roman Urdu
# questions later without swapping the model.
EMBED_MODEL = "intfloat/multilingual-e5-small"

# E5 was trained with these exact prefixes. Queries and passages must be
# labelled differently or retrieval quality drops.
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# Cached index files, so we embed the chunks once instead of on every run.
FAISS_FILE = PROCESSED_DIR / "chunks.faiss"
FAISS_IDS_FILE = PROCESSED_DIR / "chunks.faiss.ids.json"

TOP_K = 5             # how many chunks a search returns

# This project is developed on an i5 7th-gen laptop with no GPU, so everything
# runs on CPU. "cpu" is stated explicitly rather than left to auto-detection:
# it makes the hardware assumption visible, and guarantees the same behaviour
# on a marking machine that does happen to have a GPU.
DEVICE = "cpu"
EMBED_BATCH_SIZE = 8  # chunks embedded at a time. Small batches keep peak RAM
                      # low on a CPU-only machine; batch size affects speed and
                      # memory only, never the vectors that come out.

# --- Stage 2: extraction ----------------------------------------------------
# Retrieval returns whole chunks; extraction finds the sentences inside them
# that actually answer the question. Pulling more chunks than TOP_K gives the
# extractor a wider pool to pick sentences from without slowing anything down.
CHUNKS_FOR_EXTRACTION = 10
MAX_FINDINGS = 8          # sentences kept for the report
MIN_SENTENCE_WORDS = 8    # shorter fragments are headings or list markers
MAX_SENTENCE_WORDS = 90   # longer ones are usually two sentences badly split

# A sentence scoring below this against the question is not worth reporting.
# E5 similarity scores sit in a narrow band (~0.75-0.90 for this corpus), so
# this is a floor against obvious junk, not a confidence measure.
MIN_FINDING_SCORE = 0.78
