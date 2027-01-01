"""Stage 0 - Ingest.

Turns every PDF in data/pdfs/ into a list of text chunks, where each chunk
remembers which document and which page it came from. That page number is what
lets the final report cite its evidence.

Run:  python src/ingest.py
Out:  data/processed/chunks.jsonl   (one JSON object per line, one per chunk)
      data/processed/pdf_quality.csv (text-quality check for each PDF)
"""

import csv
import json
import re
import sys
from collections import Counter

import config

try:
    import fitz  # PyMuPDF
except ImportError:
    sys.exit("PyMuPDF is not installed. Run: python -m pip install -r requirements.txt")


# ---------------------------------------------------------------------------
# 1. Reading text out of a PDF
# ---------------------------------------------------------------------------

# Glyphs PyMuPDF emits where it cannot map a character: the replacement
# character (often a curly quote in the original) and various box/bullet marks.
# Left in, they become meaningless tokens for the retriever.
# U+00AD is a soft hyphen: invisible, but it splits a word in two for the
# tokeniser. Curly quotes, em dashes and section signs are deliberately kept -
# they are real punctuation, not artefacts.
JUNK_CHARS = dict.fromkeys(
    map(ord, "\ufffd\u25a0\u25a1\u25cf\u25cb\u2022\u2666\u00ad\uf0b7\uf020"), None
)


def find_boilerplate(raw_pages):
    """Return the set of lines that repeat across many pages of one document.

    Headers, footers and digital signature stamps appear on page after page,
    so counting how many *pages* a line shows up on separates them from real
    content. Counting pages rather than occurrences matters: the CSM stamp is
    printed several times on a single page, and that should still count once.
    """
    # Too few pages to tell boilerplate from content - see BOILERPLATE_MIN_PAGES.
    if len(raw_pages) < config.BOILERPLATE_MIN_PAGES:
        return set()

    pages_containing = Counter()
    for _, text in raw_pages:
        lines_on_this_page = {line.strip() for line in text.split("\n") if line.strip()}
        pages_containing.update(lines_on_this_page)

    threshold = max(2, int(len(raw_pages) * config.BOILERPLATE_PAGE_FRACTION))
    return {
        line for line, page_count in pages_containing.items()
        if page_count >= threshold and len(line) <= config.BOILERPLATE_MAX_CHARS
    }


def clean_text(text, boilerplate=frozenset()):
    """Tidy up the raw text so chunks read like sentences."""
    # Join words split across a line break:  "disconnec-\ntion" -> "disconnection"
    text = re.sub(r"-\n(\w)", r"\1", text)

    # Drop unmappable glyphs and box/bullet marks.
    text = text.translate(JUNK_CHARS)

    keep = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        # Lines that are only a page number or a bare separator.
        if re.fullmatch(r"[-_=|.\s]*\d{0,4}[-_=|.\s]*", stripped):
            continue
        # Repeated headers, footers and signature stamps.
        if stripped in boilerplate:
            continue
        keep.append(stripped)
    text = " ".join(keep)

    # Collapse runs of whitespace into single spaces.
    return re.sub(r"\s+", " ", text).strip()


def extract_pages(pdf_path):
    """Return a list of (page_number, cleaned_text). Page numbers start at 1,
    so they match what a human sees in a PDF reader.

    Cleaning happens here, once, so the later steps all share the same text.
    """
    with fitz.open(pdf_path) as doc:
        raw_pages = [(i + 1, page.get_text("text")) for i, page in enumerate(doc)]

    # Boilerplate can only be spotted by comparing pages, so it is found first
    # and then handed to clean_text for every page of this document.
    boilerplate = find_boilerplate(raw_pages)
    pages = [(number, clean_text(text, boilerplate)) for number, text in raw_pages]
    return pages, boilerplate


# ---------------------------------------------------------------------------
# 2. Quality check - is this a real text PDF or a scan?
# ---------------------------------------------------------------------------

def assess_quality(pages):
    """Work out whether a PDF has a usable text layer.

    A scanned PDF with no OCR gives back almost no characters, so a low
    average character count per page is the giveaway.
    """
    char_counts = [len(text) for _, text in pages]
    page_count = len(char_counts) or 1
    empty_pages = sum(1 for count in char_counts if count < 20)

    avg_chars = sum(char_counts) / page_count
    empty_ratio = empty_pages / page_count

    problems = []
    if avg_chars < config.MIN_CHARS_PER_PAGE:
        problems.append(f"only {avg_chars:.0f} chars/page on average")
    if empty_ratio > config.MAX_EMPTY_PAGE_RATIO:
        problems.append(f"{empty_ratio:.0%} of pages have almost no text")

    return {
        "pages": len(char_counts),
        "avg_chars_per_page": round(avg_chars, 1),
        "empty_pages": empty_pages,
        "looks_scanned": bool(problems),
        "problems": "; ".join(problems),
    }


# ---------------------------------------------------------------------------
# 3. Chunking
# ---------------------------------------------------------------------------

def chunk_document(pages, doc_name):
    """Split one document into overlapping word-count chunks.

    Trick: instead of chunking each page separately (which would cut every
    page boundary in half), we build one long list where every word carries
    its own page number. A chunk then knows the page it starts and ends on.
    """
    words = []  # list of (word, page_number)
    for page_number, text in pages:
        for word in text.split():
            words.append((word, page_number))

    chunks = []
    step = config.CHUNK_WORDS - config.CHUNK_OVERLAP  # how far the window moves
    start = 0
    while start < len(words):
        window = words[start:start + config.CHUNK_WORDS]
        if len(window) >= config.MIN_CHUNK_WORDS:
            chunks.append({
                "chunk_id": f"{doc_name}::{len(chunks):04d}",
                "doc": doc_name,
                "page_start": window[0][1],
                "page_end": window[-1][1],
                "n_words": len(window),
                "text": " ".join(word for word, _ in window),
            })
        if start + config.CHUNK_WORDS >= len(words):
            break  # that window reached the end of the document
        start += step
    return chunks


# ---------------------------------------------------------------------------
# 4. Driver
# ---------------------------------------------------------------------------

def main():
    pdf_dir = config.PDF_DIR
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_paths:
        sys.exit(f"No PDFs found in {pdf_dir}. Put the NEPRA documents there first.")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    quality_rows = []

    for pdf_path in pdf_paths:
        doc_name = pdf_path.stem
        pages, boilerplate = extract_pages(pdf_path)

        quality = assess_quality(pages)
        quality["boilerplate_lines_removed"] = len(boilerplate)
        quality["doc"] = doc_name
        quality_rows.append(quality)

        if quality["looks_scanned"]:
            print(f"  WARNING  {doc_name}: {quality['problems']}")
            print("           -> probably a scan. Replace it with a text PDF, or OCR it.")

        chunks = chunk_document(pages, doc_name)
        all_chunks.extend(chunks)
        print(f"  {doc_name}: {quality['pages']} pages -> {len(chunks)} chunks"
              f"  ({len(boilerplate)} boilerplate lines removed)")

    # Write the chunks, one JSON object per line (easy to stream and to inspect).
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as handle:
        for chunk in all_chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    # Write the quality table so it can go straight into the written report.
    columns = ["doc", "pages", "avg_chars_per_page", "empty_pages",
               "boilerplate_lines_removed", "looks_scanned", "problems"]
    with open(config.QUALITY_FILE, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(quality_rows)

    print(f"\n{len(all_chunks)} chunks from {len(pdf_paths)} documents")
    print(f"chunks  -> {config.CHUNKS_FILE}")
    print(f"quality -> {config.QUALITY_FILE}")


if __name__ == "__main__":
    main()
