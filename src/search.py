"""Compare both retrievers on one question.

Run:  python src/search.py "When is disconnecting a customer's electricity wrongful?"
      python src/search.py                 (uses a default demo question)
      python src/search.py --rebuild "..."  (force the FAISS index to rebuild)
"""

import sys
import textwrap

import config
import retriever

# The PDFs contain stray glyphs (bullets, box characters) that Windows' default
# console encoding, cp1252, cannot print - it raises UnicodeEncodeError halfway
# through the results. Force UTF-8 output, and replace anything still unprintable
# rather than crashing.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_QUESTION = "When is disconnecting a customer's electricity wrongful?"

PREVIEW_CHARS = 300  # how much chunk text to show per hit


def format_hit(hit):
    """One retrieval result as a few readable lines."""
    chunk = hit["chunk"]

    # A chunk can span two pages, so show a range only when it really does.
    if chunk["page_start"] == chunk["page_end"]:
        pages = f"p.{chunk['page_start']}"
    else:
        pages = f"pp.{chunk['page_start']}-{chunk['page_end']}"

    preview = chunk["text"][:PREVIEW_CHARS].strip()
    if len(chunk["text"]) > PREVIEW_CHARS:
        preview += " ..."

    header = f"  {hit['rank']}. [{hit['score']:.3f}]  {chunk['doc']}  {pages}"
    body = textwrap.fill(preview, width=88,
                         initial_indent="     ", subsequent_indent="     ")
    return f"{header}\n{body}"


def show(title, hits):
    print(f"\n{title}")
    print("-" * len(title))
    if not hits:
        print("  (nothing found)")
    for hit in hits:
        print(format_hit(hit))


def main():
    args = [a for a in sys.argv[1:] if a != "--rebuild"]
    rebuild = "--rebuild" in sys.argv
    question = args[0] if args else DEFAULT_QUESTION

    print(f'Question: "{question}"\n')
    e5, tfidf = retriever.build_both(rebuild=rebuild)

    # Search once per method and reuse the results - embedding a query on CPU
    # is the slow part, so there is no reason to do it twice.
    e5_hits = e5.search(question)
    tfidf_hits = tfidf.search(question)

    show(f"{e5.name} - top {config.TOP_K}", e5_hits)
    show(f"{tfidf.name} (baseline) - top {config.TOP_K}", tfidf_hits)

    # Which chunks did both methods agree on? Overlap is a quick sanity check:
    # zero overlap usually means one of the two is misbehaving.
    e5_ids = {h["chunk"]["chunk_id"] for h in e5_hits}
    tfidf_ids = {h["chunk"]["chunk_id"] for h in tfidf_hits}
    shared = e5_ids & tfidf_ids
    print(f"\nBoth methods returned {len(shared)} of the same {config.TOP_K} chunks.")

    print("\nNote: this is information, not legal advice.")


if __name__ == "__main__":
    main()
