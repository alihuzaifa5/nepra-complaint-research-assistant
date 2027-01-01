"""Ask a question and get a report - the whole pipeline end to end.

Run:  python src/ask.py "When is disconnecting a customer's electricity wrongful?"
      python src/ask.py --stages "..."    also print what each stage produced

Stages: ingest (already done) -> retrieve -> extract -> report.
Verification (stage 3) arrives on day 4 and slots in between extract and report.
"""

import sys

import config
import extract
import report
import retriever

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_QUESTION = "When is disconnecting a customer's electricity wrongful?"


def answer(question, show_stages=False):
    chunks = retriever.load_chunks()
    e5 = retriever.E5Retriever(chunks).build()

    # Retrieve a wider pool than we display, so the extractor has more
    # sentences to choose from.
    hits = e5.search(question, k=config.CHUNKS_FOR_EXTRACTION)
    if show_stages:
        print(f"\n--- stage 1: retrieved {len(hits)} chunks ---")
        for hit in hits:
            chunk = hit["chunk"]
            print(f"  [{hit['score']:.3f}] {chunk['doc']} "
                  f"p.{chunk['page_start']}-{chunk['page_end']}")

    findings = extract.extract_findings(question, hits, e5)
    if show_stages:
        print(f"\n--- stage 2: kept {len(findings)} sentences ---")

    markdown = report.build_report(question, findings)
    path = report.save_report(question, markdown)
    return markdown, path


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    question = args[0] if args else DEFAULT_QUESTION
    show_stages = "--stages" in sys.argv

    print(f'Question: "{question}"')
    markdown, path = answer(question, show_stages=show_stages)

    print("\n" + "=" * 78)
    print(markdown)
    print("=" * 78)
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    main()
