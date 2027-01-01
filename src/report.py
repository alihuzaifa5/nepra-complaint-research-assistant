"""Stage 4 - Report.

Turns a list of findings into a short report, grouped by document, with the
source sentence, document name and page under every point.

Nothing here is generated text: every line quoted is a sentence copied
verbatim from one of the PDFs. That is a deliberate choice, not a limitation -
the brief requires every point to show its supporting source sentence, and a
summarisation model would put words in NEPRA's mouth that NEPRA never wrote.
"""

import datetime
import re

import config

DISCLAIMER = ("This report is assembled automatically from NEPRA documents. "
              "It is information, not legal advice.")


def cite(finding):
    """The citation for one finding: document name and page.

    A chunk that spans two pages cannot say which of them a sentence sits on,
    so the range is shown honestly rather than guessing one page.
    """
    if finding["page_start"] == finding["page_end"]:
        return f"{finding['doc']}, p.{finding['page_start']}"
    return f"{finding['doc']}, pp.{finding['page_start']}-{finding['page_end']}"


def group_by_document(findings):
    """Group findings by document, keeping each group in score order.

    Documents are ordered by their best finding, so the most relevant source
    comes first rather than whichever happens to sort first alphabetically.
    """
    groups = {}
    for finding in findings:
        groups.setdefault(finding["doc"], []).append(finding)
    return dict(sorted(groups.items(), key=lambda kv: -kv[1][0]["score"]))


def build_report(question, findings):
    """Return the report as a Markdown string."""
    today = datetime.date.today().isoformat()
    lines = [
        f"# {question}",
        "",
        f"*Generated {today} from the NEPRA document collection.*",
        "",
        f"> {DISCLAIMER}",
        "",
    ]

    if not findings:
        lines += [
            "## No supported findings",
            "",
            "Nothing in the document collection scored above the relevance "
            f"floor of {config.MIN_FINDING_SCORE} for this question. The "
            "collection covers billing, complaints and connection procedure; "
            "questions outside that scope have no answer to find.",
            "",
        ]
        return "\n".join(lines)

    lines += [f"## Findings ({len(findings)})", ""]

    for doc, doc_findings in group_by_document(findings).items():
        lines += [f"### {doc}", ""]
        for finding in doc_findings:
            lines += [
                f"**{finding['rank']}.** {finding['sentence']}",
                "",
                f"> Source: {cite(finding)} · similarity {finding['score']:.3f} "
                f"· chunk `{finding['chunk_id']}`",
                "",
            ]

    lines += [
        "## How this was produced",
        "",
        f"- Retrieved the {config.CHUNKS_FOR_EXTRACTION} most relevant chunks "
        f"with `{config.EMBED_MODEL}` and FAISS.",
        "- Split those chunks into sentences and scored each sentence against "
        "the question with the same model.",
        f"- Kept the {len(findings)} highest-scoring sentences above a floor "
        f"of {config.MIN_FINDING_SCORE}.",
        "- Every sentence above is quoted verbatim from its source PDF.",
        "",
    ]
    return "\n".join(lines)


def save_report(question, markdown):
    """Write the report to reports/ and return the path."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Turn the question into a safe, short file name.
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:60]
    path = config.REPORTS_DIR / f"{slug or 'report'}.md"
    path.write_text(markdown, encoding="utf-8")
    return path
