"""Stage 2 - Extraction.

Retrieval hands back whole chunks of ~180 words. Most of that is context; only
a sentence or two actually answers the question. This stage splits the
retrieved chunks into sentences and keeps the ones closest in meaning to the
question, using the same E5 model that did the retrieving.

Every finding is a sentence copied verbatim from a PDF - nothing is rewritten.
"""

import re

import config

# Words that end in a full stop without ending a sentence. Without this list a
# splitter turns "No. 21 near Post Office" into two sentences.
ABBREVIATIONS = {
    "no", "nos", "mr", "mrs", "ms", "dr", "vs", "etc", "viz", "sr", "jr",
    "govt", "ltd", "pvt", "co", "art", "sec", "cl", "fig", "i.e", "e.g",
    "rs", "kv", "kw", "kwh", "m", "s", "w",
}


def _is_sentence_end(fragment):
    """Does this fragment really end a sentence, or just contain a full stop?"""
    words = fragment.split()
    if not words:
        return False

    last = words[-1].lower().rstrip(".,;:)")

    # "8.2.9" or "(iv)" - a numbering token, so the sentence continues.
    if re.fullmatch(r"[\d.]+|[ivxlc]+|[a-z]", last):
        return False
    if last in ABBREVIATIONS:
        return False
    return True


def split_sentences(text):
    """Split a chunk into sentences, carefully enough for legal prose.

    Splits on . ; ! ? followed by whitespace, then glues fragments back
    together when the break was a false alarm (an abbreviation or a clause
    number) or when the piece is too short to stand alone.
    """
    pieces = re.split(r"(?<=[.;!?])\s+", text)

    sentences = []
    buffer = ""
    for piece in pieces:
        buffer = f"{buffer} {piece}".strip() if buffer else piece.strip()

        # re.split cuts *after* the punctuation, so every piece except the last
        # ends in it. Requiring that here is what keeps half-sentences out: a
        # chunk ends wherever the 180-word window fell, so its tail is usually
        # cut mid-clause ("...fault/fire in the internal wiring of the").
        # Quoting half a sentence as evidence is worse than quoting nothing.
        ends_properly = buffer.rstrip().endswith((".", ";", "!", "?"))
        long_enough = len(buffer.split()) >= config.MIN_SENTENCE_WORDS

        if ends_properly and long_enough and _is_sentence_end(buffer):
            sentences.append(buffer)
            buffer = ""

    # Anything still in the buffer is that truncated tail - deliberately dropped.

    # Drop anything absurdly long - usually a table that has no full stops.
    return [s for s in sentences if len(s.split()) <= config.MAX_SENTENCE_WORDS]


def _normalise(sentence):
    """A key for spotting the same sentence twice.

    Chunks overlap by 40 words on purpose, so a sentence near a chunk boundary
    is genuinely present in two retrieved chunks. Comparing lowercased,
    punctuation-stripped text catches those without needing exact equality.
    """
    return re.sub(r"[^a-z0-9 ]", "", sentence.lower()).strip()


def extract_findings(question, hits, retriever, max_findings=None):
    """Pick the sentences from `hits` that best answer `question`.

    hits      - what a retriever's .search() returned (chunks with page info)
    retriever - the E5Retriever, reused so the model is loaded only once
    returns   - findings sorted best first, each carrying its own citation
    """
    max_findings = max_findings or config.MAX_FINDINGS

    # Collect candidate sentences, remembering which chunk each came from so
    # the citation survives.
    candidates = []
    seen = set()
    for hit in hits:
        chunk = hit["chunk"]
        for sentence in split_sentences(chunk["text"]):
            key = _normalise(sentence)
            if not key or key in seen:
                continue          # duplicate from an overlapping chunk
            seen.add(key)
            candidates.append({"sentence": sentence, "chunk": chunk})

    if not candidates:
        return []

    # Score every candidate against the question in one batch. Sentences are
    # passages and the question is a query, so the E5 prefixes differ - the
    # same asymmetry as in retrieval.
    sentence_vectors = retriever._embed(
        [c["sentence"] for c in candidates], config.PASSAGE_PREFIX
    )
    question_vector = retriever._embed([question], config.QUERY_PREFIX)

    # Both sides are unit length, so this dot product is cosine similarity.
    scores = sentence_vectors @ question_vector[0]

    findings = []
    for candidate, score in zip(candidates, scores):
        if score < config.MIN_FINDING_SCORE:
            continue
        chunk = candidate["chunk"]
        findings.append({
            "sentence": candidate["sentence"],
            "score": float(score),
            "doc": chunk["doc"],
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "chunk_id": chunk["chunk_id"],
        })

    findings.sort(key=lambda f: f["score"], reverse=True)
    for rank, finding in enumerate(findings[:max_findings], start=1):
        finding["rank"] = rank
    return findings[:max_findings]
