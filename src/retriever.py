"""Stage 1 - Retrieval.

Two ways to find the chunks that are most relevant to a question:

  TfidfRetriever  - word overlap, weighted so rare words count more (baseline)
  E5Retriever     - sentence embeddings + FAISS, matches meaning not words

Both expose the same .search(question, k) so search.py can compare them fairly.
"""

import json
import sys

import numpy as np

import config


# ---------------------------------------------------------------------------
# Loading the chunks
# ---------------------------------------------------------------------------

def load_chunks(path=config.CHUNKS_FILE):
    """Read chunks.jsonl and return a list of chunk dictionaries.

    The file holds one JSON object per line, each like:
        {"chunk_id": "CSM::0000", "doc": "CSM", "page_start": 1,
         "page_end": 1, "n_words": 180, "text": "A distribution company ..."}

    The list comes back in file order, and that is not a detail: E5Retriever
    adds the chunk vectors to FAISS in this order, so row N of the index is
    chunks[N]. Sorting or filtering this list would make every citation point
    at the wrong chunk, silently.
    """
    if not path.exists():
        sys.exit(f"{path} not found. Run: python src/ingest.py")

    chunks = []
    with open(path, encoding="utf-8") as handle:   # utf-8: the PDFs contain
        for line in handle:                        # characters cp1252 cannot read
            line = line.strip()
            if not line:
                continue                           # the final line is often blank
            chunks.append(json.loads(line))
    return chunks


# ---------------------------------------------------------------------------
# Baseline: TF-IDF
# ---------------------------------------------------------------------------

class TfidfRetriever:
    """Keyword search. Scores a chunk by how many rare words it shares with
    the question. No neural model, no GPU, builds in under a second."""

    name = "TF-IDF"

    def __init__(self, chunks):
        self.chunks = chunks
        self.matrix = None
        self.vectorizer = None

    def build(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",   # drop "the", "of", "and" - they match everything
            ngram_range=(1, 2),     # single words and two-word phrases
            min_df=2,               # ignore words appearing in only one chunk (typos, OCR junk)
            sublinear_tf=True,      # a word appearing 20x is not 20x more relevant
        )
        # fit_transform learns the vocabulary AND produces the chunk vectors.
        self.matrix = self.vectorizer.fit_transform(c["text"] for c in self.chunks)
        return self

    def search(self, question, k=config.TOP_K):
        from sklearn.metrics.pairwise import cosine_similarity

        # transform (not fit_transform): reuse the vocabulary learned from the chunks.
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix)[0]
        return self._top_k(scores, k)

    def _top_k(self, scores, k):
        # argsort gives ascending order, so take the last k and flip them.
        best = np.argsort(scores)[::-1][:k]
        return [
            {"rank": rank, "score": float(scores[i]), "chunk": self.chunks[i]}
            for rank, i in enumerate(best, start=1)
        ]


# ---------------------------------------------------------------------------
# Main retriever: E5 embeddings + FAISS
# ---------------------------------------------------------------------------

class E5Retriever:
    """Semantic search. Each chunk becomes a 384-number vector; the question
    becomes one too; FAISS finds the chunk vectors pointing the same way."""

    name = "E5 + FAISS"

    def __init__(self, chunks):
        self.chunks = chunks
        self.model = None
        self.index = None

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            print(f"  loading {config.EMBED_MODEL} on {config.DEVICE}"
                  f" (~470 MB, downloaded once then cached by huggingface)")
            self.model = SentenceTransformer(config.EMBED_MODEL,
                                             device=config.DEVICE)
        return self.model

    def _embed(self, texts, prefix):
        """Embed texts with the E5 prefix, and normalise to unit length.

        Normalising is what lets us use FAISS inner product as cosine
        similarity: for unit vectors the two are the same thing.
        """
        model = self._load_model()
        prefixed = [prefix + text for text in texts]
        vectors = model.encode(
            prefixed,
            batch_size=config.EMBED_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=len(prefixed) > 50,
        )
        return np.asarray(vectors, dtype="float32")

    def build(self, rebuild=False):
        """Build the FAISS index, reusing the cached one when it is still valid."""
        import faiss

        current_ids = [c["chunk_id"] for c in self.chunks]

        if not rebuild and config.FAISS_FILE.exists() and config.FAISS_IDS_FILE.exists():
            cached_ids = json.loads(config.FAISS_IDS_FILE.read_text(encoding="utf-8"))
            if cached_ids == current_ids:
                self.index = faiss.read_index(str(config.FAISS_FILE))
                print(f"  loaded cached index ({self.index.ntotal} vectors)")
                return self
            print("  chunks changed since the index was built - rebuilding")

        vectors = self._embed([c["text"] for c in self.chunks], config.PASSAGE_PREFIX)

        # IndexFlatIP = exact inner-product search over every vector.
        # "Flat" means no approximation: at 285 chunks it is instant, and an
        # exact baseline is one less thing to defend in the viva.
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

        faiss.write_index(self.index, str(config.FAISS_FILE))
        config.FAISS_IDS_FILE.write_text(json.dumps(current_ids), encoding="utf-8")
        print(f"  built and cached index ({self.index.ntotal} vectors, "
              f"{vectors.shape[1]} dimensions)")
        return self

    def search(self, question, k=config.TOP_K):
        query_vector = self._embed([question], config.QUERY_PREFIX)
        scores, indices = self.index.search(query_vector, k)
        return [
            {"rank": rank, "score": float(score), "chunk": self.chunks[i]}
            for rank, (score, i) in enumerate(zip(scores[0], indices[0]), start=1)
        ]


# ---------------------------------------------------------------------------
# Helper used by search.py and by later stages
# ---------------------------------------------------------------------------

def build_both(chunks=None, rebuild=False):
    """Return (e5_retriever, tfidf_retriever), both ready to search."""
    if chunks is None:
        chunks = load_chunks()
    if not chunks:
        sys.exit("No chunks found. Run: python src/ingest.py")
    print(f"{len(chunks)} chunks loaded")
    return E5Retriever(chunks).build(rebuild=rebuild), TfidfRetriever(chunks).build()
