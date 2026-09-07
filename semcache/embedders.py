"""Pluggable text embedders for the semantic cache.

Three implementations share the same tiny interface (:class:`Embedder`):

* :class:`HashingEmbedder` - fully offline and deterministic. It hashes word
  and character n-grams with scikit-learn's ``HashingVectorizer``, applies
  sub-linear TF scaling (and, optionally, IDF weights fitted on a corpus) and
  L2-normalises the result so that a dot product is a cosine similarity.
* :class:`SentenceTransformerEmbedder` - optional dense embeddings from
  ``sentence-transformers`` (``all-MiniLM-L6-v2`` by default). Only usable if
  the package and the model weights are available.
* :class:`OpenAIEmbedder` - optional hosted embeddings (``text-embedding-3-small``
  by default). Requires the ``openai`` package and ``OPENAI_API_KEY``.

Every embedder counts how many times it was called (``calls``) so the cache
can report the embedding round trips that every lookup pays.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

# Words that carry little meaning for paraphrase detection. Deliberately small:
# negation words such as "not" / "no" / "without" are *kept* on purpose so that
# the guards (and, to a lesser extent, the embedder) can see them.
_STOPWORDS = frozenset(
    """
    a an the of to in on at for and or is are am was were be been being do does
    did have has had i you he she it we they me my your his her its our their
    this that these those what which who whom whose how why when where can could
    would should shall will may might must please tell give show explain let
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9$#%.'/+-]+")


class Embedder(Protocol):
    """Minimal embedder interface used by :class:`semcache.cache.SemanticCache`."""

    name: str
    calls: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return a ``(len(texts), dim)`` float32 array of L2-normalised vectors."""


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


def _preprocess(text: str, drop_stopwords: bool) -> str:
    tokens = _TOKEN_RE.findall(text.lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]
    return " ".join(tokens)


@dataclass
class HashingEmbedder:
    """Deterministic, dependency-light bag-of-n-grams embedder.

    The vector is the concatenation of a hashed *word* n-gram block and a hashed
    *character* n-gram block, each L2-normalised and weighted, so the cosine
    similarity is a weighted mix of "same words" and "same spelling". Character
    n-grams make the embedder forgiving of morphology and typos - which is
    exactly why ``safe`` and ``unsafe`` end up nearly identical. That is not a
    bug of this embedder alone: dense sentence encoders exhibit the same
    blind spots (see ``failure_modes.py``).

    Args:
        n_features: Size of each hashing space.
        word_ngrams: Word n-gram range for the word block.
        char_ngrams: Character n-gram range (``char_wb`` analyser).
        word_weight: Relative weight of the word block.
        char_weight: Relative weight of the character block.
        drop_stopwords: Remove a small stop-word list before hashing.
    """

    n_features: int = 2**12
    word_ngrams: tuple[int, int] = (1, 2)
    char_ngrams: tuple[int, int] = (3, 5)
    word_weight: float = 1.0
    char_weight: float = 1.0
    drop_stopwords: bool = True
    name: str = "hashing"
    calls: int = field(default=0, init=False)
    _idf: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        common = dict(n_features=self.n_features, alternate_sign=False, norm=None)
        self._word = HashingVectorizer(analyzer="word", ngram_range=self.word_ngrams, **common)
        self._char = HashingVectorizer(analyzer="char_wb", ngram_range=self.char_ngrams, **common)

    @property
    def dim(self) -> int:
        """Dimensionality of the produced vectors."""
        return 2 * self.n_features

    def fit_idf(self, corpus: Sequence[str]) -> "HashingEmbedder":
        """Optionally learn IDF weights from ``corpus`` (TF-IDF-style weighting).

        Without this call the embedder is pure sub-linear TF. IDF changes the
        vectors, so fit it *before* filling a cache.
        """
        counts = self._raw_counts([_preprocess(t, self.drop_stopwords) for t in corpus])
        df = np.asarray((counts > 0).sum(axis=0)).ravel()
        n_docs = max(len(corpus), 1)
        self._idf = (np.log((1.0 + n_docs) / (1.0 + df)) + 1.0).astype(np.float32)
        return self

    def _raw_counts(self, texts: Sequence[str]) -> np.ndarray:
        word = self._word.transform(texts).toarray().astype(np.float32)
        char = self._char.transform(texts).toarray().astype(np.float32)
        return np.hstack([word, char])

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` into unit-length vectors (one embedding call)."""
        self.calls += 1
        cleaned = [_preprocess(t, self.drop_stopwords) for t in texts]
        counts = self._raw_counts(cleaned)
        counts = np.log1p(counts)  # sub-linear TF
        if self._idf is not None:
            counts = counts * self._idf
        word_block = _l2_normalise(counts[:, : self.n_features]) * self.word_weight
        char_block = _l2_normalise(counts[:, self.n_features :]) * self.char_weight
        return _l2_normalise(np.hstack([word_block, char_block]))


class SentenceTransformerEmbedder:
    """Dense sentence embeddings via ``sentence-transformers`` (optional).

    Install with ``pip install sentence-transformers`` (pulls in PyTorch, which
    is large). The model is downloaded from the Hugging Face Hub on first use.
    """

    name = "sentence-transformer"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on optional package
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run `pip install sentence-transformers` to use this embedder."
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - optional
        self.calls += 1
        vectors = self._model.encode(list(texts), normalize_embeddings=True)
        return np.asarray(vectors, dtype=np.float32)


class OpenAIEmbedder:
    """Hosted embeddings from the OpenAI Embeddings API (optional).

    Reads ``OPENAI_API_KEY`` from the environment. Never hard-code keys.
    """

    name = "openai"

    def __init__(self, model: str = "text-embedding-3-small", api_key: str | None = None) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set; cannot use OpenAIEmbedder.")
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional package
            raise ImportError("Run `pip install openai` to use OpenAIEmbedder.") from exc
        self._client = OpenAI(api_key=key)
        self._model = model
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:  # pragma: no cover - needs network
        self.calls += 1
        response = self._client.embeddings.create(model=self._model, input=list(texts))
        vectors = np.asarray([item.embedding for item in response.data], dtype=np.float32)
        return _l2_normalise(vectors)


def make_embedder(kind: str) -> Embedder:
    """Factory used by the CLI: ``hashing`` (default), ``minilm`` or ``openai``."""
    kind = kind.lower()
    if kind == "hashing":
        return HashingEmbedder()
    if kind in {"minilm", "sentence-transformer", "st"}:
        return SentenceTransformerEmbedder()
    if kind == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"Unknown embedder '{kind}'. Choose from: hashing, minilm, openai.")
