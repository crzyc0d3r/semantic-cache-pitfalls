"""semcache - a semantic response cache plus a harness that exposes its failure modes."""

from .cache import CacheStats, LookupResult, SemanticCache
from .embedders import HashingEmbedder, OpenAIEmbedder, SentenceTransformerEmbedder, make_embedder

__all__ = [
    "CacheStats",
    "HashingEmbedder",
    "LookupResult",
    "OpenAIEmbedder",
    "SemanticCache",
    "SentenceTransformerEmbedder",
    "make_embedder",
]
__version__ = "0.1.0"
