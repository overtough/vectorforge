"""VectorForge: a vector search engine built from scratch.

Public API:
    VectorForge       - store + exact search + HNSW index + save/load
    VectorStore       - raw vector storage
    BruteForceIndex   - exact nearest-neighbour search
    HnswIndex         - approximate nearest-neighbour index
    metrics           - cosine / dot / euclidean implemented in pure Python
"""

from .brute import BruteForceIndex
from .engine import VectorForge
from .hnsw import HnswIndex
from .store import DuplicateIDError, VectorStore

__all__ = [
    "BruteForceIndex",
    "DuplicateIDError",
    "HnswIndex",
    "VectorForge",
    "VectorStore",
]

__version__ = "0.1.0"
