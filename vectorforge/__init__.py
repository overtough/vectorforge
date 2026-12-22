"""VectorForge: a vector search engine built from scratch.

Public API:
    VectorForge       - store + exact search + optional ANN index + save/load
    VectorStore       - raw vector storage
    BruteForceIndex   - exact nearest-neighbour search
    HnswIndex         - HNSW approximate nearest-neighbour index
    IvfFlatIndex      - IVF-Flat inverted-file ANN index (k-means from scratch)
    metrics           - cosine / dot / euclidean implemented in pure Python
"""

from .brute import BruteForceIndex
from .engine import VectorForge
from .hnsw import HnswIndex
from .ivf import IvfFlatIndex
from .store import DuplicateIDError, VectorStore

__all__ = [
    "BruteForceIndex",
    "DuplicateIDError",
    "HnswIndex",
    "IvfFlatIndex",
    "VectorForge",
    "VectorStore",
]

__version__ = "0.2.0"
