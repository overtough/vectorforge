"""VectorForge: a vector search engine built from scratch.

Public API:
    VectorForge       - store + exact search + optional ANN index + save/load
    VectorStore       - raw vector storage
    BruteForceIndex   - exact nearest-neighbour search
    HnswIndex         - HNSW approximate nearest-neighbour index
    IvfFlatIndex      - IVF-Flat inverted-file ANN index (k-means from scratch)
    IvfPqIndex        - IVF-PQ index (coarse IVF + residual Product Quantization)
    LshIndex          - random-hyperplane SimHash LSH index (from scratch)
    ScalarQuantizer   - per-dimension affine scalar quantizer (4-bit packed or 8-bit)
    SqIndex           - flat scalar-quantization index (asymmetric ADC scoring)
    ProductQuantizer  - from-scratch Product Quantization codec
    metrics           - cosine / dot / euclidean implemented in pure Python
"""

from .brute import BruteForceIndex
from .engine import VectorForge
from .hnsw import HnswIndex
from .ivf import IvfFlatIndex
from .ivfpq import IvfPqIndex
from .lsh import LshIndex
from .pq import ProductQuantizer
from .sq import ScalarQuantizer, SqIndex
from .store import DuplicateIDError, VectorStore

__all__ = [
    "BruteForceIndex",
    "DuplicateIDError",
    "HnswIndex",
    "IvfFlatIndex",
    "IvfPqIndex",
    "LshIndex",
    "ProductQuantizer",
    "ScalarQuantizer",
    "SqIndex",
    "VectorForge",
    "VectorStore",
]

__version__ = "0.3.0"
