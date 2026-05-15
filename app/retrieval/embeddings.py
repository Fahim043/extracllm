from functools import lru_cache
from typing import List
import hashlib
import math
import re

from app.config import EMBEDDING_BACKEND, EMBEDDING_MODEL

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover
    SentenceTransformer = None


HASH_EMBEDDING_SIZE = 384


def tokenize(text: str) -> List[str]:
    return re.findall(r"[\w\u0980-\u09FF]+", text.lower())


def hash_embedding(text: str, size: int = HASH_EMBEDDING_SIZE) -> List[float]:
    vector = [0.0] * size
    tokens = tokenize(text)

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % size
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


class HashEmbeddingModel:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return [hash_embedding(text) for text in texts]


@lru_cache(maxsize=1)
def get_embedding_model():
    if EMBEDDING_BACKEND == "hash" or SentenceTransformer is None:
        return HashEmbeddingModel()

    try:
        return SentenceTransformer(EMBEDDING_MODEL)
    except Exception:
        return HashEmbeddingModel()


def embed_passages(texts: List[str]) -> List[List[float]]:
    model = get_embedding_model()
    prefixed = [f"passage: {text}" for text in texts]
    vectors = model.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist() if hasattr(vectors, "tolist") else vectors


def embed_query(query: str) -> List[float]:
    model = get_embedding_model()
    vector = model.encode(
        [f"query: {query}"],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    return vector.tolist() if hasattr(vector, "tolist") else vector
