"""Local-only embedding model for MLEvolve Global Memory (zero remote API code)."""

from __future__ import annotations

import hashlib
import logging
import os
from typing import List, Optional

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

import numpy as np

logger = logging.getLogger("MLEvolve")


class _HashEmbeddingFallback:
    """Deterministic zero-dependency local hashing embedder if SentenceTransformer is unavailable."""

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def encode(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        del show_progress_bar
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in (text or "").lower().split():
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
                idx = h % self.dimension
                sign = 1.0 if ((h >> 1) & 1) == 0 else -1.0
                out[i, idx] += sign
            norm = float(np.linalg.norm(out[i]))
            if norm > 0:
                out[i] /= norm
        return out


class EmbeddingModel:
    """Strictly local embedding model (SentenceTransformer with local hash fallback)."""

    def __init__(
        self,
        model_type: str = "local",
        model_name: str = "BAAI/bge-base-en-v1.5",
        dimension: Optional[int] = None,
        device: Optional[str] = None,
        **kwargs,
    ):
        del kwargs
        if model_type != "local":
            raise ValueError(f"Only local embedding models are allowed; got model_type={model_type!r}")
        self.model_type = "local"
        self.model_name = model_name
        self.device = device or "cpu"

        try:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(model_name, device=self.device)
            self.dimension = int(self.model.get_sentence_embedding_dimension())
            self._fallback = False
        except Exception as exc:
            logger.warning(
                "Local SentenceTransformer(%s) unavailable (%s); using deterministic local hash embedder.",
                model_name,
                exc,
            )
            self.model = _HashEmbeddingFallback(dimension=dimension or 384)
            self.dimension = self.model.dimension
            self._fallback = True

    def encode(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        embeddings = self.model.encode(texts, show_progress_bar=show_progress_bar)
        return np.asarray(embeddings, dtype=np.float32)
