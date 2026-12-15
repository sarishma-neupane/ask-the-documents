"""Embedding search over the chunks (bge-m3 + numpy)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from app.chunking import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float  # cosine similarity


class Retriever:
    # We only have about 100 chunks, so we keep them all in a numpy array
    # and compare the question with every one. No vector database needed.

    def __init__(self, chunks: list[Chunk], model_name: str):
        self.chunks = chunks
        self.model = SentenceTransformer(model_name, device="cpu")
        texts = [chunk.embed_text for chunk in chunks]
        self.chunk_vectors = self.embed(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        # The vectors are normalized, so a simple dot product
        # gives us the cosine similarity.
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def search(self, question: str, k: int = 8) -> list[Hit]:
        question_vector = self.embed([question])[0]
        scores = self.chunk_vectors @ question_vector

        # Sort from highest score to lowest and keep the top k.
        best = np.argsort(-scores)[:k]

        return [Hit(self.chunks[i], float(scores[i])) for i in best]
