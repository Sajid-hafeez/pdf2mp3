"""Summarization utilities backed by Ollama models and embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
from ollama import Client


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return vectors / norms


@dataclass
class SummaryResult:
    """Structured response including key points."""

    summary: str
    key_points: List[str]


class OllamaSummarizer:
    """Generate summaries using Ollama embeddings to identify salient chunks."""

    def __init__(
        self,
        *,
        embedding_model: str = "nomic-embed-text",
        generation_model: str = "llama3.2",
        batch_size: int = 4,
        client: Client | None = None,
    ) -> None:
        self.client = client or Client()
        self.embedding_model = embedding_model
        self.generation_model = generation_model
        self.batch_size = batch_size

    def summarize_document(
        self,
        chunks: Sequence[str],
        *,
        top_k: int = 6,
    ) -> SummaryResult:
        if not chunks:
            raise ValueError("No text chunks provided for summarization")

        embeddings = self._embed_chunks(chunks)
        representative_chunks = self._select_representative_chunks(chunks, embeddings, top_k=top_k)
        context = "\n\n".join(representative_chunks)

        summary_prompt = (
            "You are an expert research communicator. Read the provided excerpts from a scientific paper. "
            "Write a concise summary that explains the core idea in simple language for a graduate student. "
            "Keep it under 180 words.\n\nText:\n" + context
        )
        summary_text = self._generate_text(summary_prompt)

        key_points_prompt = (
            "From the same excerpts, extract 3 to 5 bullet points describing the most important contributions and findings. "
            "Use plain English, one sentence per bullet.\n\nText:\n" + context
        )
        bullet_output = self._generate_text(key_points_prompt)
        key_points = self._parse_bullets(bullet_output)

        return SummaryResult(summary=summary_text.strip(), key_points=key_points)

    def _embed_chunks(self, chunks: Sequence[str]) -> np.ndarray:
        embeddings: List[List[float]] = []
        for chunk in chunks:
            response = self.client.embeddings(model=self.embedding_model, prompt=chunk)
            embedding_vector = response.get("embedding")
            if embedding_vector is None:
                raise RuntimeError("Embedding response did not include 'embedding'")
            embeddings.append(embedding_vector)
        return np.array(embeddings, dtype=np.float32)

    def _select_representative_chunks(
        self,
        chunks: Sequence[str],
        embeddings: np.ndarray,
        *,
        top_k: int,
    ) -> List[str]:
        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embeddings count does not match chunks")

        top_k = min(top_k, len(chunks))
        normalized_embeddings = _normalize_vectors(embeddings)
        centroid = normalized_embeddings.mean(axis=0, keepdims=True)
        centroid = _normalize_vectors(centroid)
        scores = (normalized_embeddings @ centroid.T).ravel()
        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [chunks[i] for i in top_indices]

    def _generate_text(self, prompt: str) -> str:
        response = self.client.generate(model=self.generation_model, prompt=prompt)
        output = response.get("response")
        if output is None:
            raise RuntimeError("Generation response did not include 'response'")
        return output

    @staticmethod
    def _parse_bullets(text: str) -> List[str]:
        candidates: List[str] = []
        for line in text.splitlines():
            stripped = line.strip().lstrip("-•* ")
            if stripped:
                candidates.append(stripped)
        if not candidates:
            candidates.append(text.strip())
        return candidates
