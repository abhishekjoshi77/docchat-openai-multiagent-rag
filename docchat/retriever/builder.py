from __future__ import annotations

import math
from hashlib import sha256
from typing import List

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from .. import settings


class _OpenAIVectorRetriever:
    def __init__(self, docs: List[Document], embeddings: OpenAIEmbeddings, k: int):
        self.docs = docs
        self.embeddings = embeddings
        self.k = k
        self.doc_vectors = self.embeddings.embed_documents([d.page_content for d in docs])

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))
        if norm_a == 0.0 or norm_b == 0.0:
            return 0.0
        return dot / (norm_a * norm_b)

    def invoke(self, query: str) -> List[Document]:
        qv = self.embeddings.embed_query(query)
        scored = [
            (self._cosine(qv, dv), idx) for idx, dv in enumerate(self.doc_vectors)
        ]
        scored.sort(reverse=True, key=lambda x: x[0])
        return [self.docs[i] for _, i in scored[: self.k]]


class _HybridRetriever:
    def __init__(self, bm25: BM25Retriever, vector: _OpenAIVectorRetriever, weights: list[float]):
        self.bm25 = bm25
        self.vector = vector
        self.weights = weights

    def invoke(self, query: str) -> List[Document]:
        bm25_docs = self.bm25.invoke(query)
        vector_docs = self.vector.invoke(query)

        scores: dict[str, tuple[float, Document]] = {}
        for rank, doc in enumerate(bm25_docs):
            key = sha256(doc.page_content.encode("utf-8")).hexdigest()
            score = self.weights[0] * (1.0 / (rank + 1))
            prev = scores.get(key, (0.0, doc))[0]
            scores[key] = (prev + score, doc)

        for rank, doc in enumerate(vector_docs):
            key = sha256(doc.page_content.encode("utf-8")).hexdigest()
            score = self.weights[1] * (1.0 / (rank + 1))
            prev = scores.get(key, (0.0, doc))[0]
            scores[key] = (prev + score, doc)

        ranked = sorted(scores.values(), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in ranked[: settings.VECTOR_SEARCH_K]]


class RetrieverBuilder:
    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(model=settings.EMBEDDING_MODEL)

    def build_hybrid_retriever(self, docs):
        bm25 = BM25Retriever.from_documents(docs)
        bm25.k = settings.VECTOR_SEARCH_K

        vector_retriever = _OpenAIVectorRetriever(
            docs=docs, embeddings=self.embeddings, k=settings.VECTOR_SEARCH_K
        )

        return _HybridRetriever(
            bm25=bm25,
            vector=vector_retriever,
            weights=settings.HYBRID_RETRIEVER_WEIGHTS,
        )
