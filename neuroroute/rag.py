"""Hybrid TF-IDF + BM25 Retrieval-Augmented Generation (RAG) engine."""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


DEFAULT_KB_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge_base.json"

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "by", "as", "at", "from", "that", "this", "it", "how", "what",
    "when", "where", "which", "who", "why", "can", "does", "do", "should", "would",
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9\.\-_]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]


class HybridRAGRetriever:
    """In-memory hybrid BM25 + TF-IDF cosine retriever with runtime document ingestion."""

    def __init__(self, kb_path: Optional[Path] = None) -> None:
        self.kb_path = Path(kb_path) if kb_path else DEFAULT_KB_PATH
        self.documents: List[Dict[str, Any]] = []
        self._doc_tokens: List[List[str]] = []
        self._vocab: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self._tfidf_matrix: Optional[np.ndarray] = None
        self._avg_doc_len: float = 1.0
        self.load_knowledge_base()

    def load_knowledge_base(self) -> None:
        if self.kb_path.exists():
            with open(self.kb_path, "r", encoding="utf-8") as f:
                self.documents = json.load(f)
        else:
            self.documents = []
        self._rebuild_index()

    def add_document(
        self,
        title: str,
        content: str,
        domain: str = "custom",
        keywords: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Add a custom document to the live RAG index."""
        doc = {
            "id": f"kb-custom-{len(self.documents) + 1:02d}",
            "domain": domain,
            "title": title.strip(),
            "content": content.strip(),
            "keywords": keywords or [],
        }
        self.documents.append(doc)
        self._rebuild_index()
        return doc

    def _rebuild_index(self) -> None:
        if not self.documents:
            self._doc_tokens = []
            self._vocab = {}
            self._idf = {}
            self._tfidf_matrix = None
            self._avg_doc_len = 1.0
            return

        self._doc_tokens = []
        df: Counter = Counter()
        for doc in self.documents:
            joined = " ".join(
                [
                    doc.get("title", ""),
                    doc.get("domain", ""),
                    " ".join(doc.get("keywords", [])),
                    doc.get("content", ""),
                ]
            )
            toks = _tokenize(joined)
            self._doc_tokens.append(toks)
            for term in set(toks):
                df[term] += 1

        n_docs = len(self.documents)
        self._avg_doc_len = max(1.0, sum(len(t) for t in self._doc_tokens) / n_docs)
        self._vocab = {term: idx for idx, term in enumerate(sorted(df.keys()))}
        self._idf = {
            term: math.log((n_docs + 1.0) / (freq + 0.5)) + 1.0
            for term, freq in df.items()
        }

        mat = np.zeros((n_docs, len(self._vocab)), dtype=np.float32)
        for doc_idx, toks in enumerate(self._doc_tokens):
            counts = Counter(toks)
            doc_len = max(1, len(toks))
            for term, cnt in counts.items():
                col = self._vocab[term]
                tf = cnt / doc_len
                mat[doc_idx, col] = tf * self._idf[term]
            norm = np.linalg.norm(mat[doc_idx])
            if norm > 0:
                mat[doc_idx] /= norm
        self._tfidf_matrix = mat

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.08) -> List[Dict[str, Any]]:
        """Retrieve top-k passages scored by hybrid TF-IDF cosine + BM25."""
        if not self.documents or self._tfidf_matrix is None:
            return []

        q_tokens = _tokenize(query)
        if not q_tokens:
            return []

        # 1. TF-IDF cosine vector
        q_vec = np.zeros(len(self._vocab), dtype=np.float32)
        q_counts = Counter(q_tokens)
        for term, cnt in q_counts.items():
            if term in self._vocab:
                q_vec[self._vocab[term]] = (cnt / len(q_tokens)) * self._idf[term]
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec /= q_norm
        cosine_scores = self._tfidf_matrix @ q_vec

        # 2. BM25 lexical relevance
        k1 = 1.5
        b = 0.75
        bm25_scores = np.zeros(len(self.documents), dtype=np.float32)
        for idx, doc_toks in enumerate(self._doc_tokens):
            counts = Counter(doc_toks)
            dl = len(doc_toks)
            score = 0.0
            for term in q_tokens:
                if term not in counts:
                    continue
                f = counts[term]
                idf = self._idf.get(term, 0.0)
                denom = f + k1 * (1.0 - b + b * (dl / self._avg_doc_len))
                score += idf * ((f * (k1 + 1.0)) / max(1e-6, denom))
            bm25_scores[idx] = score

        max_bm25 = float(np.max(bm25_scores)) if len(bm25_scores) else 1.0
        norm_bm25 = bm25_scores / max(1e-6, max_bm25) if max_bm25 > 0 else bm25_scores

        # 3. Keyword boost + hybrid combination
        q_lower = query.lower()
        results: List[Dict[str, Any]] = []
        for idx, doc in enumerate(self.documents):
            kw_hits = sum(1 for kw in doc.get("keywords", []) if kw.lower() in q_lower)
            kw_boost = min(0.25, 0.12 * kw_hits)
            hybrid = float(0.55 * cosine_scores[idx] + 0.35 * norm_bm25[idx] + kw_boost)
            if hybrid >= min_score:
                results.append(
                    {
                        "id": doc["id"],
                        "domain": doc["domain"],
                        "title": doc["title"],
                        "content": doc["content"],
                        "score": round(min(0.99, hybrid), 3),
                        "cosine": round(float(cosine_scores[idx]), 3),
                        "bm25": round(float(norm_bm25[idx]), 3),
                    }
                )

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

