"""BM25 retrieval with an interpretable coverage score used as the refusal gate.

BM25 ranks chunks; `coverage` (IDF-weighted share of query terms found in a chunk, 0..1)
decides whether anything relevant was found at all. A raw BM25 threshold would be
corpus-dependent; coverage is not, so the same refusal threshold transfers to unseen folders.
"""
from __future__ import annotations

import math
from collections import Counter

from .docs import Chunk
from .textutil import tokenize


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.4, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(c.text)) for c in chunks]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = (sum(self.lens) / len(self.lens)) if self.lens else 1.0
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = max(1, len(chunks))
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.default_idf = math.log(1 + (n + 0.5) / 0.5)

    def _expand(self, query: str, expansions: dict | None) -> list[str]:
        terms = tokenize(query)
        if expansions:
            low = query.lower()
            for key, syns in expansions.items():
                if key.lower() in low:
                    for s in syns:
                        terms += tokenize(s)
        return terms

    def coverage(self, terms: list[str], idx: int) -> float:
        uniq = set(terms)
        if not uniq:
            return 0.0
        total = sum(self.idf.get(t, self.default_idf) for t in uniq)
        hit = sum(self.idf.get(t, self.default_idf) for t in uniq if t in self.tfs[idx])
        return hit / total if total else 0.0

    def search(self, query: str, top_k: int = 4, expansions: dict | None = None) -> list[dict]:
        terms = self._expand(query, expansions)
        if not terms or not self.chunks:
            return []
        scores = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in set(terms):
                f = tf.get(t)
                if not f:
                    continue
                idf = self.idf.get(t, 0.0)
                s += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        # coverage is measured against the user's own words, not the expansions
        own_terms = tokenize(query)
        out = []
        for s, i in scores[:top_k]:
            c = self.chunks[i]
            out.append({"chunk_id": c.chunk_id, "doc_id": c.doc_id, "heading": c.heading, "text": c.text,
                        "score": round(s, 3), "coverage": round(max(self.coverage(own_terms, i),
                                                                       self.coverage(terms, i) * 0.9), 3)})
        return out
