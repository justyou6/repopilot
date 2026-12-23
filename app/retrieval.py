"""Data loading + lightweight hybrid retrieval (TF-IDF vector + BM25, pure Python).

The public NLBSE'24 issue classification dataset is used:
  - train: 1500 labeled historical issues (retrieval knowledge base)
  - test : 1500 labeled issues (evaluation)
Labels: bug / feature / question.  No dense-embedding model is required for this MVP.
"""
from __future__ import annotations

import csv
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .config import RAW_DIR

# Some issue bodies are very long (GitHub templates, logs, ...).
csv.field_size_limit(min(sys.maxsize, 10**8))

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


@dataclass(frozen=True)
class IssueRecord:
    issue_id: str
    repo: str
    label: str
    title: str
    body: str
    created_at: str

    @property
    def full_text(self) -> str:
        return f"{self.title}\n{self.body}"


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens; individual CJK characters also count as tokens."""
    return _TOKEN_RE.findall(text.lower())


def load_split(split: str) -> list[IssueRecord]:
    """Load train or test CSV from data/raw. IDs are stable row-based IDs."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    path: Path = RAW_DIR / f"issues_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Run: python scripts/prepare_data.py"
        )
    records: list[IssueRecord] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            label = (row.get("label") or "").strip().lower()
            if label not in {"bug", "feature", "question"}:
                continue
            records.append(
                IssueRecord(
                    issue_id=f"{split}-{i:04d}",
                    repo=(row.get("repo") or "unknown").strip(),
                    label=label,
                    title=(row.get("title") or "").strip(),
                    body=row.get("body") or "",
                    created_at=(row.get("created_at") or "").strip(),
                )
            )
    return records


def _snippet(text: str, limit: int = 280) -> str:
    one_line = " ".join(text.split())
    return one_line[:limit] + ("…" if len(one_line) > limit else "")


class HybridRetriever:
    """In-memory BM25 + TF-IDF cosine retrieval fused with Reciprocal Rank Fusion."""

    def __init__(self, records: list[IssueRecord], rrf_k: int = 60):
        self.records = records
        self.rrf_k = rrf_k
        self.n = len(records)

        self.doc_tokens: list[list[str]] = []
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avgdl = 1.0

        df: Counter[str] = Counter()
        for rec in records:
            toks = tokenize(rec.full_text)
            tf = Counter(toks)
            self.doc_tokens.append(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            df.update(tf.keys())
        if self.doc_lens:
            self.avgdl = sum(self.doc_lens) / len(self.doc_lens)

        self.df = df
        # term -> [(doc_idx, term_frequency), ...]  (used by BM25)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, tf in enumerate(self.doc_tfs):
            for term, freq in tf.items():
                self.postings[term].append((idx, freq))

        # TF-IDF document vectors, L2-normalised, stored sparsely + inverted index.
        self.idf: dict[str, float] = {
            term: math.log((self.n + 1) / (freq + 1)) + 1.0 for term, freq in df.items()
        }
        self.doc_vectors: list[dict[str, float]] = []
        self.vector_postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for idx, tf in enumerate(self.doc_tfs):
            raw = {t: (1.0 + math.log(c)) * self.idf.get(t, 1.0) for t, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            vec = {t: v / norm for t, v in raw.items() if v > 0}
            self.doc_vectors.append(vec)
            for term, weight in vec.items():
                self.vector_postings[term].append((idx, weight))

        self.k1 = 1.5
        self.b = 0.75

    # ------------------------------------------------------------------ scores
    def _bm25_scores(self, query_tokens: list[str]) -> dict[int, float]:
        scores: dict[int, float] = defaultdict(float)
        q_counts = Counter(query_tokens)
        for term, q_count in q_counts.items():
            plist = self.postings.get(term)
            if not plist:
                continue
            df = self.df[term]
            idf = math.log(1.0 + (self.n - df + 0.5) / (df + 0.5))
            for idx, tf in plist:
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] += q_count * idf * tf * (self.k1 + 1.0) / denom
        return scores

    def _vector_scores(self, query_tokens: list[str]) -> dict[int, float]:
        q_counts = Counter(query_tokens)
        q_raw = {
            t: c * self.idf.get(t, 1.0)
            for t, c in q_counts.items()
            if t in self.idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_raw.values())) or 1.0
        q_vec = {t: v / q_norm for t, v in q_raw.items()}
        scores: dict[int, float] = defaultdict(float)
        for term, q_weight in q_vec.items():
            for idx, d_weight in self.vector_postings.get(term, ()):
                scores[idx] += q_weight * d_weight
        return scores

    # ------------------------------------------------------------------ public
    def search(
        self,
        query: str,
        top_k: int = 5,
        repo: str | None = None,
        include_details: bool = True,
    ) -> list[dict[str, Any]]:
        """Return top-k historical issues using BM25 + TF-IDF vector RRF fusion.

        repo: when given, restrict candidates to that repository.
        """
        top_k = max(1, min(int(top_k), 20))
        query_tokens = tokenize(query or "")
        if not query_tokens or self.n == 0:
            return []

        allowed: set[int] | None = None
        if repo:
            wanted = repo.strip().lower()
            allowed = {i for i, r in enumerate(self.records) if r.repo.lower() == wanted}

        bm25 = self._bm25_scores(query_tokens)
        vec = self._vector_scores(query_tokens)
        if allowed is not None:
            bm25 = {i: s for i, s in bm25.items() if i in allowed}
            vec = {i: s for i, s in vec.items() if i in allowed}

        bm_ranked = sorted(bm25.items(), key=lambda kv: (-kv[1], kv[0]))[:60]
        vec_ranked = sorted(vec.items(), key=lambda kv: (-kv[1], kv[0]))[:60]

        fused: dict[int, float] = defaultdict(float)
        for rank, (idx, _score) in enumerate(bm_ranked, start=1):
            fused[idx] += 1.0 / (self.rrf_k + rank)
        for rank, (idx, _score) in enumerate(vec_ranked, start=1):
            fused[idx] += 1.0 / (self.rrf_k + rank)

        ranked = sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        max_score = ranked[0][1] if ranked else 1.0

        results: list[dict[str, Any]] = []
        for idx, fused_score in ranked:
            rec = self.records[idx]
            results.append(
                {
                    "issue_id": rec.issue_id,
                    "repo": rec.repo,
                    "label": rec.label,
                    "title": rec.title,
                    "snippet": _snippet(rec.body) if include_details else "",
                    "score": round(fused_score / max_score, 4) if max_score else 0.0,
                    "created_at": rec.created_at,
                    "bm25": round(bm25.get(idx, 0.0), 3),
                    "vector": round(vec.get(idx, 0.0), 3),
                }
            )
        return results

    def by_label(
        self, label: str, query: str = "", top_k: int = 3, repo: str | None = None
    ) -> list[dict[str, Any]]:
        """Return examples filtered by label, optionally re-ranked by similarity to query."""
        label = label.strip().lower()
        allowed = {i for i, r in enumerate(self.records) if r.label == label}
        if repo:
            wanted = repo.strip().lower()
            allowed &= {i for i, r in enumerate(self.records) if r.repo.lower() == wanted}
        candidates = [self.records[i] for i in sorted(allowed)]
        if query and query.strip():
            results = self.search(query, top_k=min(30, len(candidates) or 1), repo=repo)
            results = [r for r in results if r["label"] == label][:top_k]
            if results:
                return results
        return [
            {
                "issue_id": r.issue_id,
                "repo": r.repo,
                "label": r.label,
                "title": r.title,
                "snippet": _snippet(r.body),
                "score": 1.0,
                "created_at": r.created_at,
            }
            for r in candidates[:top_k]
        ]


@lru_cache(maxsize=2)
def get_retriever(split: str = "train") -> HybridRetriever:
    """Cached retriever over train (default) or test records."""
    return HybridRetriever(load_split(split))


def dataset_stats(records: list[IssueRecord]) -> dict[str, Any]:
    labels = Counter(r.label for r in records)
    repos = Counter(r.repo for r in records)
    return {
        "count": len(records),
        "labels": dict(labels),
        "repos": dict(repos),
    }
