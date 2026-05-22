"""
tool_rot/router.py
Semantic routing engine.
Builds a FAISS index of tool schemas and retrieves the top-K most
relevant tools for each user query.
"""
from __future__ import annotations

import json
import logging
import pickle
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import faiss
import numpy as np

from .embedder import Embedder, EMBED_DIM
from .schema import slim_tool_schema

logger = logging.getLogger("tool-rot.router")
NAMESPACE_SEPARATOR = "."
LEGACY_NAMESPACE_SEPARATOR = "::"


@dataclass
class ToolEntry:
    """Flat representation of one tool for indexing."""
    vector_id: int
    server_name: str
    tool_name: str
    full_name: str
    description: str
    input_schema: dict
    raw_schema_json: str

    def schema_text(self) -> str:
        """Text used for embedding: name + description + param names."""
        params = list((self.input_schema or {}).get("properties", {}).keys())
        param_str = ", ".join(params) if params else ""
        return f"{self.tool_name}: {self.description}. params: {param_str}"

    def estimated_tokens(self) -> int:
        return max(1, len(self.raw_schema_json) // 4)


class Router:
    """
    Maintains the FAISS index over all registered tools and performs
    per-turn semantic retrieval.
    """

    def __init__(
        self,
        embedder: Embedder,
        cache_dir: Path,
        index_type: str = "flat",
        ranking_mode: str = "hybrid",
    ):
        self.embedder = embedder
        self.cache_dir = cache_dir
        self.index_type = index_type
        self.ranking_mode = ranking_mode

        self._index: Optional[faiss.Index] = None
        self._entries: list[ToolEntry] = []
        self._name_to_entry: dict[str, ToolEntry] = {}
        self._total_tokens: int = 0

        self._hit_count = 0
        self._miss_count = 0

    def build(self, tool_dicts: list[dict[str, Any]]) -> dict:
        """
        Build FAISS index from a list of tool dicts.
        Each dict: {server_name, name, description, inputSchema}
        Returns build stats.
        """
        t0 = time.monotonic()
        self._entries = []
        self._name_to_entry = {}
        self._total_tokens = 0

        texts = []
        for i, td in enumerate(tool_dicts):
            server = td.get("server_name", "unknown")
            name = td.get("name", f"tool_{i}")
            full_name = f"{server}{NAMESPACE_SEPARATOR}{name}" if server != "unknown" else name
            legacy_full_name = (
                f"{server}{LEGACY_NAMESPACE_SEPARATOR}{name}"
                if server != "unknown"
                else name
            )
            desc = td.get("description") or ""
            slim = slim_tool_schema(
                {
                    "name": name,
                    "description": desc,
                    "inputSchema": td.get("inputSchema") or {},
                }
            )
            schema = slim.get("inputSchema") or {}
            raw_json = json.dumps(
                slim,
                separators=(",", ":"),
            )
            entry = ToolEntry(
                vector_id=i,
                server_name=server,
                tool_name=name,
                full_name=full_name,
                description=desc,
                input_schema=schema,
                raw_schema_json=raw_json,
            )
            self._entries.append(entry)
            self._name_to_entry[full_name] = entry
            self._name_to_entry[legacy_full_name] = entry
            self._name_to_entry[name] = entry
            self._total_tokens += entry.estimated_tokens()
            texts.append(entry.schema_text())

        if not texts:
            logger.warning("No tools to index.")
            return {"tools": 0, "elapsed_ms": 0}

        self.embedder.fit(texts)

        embeddings = self.embedder.encode(texts)

        if self.index_type == "hnsw":
            self._index = faiss.IndexHNSWFlat(EMBED_DIM, 32)
            self._index.hnsw.efConstruction = 40
        else:
            self._index = faiss.IndexFlatIP(EMBED_DIM)

        self._index.add(embeddings)
        elapsed = (time.monotonic() - t0) * 1000

        stats = {
            "tools_indexed": len(self._entries),
            "total_schema_tokens": self._total_tokens,
            "index_type": self.index_type,
            "ranking_mode": self.ranking_mode,
            "elapsed_ms": round(elapsed, 1),
            "embedder_mode": self.embedder._mode,
        }
        logger.info(
            f"Index built: {stats['tools_indexed']} tools, "
            f"{stats['total_schema_tokens']} tokens, "
            f"{stats['elapsed_ms']}ms"
        )
        return stats

    def save(self):
        """Persist index + entries to disk."""
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        index_path = self.cache_dir / "index.bin"
        entries_path = self.cache_dir / "entries.pkl"
        if self._index is not None:
            faiss.write_index(self._index, str(index_path))
        with open(entries_path, "wb") as f:
            pickle.dump(self._entries, f)
        logger.info(f"Index saved to {self.cache_dir}")

    def load(self) -> bool:
        """Load persisted index. Returns True on success."""
        index_path = self.cache_dir / "index.bin"
        entries_path = self.cache_dir / "entries.pkl"
        if not index_path.exists() or not entries_path.exists():
            return False
        try:
            self._index = faiss.read_index(str(index_path))
            with open(entries_path, "rb") as f:
                self._entries = pickle.load(f)
            self._name_to_entry = {}
            self._total_tokens = 0
            for e in self._entries:
                self._name_to_entry[e.full_name] = e
                self._name_to_entry[e.tool_name] = e
                self._total_tokens += e.estimated_tokens()
            logger.info(f"Index loaded: {len(self._entries)} tools")
            return True
        except Exception as ex:
            logger.warning(f"Index load failed: {ex}")
            return False

    def route(self, query: str, k: int) -> tuple[list[ToolEntry], float]:
        """
        Retrieve top-k tools relevant to query.
        Returns (entries, routing_ms).
        """
        if self._index is None or not self._entries:
            return self._entries[:k], 0.0

        t0 = time.monotonic()
        q_vec = self.embedder.encode_one(query).reshape(1, -1)
        search_k = len(self._entries) if self.ranking_mode == "hybrid" else k
        k_actual = min(search_k, len(self._entries))
        scores, ids = self._index.search(q_vec, k_actual)
        elapsed = (time.monotonic() - t0) * 1000
        results = [self._entries[i] for i in ids[0] if i >= 0]
        if self.ranking_mode == "hybrid":
            vector_scores = {
                int(vector_id): float(score)
                for vector_id, score in zip(ids[0], scores[0])
                if vector_id >= 0
            }
            results = self._rerank_hybrid(query, results, vector_scores)
            results = results[: min(k, len(results))]
        return results, round(elapsed, 2)

    def get_default_k(self, k: int) -> list[ToolEntry]:
        """Return first k entries (fallback when no query context)."""
        return self._entries[:k]

    def get_entry(self, name: str) -> Optional[ToolEntry]:
        return self._name_to_entry.get(_normalize_tool_name(name))

    def record_hit(self, called_tool: str, injected_names: set[str]):
        """Track routing accuracy: was the called tool in the injected set?"""
        normalized_called = _normalize_tool_name(called_tool)
        normalized_injected = {_normalize_tool_name(name) for name in injected_names}
        called_bare = _bare_tool_name(normalized_called)
        injected_bare = {_bare_tool_name(name) for name in normalized_injected}
        if normalized_called in normalized_injected or called_bare in injected_bare:
            self._hit_count += 1
        else:
            self._miss_count += 1

    def _rerank_hybrid(
        self,
        query: str,
        entries: list[ToolEntry],
        vector_scores: dict[int, float],
    ) -> list[ToolEntry]:
        query_terms = _tokenize(query)

        def combined_score(entry: ToolEntry) -> float:
            semantic = vector_scores.get(entry.vector_id, 0.0)
            keyword = _keyword_score(query_terms, entry)
            return semantic + keyword

        return sorted(entries, key=combined_score, reverse=True)

    def accuracy(self) -> Optional[float]:
        total = self._hit_count + self._miss_count
        if total == 0:
            return None
        return round(self._hit_count / total * 100, 1)

    @property
    def all_entries(self) -> list[ToolEntry]:
        return self._entries

    @property
    def total_tokens(self) -> int:
        return self._total_tokens


def _tokenize(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if len(token) > 1
    }


def _keyword_score(query_terms: set[str], entry: ToolEntry) -> float:
    if not query_terms:
        return 0.0

    name_terms = _tokenize(entry.tool_name.replace("_", " "))
    full_name_terms = _tokenize(
        entry.full_name.replace(LEGACY_NAMESPACE_SEPARATOR, " ").replace(
            NAMESPACE_SEPARATOR, " "
        )
    )
    description_terms = _tokenize(entry.description)
    param_terms = set()
    for name, schema in (entry.input_schema or {}).get("properties", {}).items():
        param_terms.update(_tokenize(name.replace("_", " ")))
        if isinstance(schema, dict):
            param_terms.update(_tokenize(str(schema.get("description", ""))))

    doc_terms = name_terms | full_name_terms | description_terms | param_terms
    bm25_like = _bm25_like_score(query_terms, doc_terms)
    score = bm25_like
    score += 0.7 * len(query_terms & name_terms)
    score += 0.3 * len(query_terms & full_name_terms)
    score += 0.45 * len(query_terms & param_terms)
    score += 0.15 * len(query_terms & description_terms)
    if entry.tool_name.lower() in " ".join(query_terms):
        score += 0.5
    return score


def _bm25_like_score(query_terms: set[str], doc_terms: set[str]) -> float:
    if not query_terms or not doc_terms:
        return 0.0
    matches = len(query_terms & doc_terms)
    saturation = matches / (matches + 1.2)
    coverage = matches / len(query_terms)
    return saturation + coverage


def _normalize_tool_name(name: str) -> str:
    return name.replace(LEGACY_NAMESPACE_SEPARATOR, NAMESPACE_SEPARATOR, 1)


def _bare_tool_name(name: str) -> str:
    if LEGACY_NAMESPACE_SEPARATOR in name:
        return name.split(LEGACY_NAMESPACE_SEPARATOR, 1)[1]
    if NAMESPACE_SEPARATOR in name:
        return name.split(NAMESPACE_SEPARATOR, 1)[1]
    return name
