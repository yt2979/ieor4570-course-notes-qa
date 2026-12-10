"""Offline BM25 and normalized FAISS cosine retrieval fused by reciprocal rank."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, validate_vectors


INDEX_FORMAT_VERSION = 1
RRF_K = 60


class IndexValidationError(ValueError):
    """An index is incomplete, stale, or incompatible with the active corpus."""


def content_hash(passages):
    """Bind vectors to their source content and citation metadata, independent of list order."""
    fields = ("id", "document", "page", "text", "path", "corpus_version")
    content = [{key: passage.get(key) for key in fields}
               for passage in sorted(passages, key=lambda item: item["id"])]
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def corpus_versions(passages):
    return sorted({str(passage.get("corpus_version", "unversioned")) for passage in passages})


def metadata_hash(metadata):
    payload = {key: value for key, value in metadata.items() if key != "metadata_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_passages(passages):
    if not isinstance(passages, list):
        raise ValueError("Corpus must be a list of passages.")
    ids = set()
    for passage in passages:
        if (not isinstance(passage, dict) or not isinstance(passage.get("id"), str)
                or not passage["id"] or not isinstance(passage.get("document"), str)
                or not isinstance(passage.get("text"), str) or not passage["text"].strip()):
            raise ValueError("Each passage needs a unique ID, document, and nonempty text.")
        if passage["id"] in ids:
            raise ValueError("Corpus passage IDs must be unique.")
        ids.add(passage["id"])


def normalized_matrix(vectors, *, count=None, dimension=None):
    """Validate before FAISS receives native float32 data; reject zero cosine vectors."""
    if isinstance(vectors, np.ndarray):
        vectors = vectors.tolist()
    checked = validate_vectors(vectors, count=count, dimension=dimension)
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = np.asarray(checked, dtype="float32")
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise EmbeddingError("Embedding vectors must have valid finite float32 values.")
    # Compute the norm in float64 to avoid overflow for finite float32 inputs.
    norms = np.linalg.norm(matrix.astype("float64"), axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise EmbeddingError("Embedding vectors must have a nonzero finite cosine norm.")
    return np.ascontiguousarray(matrix / norms, dtype="float32")


def tokenize(text):
    return re.findall(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]", text.lower())


class HybridRetriever:
    def __init__(self, passages: list[dict], index_dir: Path | None = None, embed_query=None):
        validate_passages(passages)
        self.passages = {passage["id"]: dict(passage) for passage in passages}
        self._counts = {pid: Counter(tokenize(passage["text"])) for pid, passage in self.passages.items()}
        self._df = Counter(token for counts in self._counts.values() for token in counts)
        self._avg_len = sum(sum(counts.values()) for counts in self._counts.values()) / max(len(passages), 1)
        self._embed_query = embed_query
        if embed_query is not None and not callable(embed_query):
            raise ValueError("embed_query must be callable.")
        self._index = None
        self._metadata = None
        if index_dir is not None:
            self._load_index(Path(index_dir), passages)

    def _load_index(self, index_dir, passages):
        index_path = index_dir / "index.faiss"
        metadata_path = index_dir / "metadata.json"
        if not index_path.exists() and not metadata_path.exists():
            return
        if not index_path.is_file() or not metadata_path.is_file():
            raise IndexValidationError("Retrieval index is incomplete: index.faiss or metadata.json is missing. Rebuild the index.")
        try:
            import faiss

            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            ids = metadata["ids"]
            if (metadata["format_version"] != INDEX_FORMAT_VERSION
                    or metadata["metadata_sha256"] != metadata_hash(metadata)
                    or metadata["content_hash"] != content_hash(passages)
                    or metadata["corpus_versions"] != corpus_versions(passages)
                    or metadata["embedding_model"] != DEFAULT_EMBEDDING_MODEL
                    or metadata["task_type"] != "RETRIEVAL_DOCUMENT"
                    or not isinstance(ids, list) or len(ids) != len(self.passages)
                    or len(set(ids)) != len(ids) or set(ids) != set(self.passages)
                    or metadata["index_sha256"] != hashlib.sha256(index_path.read_bytes()).hexdigest()):
                raise IndexValidationError("Retrieval index does not match the corpus or embedding model; it may be stale. Rebuild the index.")
            index = faiss.read_index(str(index_path))
            if (index.ntotal != len(ids) or index.d != metadata["dimension"]
                    or index.metric_type != faiss.METRIC_INNER_PRODUCT
                    or not isinstance(index, faiss.IndexFlatIP)):
                raise IndexValidationError("Retrieval index dimension or vector format does not match its metadata. Rebuild the index.")
            if index.ntotal:
                vectors = index.reconstruct_n(0, index.ntotal)
                norms = np.linalg.norm(vectors, axis=1)
                if not np.isfinite(vectors).all() or not np.allclose(norms, 1, rtol=1e-4, atol=1e-5):
                    raise IndexValidationError("Retrieval index contains invalid cosine vectors. Rebuild the index.")
        except IndexValidationError:
            raise
        except ImportError:
            raise IndexValidationError("FAISS is unavailable. Install faiss-cpu to use the built retrieval index.") from None
        except Exception:
            raise IndexValidationError("Retrieval index metadata or vectors are invalid. Rebuild the index.") from None
        self._index = index
        self._metadata = metadata

    def status(self):
        return {
            "dense_ready": self._index is not None and self._embed_query is not None,
            "index_ready": self._index is not None,
            "embedding_model": self._metadata["embedding_model"] if self._metadata else None,
            "document_count": len({passage["document"] for passage in self.passages.values()}),
            "passage_count": len(self.passages),
        }

    def _bm25(self, query, eligible):
        terms = tokenize(query)
        scored = []
        doc_count = len(self.passages)
        for pid in eligible:
            counts = self._counts[pid]
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                tf = counts.get(term, 0)
                if tf:
                    df = self._df[term]
                    idf = math.log(1 + (doc_count - df + 0.5) / (df + 0.5))
                    denominator = tf + 1.5 * (1 - 0.75 + 0.75 * length / max(self._avg_len, 1e-9))
                    score += idf * tf * 2.5 / denominator
            if score > 0:
                scored.append((pid, score))
        return sorted(scored, key=lambda item: (-item[1], item[0]))

    def _dense(self, query, eligible):
        try:
            raw_vector = self._embed_query(query)
            if isinstance(raw_vector, np.ndarray):
                raw_vector = raw_vector.tolist()
            if isinstance(raw_vector, (list, tuple)) and raw_vector and not isinstance(raw_vector[0], (list, tuple)):
                raw_vector = [raw_vector]
            vector = normalized_matrix(raw_vector, count=1, dimension=self._index.d)
        except EmbeddingError:
            raise
        except Exception:
            raise EmbeddingError("Dense query embedding failed or has invalid dimensions. Check the embedding service and model configuration.",
                                 code='invalid_query_embedding') from None
        try:
            # Search all rows before filtering so narrow scopes cannot lose candidates.
            scores, row_ids = self._index.search(vector, self._index.ntotal)
            scored = []
            for score, row in zip(scores[0], row_ids[0]):
                if row >= 0:
                    pid = self._metadata["ids"][int(row)]
                    if pid in eligible:
                        if not math.isfinite(float(score)):
                            raise EmbeddingError("Dense retrieval returned an invalid score.")
                        scored.append((pid, float(score)))
            return sorted(scored, key=lambda item: (-item[1], item[0]))
        except Exception:
            raise EmbeddingError("Dense retrieval failed. Rebuild and validate the FAISS index.") from None

    def search(self, query: str, documents: list[str] | None = None, limit: int = 6,
               method: str = "hybrid") -> list[dict]:
        if not isinstance(query, str):
            raise ValueError("Search query must be text.")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("Search limit must be a positive integer.")
        if method not in {"bm25", "dense", "hybrid"}:
            raise ValueError("Search method must be bm25, dense, or hybrid.")
        if documents is not None and (not isinstance(documents, list) or any(not isinstance(doc, str) for doc in documents)):
            raise ValueError("Search documents must be a list of document names.")
        if method == "dense" and not self.status()["dense_ready"]:
            raise ValueError("Dense retrieval requires a valid index and a configured query embedding client.")
        scope = set(documents) if documents is not None else None
        eligible = {pid for pid, passage in self.passages.items()
                    if scope is None or passage["document"] in scope}
        if not query.strip() or not eligible:
            return []
        actual = method
        if method == "hybrid" and not self.status()["dense_ready"]:
            actual = "bm25"
        bm25 = self._bm25(query, eligible) if actual in {"bm25", "hybrid"} else []
        dense = self._dense(query, eligible) if actual in {"dense", "hybrid"} else []
        bm25_ranks = {pid: rank for rank, (pid, _) in enumerate(bm25, 1)}
        dense_ranks = {pid: rank for rank, (pid, _) in enumerate(dense, 1)}
        if actual == "hybrid":
            scores = {pid: sum(1 / (RRF_K + rank) for rank in (bm25_ranks.get(pid), dense_ranks.get(pid)) if rank is not None)
                      for pid in bm25_ranks.keys() | dense_ranks.keys()}
            ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        else:
            ranked = bm25 if actual == "bm25" else dense
        return [{**self.passages[pid], "score": score, "dense_rank": dense_ranks.get(pid),
                 "bm25_rank": bm25_ranks.get(pid), "method": actual}
                for pid, score in ranked[:limit]]
