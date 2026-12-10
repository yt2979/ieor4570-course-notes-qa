#!/usr/bin/env python3
"""Build a resumable Vertex embedding cache and a normalized FAISS cosine index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

# Support `python scripts/build_index.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from embeddings import DEFAULT_EMBEDDING_MODEL, EmbeddingError, VertexEmbeddingClient, validate_vectors
from retrieval import (INDEX_FORMAT_VERSION, IndexValidationError, content_hash,
                       corpus_versions, metadata_hash, normalized_matrix, validate_passages)


def save_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def build_index(corpus_path, output_dir, batch_size=5, client=None):
    """Persist each successful batch; never reuse cached vectors across corpus/model versions."""
    import faiss

    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 5:
        raise ValueError("Embedding batch size must be between 1 and 5.")
    try:
        passages = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ValueError("Unable to read the corpus JSON file.") from None
    validate_passages(passages)
    if not passages:
        raise ValueError("Cannot build an empty corpus index.")
    if any(len(passage["text"]) > 1600 for passage in passages):
        raise ValueError("Each corpus chunk must be at most 1600 characters before embedding.")
    client = client if client is not None else VertexEmbeddingClient()
    model = getattr(client, "model", DEFAULT_EMBEDDING_MODEL)
    if model != DEFAULT_EMBEDDING_MODEL:
        raise IndexValidationError("Embedding model is incompatible with this index configuration.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    binding = {"format_version": INDEX_FORMAT_VERSION, "content_hash": content_hash(passages),
               "corpus_versions": corpus_versions(passages), "embedding_model": model,
               "task_type": "RETRIEVAL_DOCUMENT"}
    cache_path = output / "embeddings-cache.json"
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if any(cache.get(key) != value for key, value in binding.items()):
                raise IndexValidationError("Embedding cache does not match this corpus version or model. Use a new output directory.")
            vectors = cache["vectors"]
            if not isinstance(vectors, dict) or set(vectors) - {passage["id"] for passage in passages}:
                raise IndexValidationError("Embedding cache contains invalid passage IDs.")
            validated = validate_vectors(list(vectors.values()), dimension=cache.get("dimension"))
            if validated and cache.get("dimension") != len(validated[0]):
                raise IndexValidationError("Embedding cache dimension is invalid.")
        except IndexValidationError:
            raise
        except Exception:
            raise IndexValidationError("Embedding cache is invalid. Use a new output directory.") from None
    else:
        cache = {**binding, "dimension": None, "vectors": {}}
        vectors = cache["vectors"]
    remaining = [passage for passage in passages if passage["id"] not in vectors]
    for offset in range(0, len(remaining), batch_size):
        batch = remaining[offset:offset + batch_size]
        try:
            embedded = client.embed([passage["text"] for passage in batch], task_type="RETRIEVAL_DOCUMENT")
        except Exception:
            raise EmbeddingError("Corpus embedding request failed. Completed batches remain cached; rerun the build to resume.") from None
        checked = validate_vectors(embedded, count=len(batch), dimension=cache["dimension"])
        normalized_matrix(checked, count=len(batch), dimension=cache["dimension"])
        cache["dimension"] = len(checked[0])
        vectors.update({passage["id"]: vector for passage, vector in zip(batch, checked)})
        save_json(cache_path, cache)
    matrix = normalized_matrix([vectors[passage["id"]] for passage in passages], count=len(passages), dimension=cache["dimension"])
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    index_path = output / "index.faiss"
    temporary_index = output / "index.faiss.tmp"
    faiss.write_index(index, str(temporary_index))
    metadata = {
        **binding, "ids": [passage["id"] for passage in passages],
        "dimension": int(matrix.shape[1]), "passage_count": len(passages),
        "document_count": len({passage["document"] for passage in passages}),
        "index_sha256": hashlib.sha256(temporary_index.read_bytes()).hexdigest(),
    }
    metadata["metadata_sha256"] = metadata_hash(metadata)
    # A process interrupted between replacements is detected as an index/metadata mismatch.
    temporary_index.replace(index_path)
    save_json(output / "metadata.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("corpus/lectures.json"))
    parser.add_argument("--output", type=Path, default=Path("corpus/index"))
    parser.add_argument("--batch-size", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        metadata = build_index(args.corpus, args.output, args.batch_size)
    except (EmbeddingError, IndexValidationError, ValueError) as error:
        parser.exit(1, f"Index build failed: {error}\n")
    print(f"Built cosine index: {metadata['passage_count']} passages, {metadata['dimension']} dimensions, {metadata['embedding_model']}.")


if __name__ == "__main__":
    main()
