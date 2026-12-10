import json
import math
from pathlib import Path

import pytest

from embeddings import EmbeddingError
from retrieval import HybridRetriever, IndexValidationError
from scripts.build_index import build_index


def passage(pid, text, document="Lecture A"):
    return {"id": pid, "document": document, "page": 2, "text": text, "path": "notes.pdf", "corpus_version": "course-v1"}


class Client:
    model = "text-embedding-005"

    def __init__(self, vectors, fail_at=None):
        self.vectors = vectors
        self.calls = []
        self.fail_at = fail_at

    def embed(self, texts, task_type):
        self.calls.append((list(texts), task_type))
        if self.fail_at == len(self.calls):
            raise EmbeddingError("Embedding request failed.")
        return [self.vectors[text] for text in texts]


def built(tmp_path, passages, vectors):
    corpus = tmp_path / "lectures.json"
    corpus.write_text(json.dumps(passages))
    output = tmp_path / "index"
    build_index(corpus, output, client=Client(vectors))
    return output


def test_offline_bm25_preserves_source_fields_and_actual_method():
    source = passage("lexical", "precision precision retrieval ranking")
    retriever = HybridRetriever([source, passage("other", "cooking recipes")])
    hits = retriever.search("precision", method="hybrid")
    assert len(hits) == 1
    assert all(hits[0][key] == value for key, value in source.items())
    assert hits[0]["method"] == "bm25"
    assert hits[0]["dense_rank"] is None
    assert hits[0]["bm25_rank"] == 1
    assert hits[0]["score"] > 0
    assert retriever.status()["dense_ready"] is False
    assert retriever.status()["document_count"] == 1
    assert retriever.status()["passage_count"] == 2


def test_dense_error_preserves_sanitized_service_diagnostics(tmp_path):
    passages = [passage('a', 'query terms')]
    index_dir = built(tmp_path, passages, {'query terms': [1, 0]})
    error = EmbeddingError('Embedding service temporarily unavailable.')
    error.code, error.http_status, error.attempts, error.retryable = 'http_error', 429, 3, True
    def fail(query): raise error
    retriever = HybridRetriever(passages, index_dir, embed_query=fail)
    with pytest.raises(EmbeddingError) as caught:
        retriever.search('query', method='hybrid')
    assert caught.value is error
    assert caught.value.http_status == 429


def test_recovered_embedding_keeps_hybrid_scope_and_canonical_read_guards(tmp_path, monkeypatch):
    import embeddings
    from embeddings import VertexEmbeddingClient
    from core import Corpus, validate_answer
    sources = [passage('outside', 'Tools in another lecture.', 'Outside'),
               passage('inside', 'A harness executes the requested tool.', 'Selected')]
    index = built(tmp_path, sources, {sources[0]['text']: [1, 0], sources[1]['text']: [.5, 1]})
    class Response:
        headers = {}
        def __init__(self, status): self.status_code = status
        def json(self): return {'predictions': [{'embeddings': {'values': [1, 0]}}]}
    class RecoveringSession:
        calls = 0
        def post(self, url, **kwargs):
            self.calls += 1
            return Response(503 if self.calls == 1 else 200)
    session = RecoveringSession()
    monkeypatch.setattr(embeddings, 'sleep', lambda delay: None)
    client = VertexEmbeddingClient(session=session)
    corpus = Corpus(sources, index_dir=index,
                    embed_query=lambda query: client.embed([query], 'RETRIEVAL_QUERY')[0])
    hits = corpus.search('harness tool', documents=['Selected'], limit=1)
    assert session.calls == 2
    assert [(hit['id'], hit['method']) for hit in hits] == [('inside', 'hybrid')]
    read = corpus.read('inside', {hit['id']: hit for hit in hits})
    accepted = validate_answer({'status': 'answered', 'answer': 'The harness executes tools.',
                               'citations': [{'source_id': 'inside', 'quote': read['text']}]}, {'inside': read})
    assert accepted['citations'][0]['document'] == 'Selected'
    with pytest.raises(ValueError, match='source_id'):
        corpus.read('outside', {hit['id']: hit for hit in hits})


def test_actual_cosine_order_normalizes_documents_and_query(tmp_path):
    passages = [passage("large", "large magnitude"), passage("aligned", "aligned vector"), passage("orthogonal", "unrelated")]
    vectors = {"large magnitude": [100, 100], "aligned vector": [2, 0], "unrelated": [0, 7]}
    index_dir = built(tmp_path, passages, vectors)
    retriever = HybridRetriever(passages, index_dir, embed_query=lambda query: [50, 0])
    hits = retriever.search("semantic", method="dense", limit=3)
    assert [hit["id"] for hit in hits] == ["aligned", "large", "orthogonal"]
    assert [hit["score"] for hit in hits] == pytest.approx([1, 1 / math.sqrt(2), 0])
    assert [hit["dense_rank"] for hit in hits] == [1, 2, 3]
    assert all(hit["method"] == "dense" for hit in hits)
    assert retriever.status()["dense_ready"] is True
    assert retriever.status()["embedding_model"] == "text-embedding-005"


def test_hybrid_complements_bm25_with_semantic_hit_and_uses_rrf(tmp_path):
    passages = [passage("keyword", "rarekeyword"), passage("semantic", "meaning without lexical overlap"), passage("other", "unrelated")]
    index_dir = built(tmp_path, passages, {"rarekeyword": [0.8, 0.6], "meaning without lexical overlap": [1, 0], "unrelated": [0, 1]})
    retriever = HybridRetriever(passages, index_dir, embed_query=lambda query: [[4, 0]])
    assert [hit["id"] for hit in retriever.search("rarekeyword", method="bm25")] == ["keyword"]
    hits = retriever.search("rarekeyword", method="hybrid", limit=2)
    assert [hit["id"] for hit in hits] == ["keyword", "semantic"]
    assert hits[0]["score"] == pytest.approx(1 / 61 + 1 / 62)
    assert hits[0]["bm25_rank"] == 1
    assert hits[0]["dense_rank"] == 2
    assert hits[1]["score"] == pytest.approx(1 / 61)
    assert hits[1]["bm25_rank"] is None
    assert all(hit["method"] == "hybrid" for hit in hits)


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_document_scope_applies_before_top_k(tmp_path, method):
    passages = [passage(f"other{i}", f"term {i}", "Outside") for i in range(8)] + [passage("inside", "term included", "Inside")]
    vectors = {p["text"]: [1, 0] if p["document"] == "Outside" else [0.5, 1] for p in passages}
    retriever = HybridRetriever(passages, built(tmp_path, passages, vectors), embed_query=lambda query: [1, 0])
    hits = retriever.search("term", documents=["Inside"], limit=1, method=method)
    assert [hit["id"] for hit in hits] == ["inside"]
    assert retriever.search("term", documents=["Unknown"], method=method) == []
    assert retriever.search("term", documents=[], method=method) == []


def test_missing_index_and_unconfigured_embeddings_truthfully_use_bm25(tmp_path):
    passages = [passage("a", "term")]
    assert HybridRetriever(passages, tmp_path / "missing", embed_query=lambda query: [1, 0]).search("term")[0]["method"] == "bm25"
    index_dir = built(tmp_path, passages, {"term": [1, 0]})
    retriever = HybridRetriever(passages, index_dir)
    assert retriever.status()["index_ready"] is True
    assert retriever.status()["dense_ready"] is False
    assert retriever.search("term")[0]["method"] == "bm25"
    with pytest.raises(ValueError, match="(?i)dense"):
        retriever.search("term", method="dense")


def test_stale_content_and_partial_index_fail_safely(tmp_path):
    passages = [passage("a", "term")]
    index_dir = built(tmp_path, passages, {"term": [1, 0]})
    with pytest.raises(IndexValidationError, match="match|stale"):
        HybridRetriever([{**passages[0], "text": "changed"}], index_dir, lambda query: [1, 0])
    (index_dir / "index.faiss").unlink()
    with pytest.raises(IndexValidationError, match="incomplete|missing"):
        HybridRetriever(passages, index_dir)


def test_metadata_version_model_dimension_and_vector_order_are_validated(tmp_path):
    passages = [passage("a", "one"), passage("b", "two")]
    index_dir = built(tmp_path, passages, {"one": [1, 0], "two": [0, 1]})
    metadata_path = index_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    assert metadata["ids"] == ["a", "b"]
    assert metadata["dimension"] == 2
    assert metadata["corpus_versions"] == ["course-v1"]
    for key, value in [("dimension", 3), ("ids", ["a", "a"]), ("embedding_model", "different-model"), ("corpus_versions", ["old"])]:
        metadata_path.write_text(json.dumps({**metadata, key: value}))
        with pytest.raises(IndexValidationError):
            HybridRetriever(passages, index_dir, lambda query: [1, 0])


def test_metadata_cannot_reassign_vectors_to_different_passage_ids(tmp_path):
    passages = [passage("a", "one"), passage("b", "two")]
    index_dir = built(tmp_path, passages, {"one": [1, 0], "two": [0, 1]})
    metadata_path = index_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["ids"].reverse()
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(IndexValidationError):
        HybridRetriever(passages, index_dir, lambda query: [1, 0])


def test_reordering_corpus_inputs_preserves_stored_vector_mapping(tmp_path):
    passages = [passage("a", "one"), passage("b", "two")]
    index_dir = built(tmp_path, passages, {"one": [1, 0], "two": [0, 1]})
    retriever = HybridRetriever(list(reversed(passages)), index_dir, lambda query: [1, 0])
    assert retriever.search("question", method="dense", limit=1)[0]["id"] == "a"


def test_corrupted_index_file_fails_before_faiss_search(tmp_path):
    passages = [passage("a", "one")]
    index_dir = built(tmp_path, passages, {"one": [1, 0]})
    with (index_dir / "index.faiss").open("ab") as stream:
        stream.write(b"incorrect file")
    with pytest.raises(IndexValidationError):
        HybridRetriever(passages, index_dir, lambda query: [1, 0])


@pytest.mark.parametrize("value", [[float("nan"), 0], [1], [0, 0]])
def test_invalid_dense_query_fails_without_fabricated_scores(tmp_path, value):
    passages = [passage("a", "term")]
    retriever = HybridRetriever(passages, built(tmp_path, passages, {"term": [1, 0]}), lambda query: value)
    with pytest.raises(EmbeddingError):
        retriever.search("term")


def test_configured_dense_failure_is_sanitized_and_not_silently_fallback(tmp_path):
    passages = [passage("a", "term")]

    def fail(query):
        raise RuntimeError("secret token")

    retriever = HybridRetriever(passages, built(tmp_path, passages, {"term": [1, 0]}), fail)
    with pytest.raises(EmbeddingError) as error:
        retriever.search("term")
    assert "secret" not in str(error.value)
    assert retriever.search("term", method="bm25")[0]["method"] == "bm25"


def test_index_build_resumes_completed_batches_and_blocks_model_or_corpus_mixing(tmp_path):
    passages = [passage(str(i), f"passage {i}") for i in range(6)]
    corpus = tmp_path / "lectures.json"
    corpus.write_text(json.dumps(passages))
    output = tmp_path / "index"
    vectors = {p["text"]: [i + 1, 1] for i, p in enumerate(passages)}
    interrupted = Client(vectors, fail_at=2)
    with pytest.raises(EmbeddingError):
        build_index(corpus, output, client=interrupted)
    assert not (output / "index.faiss").exists()
    assert len(json.loads((output / "embeddings-cache.json").read_text())["vectors"]) == 5
    resumed = Client(vectors)
    build_index(corpus, output, client=resumed)
    assert resumed.calls == [(["passage 5"], "RETRIEVAL_DOCUMENT")]
    assert HybridRetriever(passages, output, lambda query: [1, 0]).status()["dense_ready"]
    changed = Client(vectors)
    changed.model = "another-model"
    with pytest.raises(IndexValidationError, match="model|cache"):
        build_index(corpus, output, client=changed)
    corpus.write_text(json.dumps([{**passages[0], "text": "changed"}] + passages[1:]))
    with pytest.raises(IndexValidationError, match="corpus|cache"):
        build_index(corpus, output, client=Client(vectors))


def test_build_rejects_overlong_chunks_and_nonfinite_vectors(tmp_path):
    corpus = tmp_path / "lectures.json"
    output = tmp_path / "index"
    corpus.write_text(json.dumps([passage("long", "a" * 1601)]))
    with pytest.raises(ValueError, match="1600"):
        build_index(corpus, output, client=Client({}))
    corpus.write_text(json.dumps([passage("a", "short")]))
    with pytest.raises(EmbeddingError):
        build_index(corpus, output, client=Client({"short": [float("inf"), 1]}))


def test_build_accepts_ingestion_maximum_chunk_length(tmp_path):
    corpus=tmp_path/'lectures.json'
    text='a'*1600
    corpus.write_text(json.dumps([passage('boundary',text)]))
    build_index(corpus,tmp_path/'index',client=Client({text:[1,0]}))
    assert (tmp_path/'index'/'index.faiss').exists()
