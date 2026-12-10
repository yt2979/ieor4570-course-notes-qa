import math

import pytest

from embeddings import EmbeddingError, VertexEmbeddingClient


class Response:
    def __init__(self, vectors=None, status=200, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else {
            "predictions": [{"embeddings": {"values": vector}} for vector in vectors or []]
        }

    def json(self):
        return self._payload


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def test_vertex_batches_at_five_and_uses_retrieval_request_contract(monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "course-project")
    vectors = [[float(i), 1.0] for i in range(7)]
    session = Session([Response(vectors[:5]), Response(vectors[5:])])
    client = VertexEmbeddingClient(session=session, timeout=12)
    assert client.embed([f"text {i}" for i in range(7)], "RETRIEVAL_DOCUMENT") == vectors
    assert [len(call[1]["json"]["instances"]) for call in session.calls] == [5, 2]
    url, kwargs = session.calls[0]
    assert url == "https://us-central1-aiplatform.googleapis.com/v1/projects/course-project/locations/us-central1/publishers/google/models/text-embedding-005:predict"
    assert kwargs["timeout"] == 12
    assert kwargs["json"]["parameters"] == {"autoTruncate": False}
    assert kwargs["json"]["instances"][0] == {"content": "text 0", "task_type": "RETRIEVAL_DOCUMENT"}


def test_query_task_and_empty_inputs_make_no_extra_requests():
    session = Session([Response([[0.2, 0.8]])])
    client = VertexEmbeddingClient(session=session)
    assert client.embed([], "RETRIEVAL_QUERY") == []
    assert client.embed(["question"], "RETRIEVAL_QUERY") == [[0.2, 0.8]]
    assert session.calls[0][1]["json"]["instances"][0]["task_type"] == "RETRIEVAL_QUERY"


@pytest.mark.parametrize("vectors", [[[math.nan, 1]], [[math.inf, 1]], [[1, 2], [1]], [[]], [["secret", 1]]])
def test_rejects_nonfinite_empty_or_inconsistent_vectors(vectors):
    session = Session([Response(vectors)])
    client = VertexEmbeddingClient(session=session)
    with pytest.raises(EmbeddingError, match="valid|dimension|finite"):
        client.embed(["passage"] * len(vectors), "RETRIEVAL_DOCUMENT")


def test_validates_dimensions_across_batches():
    session = Session([Response([[1, 2]] * 5), Response([[1, 2, 3]])])
    with pytest.raises(EmbeddingError, match="dimension"):
        VertexEmbeddingClient(session=session).embed(["a"] * 6, "RETRIEVAL_DOCUMENT")


@pytest.mark.parametrize("response", [Response(status=403, payload={"error": "secret token"}), RuntimeError("secret credential"), Response([[1, 2]], payload={"predictions": []})])
def test_service_errors_are_clear_and_do_not_expose_credentials(response):
    session = Session([response])
    with pytest.raises(EmbeddingError) as error:
        VertexEmbeddingClient(session=session).embed(["a"], "RETRIEVAL_QUERY")
    assert "secret" not in str(error.value)
    assert "embedding" in str(error.value).lower()


@pytest.mark.parametrize("texts,task", [([""], "RETRIEVAL_QUERY"), (["ok"], "UNSUPPORTED"), ([7], "RETRIEVAL_DOCUMENT")])
def test_invalid_input_fails_before_network(texts, task):
    session = Session([])
    with pytest.raises(ValueError):
        VertexEmbeddingClient(session=session).embed(texts, task)
    assert session.calls == []


def test_default_auth_is_scoped_and_reused(monkeypatch):
    import google.auth
    import google.auth.transport.requests

    credentials = object()
    auth_calls = []
    transport_options = []
    session = Session([Response([[1, 2]]), Response([[2, 1]])])

    def default(**kwargs):
        auth_calls.append(kwargs)
        return credentials, "ignored-project"

    monkeypatch.setattr(google.auth, "default", default)
    def authorized(value, **kwargs):
        transport_options.append(kwargs)
        return session if value is credentials else None
    monkeypatch.setattr(google.auth.transport.requests, "AuthorizedSession", authorized)
    client = VertexEmbeddingClient()
    client.embed(["a"], "RETRIEVAL_QUERY")
    client.embed(["b"], "RETRIEVAL_QUERY")
    assert auth_calls == [{"scopes": ["https://www.googleapis.com/auth/cloud-platform"]}]
    assert transport_options[0].get('max_refresh_attempts') == 0


def test_authentication_failure_is_sanitized(monkeypatch):
    import google.auth

    def fail(**kwargs):
        raise RuntimeError("secret credential path")

    monkeypatch.setattr(google.auth, "default", fail)
    with pytest.raises(EmbeddingError, match="credentials") as error:
        VertexEmbeddingClient().embed(["a"], "RETRIEVAL_QUERY")
    assert "secret" not in str(error.value)


@pytest.fixture
def retry_delays(monkeypatch):
    import embeddings
    delays = []
    monkeypatch.setattr(embeddings, 'sleep', delays.append, raising=False)
    monkeypatch.setattr(embeddings, 'uniform', lambda low, high: 0, raising=False)
    return delays


def test_transient_http_failures_recover_with_bounded_backoff(retry_delays, caplog):
    session = Session([Response(status=429), Response(status=503), Response([[1, 2]])])
    assert VertexEmbeddingClient(session=session).embed(['private query'], 'RETRIEVAL_QUERY') == [[1, 2]]
    assert len(session.calls) == 3
    assert retry_delays == [1, 2]
    assert all(0 < call[1]['timeout'] <= 10 for call in session.calls)
    assert 'private query' not in caplog.text


@pytest.mark.parametrize('status', [400, 401, 403, 404])
def test_permanent_http_failures_are_not_retried(status, retry_delays):
    session = Session([Response(status=status, payload={'error': 'secret credential'})])
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert len(session.calls) == 1 and retry_delays == []
    assert getattr(caught.value, 'http_status', None) == status
    assert getattr(caught.value, 'attempts', None) == 1
    assert getattr(caught.value, 'retryable', None) is False
    assert 'secret' not in str(caught.value)


def test_persistent_transient_failure_keeps_safe_status_after_three_attempts(retry_delays):
    session = Session([Response(status=503, payload={'error': 'secret'}) for _ in range(3)])
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert len(session.calls) == 3 and retry_delays == [1, 2]
    assert getattr(caught.value, 'http_status', None) == 503
    assert getattr(caught.value, 'attempts', None) == 3
    assert getattr(caught.value, 'retryable', None) is True
    assert 'secret' not in str(caught.value)


@pytest.mark.parametrize('kind', ['timeout', 'connection'])
def test_transient_network_errors_can_recover(kind, retry_delays):
    from requests.exceptions import Timeout, ConnectionError
    failure = (Timeout if kind == 'timeout' else ConnectionError)('secret credential')
    session = Session([failure, Response([[1, 2]])])
    assert VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY') == [[1, 2]]
    assert len(session.calls) == 2 and retry_delays == [1]


def test_retry_deadline_includes_request_time_and_backoff(monkeypatch):
    import embeddings
    from requests.exceptions import Timeout
    now = [0.0]
    monkeypatch.setattr(embeddings, 'monotonic', lambda: now[0], raising=False)
    monkeypatch.setattr(embeddings, 'sleep', lambda delay: now.__setitem__(0, now[0] + delay), raising=False)
    monkeypatch.setattr(embeddings, 'uniform', lambda low, high: 0, raising=False)
    class SlowSession:
        def __init__(self): self.timeouts = []
        def post(self, url, **kwargs):
            self.timeouts.append(kwargs['timeout'])
            now[0] += kwargs['timeout']
            raise Timeout('secret')
    session = SlowSession()
    with pytest.raises(EmbeddingError):
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert len(session.timeouts) == 3
    assert session.timeouts == [10, 10, 7]
    assert now[0] <= 30


def test_long_retry_after_is_not_ignored_or_slept_past_deadline(retry_delays):
    response = Response(status=429)
    response.headers = {'Retry-After': '120'}
    session = Session([response])
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert len(session.calls) == 1 and retry_delays == []
    assert getattr(caught.value, 'http_status', None) == 429


def test_invalid_success_payload_is_not_retried_and_is_diagnosable(retry_delays):
    session = Session([Response(payload={'predictions': []})])
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert len(session.calls) == 1 and retry_delays == []
    assert getattr(caught.value, 'code', None) == 'invalid_response'


def test_http_date_retry_after_is_honored(retry_delays):
    from datetime import datetime, timedelta, timezone
    from email.utils import format_datetime
    response = Response(status=429)
    response.headers = {'Retry-After': format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120))}
    session = Session([response])
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert len(session.calls) == 1 and retry_delays == []
    assert getattr(caught.value, 'http_status', None) == 429


def test_response_cleanup_cannot_hide_primary_error_or_leak_text(retry_delays, caplog):
    response = Response(status=503)
    def close(): raise RuntimeError('secret transport credential')
    response.close = close
    session = Session([response, response, response])
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['private question'], 'RETRIEVAL_QUERY')
    assert len(session.calls) == 3
    assert getattr(caught.value, 'http_status', None) == 503
    assert 'secret' not in caplog.text and 'private question' not in caplog.text


def test_safe_diagnostics_whitelist_values_even_on_malformed_errors():
    from embeddings import service_error_details
    error = EmbeddingError('secret credential')
    error.code, error.http_status, error.attempts, error.retryable = ['secret'], 'secret', 'secret', 'secret'
    assert service_error_details(error) == {'code': 'embedding_error', 'http_status': None,
                                            'attempts': 0, 'retryable': False}


def test_late_success_is_rejected_and_transport_gets_remaining_budget(monkeypatch):
    import embeddings
    now = [0.0]
    monkeypatch.setattr(embeddings, 'monotonic', lambda: now[0])
    class LateSession:
        kwargs = None
        def post(self, url, **kwargs):
            self.kwargs = kwargs
            now[0] = 31
            return Response([[1, 2]])
    session = LateSession()
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient(session=session).embed(['question'], 'RETRIEVAL_QUERY')
    assert session.kwargs.get('max_allowed_time') == 30
    assert caught.value.code == 'deadline_exceeded'


def test_real_authorized_transport_does_not_replay_unauthorized_provider_posts(monkeypatch, retry_delays):
    import embeddings
    from types import SimpleNamespace
    import google.auth
    import google.auth.credentials
    import google.auth.transport.requests
    import requests
    original = google.auth.transport.requests.AuthorizedSession
    class Credentials(google.auth.credentials.Credentials):
        refreshes = 0
        def refresh(self, request):
            self.refreshes += 1
            self.token = 'fixture-token'
    credentials = Credentials()
    credentials.token = 'fixture-token'
    class Adapter(requests.adapters.BaseAdapter):
        calls = 0
        def send(self, request, **kwargs):
            self.calls += 1
            response = requests.Response()
            response.status_code, response._content, response.request = 401, b'{}', request
            return response
        def close(self): pass
    adapter = Adapter()
    def authorized(value, **kwargs):
        session = original(value, **kwargs)
        session.mount('https://', adapter)
        return session
    monkeypatch.setattr(google.auth, 'default', lambda **kwargs: (credentials, 'fixture'))
    monkeypatch.setattr(embeddings, 'auth_requests', SimpleNamespace(AuthorizedSession=authorized))
    with pytest.raises(EmbeddingError) as caught:
        VertexEmbeddingClient().embed(['question'], 'RETRIEVAL_QUERY')
    assert adapter.calls == 1 and credentials.refreshes == 0
    assert caught.value.http_status == 401 and caught.value.attempts == 1
