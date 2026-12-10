"""Vertex text embeddings with bounded requests and sanitized service errors."""

from __future__ import annotations

import math
import os
import re
import logging
from random import uniform
from time import monotonic, sleep, time
from email.utils import parsedate_to_datetime

import google.auth
from google.auth.transport import requests as auth_requests
from requests.exceptions import ConnectionError, Timeout, SSLError


DEFAULT_EMBEDDING_MODEL = "text-embedding-005"
MAX_ATTEMPTS = 3
RETRY_BUDGET_SECONDS = 30
RETRYABLE_HTTP = {408, 429, 500, 502, 503, 504}
logger = logging.getLogger(__name__)


def retry_after_seconds(header):
    """Read an HTTP Retry-After delay or date without trusting the header text."""
    try:
        seconds = float(header)
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(header).timestamp() - time()
        except (TypeError, ValueError, OverflowError, OSError):
            return 0.0
    return seconds if math.isfinite(seconds) and seconds >= 0 else 0.0


class EmbeddingError(RuntimeError):
    """A safe, user-visible embedding failure."""

    def __init__(self, message, *, code='embedding_error', http_status=None, attempts=0, retryable=False):
        super().__init__(message)
        self.code, self.http_status = code, http_status
        self.attempts, self.retryable = attempts, retryable


def service_error_details(error):
    """Only fixed categories/counts cross the HTTP boundary, never exception text."""
    if not isinstance(error, EmbeddingError):
        return None
    allowed = {'embedding_error', 'http_error', 'timeout', 'connection_error',
               'credentials_unavailable', 'invalid_response', 'deadline_exceeded', 'invalid_query_embedding'}
    status, attempts = error.http_status, error.attempts
    return {'code': error.code if isinstance(error.code, str) and error.code in allowed else 'embedding_error',
            'http_status': status if type(status) is int and 100 <= status <= 599 else None,
            'attempts': attempts if type(attempts) is int and 0 <= attempts <= MAX_ATTEMPTS else 0,
            'retryable': error.retryable is True}


def validate_vectors(vectors, *, count=None, dimension=None):
    """Return finite numeric vectors of a consistent, nonempty dimension."""
    if not isinstance(vectors, (list, tuple)) or (count is not None and len(vectors) != count):
        raise EmbeddingError("Embedding response has an invalid number of vectors.")
    checked = []
    expected = dimension
    for vector in vectors:
        if not isinstance(vector, (list, tuple)) or not vector:
            raise EmbeddingError("Embedding vectors must have a valid nonempty dimension.")
        if expected is None:
            expected = len(vector)
        if len(vector) != expected:
            raise EmbeddingError("Embedding vectors have inconsistent dimensions.")
        try:
            values = [float(value) for value in vector]
        except (TypeError, ValueError, OverflowError):
            raise EmbeddingError("Embedding vectors must contain valid finite numbers.") from None
        if not all(math.isfinite(value) for value in values):
            raise EmbeddingError("Embedding vectors must contain valid finite numbers.")
        checked.append(values)
    return checked


class VertexEmbeddingClient:
    """Lazy ADC-authenticated HTTPS client for the Vertex embedding endpoint."""

    def __init__(self, project=None, location="us-central1", model=DEFAULT_EMBEDDING_MODEL,
                 *, session=None, timeout=10):
        self.project = project or os.getenv("GOOGLE_CLOUD_PROJECT") or "ieor-4570-f26-yt2979"
        self.location = location
        self.model = model
        if any(not isinstance(part, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]+", part)
               for part in (self.project, self.location, self.model)):
            raise ValueError("Use valid Vertex project, location, and embedding model identifiers.")
        if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Embedding timeout must be a positive number.")
        self.timeout = timeout
        self._session = session

    def _authorized_session(self):
        if self._session is None:
            try:
                credentials, _ = google.auth.default(
                    scopes=["https://www.googleapis.com/auth/cloud-platform"]
                )
                # Keep provider POST counts owned by this retry loop. Normal
                # pre-request credential refresh still works; a returned 401 is final.
                self._session = auth_requests.AuthorizedSession(credentials, max_refresh_attempts=0)
            except Exception:
                raise EmbeddingError("Vertex embedding credentials are unavailable. Configure application default credentials.",
                                     code='credentials_unavailable') from None
        return self._session

    def _predict(self, session, endpoint, payload, count, dimension):
        deadline = monotonic() + RETRY_BUDGET_SECONDS
        for attempt in range(1, MAX_ATTEMPTS + 1):
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise EmbeddingError('Vertex embedding retry deadline reached.', code='deadline_exceeded',
                                     attempts=attempt - 1, retryable=True)
            response = None
            retry_after = 0.0
            try:
                response = session.post(endpoint, json=payload, timeout=min(self.timeout, remaining),
                                        max_allowed_time=remaining)
                if monotonic() >= deadline:
                    raise EmbeddingError('Vertex embedding retry deadline reached.', code='deadline_exceeded',
                                         attempts=attempt, retryable=True)
                status = response.status_code
                if type(status) is int and 200 <= status < 300:
                    try:
                        predictions = response.json()['predictions']
                        vectors = [prediction['embeddings']['values'] for prediction in predictions]
                        return validate_vectors(vectors, count=count, dimension=dimension)
                    except Exception:
                        raise EmbeddingError('Vertex embedding response has invalid vectors or dimensions.',
                                             code='invalid_response', attempts=attempt) from None
                safe_status = status if type(status) is int and 100 <= status <= 599 else None
                error = EmbeddingError(f'Vertex embedding request failed (HTTP {safe_status or "unknown"}).',
                                       code='http_error', http_status=safe_status, attempts=attempt,
                                       retryable=safe_status in RETRYABLE_HTTP)
                retry_after = retry_after_seconds(getattr(response, 'headers', {}).get('Retry-After', 0))
            except Timeout:
                error = EmbeddingError('Vertex embedding request timed out.', code='timeout',
                                       attempts=attempt, retryable=True)
            except SSLError:
                error = EmbeddingError('Vertex embedding connection could not be verified.',
                                       code='connection_error', attempts=attempt)
            except ConnectionError:
                error = EmbeddingError('Vertex embedding connection failed.', code='connection_error',
                                       attempts=attempt, retryable=True)
            except EmbeddingError:
                raise
            except Exception:
                raise EmbeddingError('Vertex embedding request failed or returned an invalid response.',
                                     code='invalid_response', attempts=attempt) from None
            finally:
                close = getattr(response, 'close', None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        logger.warning('embedding_response_cleanup_failed')
            if not error.retryable or attempt == MAX_ATTEMPTS:
                raise error from None
            delay = max(2 ** (attempt - 1) + uniform(0, .25), retry_after)
            if delay >= deadline - monotonic():
                raise error from None
            logger.warning('embedding_retry code=%s http_status=%s attempt=%s',
                           error.code, error.http_status, attempt)
            sleep(delay)

    def embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if task_type not in {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"}:
            raise ValueError("Use a RETRIEVAL_DOCUMENT or RETRIEVAL_QUERY embedding task.")
        if not isinstance(texts, list) or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be a list of nonempty text strings.")
        if not texts:
            return []
        endpoint = (
            f"https://{self.location}-aiplatform.googleapis.com/v1/projects/{self.project}"
            f"/locations/{self.location}/publishers/google/models/{self.model}:predict"
        )
        session = self._authorized_session()
        vectors = []
        dimension = None
        for offset in range(0, len(texts), 5):
            batch = texts[offset:offset + 5]
            payload = {
                "instances": [{"content": text, "task_type": task_type} for text in batch],
                "parameters": {"autoTruncate": False},
            }
            checked = self._predict(session, endpoint, payload, len(batch), dimension)
            dimension = len(checked[0])
            vectors.extend(checked)
        return vectors
