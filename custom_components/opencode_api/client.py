"""Async client for the OpenCode Console inference API.

The client speaks only to the fixed Console endpoints documented at
https://opencode.ai/docs/console/harnesses#base-urls and
https://opencode.ai/docs/console/api/inference. It never retries, never
falls back to another plan's URL, and never puts the API key anywhere except
the Authorization header. Provider-supplied error text is parsed only to pick
a safe error class; it is never copied into an exception or a log.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import Any, Protocol, override

import aiohttp

from .const import PLAN_GO, PLAN_PAYG, Plan

__all__ = [
    "INTEGRATION_VERSION",
    "OPENCODE_SESSION_HEADER",
    "USER_AGENT",
    "GoUsage",
    "GoUsageWindow",
    "OpenCodeAuthError",
    "OpenCodeBudgetError",
    "OpenCodeClient",
    "OpenCodeEntitlementError",
    "OpenCodeError",
    "OpenCodeForbiddenError",
    "OpenCodeOutageError",
    "OpenCodePermissionError",
    "OpenCodeRateLimitError",
    "OpenCodeResponseError",
]

INTEGRATION_VERSION = "0.5.0"
USER_AGENT = f"opencode-api-homeassistant/{INTEGRATION_VERSION}"
OPENCODE_SESSION_HEADER = "x-opencode-session"

_API_ORIGIN = "https://opencode.ai"
# The model list backs setup and config-flow validation, and Go usage backs
# setup, so a hung endpoint must fail fast; inference can take much longer.
_MODELS_TIMEOUT = aiohttp.ClientTimeout(total=10)
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=120)
# A reasoning model can stream for minutes, so silence ends a stream, not its
# length. The total still bounds what one request can cost.
_STREAM_TIMEOUT = aiohttp.ClientTimeout(total=600, sock_connect=120, sock_read=120)
# https://opencode.ai/docs/console/go#usage
_GO_USAGE_PATH = "v1/usage"
_GO_USAGE_WINDOWS = ("rolling", "weekly", "monthly")

# The Console docs serve pay-as-you-go and Go from different base URLs. Go,
# Go Plus and Go Teams all use the Go URL.
_BASE_URLS: dict[Plan, str] = {
    PLAN_PAYG: f"{_API_ORIGIN}/inference",
    PLAN_GO: f"{_API_ORIGIN}/inference/go",
}

# Image JSON carries base64, so its bound is larger than a text response's:
# 32 MiB of JSON carries about 24 MiB of decoded image, while a text response
# needs only a few MiB.
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024
_MAX_IMAGE_RESPONSE_BYTES = 32 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
# A streamed reply carries many small chunks, so its total bound is larger than
# a single text response's, while one SSE line stays small.
_MAX_STREAM_BYTES = 8 * 1024 * 1024
_MAX_STREAM_LINE_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class _Endpoint:
    path: str
    max_bytes: int = _MAX_RESPONSE_BYTES
    requires_session: bool = False
    streams: bool = False


# Aliases callers pass to async_request. Only endpoints the integration calls
# are listed.
_ENDPOINTS: dict[str, _Endpoint] = {
    "chat/completions": _Endpoint(
        "openai/v1/chat/completions", requires_session=True, streams=True
    ),
    "decisions": _Endpoint("openai/v1/decisions"),
    "images": _Endpoint("openai/v1/images/generations", _MAX_IMAGE_RESPONSE_BYTES),
    "xai/v1/images/generations": _Endpoint(
        "xai/v1/images/generations", _MAX_IMAGE_RESPONSE_BYTES
    ),
    "xai/v1/images/edits": _Endpoint("xai/v1/images/edits", _MAX_IMAGE_RESPONSE_BYTES),
    "audio/transcriptions": _Endpoint("openai/v1/audio/transcriptions"),
}

# Google puts the model ID in the path, so it cannot be a fixed alias. The ID
# pattern keeps path separators, queries and escapes out of the URL.
_GOOGLE_GENERATE_CONTENT_PATH = re.compile(
    r"google/v1beta/models/[A-Za-z0-9][A-Za-z0-9._-]{0,127}:generateContent"
)

_SESSION_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_ENCODED_CONVERSATION_PREFIX = "ha-sha256:"


@dataclass(frozen=True, slots=True)
class GoUsageWindow:
    """One OpenCode Go usage meter.

    Every field is None when the response omitted it or sent an unusable value.
    """

    status: str | None
    percent: int | None
    resets_at: datetime | None

    @property
    def rate_limited(self) -> bool:
        return self.status == "rate-limited"


@dataclass(frozen=True, slots=True)
class GoUsage:
    """The three OpenCode Go usage meters: 5-hour, weekly and monthly."""

    rolling: GoUsageWindow
    weekly: GoUsageWindow
    monthly: GoUsageWindow

    @classmethod
    def from_response(cls, body: Any) -> GoUsage:
        """Parse the usage endpoint body, raising OpenCodeResponseError if unusable."""
        usage = body.get("usage") if isinstance(body, dict) else None
        if not isinstance(usage, dict) or not any(
            isinstance(usage.get(name), dict) for name in _GO_USAGE_WINDOWS
        ):
            raise OpenCodeResponseError("OpenCode returned an unusable usage response")
        return cls(
            rolling=_parse_usage_window(usage.get("rolling")),
            weekly=_parse_usage_window(usage.get("weekly")),
            monthly=_parse_usage_window(usage.get("monthly")),
        )


def _parse_usage_window(raw: Any) -> GoUsageWindow:
    if not isinstance(raw, dict):
        return GoUsageWindow(None, None, None)
    status = raw.get("status")
    percent = raw.get("percent")
    if isinstance(percent, float) and percent.is_integer():
        percent = int(percent)
    if (
        isinstance(percent, bool)
        or not isinstance(percent, int)
        or not 0 <= percent <= 100
    ):
        percent = None
    resets_at = None
    raw_resets_at = raw.get("resetsAt")
    if isinstance(raw_resets_at, str):
        try:
            resets_at = datetime.fromisoformat(raw_resets_at)
        except ValueError:
            resets_at = None
        else:
            resets_at = None if resets_at.tzinfo is None else resets_at.astimezone(UTC)
    return GoUsageWindow(
        status=status if isinstance(status, str) else None,
        percent=percent,
        resets_at=resets_at,
    )


class _HTTPSession(Protocol):
    """The one ClientSession method this client uses."""

    def request(self, method: str, url: str, **kwargs: Any) -> Any: ...


class OpenCodeError(Exception):
    """Base error for every OpenCode API failure.

    ``kind`` is the stable category callers branch on: ``auth``,
    ``permission``, ``entitlement``, ``forbidden``, ``budget``,
    ``rate_limit``, ``outage`` or ``response``.
    """

    kind = "error"

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class OpenCodeAuthError(OpenCodeError):
    """HTTP 401: the key is missing, expired or revoked."""

    kind = "auth"


class OpenCodePermissionError(OpenCodeError):
    """HTTP 403 on the model list, which the docs define as a key without
    Models › Read permission."""

    kind = "permission"


class OpenCodeEntitlementError(OpenCodeError):
    """HTTP 403 whose body names an EntitlementError, for example a Go key
    on a workspace without an active Go subscription."""

    kind = "entitlement"


class OpenCodeForbiddenError(OpenCodeError):
    """HTTP 403 on inference that the server did not classify.

    The docs give no way to tell a scope failure from a model or region
    restriction here, so this error reports a generic refusal and keeps the
    server text out of the message.
    """

    kind = "forbidden"


class OpenCodeBudgetError(OpenCodeError):
    """HTTP 402, or a 429 from a budget policy, meaning spend is exhausted."""

    kind = "budget"


class OpenCodeRateLimitError(OpenCodeError):
    """HTTP 429 other than a budget policy failure."""

    kind = "rate_limit"

    def __init__(
        self,
        message: str,
        *,
        status: int = 429,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message, status=status)
        self.retry_after = retry_after


class OpenCodeOutageError(OpenCodeError):
    """A 5xx response, a connection failure, or a timeout."""

    kind = "outage"


class OpenCodeResponseError(OpenCodeError):
    """Any other unclassified HTTP or payload failure."""

    kind = "response"


class OpenCodeClient:
    """Send requests to the OpenCode Console inference API.

    ``session`` is an aiohttp ClientSession owned by the caller (in Home
    Assistant, the shared session from ``async_get_clientsession``). The
    client never closes it.
    """

    def __init__(
        self,
        session: _HTTPSession,
        *,
        api_key: str,
        plan: str,
    ) -> None:
        if not isinstance(api_key, str) or not api_key:
            raise ValueError("An OpenCode API key is required")
        if any(ord(char) < 33 or ord(char) > 126 for char in api_key):
            raise ValueError(
                "The OpenCode API key must be printable ASCII without whitespace"
            )
        if not isinstance(plan, str) or plan not in _BASE_URLS:
            allowed = ", ".join(sorted(_BASE_URLS))
            raise ValueError(f"Unsupported OpenCode plan {plan!r}; use {allowed}")
        self._plan: Plan = plan
        self._session = session
        self._api_key = api_key

    @override
    def __repr__(self) -> str:
        return f"OpenCodeClient(plan={self._plan!r})"

    async def async_models(self) -> Any:
        """GET the plan's model list and return the raw JSON body."""
        url = f"{_BASE_URLS[self._plan]}/v1/models"
        return await self._async_request(
            "GET", url, headers=self._headers(), is_models=True
        )

    async def async_go_usage(self) -> GoUsage:
        """GET the Go usage meters; only Go profiles have this endpoint.

        Documented at https://opencode.ai/docs/console/go#usage. A 403 without an
        EntitlementError body is reported as a forbidden error.
        """
        if self._plan != PLAN_GO:
            raise ValueError("Usage meters are only available on OpenCode Go")
        url = f"{_BASE_URLS[PLAN_GO]}/{_GO_USAGE_PATH}"
        body = await self._async_request(
            "GET", url, headers=self._headers(), request_timeout=_MODELS_TIMEOUT
        )
        return GoUsage.from_response(body)

    async def async_request(
        self,
        path: str,
        payload: Mapping[str, Any] | aiohttp.FormData,
        *,
        session_id: str | None = None,
    ) -> Any:
        """POST a JSON payload or multipart form to a bare API path.

        Returns the raw JSON body. For Go chat, pass the Home Assistant
        conversation ID on every turn. Other endpoints do not send a session
        header.
        """
        is_form = isinstance(payload, aiohttp.FormData)
        if not is_form and not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping or a form")
        endpoint = self._resolve_endpoint(path)
        headers = self._post_headers(endpoint, session_id)
        if is_form:
            # aiohttp writes the multipart Content-Type, with its boundary.
            del headers["Content-Type"]
        url = f"{_BASE_URLS[self._plan]}/{endpoint.path}"
        return await self._async_request(
            "POST",
            url,
            headers=headers,
            payload=payload if is_form else dict(payload),
            max_bytes=endpoint.max_bytes,
        )

    def async_stream_request(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        session_id: str | None = None,
    ) -> AsyncGenerator[Any]:
        """POST a streaming Chat Completions request and iterate its JSON chunks.

        Arguments are validated when this is called; network errors surface
        while iterating. Should the server ignore ``stream`` and answer with a
        JSON body, that body is yielded once as the only chunk.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        endpoint = self._resolve_endpoint(path)
        if not endpoint.streams:
            raise ValueError(f"OpenCode API path {path!r} does not support streaming")
        headers = self._post_headers(endpoint, session_id)
        headers["Accept"] = "text/event-stream"
        url = f"{_BASE_URLS[self._plan]}/{endpoint.path}"
        return self._async_stream(url, headers, dict(payload), endpoint.max_bytes)

    def _post_headers(
        self, endpoint: _Endpoint, session_id: str | None
    ) -> dict[str, str]:
        headers = self._headers(content_type="application/json")
        if self._plan == PLAN_GO and endpoint.requires_session:
            if session_id is None:
                raise ValueError(
                    "OpenCode Go requires a stable x-opencode-session for this endpoint"
                )
            headers[OPENCODE_SESSION_HEADER] = _session_header_value(session_id)
        return headers

    def _headers(self, *, content_type: str | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        }
        if content_type is not None:
            headers["Content-Type"] = content_type
        return headers

    @staticmethod
    def _resolve_endpoint(path: str) -> _Endpoint:
        if not isinstance(path, str):
            raise TypeError("path must be a string")
        key = path.strip().strip("/")
        if _GOOGLE_GENERATE_CONTENT_PATH.fullmatch(key):
            return _Endpoint(key, _MAX_IMAGE_RESPONSE_BYTES)
        try:
            return _ENDPOINTS[key]
        except KeyError:
            allowed = ", ".join(sorted(_ENDPOINTS))
            raise ValueError(
                f"Unsupported OpenCode API path {path!r}; use {allowed}"
            ) from None

    async def _async_request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str],
        payload: Mapping[str, Any] | aiohttp.FormData | None = None,
        is_models: bool = False,
        max_bytes: int = _MAX_RESPONSE_BYTES,
        request_timeout: aiohttp.ClientTimeout | None = None,
    ) -> Any:
        try:
            async with self._session.request(
                method,
                url,
                headers=headers,
                timeout=request_timeout
                or (_MODELS_TIMEOUT if is_models else _REQUEST_TIMEOUT),
                allow_redirects=False,
                **(
                    {"data": payload}
                    if isinstance(payload, aiohttp.FormData)
                    else {"json": payload}
                ),
            ) as response:
                raw = await _read_bounded(response, max_bytes)
                body = raw.decode(response.charset or "utf-8", errors="replace")
                if not 200 <= response.status < 300:
                    raise self._error(
                        response.status,
                        response.headers,
                        body,
                        is_models=is_models,
                    )
                if not body.strip():
                    return None
                try:
                    return json.loads(body)
                except ValueError:
                    raise OpenCodeResponseError(
                        "OpenCode returned a response that was not JSON",
                        status=response.status,
                    ) from None
        except (aiohttp.ClientError, TimeoutError) as err:
            raise OpenCodeOutageError("Could not reach the OpenCode API") from err

    async def _async_stream(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        max_bytes: int,
    ) -> AsyncGenerator[Any]:
        try:
            async with self._session.request(
                "POST",
                url,
                headers=headers,
                json=payload,
                timeout=_STREAM_TIMEOUT,
                allow_redirects=False,
            ) as response:
                if not 200 <= response.status < 300:
                    raw = await _read_bounded(response, max_bytes)
                    raise self._error(
                        response.status,
                        response.headers,
                        raw.decode(response.charset or "utf-8", errors="replace"),
                        is_models=False,
                    )
                chunks = response.content.iter_chunked(_READ_CHUNK_BYTES)
                first = await anext(chunks, b"")
                content_type = response.headers.get("Content-Type", "").lower()
                # A server that ignored ``stream`` answers with one JSON body.
                # A missing Content-Type is told apart by the body's first byte.
                if "application/json" in content_type or (
                    "text/event-stream" not in content_type
                    and first.lstrip().startswith(b"{")
                ):
                    raw = await _collect(first, chunks, max_bytes, response.status)
                    try:
                        body = json.loads(raw.decode("utf-8", errors="replace"))
                    except ValueError:
                        raise OpenCodeResponseError(
                            "OpenCode returned a response that was not JSON",
                            status=response.status,
                        ) from None
                    yield body
                    return
                async with aclosing(
                    _sse_lines(first, chunks, response.status)
                ) as lines:
                    async for line in lines:
                        chunk = _parse_sse_line(line, response.status)
                        if chunk is _DONE:
                            return
                        if chunk is not None:
                            yield chunk
        except (aiohttp.ClientError, TimeoutError) as err:
            raise OpenCodeOutageError("Could not reach the OpenCode API") from err

    def _error(
        self,
        status: int,
        response_headers: Mapping[str, str],
        body: str,
        *,
        is_models: bool,
    ) -> OpenCodeError:
        error_type, is_budget = _error_hints(body)

        # Provider-supplied text never reaches the message, the log or the
        # exception chain. The classification alone drives what the caller
        # tells the user; this keeps echoed keys and household data out.
        if status == 401:
            return OpenCodeAuthError(
                "OpenCode rejected the API key (HTTP 401). "
                "Create or paste a current key.",
                status=status,
            )
        if status == 403:
            if error_type == "EntitlementError":
                return OpenCodeEntitlementError(
                    "The workspace does not have the subscription this plan needs "
                    "(HTTP 403).",
                    status=status,
                )
            if is_models:
                return OpenCodePermissionError(
                    "The API key cannot list models (HTTP 403). "
                    "Grant Models › Read permission in the OpenCode Console.",
                    status=status,
                )
            return OpenCodeForbiddenError(
                "OpenCode refused the request (HTTP 403). "
                "Check the key's scope and the selected plan.",
                status=status,
            )
        if status == 402:
            return OpenCodeBudgetError(
                "The account's budget or credits are exhausted (HTTP 402). "
                "Top up or raise the budget in the OpenCode Console.",
                status=status,
            )
        if status == 429:
            if is_budget:
                return OpenCodeBudgetError(
                    "The OpenCode budget or allowance is exhausted (HTTP 429). "
                    "Top up or raise the budget in the OpenCode Console.",
                    status=status,
                )
            return OpenCodeRateLimitError(
                "OpenCode rate limit reached (HTTP 429). Retry later.",
                status=status,
                retry_after=_retry_after(response_headers),
            )
        if status >= 500:
            return OpenCodeOutageError(
                f"OpenCode is unavailable (HTTP {status}). Retry later.",
                status=status,
            )
        return OpenCodeResponseError(
            f"OpenCode request failed (HTTP {status}).", status=status
        )


def _session_header_value(conversation_id: str) -> str:
    """Keep HA IDs verbatim when safe and outside the encoding namespace."""
    if not conversation_id.startswith(
        _ENCODED_CONVERSATION_PREFIX
    ) and _SESSION_ID_PATTERN.fullmatch(conversation_id):
        return conversation_id
    digest = sha256(conversation_id.encode(errors="surrogatepass")).hexdigest()
    return f"{_ENCODED_CONVERSATION_PREFIX}{digest}"


def _retry_after(headers: Mapping[str, str]) -> int | None:
    value = headers.get("Retry-After")
    if value is None:
        return None
    try:
        seconds = int(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


async def _read_bounded(response: Any, limit: int) -> bytes:
    """Accumulate a response to EOF, refusing one larger than ``limit``.

    ``StreamReader.read(n)`` may return a partial chunk, so the read loops
    through ``iter_chunked`` until EOF instead of trusting a single call.
    """
    chunks: list[bytes] = []
    total = 0
    async for chunk in response.content.iter_chunked(_READ_CHUNK_BYTES):
        total += len(chunk)
        if total > limit:
            raise OpenCodeResponseError(
                "OpenCode returned an oversized response", status=response.status
            )
        chunks.append(chunk)
    return b"".join(chunks)


_DONE: Any = object()


async def _collect(
    first: bytes, chunks: AsyncIterator[bytes], limit: int, status: int
) -> bytes:
    """Join the remaining chunks after ``first``, refusing more than ``limit``."""
    parts = [first]
    total = len(first)
    async for chunk in chunks:
        total += len(chunk)
        if total > limit:
            raise OpenCodeResponseError(
                "OpenCode returned an oversized response", status=status
            )
        parts.append(chunk)
    return b"".join(parts)


async def _sse_lines(
    first: bytes, chunks: AsyncIterator[bytes], status: int
) -> AsyncGenerator[bytes]:
    """Split a byte stream into lines, bounding both one line and the total."""
    buffer = bytearray()
    total = 0

    pending: bytes | None = first or None
    while True:
        if pending is not None:
            chunk, pending = pending, None
        else:
            chunk = await anext(chunks, None)
            if chunk is None:
                break
        total += len(chunk)
        if total > _MAX_STREAM_BYTES:
            raise OpenCodeResponseError(
                "OpenCode returned an oversized response", status=status
            )
        buffer += chunk
        while (newline := buffer.find(b"\n")) >= 0:
            line = bytes(buffer[:newline])
            del buffer[: newline + 1]
            if len(line) > _MAX_STREAM_LINE_BYTES:
                raise _oversized_line(status)
            yield line.rstrip(b"\r")
        if len(buffer) > _MAX_STREAM_LINE_BYTES:
            raise _oversized_line(status)
    if buffer:
        yield bytes(buffer).rstrip(b"\r")


def _oversized_line(status: int) -> OpenCodeResponseError:
    return OpenCodeResponseError("OpenCode streamed an oversized line", status=status)


def _parse_sse_line(line: bytes, status: int) -> Any:
    """Return the JSON object of a ``data:`` line, ``_DONE``, or None to skip.

    Every ``data:`` line is parsed on its own rather than joined with its
    neighbours: Chat Completions servers send one JSON object per event.
    Comments and the ``event``, ``id`` and ``retry`` fields carry nothing the
    adapter uses.
    """
    if not line.startswith(b"data:"):
        return None
    text = line[5:].decode("utf-8", errors="replace").strip()
    if not text:
        return None
    if text == "[DONE]":
        return _DONE
    try:
        chunk = json.loads(text)
    except ValueError:
        raise OpenCodeResponseError(
            "OpenCode streamed a chunk that was not JSON", status=status
        ) from None
    if not isinstance(chunk, dict):
        raise OpenCodeResponseError(
            "OpenCode streamed a chunk that was not an object", status=status
        )
    if chunk.get("error"):
        raise _stream_error(text, status)
    return chunk


def _stream_error(text: str, status: int) -> OpenCodeError:
    """Classify an error object sent inside a 200 stream.

    The HTTP status was already 2xx, so only the body can say what happened:
    a budget message is a budget error, a rate-limit type is a rate-limit
    error, and anything else is an unclassified response failure. Provider
    text is dropped, as it is for HTTP errors.
    """
    error_type, is_budget = _error_hints(text)
    if is_budget:
        return OpenCodeBudgetError(
            "The OpenCode budget or allowance is exhausted (reported mid-stream). "
            "Top up or raise the budget in the OpenCode Console.",
            status=status,
        )
    if "ratelimit" in error_type.lower().replace("_", "").replace("-", ""):
        return OpenCodeRateLimitError(
            "OpenCode rate limit reached (reported mid-stream). Retry later.",
            status=status,
        )
    return OpenCodeResponseError(
        "OpenCode reported an error mid-stream.", status=status
    )


def _error_hints(body: str) -> tuple[str, bool]:
    """Classify an error body without keeping or copying its text.

    Returns the structured error type and whether the message names a budget
    policy. The provider text is discarded; it is never put in an exception or
    a log.
    """
    error_type = ""
    message = ""
    try:
        parsed = json.loads(body)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict):
            message = _as_text(error.get("message"))
            error_type = _as_text(error.get("type"))
        elif isinstance(error, str):
            message = error
        if not message:
            message = _as_text(parsed.get("message"))
        if not error_type:
            top_level = _as_text(parsed.get("type"))
            error_type = "" if top_level == "error" else top_level
    if not message:
        message = body
    return error_type, "budget" in message.lower()


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else ""
