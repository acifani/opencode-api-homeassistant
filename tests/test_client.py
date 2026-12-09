"""Behavior tests for the OpenCode Console client.

Every request is recorded by a fake aiohttp session, so no test touches the
network or calls real inference.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

import aiohttp
import pytest

from custom_components.opencode_api.client import (
    OPENCODE_SESSION_HEADER,
    USER_AGENT,
    GoUsageWindow,
    OpenCodeAuthError,
    OpenCodeBudgetError,
    OpenCodeClient,
    OpenCodeEntitlementError,
    OpenCodeError,
    OpenCodeForbiddenError,
    OpenCodeOutageError,
    OpenCodePermissionError,
    OpenCodeRateLimitError,
    OpenCodeResponseError,
)
from custom_components.opencode_api.const import PLAN_GO, PLAN_PAYG

API_KEY = "oc_sk_test_key_not_real"
PAYG_BASE = "https://opencode.ai/inference"
GO_BASE = "https://opencode.ai/inference/go"

HA_CONVERSATION_ID = "01ARZ3NDEKTSV4RRFFQ69G5FAV"


@dataclass
class _Call:
    method: str
    url: str
    kwargs: dict[str, Any]


@dataclass
class _FakeResponse:
    status: int = 200
    body: str = "{}"
    headers: dict[str, str] = field(default_factory=dict)
    charset: str | None = "utf-8"
    chunks: tuple[bytes, ...] | None = None

    @property
    def content(self) -> _FakeContent:
        return _FakeContent(self.body.encode(), self.chunks)


class _FakeContent:
    def __init__(self, data: bytes, chunks: tuple[bytes, ...] | None) -> None:
        self._chunks = chunks if chunks is not None else (data,)

    async def iter_chunked(self, size: int) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


class _ResponseContext:
    def __init__(self, response: _FakeResponse) -> None:
        self._response = response

    async def __aenter__(self) -> _FakeResponse:
        return self._response

    async def __aexit__(self, *exc_info: object) -> bool:
        return False


class RecordingSession:
    """Stand-in for aiohttp.ClientSession that records outgoing requests."""

    def __init__(
        self,
        *responses: _FakeResponse,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[_Call] = []
        self._responses = list(responses)
        self._error = error

    def request(self, method: str, url: str, **kwargs: Any) -> _ResponseContext:
        self.calls.append(_Call(method, url, kwargs))
        if self._error is not None:
            raise self._error
        response = self._responses.pop(0) if self._responses else _FakeResponse()
        return _ResponseContext(response)

    @property
    def call(self) -> _Call:
        assert len(self.calls) == 1
        return self.calls[0]


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def make_client(session: RecordingSession, plan: str = PLAN_PAYG) -> OpenCodeClient:
    return OpenCodeClient(session, api_key=API_KEY, plan=plan)


def test_models_gets_plan_url_and_returns_raw_json() -> None:
    raw = {"object": "list", "data": [{"id": "kimi-k3"}]}
    session = RecordingSession(
        _FakeResponse(body='{"object": "list", "data": [{"id": "kimi-k3"}]}')
    )

    result = run(make_client(session).async_models())

    assert result == raw
    call = session.call
    assert call.method == "GET"
    assert call.url == f"{PAYG_BASE}/v1/models"
    assert call.kwargs["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert call.kwargs["headers"]["User-Agent"] == USER_AGENT
    assert call.kwargs["headers"]["Accept"] == "application/json"
    assert "Content-Type" not in call.kwargs["headers"]
    assert API_KEY not in call.url


def test_models_go_uses_go_url() -> None:
    session = RecordingSession(_FakeResponse(body='{"data": []}'))

    run(make_client(session, PLAN_GO).async_models())

    assert session.call.url == f"{GO_BASE}/v1/models"


def test_chat_request_maps_bare_path_and_posts_json() -> None:
    raw = {"id": "chatcmpl-1", "choices": []}
    session = RecordingSession(
        _FakeResponse(body='{"id": "chatcmpl-1", "choices": []}')
    )
    payload = {"model": "kimi-k3", "messages": [{"role": "user", "content": "hi"}]}

    result = run(make_client(session).async_request("chat/completions", payload))

    assert result == raw
    call = session.call
    assert call.method == "POST"
    assert call.url == f"{PAYG_BASE}/openai/v1/chat/completions"
    assert call.kwargs["json"] == payload
    assert call.kwargs["headers"]["Content-Type"] == "application/json"
    assert OPENCODE_SESSION_HEADER not in call.kwargs["headers"]


def test_models_use_a_short_timeout_and_inference_keeps_the_long_one() -> None:
    session = RecordingSession(_FakeResponse(), _FakeResponse())
    client = make_client(session)

    run(client.async_models())
    run(client.async_request("chat/completions", {"model": "kimi-k3"}))

    models_call, chat_call = session.calls
    assert models_call.kwargs["timeout"].total == 10
    assert chat_call.kwargs["timeout"].total == 120


def test_go_chat_forwards_the_supplied_ha_session_on_every_call() -> None:
    session = RecordingSession(_FakeResponse(), _FakeResponse())
    client = make_client(session, PLAN_GO)
    payload = {"model": "kimi-k3"}

    run(
        client.async_request("chat/completions", payload, session_id=HA_CONVERSATION_ID)
    )
    run(
        client.async_request("chat/completions", payload, session_id=HA_CONVERSATION_ID)
    )

    assert [call.url for call in session.calls] == [
        f"{GO_BASE}/openai/v1/chat/completions",
        f"{GO_BASE}/openai/v1/chat/completions",
    ]
    assert [
        call.kwargs["headers"][OPENCODE_SESSION_HEADER] for call in session.calls
    ] == [
        HA_CONVERSATION_ID,
        HA_CONVERSATION_ID,
    ]


def test_go_requires_a_session_for_text_generation() -> None:
    session = RecordingSession()

    with pytest.raises(ValueError, match="x-opencode-session"):
        run(make_client(session, "go").async_request("chat/completions", {}))

    assert session.calls == []


def test_go_decisions_do_not_require_a_session() -> None:
    session = RecordingSession()

    run(
        make_client(session, "go").async_request(
            "decisions", {"model": "gpt-6-luna-decision"}
        )
    )

    call = session.call
    assert call.url == f"{GO_BASE}/openai/v1/decisions"
    assert OPENCODE_SESSION_HEADER not in call.kwargs["headers"]


@pytest.mark.parametrize(
    ("plan", "path"),
    [
        (PLAN_PAYG, "chat/completions"),
        (PLAN_PAYG, "decisions"),
        (PLAN_PAYG, "images"),
        (PLAN_PAYG, "xai/v1/images/generations"),
        (PLAN_PAYG, "xai/v1/images/edits"),
        (PLAN_GO, "decisions"),
    ],
)
def test_only_go_chat_sends_the_session_header(plan: str, path: str) -> None:
    session = RecordingSession()

    run(
        make_client(session, plan).async_request(
            path, {"model": "kimi-k3"}, session_id=HA_CONVERSATION_ID
        )
    )

    assert OPENCODE_SESSION_HEADER not in session.call.kwargs["headers"]


@pytest.mark.parametrize(
    ("path", "url"),
    [
        ("images", f"{PAYG_BASE}/openai/v1/images/generations"),
        ("xai/v1/images/generations", f"{PAYG_BASE}/xai/v1/images/generations"),
        ("xai/v1/images/edits", f"{PAYG_BASE}/xai/v1/images/edits"),
        (
            "google/v1beta/models/gemini-nano-banana-2.1:generateContent",
            f"{PAYG_BASE}/google/v1beta/models/gemini-nano-banana-2.1:generateContent",
        ),
    ],
)
def test_image_request_maps_to_the_official_images_endpoint(
    path: str, url: str
) -> None:
    session = RecordingSession()

    run(make_client(session).async_request(path, {"model": "image-model"}))

    assert session.call.url == url


def test_multi_chunk_body_is_accumulated_to_eof() -> None:
    raw = {"object": "list", "data": [{"id": "kimi-k3", "name": "Kimi K3"}]}
    body = json.dumps(raw).encode()
    pieces = (body[:5], body[5:17], body[17:29], body[29:])
    session = RecordingSession(_FakeResponse(body="", chunks=pieces))

    result = run(make_client(session).async_models())

    assert result == raw


@pytest.mark.parametrize(
    "path",
    [
        "images",
        "xai/v1/images/generations",
        "xai/v1/images/edits",
        "google/v1beta/models/gemini-nano-banana-2.1:generateContent",
    ],
)
def test_image_response_may_exceed_the_text_response_bound(path: str) -> None:
    image_json = json.dumps({"data": [{"b64_json": "A" * (5 * 1024 * 1024)}]})
    session = RecordingSession(_FakeResponse(body=image_json))

    result = run(make_client(session).async_request(path, {"model": "image-model"}))

    assert len(result["data"][0]["b64_json"]) == 5 * 1024 * 1024


@pytest.mark.parametrize(
    "path",
    [
        "openai/v1/chat/completions",
        "embeddings",
        "responses",
        "messages",
        "systemone",
        "google/v1beta/models/:generateContent",
        "google/v1beta/models/../x:generateContent",
        "google/v1beta/models/a/b:generateContent",
        "google/v1beta/models/a?b:generateContent",
        "google/v1beta/models/a%2Fb:generateContent",
    ],
)
def test_unsupported_path_is_rejected_without_a_request(path: str) -> None:
    session = RecordingSession()

    with pytest.raises(ValueError, match="Unsupported OpenCode API path"):
        run(make_client(session).async_request(path, {}))

    assert session.calls == []


@pytest.mark.parametrize(
    ("status", "body", "headers", "expected", "kind"),
    [
        (
            401,
            '{"error": {"message": "Invalid API key"}}',
            {},
            OpenCodeAuthError,
            "auth",
        ),
        (
            403,
            '{"type": "error", "error": {"type": "EntitlementError", "message": "OpenCode Go subscription required."}}',
            {},
            OpenCodeEntitlementError,
            "entitlement",
        ),
        (
            403,
            '{"error": {"message": "This key cannot call models."}}',
            {},
            OpenCodeForbiddenError,
            "forbidden",
        ),
        (
            402,
            '{"error": {"message": "Insufficient account funds"}}',
            {},
            OpenCodeBudgetError,
            "budget",
        ),
        (
            429,
            '{"error": {"message": "Upstream request failed: Policy budget exceeded"}}',
            {},
            OpenCodeBudgetError,
            "budget",
        ),
        (
            429,
            '{"error": {"message": "Too many requests"}}',
            {"Retry-After": "17"},
            OpenCodeRateLimitError,
            "rate_limit",
        ),
        (500, '{"error": {"message": "boom"}}', {}, OpenCodeOutageError, "outage"),
        (503, "", {}, OpenCodeOutageError, "outage"),
        (
            400,
            '{"error": {"message": "bad request"}}',
            {},
            OpenCodeResponseError,
            "response",
        ),
        (
            307,
            "",
            {"Location": "https://elsewhere.example/"},
            OpenCodeResponseError,
            "response",
        ),
    ],
)
def test_http_failures_map_to_distinct_errors(
    status: int,
    body: str,
    headers: dict[str, str],
    expected: type[OpenCodeError],
    kind: str,
) -> None:
    session = RecordingSession(_FakeResponse(status=status, body=body, headers=headers))

    with pytest.raises(expected) as excinfo:
        run(make_client(session).async_request("chat/completions", {}))

    assert excinfo.value.kind == kind
    assert len(session.calls) == 1
    assert session.call.kwargs["allow_redirects"] is False


def test_rate_limit_exposes_retry_after() -> None:
    session = RecordingSession(
        _FakeResponse(
            status=429,
            body='{"error": {"message": "Too many requests"}}',
            headers={"Retry-After": "17"},
        )
    )

    with pytest.raises(OpenCodeRateLimitError) as excinfo:
        run(make_client(session).async_request("chat/completions", {}))

    assert excinfo.value.retry_after == 17
    assert excinfo.value.status == 429


def test_models_403_is_the_documented_permission_failure() -> None:
    session = RecordingSession(
        _FakeResponse(status=403, body='{"error": {"message": "Forbidden"}}')
    )

    with pytest.raises(OpenCodePermissionError) as excinfo:
        run(make_client(session).async_models())

    assert excinfo.value.kind == "permission"
    assert excinfo.value.status == 403


def test_plain_inference_403_is_not_guessed_as_another_cause() -> None:
    session = RecordingSession(
        _FakeResponse(status=403, body='{"error": {"message": "Forbidden"}}')
    )

    with pytest.raises(OpenCodeForbiddenError) as excinfo:
        run(make_client(session).async_request("chat/completions", {}))

    assert not isinstance(
        excinfo.value, (OpenCodeEntitlementError, OpenCodeBudgetError)
    )
    assert excinfo.value.status == 403


def test_entitlement_failure_does_not_fall_back_to_another_plan() -> None:
    session = RecordingSession(
        _FakeResponse(
            status=403,
            body='{"type": "error", "error": {"type": "EntitlementError", "message": "OpenCode Go subscription required."}}',
        )
    )

    with pytest.raises(OpenCodeEntitlementError):
        run(
            make_client(session, "go").async_request(
                "chat/completions", {}, session_id=HA_CONVERSATION_ID
            )
        )

    assert len(session.calls) == 1
    assert session.call.url.startswith(GO_BASE)


@pytest.mark.parametrize(
    "error", [aiohttp.ClientError("connection lost"), TimeoutError()]
)
def test_transport_failures_are_outages(error: Exception) -> None:
    session = RecordingSession(error=error)

    with pytest.raises(OpenCodeOutageError):
        run(make_client(session).async_models())


def test_provider_error_text_never_reaches_the_exception_or_repr() -> None:
    session = RecordingSession(
        _FakeResponse(
            status=401,
            body='{"error": {"message": "bad key oc_sk_test_key_not_real for '
            'the Rossi household"}}',
        )
    )
    client = make_client(session)

    with pytest.raises(OpenCodeAuthError) as excinfo:
        run(client.async_request("chat/completions", {}))

    message = str(excinfo.value)
    assert API_KEY not in message
    assert "Rossi" not in message
    assert "bad key" not in message
    assert "HTTP 401" in message
    assert API_KEY not in repr(client)


def test_url_encoded_credential_echo_never_reaches_the_exception() -> None:
    tricky_key = "oc_sk_a+b/c=d"
    encoded = quote(tricky_key, safe="")
    session = RecordingSession(
        _FakeResponse(
            status=401,
            body=json.dumps({"error": {"message": f"key={encoded}; tenant=Acme"}}),
        )
    )
    client = OpenCodeClient(session, api_key=tricky_key, plan=PLAN_PAYG)

    with pytest.raises(OpenCodeAuthError) as excinfo:
        run(client.async_request("chat/completions", {}))

    message = str(excinfo.value)
    assert tricky_key not in message
    assert encoded not in message
    assert "Acme" not in message


def test_oversized_response_is_rejected_without_reading_it_all() -> None:
    pieces = tuple(b"x" * (1024 * 1024) for _ in range(5))
    session = RecordingSession(_FakeResponse(body="", chunks=pieces))

    with pytest.raises(OpenCodeResponseError, match="oversized"):
        run(make_client(session).async_models())

    assert len(session.calls) == 1


@pytest.mark.parametrize("plan", ["zen", "go-plus", "", None, ["go"]])
def test_unsupported_plan_is_rejected(plan: Any) -> None:
    with pytest.raises(ValueError, match="Unsupported OpenCode plan"):
        OpenCodeClient(RecordingSession(), api_key=API_KEY, plan=plan)


@pytest.mark.parametrize(
    "api_key", ["", "oc_sk_has space", "oc_sk_line\nbreak", "oc_sk_ümlaut"]
)
def test_unsafe_api_key_is_rejected(api_key: str) -> None:
    with pytest.raises(ValueError):
        OpenCodeClient(RecordingSession(), api_key=api_key, plan="payg")


@pytest.mark.parametrize("custom_id", ["Room\r\nX: y", "Café", "a" * 129])
def test_unsafe_custom_id_uses_a_reserved_header_namespace(custom_id: str) -> None:
    session = RecordingSession(_FakeResponse(), _FakeResponse())
    client = make_client(session, PLAN_GO)

    run(client.async_request("chat/completions", {}, session_id=custom_id))
    header = session.call.kwargs["headers"][OPENCODE_SESSION_HEADER]
    assert re.fullmatch(r"ha-sha256:[0-9a-f]{64}", header)

    run(client.async_request("chat/completions", {}, session_id=header))
    second_header = session.calls[1].kwargs["headers"][OPENCODE_SESSION_HEADER]
    assert re.fullmatch(r"ha-sha256:[0-9a-f]{64}", second_header)
    assert second_header != header


GO_USAGE_BODY = {
    "usage": {
        "rolling": {
            "status": "ok",
            "percent": 30,
            "resetsAt": "2026-11-21T15:00:00.000Z",
        },
        "weekly": {
            "status": "rate-limited",
            "percent": 100,
            "resetsAt": "2026-11-23T00:00:00.000Z",
        },
        "monthly": {
            "status": "ok",
            "percent": 50,
            "resetsAt": "2026-12-01T00:00:00.000Z",
        },
    }
}


def test_go_usage_parses_windows() -> None:
    session = RecordingSession(_FakeResponse(body=json.dumps(GO_USAGE_BODY)))

    usage = run(make_client(session, PLAN_GO).async_go_usage())

    assert session.call.method == "GET"
    assert session.call.url == f"{GO_BASE}/v1/usage"
    assert session.call.kwargs["headers"]["Authorization"] == f"Bearer {API_KEY}"
    assert (usage.rolling.status, usage.rolling.percent) == ("ok", 30)
    assert usage.rolling.resets_at == datetime(2026, 11, 21, 15, tzinfo=UTC)
    assert usage.weekly.rate_limited
    assert not usage.monthly.rate_limited
    assert usage.monthly.percent == 50


def test_go_usage_tolerates_missing_and_invalid_fields() -> None:
    body = {
        "usage": {
            "rolling": {"status": "ok", "percent": 5},
            "weekly": {"status": 3, "percent": 140, "resetsAt": "not a date"},
            "monthly": {"percent": True, "resetsAt": "2026-12-01T00:00:00"},
        }
    }
    session = RecordingSession(_FakeResponse(body=json.dumps(body)))

    usage = run(make_client(session, PLAN_GO).async_go_usage())

    assert usage.rolling == GoUsageWindow("ok", 5, None)
    assert usage.weekly == GoUsageWindow(None, None, None)
    assert usage.monthly == GoUsageWindow(None, None, None)


@pytest.mark.parametrize(
    "body", ["[]", "{}", '{"usage": []}', '{"usage": {}}', "", "not json"]
)
def test_go_usage_rejects_malformed_body(body: str) -> None:
    session = RecordingSession(_FakeResponse(body=body))

    with pytest.raises(OpenCodeResponseError):
        run(make_client(session, PLAN_GO).async_go_usage())


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (_FakeResponse(status=401), OpenCodeAuthError),
        (
            _FakeResponse(status=403, body='{"error": {"type": "EntitlementError"}}'),
            OpenCodeEntitlementError,
        ),
        (_FakeResponse(status=403), OpenCodeForbiddenError),
        (_FakeResponse(status=429), OpenCodeRateLimitError),
        (_FakeResponse(status=503), OpenCodeOutageError),
    ],
)
def test_go_usage_maps_http_errors(
    response: _FakeResponse, error: type[OpenCodeError]
) -> None:
    session = RecordingSession(response)

    with pytest.raises(error):
        run(make_client(session, PLAN_GO).async_go_usage())


def test_go_usage_maps_connection_errors() -> None:
    session = RecordingSession(error=aiohttp.ClientConnectionError())

    with pytest.raises(OpenCodeOutageError):
        run(make_client(session, PLAN_GO).async_go_usage())


def test_go_usage_requires_go_plan() -> None:
    session = RecordingSession()

    with pytest.raises(ValueError, match="OpenCode Go"):
        run(make_client(session).async_go_usage())
    assert not session.calls


def test_form_payload_is_posted_as_multipart() -> None:
    session = RecordingSession(_FakeResponse(body='{"text": "hello"}'))
    form = aiohttp.FormData({"model": "gpt-transcribe"})

    body = run(make_client(session).async_request("audio/transcriptions", form))

    assert body == {"text": "hello"}
    call = session.call
    assert call.url == f"{PAYG_BASE}/openai/v1/audio/transcriptions"
    assert call.kwargs["data"] is form
    assert "json" not in call.kwargs
    # aiohttp writes the multipart Content-Type, with its boundary.
    assert "Content-Type" not in call.kwargs["headers"]
