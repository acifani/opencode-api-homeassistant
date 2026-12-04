"""Streaming Chat Completions: SSE client, delta assembly and entities."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import pytest

from custom_components.opencode_api import chat as adapter
from custom_components.opencode_api import client as client_module
from custom_components.opencode_api.client import (
    OpenCodeAuthError,
    OpenCodeBudgetError,
    OpenCodeClient,
    OpenCodeOutageError,
    OpenCodeRateLimitError,
    OpenCodeResponseError,
)

from .test_chat import APIInstance, ChatLog, FakeClient, FakeHass, Tool, UserContent

API_KEY = "oc_sk_stream_key_not_real"
CHAT_URL = "https://opencode.ai/inference/openai/v1/chat/completions"


def chunk(
    delta: dict[str, Any] | None = None,
    finish_reason: str | None = None,
) -> dict[str, Any]:
    """One streamed completion chunk."""
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}],
    }


def text_chunk(text: str) -> dict[str, Any]:
    return chunk({"content": text})


def tool_fragment(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> dict[str, Any]:
    function: dict[str, Any] = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    fragment: dict[str, Any] = {"index": index, "function": function}
    if call_id is not None:
        fragment["id"] = call_id
        fragment["type"] = "function"
    return chunk({"tool_calls": [fragment]})


def sse(*events: Any, done: bool = True) -> str:
    """Encode events (objects or raw strings) as an SSE body."""
    lines = [
        f"data: {event if isinstance(event, str) else json.dumps(event)}\n"
        for event in events
    ]
    if done:
        lines.append("data: [DONE]\n")
    return "\n".join(lines) + "\n"


@dataclass
class _Response:
    status: int = 200
    chunks: tuple[bytes | Exception, ...] = ()
    headers: dict[str, str] = field(
        default_factory=lambda: {"Content-Type": "text/event-stream"}
    )
    charset: str | None = "utf-8"

    @property
    def content(self) -> _Content:
        return _Content(self.chunks)


class _Content:
    def __init__(self, chunks: tuple[bytes | Exception, ...]) -> None:
        self._chunks = chunks

    def iter_chunked(self, size: int) -> _Iterator:
        return _Iterator(self._chunks)


class _Iterator:
    def __init__(self, chunks: tuple[bytes | Exception, ...]) -> None:
        self._chunks = iter(chunks)

    def __aiter__(self) -> _Iterator:
        return self

    async def __anext__(self) -> bytes:
        item = next(self._chunks, None)
        if item is None:
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item


class _Context:
    def __init__(self, response: _Response) -> None:
        self._response = response

    async def __aenter__(self) -> _Response:
        return self._response

    async def __aexit__(self, *exc_info: object) -> bool:
        return False


class _Session:
    def __init__(self, response: _Response) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _Context:
        self.calls.append({"method": method, "url": url, **kwargs})
        return _Context(self.response)


def _body(text: str) -> _Response:
    return _Response(chunks=(text.encode(),))


async def _stream(
    response: _Response, *, plan: str = "payg", session_id: str | None = None
) -> tuple[list[Any], _Session]:
    session = _Session(response)
    client = OpenCodeClient(session, api_key=API_KEY, plan=plan)
    chunks = [
        item
        async for item in client.async_stream_request(
            "chat/completions", {"model": "m", "stream": True}, session_id=session_id
        )
    ]
    return chunks, session


# Client


async def test_text_stream_yields_each_chunk_and_sends_hardened_request() -> None:
    events = [text_chunk("Hel"), text_chunk("lo"), chunk(finish_reason="stop")]

    chunks, session = await _stream(_body(sse(*events)))

    assert chunks == events
    [call] = session.calls
    assert call["method"] == "POST"
    assert call["url"] == CHAT_URL
    assert call["allow_redirects"] is False
    assert call["timeout"].total == 120
    assert call["json"] == {"model": "m", "stream": True}
    assert call["headers"]["Accept"] == "text/event-stream"
    assert call["headers"]["Authorization"] == f"Bearer {API_KEY}"


async def test_go_stream_sends_the_session_header() -> None:
    _, session = await _stream(_body(sse()), plan="go", session_id="conv-1")

    assert session.calls[0]["headers"]["x-opencode-session"] == "conv-1"


def test_go_stream_requires_a_session_and_other_paths_cannot_stream() -> None:
    client = OpenCodeClient(_Session(_Response()), api_key=API_KEY, plan="go")

    with pytest.raises(ValueError, match="x-opencode-session"):
        client.async_stream_request("chat/completions", {})
    with pytest.raises(ValueError, match="streaming"):
        client.async_stream_request("images", {})


async def test_comments_and_other_fields_are_ignored() -> None:
    body = (
        ": keepalive\n\n"
        "event: message\nid: 7\nretry: 100\n"
        'data: {"choices": []}\n\n'
        "data:\n"
        'data:{"n": 1}\r\n'
        "data: [DONE]\n"
    )

    chunks, _ = await _stream(_body(body))

    assert chunks == [{"choices": []}, {"n": 1}]


async def test_lines_split_across_network_chunks_are_reassembled() -> None:
    raw = sse(text_chunk("héllo")).encode()

    chunks, _ = await _stream(
        _Response(chunks=tuple(raw[i : i + 3] for i in range(0, len(raw), 3)))
    )

    assert chunks == [text_chunk("héllo")]


async def test_done_ends_the_stream_and_later_data_is_not_read() -> None:
    body = sse(text_chunk("a")) + 'data: {"late": true}\n'

    chunks, _ = await _stream(_body(body))

    assert chunks == [text_chunk("a")]


async def test_stream_without_done_or_trailing_newline_is_accepted() -> None:
    body = "data: " + json.dumps(chunk(finish_reason="stop"))

    chunks, _ = await _stream(_body(body))

    assert chunks == [chunk(finish_reason="stop")]


@pytest.mark.parametrize("line", ["data: {not json", "data: [1, 2]", "data: 5"])
async def test_malformed_data_is_a_response_error(line: str) -> None:
    with pytest.raises(OpenCodeResponseError):
        await _stream(_body(line + "\n"))


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ({"message": "Policy budget exceeded", "type": "x"}, OpenCodeBudgetError),
        ({"message": "Slow down", "type": "rate_limit_error"}, OpenCodeRateLimitError),
        (
            {"message": "boom secret-detail", "type": "server_error"},
            OpenCodeResponseError,
        ),
        ("plain failure", OpenCodeResponseError),
    ],
)
async def test_mid_stream_error_object_is_classified_without_provider_text(
    error: Any, expected: type[Exception]
) -> None:
    body = sse(text_chunk("a"), {"error": error})

    with pytest.raises(expected) as excinfo:
        await _stream(_body(body))

    assert type(excinfo.value) is expected
    assert "secret-detail" not in str(excinfo.value)
    assert API_KEY not in str(excinfo.value)


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (401, '{"error": {"message": "bad ' + API_KEY + '"}}', OpenCodeAuthError),
        (402, "{}", OpenCodeBudgetError),
        (429, '{"error": {"message": "budget gone"}}', OpenCodeBudgetError),
        (429, '{"error": {"message": "slow"}}', OpenCodeRateLimitError),
        (503, "down", OpenCodeOutageError),
        (418, "teapot", OpenCodeResponseError),
    ],
)
async def test_http_errors_before_the_stream_keep_the_taxonomy(
    status: int, body: str, expected: type[Exception]
) -> None:
    response = _Response(
        status=status,
        chunks=(body.encode(),),
        headers={"Content-Type": "application/json"},
    )

    with pytest.raises(expected) as excinfo:
        await _stream(response)

    assert type(excinfo.value) is expected
    assert API_KEY not in str(excinfo.value)
    assert excinfo.value.__cause__ is None


async def test_oversized_line_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "_MAX_STREAM_LINE_BYTES", 16)

    with pytest.raises(OpenCodeResponseError, match="oversized"):
        await _stream(_body("data: " + "x" * 64))
    with pytest.raises(OpenCodeResponseError, match="oversized"):
        await _stream(_body("data: " + "x" * 64 + "\n"))


async def test_oversized_total_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(client_module, "_MAX_STREAM_BYTES", 100)
    line = ": " + "k" * 40 + "\n"

    with pytest.raises(OpenCodeResponseError, match="oversized"):
        await _stream(_Response(chunks=(line.encode(),) * 3))


@pytest.mark.parametrize(
    "error",
    [aiohttp.ClientPayloadError("x"), TimeoutError()],
)
async def test_failure_while_iterating_is_an_outage(error: Exception) -> None:
    response = _Response(chunks=(sse(text_chunk("a"), done=False).encode(), error))

    with pytest.raises(OpenCodeOutageError) as excinfo:
        await _stream(response)

    assert excinfo.value.__cause__ is error
    assert API_KEY not in str(excinfo.value)


async def test_json_content_type_is_yielded_as_one_body() -> None:
    response = _Response(
        chunks=(b'{"object": "chat.completion", ', b'"choices": []}'),
        headers={"Content-Type": "application/json; charset=utf-8"},
    )

    chunks, _ = await _stream(response)

    assert chunks == [{"object": "chat.completion", "choices": []}]


async def test_json_body_without_content_type_is_yielded_as_one_body() -> None:
    response = _Response(chunks=(b' {"choices": []}',), headers={})

    chunks, _ = await _stream(response)

    assert chunks == [{"choices": []}]


async def test_json_fallback_with_invalid_body_is_a_response_error() -> None:
    response = _Response(
        chunks=(b"nope",), headers={"Content-Type": "application/json"}
    )

    with pytest.raises(OpenCodeResponseError):
        await _stream(response)


# Delta assembly

TOOLS = [
    Tool("set_light", "Set brightness", {"type": "object"}),
    Tool("get_state", "State", {"type": "object"}),
]


def _chat_log() -> Any:
    return ChatLog(
        content=[UserContent("Hi")],
        hass=FakeHass(),
        llm_api=APIInstance(list(TOOLS)),
        conversation_id="s",
    )


async def _run(*chunks: Any) -> list[Any]:
    client = FakeClient(chunks=list(chunks))
    return [d async for d in adapter.async_chat(client, _chat_log(), model="m")]


async def test_content_arrives_as_several_deltas() -> None:
    deltas = await _run(
        chunk({"role": "assistant", "content": ""}),
        text_chunk("Hel"),
        text_chunk("lo "),
        text_chunk("there"),
        chunk(finish_reason="stop"),
    )

    assert deltas == [
        {"role": "assistant"},
        {"content": "Hel"},
        {"content": "lo "},
        {"content": "there"},
    ]


async def test_reasoning_deltas_use_either_field_and_precede_content() -> None:
    deltas = await _run(
        chunk({"reasoning_content": "think"}),
        chunk({"reasoning": " more"}),
        text_chunk("Done"),
        chunk(finish_reason="stop"),
    )

    assert deltas == [
        {"role": "assistant"},
        {"thinking_content": "think"},
        {"thinking_content": " more"},
        {"content": "Done"},
    ]


async def test_usage_only_chunk_and_missing_choices_are_tolerated() -> None:
    deltas = await _run(
        text_chunk("Hi"),
        chunk(finish_reason="stop"),
        {"choices": [], "usage": {"total_tokens": 3}},
        {"usage": {"total_tokens": 3}},
    )

    assert deltas == [{"role": "assistant"}, {"content": "Hi"}]


async def test_one_tool_call_split_across_chunks() -> None:
    deltas = await _run(
        chunk({"role": "assistant", "content": None}),
        tool_fragment(0, call_id="call_1", name="set_light", arguments=""),
        tool_fragment(0, arguments='{"bright'),
        tool_fragment(0, arguments='ness": 50}'),
        chunk(finish_reason="tool_calls"),
    )

    assert deltas == [
        {"role": "assistant"},
        {"tool_calls": [adapter.ToolInput("set_light", {"brightness": 50}, "call_1")]},
    ]


async def test_content_then_tool_call_uses_a_single_role_delta() -> None:
    deltas = await _run(
        text_chunk("Sure"),
        tool_fragment(0, call_id="c", name="get_state", arguments="{}"),
        chunk(finish_reason="tool_calls"),
    )

    assert [list(d) for d in deltas] == [["role"], ["content"], ["tool_calls"]]


async def test_parallel_tool_calls_are_assembled_by_index() -> None:
    deltas = await _run(
        tool_fragment(0, call_id="a", name="set_light", arguments='{"x":'),
        tool_fragment(1, call_id="b", name="get_state", arguments="{}"),
        tool_fragment(0, arguments=" 1}"),
        chunk(finish_reason="tool_calls"),
    )

    assert deltas[-1] == {
        "tool_calls": [
            adapter.ToolInput("set_light", {"x": 1}, "a"),
            adapter.ToolInput("get_state", {}, "b"),
        ]
    }


async def test_repeated_name_and_id_in_later_fragments_are_not_concatenated() -> None:
    deltas = await _run(
        tool_fragment(0, call_id="a", name="set_light", arguments="{"),
        tool_fragment(0, call_id="a", name="set_light", arguments="}"),
        chunk(finish_reason="tool_calls"),
    )

    assert deltas[-1]["tool_calls"] == [adapter.ToolInput("set_light", {}, "a")]


@pytest.mark.parametrize(
    "fragments",
    [
        [tool_fragment(0, call_id="a", name="unknown", arguments="{}")],
        [tool_fragment(0, call_id="a", name="set_light", arguments="[]")],
        [tool_fragment(0, call_id="a", name="set_light", arguments="{oops")],
        [tool_fragment(0, name="set_light", arguments="{}")],
        [
            tool_fragment(0, call_id="a", name="set_light", arguments="{}"),
            tool_fragment(1, call_id="a", name="get_state", arguments="{}"),
        ],
        [
            tool_fragment(0, call_id="a", name="set_light", arguments="{}"),
            tool_fragment(0, call_id="b", arguments="{}"),
        ],
        [tool_fragment(-1, call_id="a", name="set_light", arguments="{}")],
    ],
)
async def test_invalid_tool_calls_never_reach_the_caller(
    fragments: list[Any],
) -> None:
    seen: list[Any] = []
    client = FakeClient(chunks=[*fragments, chunk(finish_reason="tool_calls")])

    with pytest.raises(adapter._InvalidChatCompletion):
        async for delta in adapter.async_chat(client, _chat_log(), model="m"):
            seen.append(delta)

    assert not any("tool_calls" in delta for delta in seen)


async def test_empty_arguments_mean_a_tool_call_without_parameters() -> None:
    deltas = await _run(
        tool_fragment(0, call_id="a", name="get_state", arguments=""),
        chunk(finish_reason="tool_calls"),
    )

    assert deltas[-1] == {"tool_calls": [adapter.ToolInput("get_state", {}, "a")]}


async def test_stream_without_finish_reason_keeps_its_text() -> None:
    """A stream may end without a finish reason; its text is still the reply."""
    deltas = await _run(text_chunk("Hel"), text_chunk("lo"))

    assert deltas == [{"role": "assistant"}, {"content": "Hel"}, {"content": "lo"}]


@pytest.mark.parametrize("reason", ["length", "content_filter"])
async def test_incomplete_finish_reasons_are_rejected(reason: str) -> None:
    with pytest.raises(adapter._InvalidChatCompletion):
        await _run(text_chunk("partial"), chunk(finish_reason=reason))


@pytest.mark.parametrize(
    "chunks",
    [
        [chunk(finish_reason="stop")],
        [chunk({"reasoning_content": "only thoughts"}, finish_reason="stop")],
        [],
        [{"choices": "nope"}],
        [chunk({"role": "user", "content": "x"}, finish_reason="stop")],
        [chunk({"content": 5}, finish_reason="stop")],
    ],
)
async def test_truncated_empty_or_malformed_streams_are_rejected(
    chunks: list[Any],
) -> None:
    with pytest.raises(adapter._InvalidChatCompletion):
        await _run(*chunks)


async def test_complete_json_reply_is_decoded_as_a_single_delta() -> None:
    reply = {
        "object": "chat.completion",
        "choices": [
            {
                "message": {"role": "assistant", "content": "Whole"},
                "finish_reason": "stop",
            }
        ],
    }

    assert await _run(reply) == [{"role": "assistant", "content": "Whole"}]


async def test_complete_reply_after_stream_data_is_rejected() -> None:
    reply = {"choices": [{"message": {"role": "assistant", "content": "x"}}]}

    with pytest.raises(adapter._InvalidChatCompletion):
        await _run(text_chunk("a"), reply)


async def test_provider_errors_pass_through_the_stream() -> None:
    error = OpenCodeOutageError("down")

    with pytest.raises(OpenCodeOutageError):
        await _run(text_chunk("a"), error)


def test_extra_body_cannot_turn_streaming_off() -> None:
    body = adapter.build_payload(
        _chat_log(),
        model="m",
        extra_body={"stream": False, "stream_options": {"include_usage": True}},
    )

    assert body["stream"] is True
    assert "stream_options" not in body


async def test_closing_the_delta_stream_closes_the_client_stream() -> None:
    closed = asyncio.Event()

    class Client:
        async def async_stream_request(self, *args: Any, **kwargs: Any) -> Any:
            try:
                yield text_chunk("a")
                yield text_chunk("b")
            finally:
                closed.set()

    source = adapter.async_chat(Client(), _chat_log(), model="m")  # type: ignore[arg-type]
    assert await anext(source) == {"role": "assistant"}
    await source.aclose()

    assert closed.is_set()
