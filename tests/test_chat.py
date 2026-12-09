from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.llm import ToolInput

from custom_components.opencode_api import chat as adapter
from custom_components.opencode_api import media
from custom_components.opencode_api.client import (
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
from custom_components.opencode_api.media import AttachmentError


@dataclass
class SystemContent:
    content: str
    role: str = "system"


@dataclass
class Attachment:
    path: Path
    mime_type: str | None
    media_content_id: str = ""


@dataclass
class UserContent:
    content: str
    attachments: list[Attachment] | None = None
    role: str = "user"


@dataclass
class ToolResult:
    data: dict[str, Any]
    error: bool = False


@dataclass
class ToolResultContent:
    tool_call_id: str
    tool_name: str
    result: ToolResult
    role: str = "tool_result"


@dataclass
class AssistantContent:
    content: str | None
    tool_calls: list[Any] | None = None
    role: str = "assistant"


@dataclass
class Tool:
    name: str
    description: str | None
    parameters: dict[str, Any]


@dataclass
class APIInstance:
    tools: list[Tool]
    custom_serializer: Any = None


@dataclass
class ChatLog:
    content: list[Any]
    hass: Any
    llm_api: APIInstance | None = None
    conversation_id: str = "conversation-1"


class FakeHass:
    def __init__(self) -> None:
        self.executor_calls = 0

    async def async_add_executor_job(self, target: Any, *args: Any) -> Any:
        self.executor_calls += 1
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, target, *args)


class FakeClient:
    """Yield one response, or each item of ``chunks``, as the stream."""

    def __init__(
        self, response: Any = None, *, chunks: list[Any] | None = None
    ) -> None:
        self.chunks = chunks if chunks is not None else [response]
        self.calls: list[tuple[Any, ...]] = []

    async def async_stream_request(
        self, path: str, payload: Mapping[str, Any], *, session_id: str
    ) -> AsyncGenerator[Any]:
        self.calls.append((path, payload, session_id))
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


def test_build_payload_converts_history_and_tools() -> None:
    hass = FakeHass()
    tools = [
        Tool(
            name="get_weather",
            description="Look up weather",
            parameters={
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "enum": ["rome", "paris"],
            },
        )
    ]
    chat_log: Any = ChatLog(
        content=[
            SystemContent(content="You are HA"),
            UserContent(content="Weather in Rome?"),
            AssistantContent(
                content=None,
                tool_calls=[ToolInput("get_weather", {"city": "Rome"}, "call_1")],
            ),
            ToolResultContent(
                tool_call_id="call_1",
                tool_name="get_weather",
                result=ToolResult(data={"temp": 21}),
            ),
            AssistantContent(content="It is 21C"),
        ],
        hass=hass,
        llm_api=APIInstance(tools=tools),
    )

    body = adapter.build_payload(
        chat_log,
        model="kimi-k3",
        temperature=0.2,
        max_tokens=512,
        extra_body={"top_p": 0.9},
    )

    assert body["model"] == "kimi-k3"
    assert body["stream"] is True
    assert "stream_options" not in body
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 512
    assert body["top_p"] == 0.9
    assert [message["role"] for message in body["messages"]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert body["messages"][0]["content"] == "You are HA"
    assert body["messages"][1]["content"] == "Weather in Rome?"
    assert body["messages"][2]["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Rome"}'},
        }
    ]
    assert json.loads(body["messages"][3]["content"]) == {
        "data": {"temp": 21},
        "error": False,
    }
    assert body["messages"][3]["tool_call_id"] == "call_1"
    function = body["tools"][0]["function"]
    assert body["tools"][0]["type"] == "function"
    assert function["name"] == "get_weather"
    assert "enum" not in function["parameters"]
    assert function["parameters"]["properties"] == {"city": {"type": "string"}}


def test_images_are_bounded_inline_data_urls(tmp_path: Path) -> None:
    png = tmp_path / "frame.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nsmall")

    local_url = "http://localhost:8123/local/frame.png"
    chat_log: Any = ChatLog(
        content=[
            UserContent(
                content="What is here?",
                attachments=[
                    Attachment(
                        path=png,
                        mime_type="image/png",
                        media_content_id=local_url,
                    ),
                ],
            )
        ],
        hass=FakeHass(),
    )

    body = adapter.build_payload(chat_log, model="kimi-k3")
    parts = body["messages"][0]["content"]

    assert parts[0] == {"type": "text", "text": "What is here?"}
    assert len(parts) == 2
    url = parts[1]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == png.read_bytes()
    assert parts[1]["image_url"]["detail"] == "auto"
    assert local_url not in json.dumps(body)
    assert "127.0.0.1" not in json.dumps(body)
    assert "file://" not in json.dumps(body)


@pytest.mark.parametrize("conversation_id", ["s-1", "living-room-2"])
def test_async_chat_uses_executor_and_chat_log_session(conversation_id: str) -> None:
    client = FakeClient(
        {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}
    )
    hass = FakeHass()
    chat_log: Any = ChatLog(
        content=[UserContent(content="Hello")],
        hass=hass,
        conversation_id=conversation_id,
    )

    deltas = asyncio.run(
        _collect(adapter.async_chat(client, chat_log, model="kimi-k3"))
    )

    assert deltas == [{"role": "assistant", "content": "Hello"}]
    assert hass.executor_calls == 1
    assert len(client.calls) == 1
    path, body, session_id = client.calls[0]
    assert path == "chat/completions"
    assert session_id == conversation_id
    assert body["messages"] == [{"role": "user", "content": "Hello"}]


async def test_real_transport_requests_json_and_decodes_chat_tool_calls(
    aioclient_mock: Any,
) -> None:
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Done",
                    "reasoning_content": "Resolved the brightness",
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "set_light",
                                "arguments": '{"brightness": 50}',
                            },
                        }
                    ],
                },
                "finish_reason": "stop",
            }
        ]
    }
    endpoint = "https://opencode.ai/inference/go/openai/v1/chat/completions"
    aioclient_mock.post(endpoint, json=response)
    chat_log: Any = ChatLog(
        content=[UserContent(content="Dim the light")],
        hass=FakeHass(),
        llm_api=APIInstance([Tool("set_light", "Set brightness", {"type": "object"})]),
        conversation_id="s-2",
    )

    async with aioclient_mock.create_session(asyncio.get_running_loop()) as session:
        client = OpenCodeClient(session, api_key="oc_sk_test", plan="go")
        deltas = await _collect(
            adapter.async_chat(
                client,
                chat_log,
                model="kimi-k3",
                extra_body={"stream": False, "stream_options": {"include_usage": True}},
            )
        )

    assert deltas == [
        {
            "role": "assistant",
            "content": "Done",
            "thinking_content": "Resolved the brightness",
            "tool_calls": [ToolInput("set_light", {"brightness": 50}, "call_2")],
        }
    ]
    [(method, url, body, headers)] = aioclient_mock.mock_calls
    assert method == "POST"
    assert str(url) == endpoint
    assert body["stream"] is True
    assert "stream_options" not in body
    assert headers["x-opencode-session"] == "s-2"


@pytest.mark.parametrize(
    ("name", "arguments"), [("unknown", "{}"), ("set_light", "{not-json")]
)
async def test_invalid_tool_call_is_not_emitted(name: str, arguments: str) -> None:
    client = FakeClient(
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call",
                                "type": "function",
                                "function": {"name": name, "arguments": arguments},
                            }
                        ],
                    }
                }
            ]
        }
    )
    chat_log: Any = ChatLog(
        content=[UserContent(content="Dim the light")],
        hass=FakeHass(),
        llm_api=APIInstance([Tool("set_light", "Set brightness", {"type": "object"})]),
        conversation_id="s",
    )
    with pytest.raises(ValueError):
        await anext(adapter.async_chat(client, chat_log, model="kimi-k3"))


@pytest.mark.parametrize(
    ("sizes", "mime_type", "expected_key"),
    [
        ([9], "image/png", "attachments_too_large"),
        ([6, 6], "image/png", "attachments_too_large"),
        ([1] * 5, "image/png", "too_many_attachments"),
        ([1], "image/gif", "unsupported_attachment_type"),
    ],
)
async def test_invalid_image_history_fails_before_the_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sizes: list[int],
    mime_type: str,
    expected_key: str,
) -> None:
    monkeypatch.setattr(media, "MAX_ATTACHMENT_BYTES", 8)
    monkeypatch.setattr(media, "MAX_TOTAL_ATTACHMENT_BYTES", 10)
    client = FakeClient({})
    user_messages = []
    for index, size in enumerate(sizes):
        path = tmp_path / f"{index}.png"
        path.write_bytes(b"x" * size)
        user_messages.append(UserContent("image", [Attachment(path, mime_type)]))
    chat_log: Any = ChatLog(user_messages, FakeHass(), conversation_id="s")

    with pytest.raises(AttachmentError) as excinfo:
        await anext(
            adapter.async_chat(
                client,
                chat_log,
                model="kimi-k3",
                attachment_mime_types=frozenset({"image/png"}),
            )
        )

    assert excinfo.value.translation_key == expected_key
    assert client.calls == []


async def _collect(source: Any) -> list[dict[str, Any]]:
    return [delta async for delta in source]


@pytest.mark.parametrize(
    ("description", "expected"), [(None, None), ("", None), ("Dim", "Dim")]
)
def test_tool_description_is_omitted_when_unset(
    description: str | None, expected: str | None
) -> None:
    chat_log: Any = ChatLog(
        content=[UserContent("Hi")],
        hass=FakeHass(),
        llm_api=APIInstance([Tool("set_light", description, {"type": "object"})]),
    )

    body = adapter.build_payload(chat_log, model="kimi-k3")

    function = body["tools"][0]["function"]
    assert function.get("description") == expected
    assert ("description" in function) is (expected is not None)


class StreamingChatLog(ChatLog):
    """A chat log that consumes delta streams like HA's, one turn per call."""

    def __init__(self, *, tool_results: bool = False) -> None:
        super().__init__(content=[UserContent("Hi")], hass=FakeHass())
        self.tool_results = tool_results
        self.turns = 0

    @property
    def unresponded_tool_results(self) -> bool:
        return self.tool_results

    async def async_add_delta_content_stream(self, agent_id: str, stream: Any) -> Any:
        self.turns += 1
        async for delta in stream:
            yield delta


class FakeEntry:
    def __init__(self) -> None:
        self.reauth_calls = 0

    def async_start_reauth_if_available(self, hass: Any) -> None:
        self.reauth_calls += 1


async def test_run_chat_log_stops_after_the_iteration_cap() -> None:
    entry: Any = FakeEntry()
    chat_log: Any = StreamingChatLog(tool_results=True)
    factory_calls = 0

    async def stream() -> Any:
        yield {"role": "assistant"}

    def factory() -> Any:
        nonlocal factory_calls
        factory_calls += 1
        return stream()

    with pytest.raises(HomeAssistantError) as excinfo:
        await adapter.async_run_chat_log(
            entry,
            chat_log,
            "conversation.agent",
            factory,
        )

    assert excinfo.value.translation_key == "tool_loop_limit"
    assert excinfo.value.translation_placeholders == {
        "limit": str(adapter.MAX_TOOL_ITERATIONS)
    }

    assert factory_calls == chat_log.turns == adapter.MAX_TOOL_ITERATIONS


@pytest.mark.parametrize(
    ("error", "expected_key", "reauth"),
    [
        (OpenCodeAuthError("x"), "invalid_api_key", True),
        (OpenCodePermissionError("x"), "permission", False),
        (OpenCodeEntitlementError("x"), "entitlement", False),
        (OpenCodeForbiddenError("x"), "forbidden", False),
        (OpenCodeBudgetError("x"), "budget", False),
        (OpenCodeRateLimitError("x"), "rate_limited", False),
        (OpenCodeOutageError("x"), "cannot_connect", False),
        (OpenCodeResponseError("x"), "invalid_response", False),
        (OpenCodeError("x"), "invalid_response", False),
    ],
)
async def test_run_chat_log_translates_provider_failures(
    error: OpenCodeError, expected_key: str, reauth: bool
) -> None:
    entry: Any = FakeEntry()
    chat_log: Any = StreamingChatLog()

    async def stream() -> Any:
        raise error
        yield

    with pytest.raises(HomeAssistantError) as excinfo:
        await adapter.async_run_chat_log(
            entry,
            chat_log,
            "conversation.agent",
            stream,
        )

    assert excinfo.value.translation_domain == "opencode_api"
    assert excinfo.value.translation_key == expected_key
    assert excinfo.value.__cause__ is error
    assert entry.reauth_calls == (1 if reauth else 0)


async def test_local_image_url_is_not_relabelled_as_an_invalid_completion() -> None:
    entry: Any = FakeEntry()
    chat_log: Any = StreamingChatLog()
    client = FakeClient({})
    remote = {
        "role": "user",
        "content": [{"type": "image_url", "image_url": {"url": "http://host/a.png"}}],
    }

    with pytest.raises(adapter._MediaNotInlined):
        await adapter.async_run_chat_log(
            entry,
            chat_log,
            "conversation.agent",
            lambda: adapter.async_chat(
                client,
                chat_log,
                model="kimi-k3",
                extra_body={"messages": [remote]},
            ),
        )
    assert client.calls == []


def _data_url(mime_type: str, data: bytes) -> str:
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}"


@pytest.mark.parametrize(
    ("name", "mime_type", "declared", "expected"),
    [
        (
            "frame.png",
            "image/png",
            {"image/png"},
            {
                "type": "image_url",
                "image_url": {
                    "url": _data_url("image/png", b"bytes"),
                    "detail": "auto",
                },
            },
        ),
        (
            "report.pdf",
            "application/pdf",
            {"image/png", "application/pdf"},
            {
                "type": "file",
                "file": {
                    "filename": "report.pdf",
                    "file_data": _data_url("application/pdf", b"bytes"),
                },
            },
        ),
        (
            "doorbell.wav",
            "audio/x-wav",
            {"audio/wav"},
            {
                "type": "input_audio",
                "input_audio": {
                    "data": base64.b64encode(b"bytes").decode("ascii"),
                    "format": "wav",
                },
            },
        ),
        (
            "doorbell.mp3",
            "audio/mpeg",
            {"audio/mp3", "audio/mpeg"},
            {
                "type": "input_audio",
                "input_audio": {
                    "data": base64.b64encode(b"bytes").decode("ascii"),
                    "format": "mp3",
                },
            },
        ),
        (
            "doorbell.ogg",
            "audio/ogg",
            {"audio/ogg"},
            {
                "type": "input_audio",
                "input_audio": {
                    "data": base64.b64encode(b"bytes").decode("ascii"),
                    "format": "ogg",
                },
            },
        ),
        (
            "porch.mp4",
            "video/mp4",
            {"video/mp4"},
            {
                "type": "video_url",
                "video_url": {"url": _data_url("video/mp4", b"bytes")},
            },
        ),
        (
            "porch.mov",
            "video/quicktime",
            {"video/mp4", "video/mov"},
            {
                "type": "video_url",
                "video_url": {"url": _data_url("video/mov", b"bytes")},
            },
        ),
    ],
    ids=["image", "pdf", "wav-alias", "mpeg", "ogg", "mp4", "quicktime-alias"],
)
def test_attachment_part_follows_the_mime_family(
    tmp_path: Path,
    name: str,
    mime_type: str,
    declared: set[str],
    expected: dict[str, Any],
) -> None:
    path = tmp_path / name
    path.write_bytes(b"bytes")
    chat_log: Any = ChatLog(
        [UserContent("Describe it.", [Attachment(path, mime_type)])], FakeHass()
    )

    body = adapter.build_payload(
        chat_log, model="m", attachment_mime_types=frozenset(declared)
    )

    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "Describe it."},
        expected,
    ]


@pytest.mark.parametrize(
    "part",
    [
        {"type": "video_url", "video_url": {"url": "http://host/a.mp4"}},
        {"type": "file", "file": {"file_id": "file-1"}},
        {
            "type": "file",
            "file": {"filename": "a.pdf", "file_data": "https://host/a.pdf"},
        },
        {
            "type": "file",
            "file": {"file_id": "file-1", "file_data": "data:application/pdf;base64,"},
        },
        {"type": "input_audio", "input_audio": {"data": "http://host/a.wav"}},
        {"type": "input_audio", "input_audio": {"data": ""}},
        {"type": "image_url", "image_url": "data:image/png;base64,eA=="},
        {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,eA=="}},
    ],
    ids=[
        "video-url",
        "file-id",
        "file-url",
        "file-id-with-data",
        "audio-url",
        "audio-empty",
        "image-url-string",
        "unknown-part",
    ],
)
async def test_media_not_inlined_fails_before_the_request(
    part: dict[str, Any],
) -> None:
    client = FakeClient({})
    chat_log: Any = ChatLog([], FakeHass())

    with pytest.raises(adapter._MediaNotInlined):
        await anext(
            adapter.async_chat(
                client,
                chat_log,
                model="m",
                extra_body={"messages": [{"role": "user", "content": [part]}]},
            )
        )
    assert client.calls == []
