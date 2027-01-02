"""Bridge Home Assistant conversation objects and streamed Chat Completions."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from contextlib import aclosing
from dataclasses import dataclass
from functools import partial
from json import JSONDecodeError, dumps, loads
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import probatio
from homeassistant.components.conversation.chat_log import AssistantContentDeltaDict
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.llm import ToolInput

from .client import OpenCodeAuthError, OpenCodeError
from .const import CONF_REASONING_EFFORT, CONF_TEMPERATURE, DOMAIN
from .media import (
    IMAGE_MIME_TYPES,
    AttachmentReader,
    InlineAttachment,
    normalize_mime_type,
)

if TYPE_CHECKING:
    from homeassistant.components.conversation import ChatLog
    from homeassistant.core import HomeAssistant

    from . import OpenCodeConfigEntry
    from .catalog import ModelRecord

CHAT_COMPLETIONS_PATH = "chat/completions"

# A turn may call HA tools several times, but never without a bound. The cap
# matches other Home Assistant conversation integrations.
MAX_TOOL_ITERATIONS = 10

# Streams that end for these reasons were cut short by the provider.
_INCOMPLETE_FINISH_REASONS = frozenset({"length", "content_filter"})

# Bounds the tool call indexes a stream may name, so a bad index cannot grow
# the assembly table.
_MAX_TOOL_CALLS = 64

# Function calling rejects these keywords, mirroring HA's OpenAI integration.
_UNSUPPORTED_SCHEMA_KEYS = frozenset({"oneOf", "anyOf", "allOf", "enum", "not"})


_PROVIDER_ERROR_KEYS = {
    "auth": "invalid_api_key",
    "permission": "permission",
    "entitlement": "entitlement",
    "forbidden": "forbidden",
    "budget": "budget",
    "rate_limit": "rate_limited",
    "outage": "cannot_connect",
}


def provider_error(
    entry: OpenCodeConfigEntry, hass: HomeAssistant, err: OpenCodeError
) -> HomeAssistantError:
    """Map a provider failure to a translated error, starting reauth on auth."""
    if isinstance(err, OpenCodeAuthError):
        entry.async_start_reauth_if_available(hass)
    return HomeAssistantError(
        translation_domain=DOMAIN,
        translation_key=_PROVIDER_ERROR_KEYS.get(err.kind, "invalid_response"),
    )


def accepts_temperature(record: ModelRecord, effort: str | None) -> bool:
    """Tell whether the model takes a temperature at this reasoning effort.

    OpenAI can refuse a temperature while a GPT model reasons, and some GPT
    models reason unless told not to, so those need an explicit "none".
    """
    return record.temperature and (not record.id.startswith("gpt-") or effort == "none")


def model_settings(record: ModelRecord, options: Mapping[str, Any]) -> dict[str, Any]:
    """Return the request fields for the saved settings the model still declares."""
    settings: dict[str, Any] = {}
    effort = options.get(CONF_REASONING_EFFORT)
    if effort not in record.efforts:
        effort = None
    if effort is not None:
        settings["reasoning_effort"] = effort
    temperature = options.get(CONF_TEMPERATURE)
    if temperature is not None and accepts_temperature(record, effort):
        settings["temperature"] = temperature
    return settings


class _InvalidChatCompletion(ValueError):
    """The provider reply cannot be used as a complete assistant turn."""


class _MediaNotInlined(RuntimeError):
    """A payload referenced media by URL or ID; the adapter must only inline it."""


class ChatCompletionsClient(Protocol):
    """The subset of the API client this adapter depends on."""

    def async_stream_request(
        self, path: str, payload: Mapping[str, Any], *, session_id: str
    ) -> AsyncGenerator[Any]: ...


def _dump(value: Any, custom_serializer: Callable[[Any], Any] | None) -> str:
    """Serialize a tool argument or result for the request body."""
    return dumps(value, separators=(",", ":"), default=custom_serializer or str)


def _tool_schema(
    parameters: Any, custom_serializer: Callable[[Any], Any] | None
) -> dict[str, Any]:
    """Encode a tool's HA schema as a Chat Completions function schema."""
    if isinstance(parameters, Mapping):
        schema = dict(parameters)
    else:
        schema = probatio.to_openapi(
            parameters,
            custom_serializer=custom_serializer,
            openapi_version="3.1.0",
        )
    return {
        key: value
        for key, value in schema.items()
        if key not in _UNSUPPORTED_SCHEMA_KEYS
    }


def _user_message(
    content: Any, attachment_parts: list[dict[str, Any]]
) -> dict[str, Any]:
    """Convert user content and its attachments to one Chat Completions message."""
    text = content.content or ""
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    return {
        "role": "user",
        "content": parts + attachment_parts if attachment_parts else text,
    }


# Chat Completions names audio formats rather than MIME types. OpenAI defines
# only "wav" and "mp3"; any other declared format is named by its subtype and
# left to OpenCode's translation to the model's own API.
_AUDIO_FORMATS = {"audio/mpeg": "mp3", "audio/mp4": "m4a"}


def _attachment_part(name: str, attachment: InlineAttachment) -> dict[str, Any]:
    """Build the Chat Completions content part for one inline attachment."""
    mime_type = normalize_mime_type(attachment.mime_type)
    family, _, subtype = mime_type.partition("/")
    if family == "image":
        return {
            "type": "image_url",
            "image_url": {"url": attachment.data_url, "detail": "auto"},
        }
    if family == "audio":
        return {
            "type": "input_audio",
            "input_audio": {
                "data": attachment.base64,
                "format": _AUDIO_FORMATS.get(mime_type, subtype),
            },
        }
    if family == "video":
        # Chat Completions defines no video part. OpenCode documents video_url
        # with a data URL for the chat-style parts of decision requests.
        return {"type": "video_url", "video_url": {"url": attachment.data_url}}
    return {
        "type": "file",
        "file": {"filename": name, "file_data": attachment.data_url},
    }


def build_payload(
    chat_log: ChatLog,
    *,
    model: str,
    tools: Iterable[Any] | None = None,
    custom_serializer: Callable[[Any], Any] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_body: Mapping[str, Any] | None = None,
    attachment_mime_types: frozenset[str] = IMAGE_MIME_TYPES,
) -> dict[str, Any]:
    """Build one Chat Completions body from a chat log and its LLM API tools.

    This runs off the event loop via ``async_add_executor_job`` because it reads
    attachment files and encodes their schemas and bytes.
    """
    llm_api = getattr(chat_log, "llm_api", None)
    if tools is None:
        tools = getattr(llm_api, "tools", None) or ()
    if custom_serializer is None:
        custom_serializer = getattr(llm_api, "custom_serializer", None)

    messages: list[dict[str, Any]] = []
    reader = AttachmentReader(attachment_mime_types)
    for content in chat_log.content:
        if content.role == "system":
            if content.content:
                messages.append({"role": "system", "content": content.content})
        elif content.role == "user":
            attachment_parts = []
            for attachment in content.attachments or ():
                path = Path(attachment.path)
                inline = reader.read(path, attachment.mime_type)
                attachment_parts.append(_attachment_part(path.name, inline))
            messages.append(_user_message(content, attachment_parts))
        elif content.role == "assistant":
            message: dict[str, Any] = {
                "role": "assistant",
                "content": _as_text(content.content),
            }
            if content.tool_calls:
                message["tool_calls"] = [
                    {
                        "id": tool_call.id,
                        "type": "function",
                        "function": {
                            "name": tool_call.tool_name,
                            "arguments": _dump(tool_call.tool_args, custom_serializer),
                        },
                    }
                    for tool_call in content.tool_calls
                ]
            messages.append(message)
        elif content.role == "tool_result":
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": content.tool_call_id,
                    "content": _dump(
                        {
                            "data": content.result.data,
                            "error": content.result.error,
                        },
                        custom_serializer,
                    ),
                }
            )

    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if tool_definitions := [
        _tool_definition(tool, custom_serializer) for tool in tools
    ]:
        body["tools"] = tool_definitions
    if temperature is not None:
        body["temperature"] = temperature
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if extra_body:
        body.update(extra_body)
        body["stream"] = True
        body.pop("stream_options", None)

    _reject_media_not_inlined(body)
    return body


def _tool_definition(
    tool: Any, custom_serializer: Callable[[Any], Any] | None
) -> dict[str, Any]:
    """Encode one LLM API tool; strict backends reject a null description."""
    function: dict[str, Any] = {"name": tool.name}
    if tool.description:
        function["description"] = tool.description
    function["parameters"] = _tool_schema(tool.parameters, custom_serializer)
    return {"type": "function", "function": function}


def _is_inline_part(part: Mapping[str, Any]) -> bool:
    """Tell whether a content part carries only text or inline bytes."""
    kind = part.get("type")
    if kind == "text":
        return True
    if kind in ("image_url", "video_url"):
        url = part.get(kind)
        return isinstance(url, Mapping) and str(url.get("url", "")).startswith("data:")
    if kind == "file":
        file = part.get("file")
        return (
            isinstance(file, Mapping)
            and "file_id" not in file
            and str(file.get("file_data", "")).startswith("data:")
        )
    if kind == "input_audio":
        audio = part.get("input_audio")
        data = audio.get("data") if isinstance(audio, Mapping) else None
        # Base64 has no colon, so any URL scheme is refused.
        return isinstance(data, str) and bool(data) and ":" not in data
    return False


def _reject_media_not_inlined(body: Mapping[str, Any]) -> None:
    """Fail closed if a part ever points at media instead of carrying its bytes.

    Attachments are files on Home Assistant's disk, so a URL or file ID in a
    part can only name something OpenCode should not be asked to fetch.
    """
    for message in body.get("messages", ()):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping) or not _is_inline_part(part):
                raise _MediaNotInlined(
                    "Media input must be inlined, never a local or remote URL"
                )


def _as_text(value: object) -> str | None:
    """Normalize text content, including list-of-parts content."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        texts: list[str] = [
            part.get("text", "")
            for part in value
            if isinstance(part, Mapping) and part.get("type") == "text"
        ]
        return "".join(texts)
    return str(value)


def _tool_input(raw_call: Any, seen: set[str], allowed_tools: set[str]) -> ToolInput:
    """Validate one complete tool call and convert it for Home Assistant."""
    if not isinstance(raw_call, Mapping) or raw_call.get("type") != "function":
        raise _InvalidChatCompletion("OpenCode returned an unsupported tool call")
    call_id = raw_call.get("id")
    function = raw_call.get("function")
    if (
        not isinstance(call_id, str)
        or not call_id
        or call_id in seen
        or not isinstance(function, Mapping)
    ):
        raise _InvalidChatCompletion("OpenCode returned an invalid tool call")
    name, arguments = function.get("name"), function.get("arguments")
    if not isinstance(name, str) or name not in allowed_tools:
        raise _InvalidChatCompletion("OpenCode requested a tool that was not offered")
    if not isinstance(arguments, str):
        raise _InvalidChatCompletion("OpenCode returned invalid tool arguments")
    if not arguments.strip():
        # Some providers send no argument text for a tool without parameters.
        arguments = "{}"
    try:
        value = loads(arguments)
    except JSONDecodeError as err:
        raise _InvalidChatCompletion(
            "OpenCode returned invalid tool arguments"
        ) from err
    if not isinstance(value, dict):
        raise _InvalidChatCompletion("OpenCode returned invalid tool arguments")
    seen.add(call_id)
    return ToolInput(tool_name=name, tool_args=value, id=call_id)


def _tool_inputs(raw_calls: Iterable[Any], allowed_tools: set[str]) -> list[ToolInput]:
    seen: set[str] = set()
    return [_tool_input(raw_call, seen, allowed_tools) for raw_call in raw_calls]


def _decode_completion(
    response: Any, *, allowed_tools: set[str]
) -> AssistantContentDeltaDict:
    """Validate the complete provider answer before passing it to HA."""
    choices = response.get("choices") if isinstance(response, Mapping) else None
    if (
        not isinstance(choices, list)
        or not choices
        or not isinstance(choices[0], Mapping)
    ):
        raise _InvalidChatCompletion("OpenCode returned no chat completion")
    choice = choices[0]
    reply = choice.get("message")
    if not isinstance(reply, Mapping) or reply.get("role") != "assistant":
        raise _InvalidChatCompletion("OpenCode returned an invalid assistant message")
    if choice.get("finish_reason") in _INCOMPLETE_FINISH_REASONS:
        raise _InvalidChatCompletion("OpenCode did not return a complete chat response")

    content = reply.get("content")
    if content is not None and not isinstance(content, str):
        raise _InvalidChatCompletion("OpenCode returned invalid assistant text")
    delta: AssistantContentDeltaDict = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    reasoning = reply.get("reasoning_content") or reply.get("reasoning")
    if isinstance(reasoning, str):
        delta["thinking_content"] = reasoning

    raw_calls = reply.get("tool_calls")
    if raw_calls is None:
        raw_calls = []
    if not isinstance(raw_calls, list):
        raise _InvalidChatCompletion("OpenCode returned invalid tool calls")
    calls = _tool_inputs(raw_calls, allowed_tools)
    if calls:
        delta["tool_calls"] = calls
    if content is None and not calls:
        raise _InvalidChatCompletion(
            "OpenCode returned no assistant text or tool calls"
        )
    return delta


def _is_complete_completion(chunk: Any) -> bool:
    """Tell a whole non-streamed reply from a streamed chunk."""
    if not isinstance(chunk, Mapping):
        return False
    if chunk.get("object") == "chat.completion":
        return True
    choices = chunk.get("choices")
    return (
        isinstance(choices, list)
        and bool(choices)
        and isinstance(choices[0], Mapping)
        and "message" in choices[0]
    )


@dataclass(slots=True)
class _PartialToolCall:
    """A tool call being assembled from streamed fragments."""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def as_raw(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


def _add_tool_call_fragments(
    partials: dict[int, _PartialToolCall], fragments: Any
) -> None:
    if not isinstance(fragments, list):
        raise _InvalidChatCompletion("OpenCode returned invalid tool calls")
    for fragment in fragments:
        if not isinstance(fragment, Mapping):
            raise _InvalidChatCompletion("OpenCode returned an unsupported tool call")
        if fragment.get("type") not in (None, "function"):
            raise _InvalidChatCompletion("OpenCode returned an unsupported tool call")
        function = fragment.get("function")
        if function is None:
            function = {}
        if not isinstance(function, Mapping):
            raise _InvalidChatCompletion("OpenCode returned an invalid tool call")
        call_id, name = fragment.get("id"), function.get("name")
        arguments = function.get("arguments")
        index = fragment.get("index")
        if index is None:
            # Without an index, a fragment that names a new call starts one and
            # any other continues the latest call.
            index = len(partials) if call_id else max(partials, default=0)
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < _MAX_TOOL_CALLS
            or not all(
                value is None or isinstance(value, str)
                for value in (call_id, name, arguments)
            )
        ):
            raise _InvalidChatCompletion("OpenCode returned an invalid tool call")
        partial_call = partials.setdefault(index, _PartialToolCall())
        if call_id:
            if partial_call.id and partial_call.id != call_id:
                raise _InvalidChatCompletion("OpenCode returned an invalid tool call")
            partial_call.id = call_id
        if name and not partial_call.name:
            partial_call.name = name
        if arguments:
            partial_call.arguments += arguments


async def async_chat(
    client: ChatCompletionsClient,
    chat_log: ChatLog,
    *,
    model: str,
    tools: Iterable[Any] | None = None,
    custom_serializer: Callable[[Any], Any] | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_body: Mapping[str, Any] | None = None,
    attachment_mime_types: frozenset[str] = IMAGE_MIME_TYPES,
) -> AsyncGenerator[AssistantContentDeltaDict]:
    """Run one streamed Chat Completions turn and yield HA-native content deltas.

    Feed the result into ``chat_log.async_add_delta_content_stream(agent_id,
    ...)`` so HA assembles messages and executes the tool calls. Text and
    reasoning are yielded as they arrive. Tool calls are held back until the
    stream is complete so that an invalid one never reaches Home Assistant.
    """
    hass: HomeAssistant = chat_log.hass
    body = await hass.async_add_executor_job(
        partial(
            build_payload,
            chat_log,
            model=model,
            tools=tools,
            custom_serializer=custom_serializer,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
            attachment_mime_types=attachment_mime_types,
        )
    )
    allowed_tools = {tool["function"]["name"] for tool in body.get("tools", ())}
    partials: dict[int, _PartialToolCall] = {}
    started = False
    has_content = False
    finished = False

    async with aclosing(
        client.async_stream_request(
            CHAT_COMPLETIONS_PATH, body, session_id=chat_log.conversation_id
        )
    ) as chunks:
        async for chunk in chunks:
            if _is_complete_completion(chunk):
                if started or finished or partials:
                    raise _InvalidChatCompletion(
                        "OpenCode mixed streamed and complete replies"
                    )
                yield _decode_completion(chunk, allowed_tools=allowed_tools)
                return
            choices = chunk.get("choices") if isinstance(chunk, Mapping) else None
            if not isinstance(choices, list):
                if choices is None and isinstance(chunk, Mapping):
                    continue
                raise _InvalidChatCompletion("OpenCode returned an invalid chunk")
            if not choices:
                continue
            choice = choices[0]
            if not isinstance(choice, Mapping):
                raise _InvalidChatCompletion("OpenCode returned an invalid chunk")
            delta = choice.get("delta")
            if delta is None:
                delta = {}
            if not isinstance(delta, Mapping) or delta.get("role") not in (
                None,
                "assistant",
            ):
                raise _InvalidChatCompletion("OpenCode returned an invalid chunk")

            content = delta.get("content")
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if (content is not None and not isinstance(content, str)) or (
                reasoning is not None and not isinstance(reasoning, str)
            ):
                raise _InvalidChatCompletion("OpenCode returned invalid assistant text")
            if content or reasoning:
                if not started:
                    started = True
                    yield {"role": "assistant"}
                if reasoning:
                    yield {"thinking_content": reasoning}
                if content:
                    has_content = True
                    yield {"content": content}
            if delta.get("tool_calls") is not None:
                _add_tool_call_fragments(partials, delta["tool_calls"])

            reason = choice.get("finish_reason")
            if reason in _INCOMPLETE_FINISH_REASONS:
                raise _InvalidChatCompletion(
                    "OpenCode did not return a complete chat response"
                )
            if reason:
                finished = True

    calls = _tool_inputs(
        (partials[index].as_raw() for index in sorted(partials)), allowed_tools
    )
    if not calls and not has_content:
        raise _InvalidChatCompletion(
            "OpenCode returned no assistant text or tool calls"
        )
    if calls:
        if not started:
            yield {"role": "assistant"}
        yield {"tool_calls": calls}


async def async_run_chat_log(
    entry: OpenCodeConfigEntry,
    chat_log: ChatLog,
    agent_id: str,
    stream_factory: Callable[[], AsyncGenerator[AssistantContentDeltaDict]],
) -> None:
    """Run completion turns until HA has no tool call left to answer.

    ``stream_factory`` returns the delta stream for one turn. HA assembles the
    messages and executes the tool calls while the stream is consumed. Every
    provider failure leaves here as a ``HomeAssistantError``.
    """
    for _ in range(MAX_TOOL_ITERATIONS):
        try:
            async for _content in chat_log.async_add_delta_content_stream(
                agent_id, stream_factory()
            ):
                pass
        except OpenCodeError as err:
            raise provider_error(entry, chat_log.hass, err) from err
        except _InvalidChatCompletion as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN, translation_key="invalid_completion"
            ) from err
        if not chat_log.unresponded_tool_results:
            return
    raise HomeAssistantError(
        translation_domain=DOMAIN,
        translation_key="tool_loop_limit",
        translation_placeholders={"limit": str(MAX_TOOL_ITERATIONS)},
    )
