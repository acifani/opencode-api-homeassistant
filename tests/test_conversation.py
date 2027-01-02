"""Regression tests for the OpenCode API Assist conversation agent.

Each test drives the real Home Assistant ``conversation.process`` service and
the real conversation entity. Only the Console HTTP transport is fake, so no
request leaves the process and no real inference runs.
"""

from __future__ import annotations

import json
from typing import Any, override

import probatio
import pytest
from homeassistant.components import conversation
from homeassistant.components.conversation import ConversationEntityFeature
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    ConfigEntryState,
    ConfigSubentryData,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import llm
from homeassistant.helpers.intent import IntentResponseType
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMockResponse
from yarl import URL

from custom_components.opencode_api.chat import MAX_TOOL_ITERATIONS
from custom_components.opencode_api.client import _SESSION_ID_PATTERN
from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    DOMAIN,
    PLAN_GO,
    PLAN_PAYG,
    SUBENTRY_CONVERSATION,
)

from .conftest import (
    CHAT_MODEL_ID,
    DECISION_MODEL_ID,
    PAYG_MODELS_URL,
    model_record,
    post_calls,
)
from .test_streaming import chunk, sse, text_chunk, tool_fragment

API_KEY = "oc_sk_test_key_not_real"
GO_CHAT_URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
PAYG_CHAT_URL = "https://opencode.ai/inference/openai/v1/chat/completions"
SESSION_HEADER = "x-opencode-session"

# A syntactically valid ULID that no test has opened a session for. Home
# Assistant treats an unknown ULID as the start of a new conversation.
STALE_ULID = "01ARZ3NDEKTSV4RRFFQ69G5FAV"

# Home Assistant keeps a caller-defined non-ULID ID verbatim, but this one
# cannot be sent as an HTTP header value.
UNSAFE_CONVERSATION_ID = "Kitchen Table / Morning"

TOOL_NAME = "record_note"
TOOL_CALL_ID = "call_note_1"
TOOL_ARGS = {"note": "buy milk"}
TOOL_ANSWER = "I recorded your note."


def _chat_url(plan: str) -> str:
    return GO_CHAT_URL if plan == PLAN_GO else PAYG_CHAT_URL


def _make_entry(
    *,
    plan: str = PLAN_GO,
    model: str = CHAT_MODEL_ID,
    llm_hass_api: str | None = None,
    settings: dict[str, Any] | None = None,
) -> MockConfigEntry:
    """Build a profile with one conversation subentry."""
    data: dict[str, Any] = {CONF_PLAN: plan, CONF_API_KEY: API_KEY}
    if plan == PLAN_GO:
        data[CONF_GO_CHAT_ACK] = True

    subentry_data: dict[str, Any] = {CONF_MODEL: model, **(settings or {})}
    if llm_hass_api is not None:
        subentry_data[CONF_LLM_HASS_API] = llm_hass_api

    return MockConfigEntry(
        domain=DOMAIN,
        title="OpenCode profile",
        data=data,
        subentries_data=[
            ConfigSubentryData(
                data=subentry_data,
                subentry_type=SUBENTRY_CONVERSATION,
                title="OpenCode chat",
                unique_id="conversation-subentry",
            )
        ],
    )


async def _setup(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    *,
    enable_custom_integrations: None,
) -> str:
    """Load the entry and return its conversation entity ID."""
    # The conversation default agent reads the assistant's exposed entities at
    # start, so the core component has to exist in this bare test instance.
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED

    registry = er.async_get(hass)
    entity_ids = [
        item.entity_id
        for item in er.async_entries_for_config_entry(registry, entry.entry_id)
        if item.domain == "conversation"
    ]
    assert len(entity_ids) == 1
    return entity_ids[0]


def _queue_chat(aioclient_mock: Any, plan: str, responses: list[dict[str, Any]]) -> str:
    """Answer successive chat POSTs with the given JSON bodies."""
    url = _chat_url(plan)
    queue = list(responses)

    async def answer(method: str, request_url: URL, _data: Any) -> Any:
        assert queue, "the agent made more requests than the test queued"
        return AiohttpClientMockResponse(method, request_url, json=queue.pop(0))

    aioclient_mock.post(url, side_effect=answer)
    return url


def _text_chunk(text: str) -> dict[str, Any]:
    """One non-streamed assistant answer shaped like a completion."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


def _tool_call_chunk(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """One complete assistant answer that asks Home Assistant to call a tool."""
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": TOOL_CALL_ID,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }


async def _process(
    hass: HomeAssistant,
    entity_id: str,
    text: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Call the public Assist service and return its response payload.

    Omitting ``conversation_id`` makes Home Assistant generate the ULID.
    """
    data: dict[str, Any] = {"text": text, "agent_id": entity_id}
    if conversation_id is not None:
        data["conversation_id"] = conversation_id
    result = await hass.services.async_call(
        conversation.DOMAIN,
        "process",
        data,
        blocking=True,
        return_response=True,
    )
    assert result is not None
    return result


def _speech(result: dict[str, Any]) -> str:
    speech = result["response"]["speech"]["plain"]["speech"]
    assert isinstance(speech, str)
    return speech


def _session_header(call: tuple[Any, ...]) -> str | None:
    """Return the session header of one chat POST, if the agent sent one."""
    headers = call[3]
    session = None if headers is None else headers.get(SESSION_HEADER)
    assert session is None or isinstance(session, str)
    return session


class _RecordingTool(llm.Tool):
    name = TOOL_NAME
    description = "Record a short note."
    integration = DOMAIN
    parameters = probatio.Schema({probatio.Required("note"): str})

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = calls

    @override
    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        self.calls.append(tool_input.tool_args)
        return llm.ToolResult(data={"recorded": True})


class _RecordingAPI(llm.API):
    def __init__(self, hass: HomeAssistant, calls: list[dict[str, Any]]) -> None:
        super().__init__(
            hass=hass, id="test_tools", name="Test tools", requires_admin=False
        )
        self.calls = calls

    @override
    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        return llm.APIInstance(
            api=self,
            api_prompt="Use the record_note tool when the user asks you to remember.",
            llm_context=llm_context,
            tools=[_RecordingTool(self.calls)],
        )


@pytest.mark.parametrize("plan", [PLAN_GO, PLAN_PAYG])
async def test_plain_answer_reaches_the_user(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
    plan: str,
) -> None:
    entry = _make_entry(plan=plan)
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    _queue_chat(aioclient_mock, plan, [_text_chunk("Three lights are on.")])

    result = await _process(hass, entity_id, "How many lights are on?", "kitchen")

    assert _speech(result) == "Three lights are on."
    assert result["response"]["response_type"] == "action_done"
    [call] = post_calls(aioclient_mock)
    assert _session_header(call) == ("kitchen" if plan == PLAN_GO else None)


@pytest.mark.parametrize(
    ("model", "temperature", "settings", "sent"),
    [
        (CHAT_MODEL_ID, True, {}, {}),
        (
            CHAT_MODEL_ID,
            True,
            {"reasoning_effort": "low", "temperature": 0.0},
            {"reasoning_effort": "low", "temperature": 0.0},
        ),
        # The model stopped declaring the saved level and temperature.
        (CHAT_MODEL_ID, False, {"reasoning_effort": "max", "temperature": 1.0}, {}),
        # GPT models can refuse a temperature while they reason.
        ("gpt-test", True, {"temperature": 1.0}, {}),
        (
            "gpt-test",
            True,
            {"reasoning_effort": "low", "temperature": 1.0},
            {"reasoning_effort": "low"},
        ),
        (
            "gpt-test",
            True,
            {"reasoning_effort": "none", "temperature": 1.0},
            {"reasoning_effort": "none", "temperature": 1.0},
        ),
    ],
)
async def test_request_carries_only_settings_the_model_declares(
    hass: HomeAssistant,
    aioclient_mock: Any,
    enable_custom_integrations: None,
    model: str,
    temperature: bool,
    settings: dict[str, Any],
    sent: dict[str, Any],
) -> None:
    row = model_record(model, "chat", ("chat-completions",))
    row["capabilities"]["reasoning"] = {"supported": True, "effort": ["none", "low"]}
    row["capabilities"]["temperature"] = temperature
    aioclient_mock.get(PAYG_MODELS_URL, json={"object": "list", "data": [row]})
    entity_id = await _setup(
        hass,
        _make_entry(plan=PLAN_PAYG, model=model, settings=settings),
        enable_custom_integrations=enable_custom_integrations,
    )
    _queue_chat(aioclient_mock, PLAN_PAYG, [_text_chunk("Hi.")])

    await _process(hass, entity_id, "Hello")

    [call] = post_calls(aioclient_mock)
    body = {key: value for key, value in call[2].items() if key != "messages"}
    assert body == {"model": model, "stream": True, **sent}


async def test_generated_conversation_id_is_the_go_session_header(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """Follow-ups reuse a generated ID and transcript; new turns can start fresh."""
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    _queue_chat(
        aioclient_mock,
        PLAN_GO,
        [
            _text_chunk(text)
            for text in ("First answer.", "Follow-up.", "Other answer.")
        ],
    )

    first = await _process(hass, entity_id, "Turn one")
    generated_id = first["conversation_id"]
    assert generated_id

    follow_up = await _process(hass, entity_id, "Turn two", generated_id)
    other = await _process(hass, entity_id, "New conversation")

    assert _speech(first) == "First answer."
    assert _speech(follow_up) == "Follow-up."
    assert follow_up["conversation_id"] == generated_id
    assert other["conversation_id"] != generated_id
    calls = post_calls(aioclient_mock)
    assert [_session_header(call) for call in calls] == [
        generated_id,
        generated_id,
        other["conversation_id"],
    ]
    assert calls[1][2]["messages"][-3:] == [
        {"role": "user", "content": "Turn one"},
        {"role": "assistant", "content": "First answer."},
        {"role": "user", "content": "Turn two"},
    ]
    assert [
        message for message in calls[2][2]["messages"] if message["role"] != "system"
    ] == [{"role": "user", "content": "New conversation"}]


async def test_stale_unknown_ulid_is_resolved_by_ha_before_the_header(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """An old ULID starts a new HA conversation; the header is the new ID."""
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    _queue_chat(aioclient_mock, PLAN_GO, [_text_chunk("Fresh answer.")])

    result = await _process(hass, entity_id, "Hello", STALE_ULID)

    resolved_id = result["conversation_id"]
    assert resolved_id != STALE_ULID
    [call] = post_calls(aioclient_mock)
    assert _session_header(call) == resolved_id


async def test_tools_are_opt_in_and_loop_with_one_conversation_header(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """A selected HA API exposes tools, runs them, then answers once."""
    tool_calls: list[dict[str, Any]] = []
    llm.async_register_api(hass, _RecordingAPI(hass, tool_calls))

    entry = _make_entry(llm_hass_api="test_tools")
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.attributes["supported_features"] & ConversationEntityFeature.CONTROL

    _queue_chat(
        aioclient_mock,
        PLAN_GO,
        [_tool_call_chunk(TOOL_NAME, TOOL_ARGS), _text_chunk(TOOL_ANSWER)],
    )

    result = await _process(hass, entity_id, "Remember to buy milk.")

    assert _speech(result) == TOOL_ANSWER
    assert tool_calls == [TOOL_ARGS]
    conversation_id = result["conversation_id"]
    assert conversation_id

    calls = post_calls(aioclient_mock)
    assert len(calls) == 2
    assert [_session_header(call) for call in calls] == [
        conversation_id,
        conversation_id,
    ]

    first_body = calls[0][2]
    assert [tool["function"]["name"] for tool in first_body["tools"]] == [TOOL_NAME]

    second_body = calls[1][2]
    tool_messages = [
        message for message in second_body["messages"] if message["role"] == "tool"
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0]["tool_call_id"] == TOOL_CALL_ID
    assert json.loads(tool_messages[0]["content"]) == {
        "data": {"recorded": True},
        "error": False,
    }
    assistant_messages = [
        message for message in second_body["messages"] if message["role"] == "assistant"
    ]
    assert assistant_messages[-1]["tool_calls"][0]["function"]["name"] == TOOL_NAME


async def test_tool_loop_exhaustion_is_reported_specifically(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    tool_calls: list[dict[str, Any]] = []
    llm.async_register_api(hass, _RecordingAPI(hass, tool_calls))
    entry = _make_entry(llm_hass_api="test_tools")
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    _queue_chat(
        aioclient_mock,
        PLAN_GO,
        [_tool_call_chunk(TOOL_NAME, TOOL_ARGS)] * MAX_TOOL_ITERATIONS,
    )

    result = await _process(hass, entity_id, "Remember to buy milk.")

    assert result["response"]["response_type"] == IntentResponseType.ERROR.value
    assert "did not finish its tool calls" in _speech(result)
    assert len(post_calls(aioclient_mock)) == MAX_TOOL_ITERATIONS


async def test_entity_uses_device_name_with_unchanged_entity_id(
    hass: HomeAssistant,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )

    registry = er.async_get(hass)
    entity = registry.async_get(entity_id)
    assert entity is not None
    assert entity.has_entity_name is True
    assert entity.name is None
    assert entity_id == "conversation.opencode_chat"
    state = hass.states.get(entity_id)
    assert state is not None
    assert state.name == "OpenCode chat"


async def test_tools_stay_off_without_an_llm_api(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """A default subentry exposes no HA tools and claims no control."""
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    state = hass.states.get(entity_id)
    assert state is not None
    assert not (
        state.attributes["supported_features"] & ConversationEntityFeature.CONTROL
    )

    _queue_chat(aioclient_mock, PLAN_GO, [_text_chunk("Hello.")])
    await _process(hass, entity_id, "Hello")

    body = post_calls(aioclient_mock)[0][2]
    assert "tools" not in body


async def test_header_safe_caller_ids_are_used_verbatim(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """Follow-ups keep their session; an unrelated conversation gets a new one."""
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    _queue_chat(
        aioclient_mock,
        PLAN_GO,
        [
            _text_chunk("First answer."),
            _text_chunk("Follow-up answer."),
            _text_chunk("Other conversation answer."),
        ],
    )

    first = await _process(hass, entity_id, "Turn one", "living-room")
    follow_up = await _process(hass, entity_id, "Turn two", "living-room")
    unrelated = await _process(hass, entity_id, "Hello", "bedroom")

    assert _speech(first) == "First answer."
    assert _speech(follow_up) == "Follow-up answer."
    assert _speech(unrelated) == "Other conversation answer."
    assert first["conversation_id"] == follow_up["conversation_id"] == "living-room"
    assert unrelated["conversation_id"] == "bedroom"
    assert [_session_header(call) for call in post_calls(aioclient_mock)] == [
        "living-room",
        "living-room",
        "bedroom",
    ]


async def test_unsafe_caller_id_keeps_its_public_id_and_gets_a_safe_header(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """HA keeps an unsafe custom ID; the wire gets a stable safe fallback.

    The fallback's exact form is an implementation detail, so this only
    requires that it is header-safe, is not the raw ID, and does not change
    between turns of the same conversation.
    """
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    _queue_chat(
        aioclient_mock,
        PLAN_GO,
        [_text_chunk("First answer."), _text_chunk("Follow-up answer.")],
    )

    first = await _process(hass, entity_id, "Turn one", UNSAFE_CONVERSATION_ID)
    follow_up = await _process(hass, entity_id, "Turn two", UNSAFE_CONVERSATION_ID)

    assert _speech(first) == "First answer."
    assert _speech(follow_up) == "Follow-up answer."
    assert (
        first["conversation_id"]
        == follow_up["conversation_id"]
        == (UNSAFE_CONVERSATION_ID)
    )

    headers = [_session_header(call) for call in post_calls(aioclient_mock)]
    assert headers[0] == headers[1]
    header = headers[0]
    assert header is not None
    assert header != UNSAFE_CONVERSATION_ID
    # The client only forwards a header value matching this pattern, so a raw
    # caller-defined ID that does not match must not reach the wire unchanged.
    assert _SESSION_ID_PATTERN.fullmatch(header)
    assert UNSAFE_CONVERSATION_ID not in header


async def test_model_without_tool_support_is_rejected_before_http(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    entry = _make_entry(model=DECISION_MODEL_ID, llm_hass_api="test_tools")
    # The API must exist before the entity resolves tools.
    llm.async_register_api(hass, _RecordingAPI(hass, []))
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )

    result = await _process(hass, entity_id, "Remember this.", "oops")

    assert result["response"]["response_type"] == IntentResponseType.ERROR.value
    assert "is no longer available for this conversation agent" in _speech(result)
    assert post_calls(aioclient_mock) == []


@pytest.mark.parametrize(("status", "needs_reauth"), [(401, True), (403, False)])
async def test_only_rejected_credentials_start_reauthentication(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
    status: int,
    needs_reauth: bool,
) -> None:
    entry = _make_entry(plan=PLAN_PAYG)
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    aioclient_mock.post(PAYG_CHAT_URL, status=status, json={"error": "refused"})

    result = await _process(hass, entity_id, "Hello", "new-session")
    await hass.async_block_till_done()

    assert result["response"]["response_type"] == IntentResponseType.ERROR.value
    assert (
        bool(list(entry.async_get_active_flows(hass, {SOURCE_REAUTH}))) is needs_reauth
    )
    assert len(post_calls(aioclient_mock)) == 1


def _queue_stream(aioclient_mock: Any, plan: str, bodies: list[str]) -> None:
    """Answer successive chat POSTs with SSE bodies."""
    queue = list(bodies)

    async def answer(method: str, request_url: URL, _data: Any) -> Any:
        assert queue, "the agent made more requests than the test queued"
        return AiohttpClientMockResponse(
            method,
            request_url,
            text=queue.pop(0),
            headers={"Content-Type": "text/event-stream"},
        )

    aioclient_mock.post(_chat_url(plan), side_effect=answer)


async def test_streamed_reply_is_assembled_and_streaming_is_advertised(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    entry = _make_entry()
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    entity = hass.data["conversation"].get_entity(entity_id)
    assert entity.supports_streaming is True
    _queue_stream(
        aioclient_mock,
        PLAN_GO,
        [
            sse(
                chunk({"role": "assistant", "content": ""}),
                text_chunk("Three "),
                text_chunk("lights "),
                text_chunk("are on."),
                chunk(finish_reason="stop"),
                {"choices": [], "usage": {"total_tokens": 9}},
            )
        ],
    )

    result = await _process(hass, entity_id, "How many lights are on?", "kitchen")

    assert _speech(result) == "Three lights are on."
    [call] = post_calls(aioclient_mock)
    assert call[2]["stream"] is True
    assert call[3]["Accept"] == "text/event-stream"
    assert _session_header(call) == "kitchen"


async def test_streamed_tool_call_is_executed_and_answered(
    hass: HomeAssistant,
    aioclient_mock: Any,
    mock_provider_http: Any,
    enable_custom_integrations: None,
) -> None:
    """A tool call split across SSE chunks runs once, then the next turn answers."""
    tool_calls: list[dict[str, Any]] = []
    llm.async_register_api(hass, _RecordingAPI(hass, tool_calls))
    entry = _make_entry(llm_hass_api="test_tools")
    entity_id = await _setup(
        hass, entry, enable_custom_integrations=enable_custom_integrations
    )
    arguments = json.dumps(TOOL_ARGS)
    _queue_stream(
        aioclient_mock,
        PLAN_GO,
        [
            sse(
                tool_fragment(
                    0, call_id=TOOL_CALL_ID, name=TOOL_NAME, arguments=arguments[:6]
                ),
                tool_fragment(0, arguments=arguments[6:]),
                chunk(finish_reason="tool_calls"),
            ),
            sse(
                text_chunk("I recorded "),
                text_chunk("your note."),
                chunk(finish_reason="stop"),
            ),
        ],
    )

    result = await _process(hass, entity_id, "Remember to buy milk.")

    assert _speech(result) == TOOL_ANSWER
    assert tool_calls == [TOOL_ARGS]
    calls = post_calls(aioclient_mock)
    assert len(calls) == 2
    tool_messages = [m for m in calls[1][2]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == [TOOL_CALL_ID]
