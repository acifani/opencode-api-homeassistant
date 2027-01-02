"""Real Home Assistant AI Task actions for OpenCode API.

Tests run against a real config entry and its real AI Task entity, through the
``ai_task`` services or ``ai_task.async_generate_data``. The provider is an
aiohttp transport mock, so setup and inference never leave the test process.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast, override
from unittest.mock import patch

import probatio
import pytest
from homeassistant.components import ai_task, media_source
from homeassistant.config_entries import SOURCE_REAUTH, ConfigEntryState
from homeassistant.const import CONF_API_KEY, EVENT_CALL_SERVICE
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers import llm
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.test_util.aiohttp import (
    AiohttpClientMocker,
    AiohttpClientMockResponse,
)

from custom_components.opencode_api import media
from custom_components.opencode_api.chat import MAX_TOOL_ITERATIONS
from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    DOMAIN,
    PLAN_GO,
    PLAN_PAYG,
    SUBENTRY_DECISION,
    SUBENTRY_IMAGE_TASK,
    SUBENTRY_TEXT_TASK,
)

from .test_streaming import chunk, sse, text_chunk

API_KEY = "oc_sk_ai_task_test_key"
PAYG_BASE = "https://opencode.ai/inference"
GO_BASE = "https://opencode.ai/inference/go"

CHAT_URL = f"{PAYG_BASE}/openai/v1/chat/completions"
DECISIONS_URL = f"{PAYG_BASE}/openai/v1/decisions"
IMAGES_URL = f"{PAYG_BASE}/openai/v1/images/generations"

GO_CHAT_URL = f"{GO_BASE}/openai/v1/chat/completions"

SESSION_HEADER = "x-opencode-session"


def _chat_model(model_id: str, *, structured: bool = True) -> dict[str, Any]:
    capabilities: dict[str, Any] = {"tools": {"supported": True}}
    if structured:
        capabilities["structured_output"] = True
    return {
        "id": model_id,
        "object": "model",
        "name": model_id,
        "type": "chat",
        "modalities": {"input": ["text"], "output": ["text"]},
        "capabilities": capabilities,
        "cost": {"text": {"input": {"price": 1}, "output": {"price": 2}}},
        "api": {"chat-completions": {"base_url": f"{PAYG_BASE}/openai/v1"}},
    }


def _decision_model(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "name": model_id,
        "type": "decision",
        "modalities": {"input": ["text"], "output": ["decision"]},
        "capabilities": {},
        "cost": {"text": {"input": {"price": 1}, "output": {"price": 2}}},
        "api": {"decisions": {"base_url": f"{PAYG_BASE}/openai/v1"}},
    }


def _image_model(model_id: str) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "name": model_id,
        "type": "image",
        "modalities": {"input": ["text"], "output": ["image/png"]},
        "capabilities": {},
        "cost": {"text": {"input": {"price": 1}, "output": {"price": 2}}},
        "api": {"images": {"base_url": f"{PAYG_BASE}/openai/v1"}},
    }


def _subentry(kind: str, title: str, model: str) -> dict[str, Any]:
    return {
        "data": {"model": model},
        "subentry_type": kind,
        "title": title,
        "unique_id": None,
    }


def _png_bytes() -> bytes:
    """Build a tiny PNG with a readable IHDR width and height."""
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + (24).to_bytes(4, "big")
        + (16).to_bytes(4, "big")
        + b"\x08\x06\x00\x00\x00"
    )


def _response(value: Any) -> dict[str, Any]:
    """Narrow HA's JSON-valued service response to a plain mapping."""
    assert isinstance(value, dict)
    return cast("dict[str, Any]", value)


def _posts(aioclient_mock: AiohttpClientMocker, url: str) -> list[tuple[Any, ...]]:
    return [
        call
        for call in aioclient_mock.mock_calls
        if call[0].lower() == "post" and str(call[1]) == url
    ]


def _session_header(call: tuple[Any, ...]) -> str | None:
    headers = call[3]
    session = headers.get(SESSION_HEADER) if headers else None
    assert session is None or isinstance(session, str)
    return session


def _entity_id(
    hass: HomeAssistant,
    entry: MockConfigEntry,
    subentry_type: str,
    *,
    title: str | None = None,
) -> str:
    """Find the AI Task entity bound to a subentry, whatever HA named it."""
    subentry = next(
        item
        for item in entry.subentries.values()
        if item.subentry_type == subentry_type
        and (title is None or item.title == title)
    )
    registry = er.async_get(hass)
    for entity in er.async_entries_for_config_entry(registry, entry.entry_id):
        if (
            entity.domain == "ai_task"
            and entity.config_subentry_id == subentry.subentry_id
        ):
            return entity.entity_id
    raise AssertionError(f"No ai_task entity for subentry {subentry.subentry_id}")


@pytest.fixture
def models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            _chat_model("chat-model"),
            _chat_model("plain-chat", structured=False),
            _decision_model("decision-model"),
            _image_model("image-model"),
        ],
    }


@pytest.fixture
def setup_profile(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    tmp_path: Any,
    enable_custom_integrations: None,
) -> Callable[..., Any]:
    """Load one profile with a mocked, keyed model list."""
    hass.config.media_dirs = {"local": str(tmp_path / "media")}

    async def _setup(
        *,
        subentries: list[dict[str, Any]],
        plan: str = PLAN_PAYG,
        go_chat_ack: bool = False,
    ) -> MockConfigEntry:
        # The default conversation agent reads exposed entities at HA start.
        assert await async_setup_component(hass, "homeassistant", {})
        base = PAYG_BASE if plan == PLAN_PAYG else GO_BASE
        aioclient_mock.get(f"{base}/v1/models", json=models)
        entry = MockConfigEntry(
            domain=DOMAIN,
            title="OpenCode",
            data={
                CONF_API_KEY: API_KEY,
                CONF_PLAN: plan,
                CONF_GO_CHAT_ACK: go_chat_ack,
            },
            subentries_data=tuple(subentries),
        )
        entry.add_to_hass(hass)
        assert await hass.config_entries.async_setup(entry.entry_id)
        await hass.async_block_till_done()
        assert not [
            call for call in aioclient_mock.mock_calls if call[0].lower() == "post"
        ]
        return entry

    return _setup


def _mock_chat(
    aioclient_mock: AiohttpClientMocker, text: str, *, base: str = PAYG_BASE
) -> None:
    aioclient_mock.post(
        f"{base}/openai/v1/chat/completions",
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "delta": {"content": text},
                    "finish_reason": "stop",
                }
            ],
        },
    )


def _queue_chat(
    aioclient_mock: AiohttpClientMocker, base: str, responses: list[dict[str, Any]]
) -> None:
    """Answer successive chat POSTs with the given completion bodies."""
    queue = list(responses)

    async def answer(method: str, request_url: Any, _data: Any) -> Any:
        assert queue, "the task made more chat requests than the test queued"
        return AiohttpClientMockResponse(method, request_url, json=queue.pop(0))

    aioclient_mock.post(f"{base}/openai/v1/chat/completions", side_effect=answer)


def _tool_chunk(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """One completion that asks HA to run a tool before answering."""
    return {
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_note",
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


class _RecordingTool(llm.Tool):
    """A test-only HA tool that records each call the model makes to it."""

    name = "record_note"
    description = "Record a short note."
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


class _ToolAPI(llm.API):
    def __init__(self, hass: HomeAssistant, calls: list[dict[str, Any]]) -> None:
        super().__init__(
            hass=hass,
            id="test_ai_task_tools",
            name="Test AI Task tools",
            requires_admin=False,
        )
        self.calls = calls

    @override
    async def async_get_api_instance(
        self, llm_context: llm.LLMContext
    ) -> llm.APIInstance:
        return llm.APIInstance(
            api=self,
            api_prompt="Use record_note when the user asks you to remember.",
            llm_context=llm_context,
            tools=[_RecordingTool(self.calls)],
        )


async def test_text_task_returns_native_text(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "The garage door is open.")

    result = _response(
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "home summary",
                "instructions": "Summarize the home state",
                "entity_id": entity_id,
            },
            blocking=True,
            return_response=True,
        )
    )

    assert result["data"] == "The garage door is open."
    assert isinstance(result["conversation_id"], str) and result["conversation_id"]
    posts = _posts(aioclient_mock, CHAT_URL)
    assert len(posts) == 1
    assert _session_header(posts[0]) is None
    payload = posts[0][2]
    assert payload["model"] == "chat-model"
    assert payload["messages"][-1] == {
        "role": "user",
        "content": "Summarize the home state",
    }


async def test_structured_task_parses_provider_json(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Structured", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, '{"name": "Ada", "age": 37}')

    result = _response(
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "resident",
                "instructions": "Name the resident and their age",
                "entity_id": entity_id,
                "structure": {
                    "name": {"selector": {"text": {}}, "required": True},
                    "age": {"selector": {"number": {}}},
                },
            },
            blocking=True,
            return_response=True,
        )
    )

    assert result["data"] == {"name": "Ada", "age": 37}


@pytest.mark.parametrize(("plan", "base"), [(PLAN_PAYG, PAYG_BASE), (PLAN_GO, GO_BASE)])
async def test_decision_returns_typed_probabilities(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    plan: str,
    base: str,
) -> None:
    entry = await setup_profile(
        plan=plan,
        subentries=[_subentry(SUBENTRY_DECISION, "Delivery", "decision-model")],
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_DECISION)
    url = f"{base}/openai/v1/decisions"
    aioclient_mock.post(
        url,
        json={
            "model": "decision-model",
            "answers": [
                {"type": "predicate", "name": "delivered", "probability": 0.93},
                {
                    "type": "choice",
                    "name": "location",
                    "choice": "door",
                    "probabilities": [
                        {"value": "door", "probability": 0.9},
                        {"value": "other", "probability": 0.1},
                    ],
                },
                {
                    "type": "score",
                    "name": "urgency",
                    "score": 0.2,
                    "probabilities": [
                        {"value": 1, "probability": 0.2},
                        {"value": 0, "probability": 0.8},
                    ],
                },
            ],
        },
    )

    result = _response(
        await hass.services.async_call(
            "ai_task",
            "evaluate",
            {
                "task_name": "Check delivery",
                "entity_id": entity_id,
                "state": "Your package was left at the front door.",
                "questions": {
                    "delivered": {
                        "type": "noul",
                        "instructions": "Has the package arrived?",
                    },
                    "location": {
                        "type": "choice",
                        "instructions": "Where was the package left?",
                        "criteria": {"door": "Front door", "other": "Elsewhere"},
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this?",
                        "criteria": ["Calm", "Urgent"],
                    },
                },
            },
            blocking=True,
            return_response=True,
        )
    )

    assert result["answers"]["delivered"] == {"type": "noul", "noul": 0.93}
    assert result["answers"]["location"] == {
        "type": "choice",
        "choice": "door",
        "probabilities": {"door": 0.9, "other": 0.1},
    }
    assert result["answers"]["urgency"]["type"] == "score"
    assert result["answers"]["urgency"]["score"] == pytest.approx(0.2)
    assert result["answers"]["urgency"]["probabilities"] == pytest.approx([0.8, 0.2])
    posts = _posts(aioclient_mock, url)
    assert len(posts) == 1
    assert _session_header(posts[0]) is None
    questions = posts[0][2]["questions"]
    assert [question["type"] for question in questions] == [
        "predicate",
        "choice",
        "score",
    ]


async def test_image_task_generates_payg_image(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_IMAGE_TASK, "Pictures", "image-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_IMAGE_TASK)
    aioclient_mock.post(
        IMAGES_URL,
        json={
            "data": [
                {
                    "b64_json": base64.b64encode(_png_bytes()).decode("ascii"),
                    "revised_prompt": "a tiny flag",
                }
            ]
        },
    )

    result = _response(
        await hass.services.async_call(
            "ai_task",
            "generate_image",
            {
                "task_name": "flag",
                "instructions": "Draw a tiny flag",
                "entity_id": entity_id,
            },
            blocking=True,
            return_response=True,
        )
    )

    assert result["mime_type"] == "image/png"
    assert result["width"] == 24
    assert result["height"] == 16
    assert result["model"] == "image-model"
    assert result["revised_prompt"] == "a tiny flag"
    assert result["media_source_id"].startswith("media-source://ai_task/image/")
    assert result["url"].startswith("/")
    posts = _posts(aioclient_mock, IMAGES_URL)
    assert len(posts) == 1
    assert _session_header(posts[0]) is None
    assert posts[0][2] == {"model": "image-model", "prompt": "Draw a tiny flag"}


async def test_image_subentry_is_not_created_on_go(
    hass: HomeAssistant, setup_profile: Callable[..., Any]
) -> None:
    entry = await setup_profile(
        plan=PLAN_GO,
        go_chat_ack=True,
        subentries=[_subentry(SUBENTRY_IMAGE_TASK, "Pictures", "image-model")],
    )

    registry = er.async_get(hass)
    assert not [
        entity
        for entity in er.async_entries_for_config_entry(registry, entry.entry_id)
        if entity.domain == "ai_task"
    ]


@pytest.mark.parametrize(
    ("status", "body", "expected_key"),
    [
        (402, {"error": {"message": "budget exhausted"}}, "budget"),
        (
            403,
            {
                "error": {
                    "type": "EntitlementError",
                    "message": "plan does not cover images",
                }
            },
            "entitlement",
        ),
    ],
)
async def test_image_billing_failure_raises_home_assistant_error(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    status: int,
    body: Mapping[str, Any],
    expected_key: str,
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_IMAGE_TASK, "Pictures", "image-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_IMAGE_TASK)
    aioclient_mock.post(IMAGES_URL, status=status, json=body)

    with pytest.raises(HomeAssistantError) as err:
        await hass.services.async_call(
            "ai_task",
            "generate_image",
            {
                "task_name": "flag",
                "instructions": "Draw a tiny flag",
                "entity_id": entity_id,
            },
            blocking=True,
            return_response=True,
        )

    assert err.value.translation_key == expected_key


async def test_structured_task_uses_json_mode_without_structured_capability(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    """JSON mode is requested and validated locally on any text model."""
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Plain", "plain-chat")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, '{"name": "Ada"}')

    result = await _generate(
        hass,
        entity_id,
        "Name the resident",
        structure={"name": {"selector": {"text": {}}, "required": True}},
    )

    assert result["data"] == {"name": "Ada"}
    posts = _posts(aioclient_mock, CHAT_URL)
    assert len(posts) == 1
    assert posts[0][2]["response_format"] == {"type": "json_object"}


async def test_structured_task_sends_the_saved_model_settings(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    models["data"][0]["capabilities"]["reasoning"] = {"effort": ["low", "high"]}
    subentry = _subentry(SUBENTRY_TEXT_TASK, "Thinker", "chat-model")
    subentry["data"]["reasoning_effort"] = "high"
    entry = await setup_profile(subentries=[subentry])
    _mock_chat(aioclient_mock, '{"name": "Ada"}')

    await _generate(
        hass,
        _entity_id(hass, entry, SUBENTRY_TEXT_TASK),
        "Name the resident",
        structure={"name": {"selector": {"text": {}}, "required": True}},
    )

    [post] = _posts(aioclient_mock, CHAT_URL)
    assert post[2]["reasoning_effort"] == "high"
    assert post[2]["response_format"] == {"type": "json_object"}


async def test_text_task_sends_the_saved_temperature(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    models["data"][0]["capabilities"]["temperature"] = True
    subentry = _subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")
    subentry["data"]["temperature"] = 0.0
    entry = await setup_profile(subentries=[subentry])
    _mock_chat(aioclient_mock, "Done.")

    result = await _generate(
        hass,
        _entity_id(hass, entry, SUBENTRY_TEXT_TASK),
        "Summarize the home state",
    )

    assert result["data"] == "Done."
    [post] = _posts(aioclient_mock, CHAT_URL)
    assert post[2]["temperature"] == 0.0


@pytest.mark.parametrize(
    "provider_json",
    [
        '{"age": 37}',
        '{"name": 7}',
        '{"name": "Ada", "age": "thirty"}',
        '{"name": "Ada", "unexpected": true}',
    ],
)
async def test_structured_task_validates_declared_shape(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    provider_json: str,
) -> None:
    """Valid JSON outside the declared structure never reaches automations."""
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Structured", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, provider_json)

    with pytest.raises(HomeAssistantError) as err:
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "resident",
                "instructions": "Name the resident and their age",
                "entity_id": entity_id,
                "structure": {
                    "name": {"selector": {"text": {}}, "required": True},
                    "age": {"selector": {"number": {}}},
                },
            },
            blocking=True,
            return_response=True,
        )

    assert err.value.translation_key == "invalid_structure"


async def test_text_task_maps_invalid_provider_completion(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    aioclient_mock.post(CHAT_URL, json={"choices": []})

    with pytest.raises(HomeAssistantError) as err:
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "home summary",
                "instructions": "Summarize the home state",
                "entity_id": entity_id,
            },
            blocking=True,
            return_response=True,
        )

    assert err.value.translation_key == "invalid_completion"


async def test_configured_prompt_appends_to_ha_system_prompt(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    subentry = _subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")
    subentry["data"]["prompt"] = "Always answer briefly."
    entry = await setup_profile(subentries=[subentry])
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "Done.")

    await hass.services.async_call(
        "ai_task",
        "generate_data",
        {
            "task_name": "home summary",
            "instructions": "Summarize the home state",
            "entity_id": entity_id,
        },
        blocking=True,
        return_response=True,
    )

    system = _posts(aioclient_mock, CHAT_URL)[0][2]["messages"][0]["content"]
    assert "You are a Home Assistant expert" in system
    assert "Always answer briefly." in system


async def test_go_text_task_invocations_get_distinct_ha_ids(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    """Each public task call owns a different HA ID and sends that ID as its header.

    The ``generate_data`` service cannot take a conversation ID, so HA cannot
    continue a previous task through this API. Two calls must not reuse an ID
    or a Go session header.
    """
    entry = await setup_profile(
        plan=PLAN_GO,
        go_chat_ack=True,
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")],
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "Done.", base=GO_BASE)

    async def _call(instructions: str) -> dict[str, Any]:
        return _response(
            await hass.services.async_call(
                "ai_task",
                "generate_data",
                {
                    "task_name": "home summary",
                    "instructions": instructions,
                    "entity_id": entity_id,
                },
                blocking=True,
                return_response=True,
            )
        )

    first = await _call("First summary")
    second = await _call("Second summary")

    assert first["conversation_id"] and second["conversation_id"]
    assert first["conversation_id"] != second["conversation_id"]
    posts = _posts(aioclient_mock, GO_CHAT_URL)
    assert len(posts) == 2
    assert [_session_header(call) for call in posts] == [
        first["conversation_id"],
        second["conversation_id"],
    ]


async def test_text_task_tool_loop_exhaustion_is_reported_specifically(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _queue_chat(
        aioclient_mock,
        PAYG_BASE,
        [_tool_chunk("record_note", {"note": "buy milk"})] * MAX_TOOL_ITERATIONS,
    )
    tool_calls: list[dict[str, Any]] = []

    with pytest.raises(HomeAssistantError, match="did not finish its tool calls"):
        await ai_task.async_generate_data(
            hass,
            task_name="remember",
            instructions="Remember to buy milk.",
            entity_id=entity_id,
            llm_api=_ToolAPI(hass, tool_calls),
        )

    assert len(tool_calls) == MAX_TOOL_ITERATIONS
    assert len(_posts(aioclient_mock, f"{PAYG_BASE}/openai/v1/chat/completions")) == (
        MAX_TOOL_ITERATIONS
    )


async def test_go_text_task_tool_loop_keeps_one_session_header(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    """Tool iterations inside one Go task share the task's HA conversation ID.

    HA's ``generate_data`` service drops the ``llm_api`` argument, so the test
    calls HA's public ``ai_task.async_generate_data`` helper with one tool API.
    That still runs the real entity and its real tool loop; only the transport
    is mocked.
    """
    entry = await setup_profile(
        plan=PLAN_GO,
        go_chat_ack=True,
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")],
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _queue_chat(
        aioclient_mock,
        GO_BASE,
        [
            _tool_chunk("record_note", {"note": "buy milk"}),
            {
                "id": "chatcmpl-final",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "I recorded your note.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        ],
    )
    tool_calls: list[dict[str, Any]] = []

    result = await ai_task.async_generate_data(
        hass,
        task_name="remember",
        instructions="Remember to buy milk.",
        entity_id=entity_id,
        llm_api=_ToolAPI(hass, tool_calls),
    )

    assert result.data == "I recorded your note."
    assert tool_calls == [{"note": "buy milk"}]
    posts = _posts(aioclient_mock, GO_CHAT_URL)
    assert len(posts) == 2
    assert all(_session_header(call) == result.conversation_id for call in posts)


async def test_task_rejects_unknown_tool_metadata_without_inference(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    models["data"] = [_bare_chat_model("chat-model")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)

    with pytest.raises(HomeAssistantError) as err:
        await ai_task.async_generate_data(
            hass,
            task_name="remember",
            instructions="Remember to buy milk.",
            entity_id=entity_id,
            llm_api=_ToolAPI(hass, []),
        )

    assert err.value.translation_key == "model_capability_unpublished"
    assert err.value.translation_placeholders == {
        "model": "chat-model",
        "feature": "text tasks",
        "capability": "Home Assistant tools",
    }
    assert len(_gets(aioclient_mock)) == 2
    assert _posts(aioclient_mock, CHAT_URL) == []


async def test_task_rejects_declared_missing_tools_without_refresh(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    model = _chat_model("chat-model")
    model["capabilities"]["tools"] = {"supported": False}
    models["data"] = [model]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)

    with pytest.raises(HomeAssistantError) as err:
        await ai_task.async_generate_data(
            hass,
            task_name="remember",
            instructions="Remember to buy milk.",
            entity_id=entity_id,
            llm_api=_ToolAPI(hass, []),
        )

    assert err.value.translation_key == "model_capability_unsupported"
    assert err.value.translation_placeholders == {
        "model": "chat-model",
        "feature": "text tasks",
        "capability": "Home Assistant tools",
    }
    assert len(_gets(aioclient_mock)) == 1
    assert _posts(aioclient_mock, CHAT_URL) == []


def _completion(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "delta": {"content": text},
                "finish_reason": "stop",
            }
        ],
    }


def _models_payload(*rows: dict[str, Any]) -> dict[str, Any]:
    """Wrap catalog rows in the OpenAI list shape."""
    return {"object": "list", "data": list(rows)}


def _without(payload: Mapping[str, Any], *model_ids: str) -> dict[str, Any]:
    return _models_payload(
        *(row for row in payload["data"] if row["id"] not in model_ids)
    )


def _bare_chat_model(model_id: str) -> dict[str, Any]:
    """Build a chat row whose optional capability metadata is unpublished."""
    model = _chat_model(model_id)
    model["capabilities"] = {}
    return model


class _ModelListSource:
    """A keyed model-list response a test can replace between service calls."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.payloads: list[dict[str, Any]] = [_models_payload(*payload["data"])]

    def set(self, payload: Mapping[str, Any]) -> None:
        self.payloads[:] = [_models_payload(*payload["data"])]

    def sequence(self, *payloads: Mapping[str, Any]) -> None:
        self.payloads[:] = [_models_payload(*item["data"]) for item in payloads]

    async def answer(self, method: str, request_url: Any, _data: Any) -> Any:
        payload = self.payloads.pop(0) if len(self.payloads) > 1 else self.payloads[0]
        return AiohttpClientMockResponse(method, request_url, json=payload)


@pytest.fixture
def model_list(
    aioclient_mock: AiohttpClientMocker, models: dict[str, Any]
) -> _ModelListSource:
    """Register a swappable keyed model list before profile setup runs."""
    source = _ModelListSource(models)
    for base in (PAYG_BASE, GO_BASE):
        aioclient_mock.get(f"{base}/v1/models", side_effect=source.answer)
    return source


def _gets(aioclient_mock: AiohttpClientMocker) -> list[tuple[Any, ...]]:
    """Return every keyed model-list GET, for either plan."""
    return [
        call
        for call in aioclient_mock.mock_calls
        if call[0].lower() == "get" and str(call[1]).endswith("/v1/models")
    ]


def _task_entity_record(
    hass: HomeAssistant, entry: MockConfigEntry, subentry_type: str
) -> Any:
    """Find the registry entry bound to a subentry's AI Task entity."""
    subentry = next(
        item
        for item in entry.subentries.values()
        if item.subentry_type == subentry_type
    )
    return next(
        entity
        for entity in er.async_entries_for_config_entry(
            er.async_get(hass), entry.entry_id
        )
        if entity.domain == "ai_task"
        and entity.config_subentry_id == subentry.subentry_id
    )


def _inference_posts(aioclient_mock: AiohttpClientMocker) -> list[tuple[Any, ...]]:
    urls = {CHAT_URL, DECISIONS_URL, IMAGES_URL, GO_CHAT_URL}
    return [
        call
        for call in aioclient_mock.mock_calls
        if call[0].lower() == "post" and str(call[1]) in urls
    ]


async def _generate(
    hass: HomeAssistant,
    entity_id: str,
    instructions: str = "Summarize the home state",
    **extra: Any,
) -> dict[str, Any]:
    """Call the real generate_data action on one entity."""
    return _response(
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "home summary",
                "instructions": instructions,
                "entity_id": entity_id,
                **extra,
            },
            blocking=True,
            return_response=True,
        )
    )


async def test_healthy_setup_adds_no_get_and_absent_reload_recovers(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    model_list: _ModelListSource,
    models: dict[str, Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    subentry_id = next(iter(entry.subentries.values())).subentry_id
    _queue_chat(
        aioclient_mock,
        PAYG_BASE,
        [_completion("First answer."), _completion("Restored answer.")],
    )

    gets_after_setup = len(_gets(aioclient_mock))
    assert (await _generate(hass, entity_id))["data"] == "First answer."
    assert len(_gets(aioclient_mock)) == gets_after_setup
    posts = _posts(aioclient_mock, CHAT_URL)
    assert len(posts) == 1
    assert posts[0][2]["model"] == "chat-model"

    model_list.set(_without(models, "chat-model"))
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()
    assert _entity_id(hass, entry, SUBENTRY_TEXT_TASK) == entity_id
    assert _task_entity_record(hass, entry, SUBENTRY_TEXT_TASK).unique_id == subentry_id
    gets_after_reload = len(_gets(aioclient_mock))

    with pytest.raises(HomeAssistantError) as err:
        await _generate(hass, entity_id, "Try again")
    assert err.value.translation_key == "model_absent"
    assert err.value.translation_placeholders == {
        "model": "chat-model",
        "feature": "text tasks",
    }
    assert len(_inference_posts(aioclient_mock)) == 1
    assert len(_gets(aioclient_mock)) - gets_after_reload == 1

    model_list.set(models)
    result = await _generate(hass, entity_id, "Try again")
    assert result["data"] == "Restored answer."
    restored = _posts(aioclient_mock, CHAT_URL)
    assert len(restored) == 2
    assert restored[1][2]["model"] == "chat-model"
    assert _entity_id(hass, entry, SUBENTRY_TEXT_TASK) == entity_id
    assert entry.state is ConfigEntryState.LOADED


async def test_automation_task_keeps_target_when_model_returns(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    model_list: _ModelListSource,
    models: dict[str, Any],
) -> None:
    model_list.set(_without(models, "chat-model"))
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    entity = _task_entity_record(hass, entry, SUBENTRY_TEXT_TASK)
    assert entity.unique_id == next(iter(entry.subentries.values())).subentry_id
    device = dr.async_get(hass).async_get(entity.device_id)
    assert isinstance(device, dr.DeviceEntry)
    assert device.model == "chat-model"

    assert await async_setup_component(
        hass,
        "automation",
        {
            "automation": [
                {
                    "alias": "AI task with a missing model",
                    "trigger": {
                        "platform": "event",
                        "event_type": "test_ai_task_model_recovery",
                    },
                    "action": {
                        "action": "ai_task.generate_data",
                        "data": {
                            "task_name": "home summary",
                            "instructions": "Summarize the home state",
                            "entity_id": entity_id,
                        },
                        "response_variable": "task_result",
                    },
                }
            ]
        },
    )
    await hass.async_block_till_done()

    targets: list[str] = []

    def _record(event: Any) -> None:
        if (
            event.data.get("domain") == "ai_task"
            and event.data.get("service") == "generate_data"
        ):
            raw = event.data["service_data"].get("entity_id", [])
            targets.extend([raw] if isinstance(raw, str) else list(raw))

    hass.bus.async_listen(EVENT_CALL_SERVICE, _record)

    gets_before = len(_gets(aioclient_mock))
    for _ in range(2):
        hass.bus.async_fire("test_ai_task_model_recovery")
        await hass.async_block_till_done()
    assert len(_gets(aioclient_mock)) - gets_before == 2
    assert not _inference_posts(aioclient_mock)
    assert targets == [entity_id, entity_id]

    model_list.set(models)
    _queue_chat(aioclient_mock, PAYG_BASE, [_completion("Recovered.")])
    hass.bus.async_fire("test_ai_task_model_recovery")
    await hass.async_block_till_done()
    posts = _posts(aioclient_mock, CHAT_URL)
    assert len(posts) == 1
    assert posts[0][2]["model"] == "chat-model"
    assert targets == [entity_id, entity_id, entity_id]
    assert _entity_id(hass, entry, SUBENTRY_TEXT_TASK) == entity_id
    assert entry.state is ConfigEntryState.LOADED


async def test_explicit_incompatibility_blocks_inference_and_keeps_entity(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    """An explicit model mismatch gets guidance, not a different model."""
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "image-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)

    for _ in range(2):
        gets_before = len(_gets(aioclient_mock))
        with pytest.raises(HomeAssistantError) as err:
            await _generate(hass, entity_id)
        assert err.value.translation_key == "model_incompatible"
        assert err.value.translation_placeholders == {
            "model": "image-model",
            "feature": "text tasks",
        }
        assert len(_gets(aioclient_mock)) - gets_before == 1
    assert not _inference_posts(aioclient_mock)
    assert _entity_id(hass, entry, SUBENTRY_TEXT_TASK) == entity_id
    assert entry.state is ConfigEntryState.LOADED


async def test_structured_task_needs_no_structured_capability_metadata(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    model_list: _ModelListSource,
) -> None:
    model_list.set(_models_payload(_bare_chat_model("chat-model")))
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Structured", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _queue_chat(aioclient_mock, PAYG_BASE, [_completion('{"name": "Ada"}')])

    result = await _generate(
        hass,
        entity_id,
        "Name the resident",
        structure={"name": {"selector": {"text": {}}, "required": True}},
    )

    assert result["data"] == {"name": "Ada"}
    assert len(_gets(aioclient_mock)) == 1
    assert len(_posts(aioclient_mock, CHAT_URL)) == 1


async def test_decision_task_keeps_entity_when_model_returns(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    model_list: _ModelListSource,
    models: dict[str, Any],
) -> None:
    model_list.set(_without(models, "decision-model"))
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_DECISION, "Delivery", "decision-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_DECISION)
    assert ir.async_get(hass).issues
    details = {
        "task_name": "Check delivery",
        "entity_id": entity_id,
        "state": "Your package was left at the front door.",
        "questions": {
            "delivered": {"type": "noul", "instructions": "Has the package arrived?"}
        },
    }

    gets_before_block = len(_gets(aioclient_mock))
    with pytest.raises(HomeAssistantError) as err:
        await hass.services.async_call(
            "ai_task", "evaluate", details, blocking=True, return_response=True
        )
    assert err.value.translation_key == "model_absent"
    assert err.value.translation_placeholders == {
        "model": "decision-model",
        "feature": "decision tasks",
    }
    assert len(_gets(aioclient_mock)) - gets_before_block == 1
    assert not _inference_posts(aioclient_mock)

    model_list.set(models)
    aioclient_mock.post(
        DECISIONS_URL,
        json={
            "model": "decision-model",
            "answers": [
                {"type": "predicate", "name": "delivered", "probability": 0.93}
            ],
        },
    )
    result = _response(
        await hass.services.async_call(
            "ai_task", "evaluate", details, blocking=True, return_response=True
        )
    )
    assert result["answers"]["delivered"] == {"type": "noul", "noul": 0.93}
    posts = _posts(aioclient_mock, DECISIONS_URL)
    assert len(posts) == 1
    assert posts[0][2]["model"] == "decision-model"
    assert _entity_id(hass, entry, SUBENTRY_DECISION) == entity_id
    # The task's fresh read replaces the profile's list, clearing the repair.
    assert entry.runtime_data.catalog.model_for("decision-model", "decision")
    assert not ir.async_get(hass).issues


async def test_image_task_keeps_entity_when_model_returns(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
    model_list: _ModelListSource,
    models: dict[str, Any],
) -> None:
    model_list.set(_without(models, "image-model"))
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_IMAGE_TASK, "Pictures", "image-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_IMAGE_TASK)
    details = {
        "task_name": "flag",
        "instructions": "Draw a tiny flag",
        "entity_id": entity_id,
    }

    gets_before_block = len(_gets(aioclient_mock))
    with pytest.raises(HomeAssistantError) as err:
        await hass.services.async_call(
            "ai_task", "generate_image", details, blocking=True, return_response=True
        )
    assert err.value.translation_key == "model_absent"
    assert err.value.translation_placeholders == {
        "model": "image-model",
        "feature": "image tasks",
    }
    assert len(_gets(aioclient_mock)) - gets_before_block == 1
    assert not _inference_posts(aioclient_mock)

    model_list.set(models)
    aioclient_mock.post(
        IMAGES_URL,
        json={
            "data": [
                {
                    "b64_json": base64.b64encode(_png_bytes()).decode("ascii"),
                    "revised_prompt": "a tiny flag",
                }
            ]
        },
    )
    result = _response(
        await hass.services.async_call(
            "ai_task", "generate_image", details, blocking=True, return_response=True
        )
    )
    assert result["mime_type"] == "image/png"
    posts = _posts(aioclient_mock, IMAGES_URL)
    assert len(posts) == 1
    assert posts[0][2]["model"] == "image-model"
    assert _entity_id(hass, entry, SUBENTRY_IMAGE_TASK) == entity_id


def _vision_chat_model(model_id: str, *types: str) -> dict[str, Any]:
    model = _chat_model(model_id)
    model["modalities"] = {"input": ["text", *types], "output": ["text"]}
    return model


def _vision_decision_model(model_id: str, *types: str) -> dict[str, Any]:
    model = _decision_model(model_id)
    model["modalities"] = {"input": ["text", *types], "output": ["decision"]}
    return model


def _image_files(tmp_path: Path, sizes: list[int]) -> list[Path]:
    paths = []
    for index, size in enumerate(sizes):
        path = tmp_path / f"snapshot_{index}.png"
        path.write_bytes(b"x" * size)
        paths.append(path)
    return paths


async def _generate_with_attachments(
    hass: HomeAssistant,
    entity_id: str,
    media: list[tuple[Path, str]],
) -> ai_task.GenDataTaskResult:
    """Run a text task whose attachments resolve to the given files."""
    resolved = [
        media_source.PlayMedia(
            url=f"http://example.com/{path.name}", mime_type=mime, path=path
        )
        for path, mime in media
    ]
    with patch(
        "homeassistant.components.media_source.async_resolve_media",
        side_effect=resolved,
    ):
        return await ai_task.async_generate_data(
            hass,
            task_name="look",
            entity_id=entity_id,
            instructions="What is in the picture?",
            attachments=[
                {"media_content_id": f"media-source://media/{path.name}"}
                for path, _mime in media
            ],
        )


def _supports_attachments(hass: HomeAssistant, entity_id: str) -> bool:
    state = hass.states.get(entity_id)
    assert state is not None
    features = ai_task.AITaskEntityFeature(state.attributes["supported_features"])
    return bool(features & ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS)


async def test_attachment_support_follows_advertised_image_input(
    hass: HomeAssistant,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    models["data"] = [
        _vision_chat_model("vision-chat", "image/png"),
        _chat_model("chat-model"),
        _vision_decision_model("vision-decision", "image/png"),
        _decision_model("decision-model"),
    ]
    entry = await setup_profile(
        subentries=[
            _subentry(SUBENTRY_TEXT_TASK, "Vision writer", "vision-chat"),
            _subentry(SUBENTRY_TEXT_TASK, "Text writer", "chat-model"),
            _subentry(SUBENTRY_DECISION, "Vision decider", "vision-decision"),
            _subentry(SUBENTRY_DECISION, "Text decider", "decision-model"),
        ]
    )

    def supports(kind: str, title: str) -> bool:
        return _supports_attachments(hass, _entity_id(hass, entry, kind, title=title))

    assert supports(SUBENTRY_TEXT_TASK, "Vision writer")
    assert not supports(SUBENTRY_TEXT_TASK, "Text writer")
    assert supports(SUBENTRY_DECISION, "Vision decider")
    assert not supports(SUBENTRY_DECISION, "Text decider")


def _listed_row(plan: str, model_id: str) -> dict[str, Any]:
    """Return a row copied unchanged from OpenCode's live model list."""
    rows = json.loads(
        (Path(__file__).parent / "fixtures" / "model_rows.json").read_text()
    )
    return next(row for row in rows[plan] if row["id"] == model_id)


async def _evaluate_with_attachments(
    hass: HomeAssistant, entity_id: str, media: list[tuple[Path, str]]
) -> ai_task.EvaluationTaskResult:
    """Run an evaluation whose attachments resolve to the given files."""
    resolved = [
        media_source.PlayMedia(
            url=f"http://example.com/{path.name}", mime_type=mime, path=path
        )
        for path, mime in media
    ]
    with patch(
        "homeassistant.components.media_source.async_resolve_media",
        side_effect=resolved,
    ):
        return await ai_task.async_evaluate(
            hass,
            task_name="look",
            entity_id=entity_id,
            questions={"delivered": {"type": "noul", "instructions": "Delivered?"}},
            attachments=[
                {"media_content_id": f"media-source://media/{path.name}"}
                for path, _mime in media
            ],
        )


async def test_evaluation_sends_a_listed_models_image_attachment(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
) -> None:
    models["data"] = [_listed_row(PLAN_PAYG, "gemini-decision-1")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_DECISION, "Doorbell", "gemini-decision-1")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_DECISION)
    aioclient_mock.post(
        DECISIONS_URL,
        json={
            "answers": [{"type": "predicate", "name": "delivered", "probability": 1}]
        },
    )
    (path,) = _image_files(tmp_path, [16])

    assert _supports_attachments(hass, entity_id)
    result = await _evaluate_with_attachments(hass, entity_id, [(path, "image/jpg")])

    assert result.answers["delivered"] == ai_task.NoulAnswer(noul=1.0)
    [post] = _posts(aioclient_mock, DECISIONS_URL)
    encoded = base64.b64encode(b"x" * 16).decode("ascii")
    assert post[2]["input"][0]["content"] == [
        {"type": "input_image", "image_url": f"data:image/jpeg;base64,{encoded}"}
    ]


@pytest.mark.parametrize(
    ("model_id", "mime_type"),
    [
        ("jev-1.14", "image/webp"),
        ("gemini-decision-1", "text/csv"),
        ("gemini-decision-1", ""),
    ],
)
async def test_evaluation_names_an_undeclared_attachment_type(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
    model_id: str,
    mime_type: str,
) -> None:
    models["data"] = [_listed_row(PLAN_PAYG, model_id)]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_DECISION, "Doorbell", model_id)]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_DECISION)
    path = tmp_path / "evidence"
    path.write_bytes(b"x" * 16)

    with pytest.raises(HomeAssistantError) as err:
        await _evaluate_with_attachments(hass, entity_id, [(path, mime_type)])

    assert err.value.translation_key == "unsupported_attachment_type"
    assert err.value.translation_placeholders == {"mime_type": mime_type or "unknown"}
    assert not _posts(aioclient_mock, DECISIONS_URL)


async def test_text_task_sends_attachment_as_inline_data_url(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
) -> None:
    models["data"] = [_vision_chat_model("vision-chat", "image/png")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Vision", "vision-chat")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "A doorbell.")
    (path,) = _image_files(tmp_path, [16])

    result = await _generate_with_attachments(hass, entity_id, [(path, "image/png")])

    assert result.data == "A doorbell."
    posts = _posts(aioclient_mock, CHAT_URL)
    assert len(posts) == 1
    content = posts[0][2]["messages"][-1]["content"]
    encoded = base64.b64encode(b"x" * 16).decode("ascii")
    assert {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}", "detail": "auto"},
    } in content


@pytest.mark.parametrize(
    ("mime_type", "advertised"),
    [
        ("image/bmp", ("image/png",)),
        ("application/pdf", ("image/png",)),
        ("image/webp", ("image/png",)),
    ],
)
async def test_text_task_rejects_unsupported_attachment_type_without_request(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
    mime_type: str,
    advertised: tuple[str, ...],
) -> None:
    models["data"] = [_vision_chat_model("vision-chat", *advertised)]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Vision", "vision-chat")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "unused")
    (path,) = _image_files(tmp_path, [16])

    with pytest.raises(HomeAssistantError) as err:
        await _generate_with_attachments(hass, entity_id, [(path, mime_type)])

    assert err.value.translation_key == "unsupported_attachment_type"
    assert not _posts(aioclient_mock, CHAT_URL)


async def test_text_task_rejects_more_than_four_images_without_request(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
) -> None:
    models["data"] = [_vision_chat_model("vision-chat", "image/png")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Vision", "vision-chat")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "unused")
    paths = _image_files(tmp_path, [8] * 5)

    with pytest.raises(HomeAssistantError) as err:
        await _generate_with_attachments(
            hass, entity_id, [(path, "image/png") for path in paths]
        )

    assert err.value.translation_key == "too_many_attachments"
    assert not _posts(aioclient_mock, CHAT_URL)


@pytest.mark.parametrize(
    ("sizes", "per_image_limit", "total_limit"),
    [([11], 10, 100), ([6, 6], 10, 10)],
    ids=["single-image", "total-bytes"],
)
async def test_text_task_rejects_oversized_images_without_request(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sizes: list[int],
    per_image_limit: int,
    total_limit: int,
) -> None:
    models["data"] = [_vision_chat_model("vision-chat", "image/png")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Vision", "vision-chat")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "unused")
    monkeypatch.setattr(media, "MAX_ATTACHMENT_BYTES", per_image_limit)
    monkeypatch.setattr(media, "MAX_TOTAL_ATTACHMENT_BYTES", total_limit)
    paths = _image_files(tmp_path, sizes)

    with pytest.raises(HomeAssistantError) as err:
        await _generate_with_attachments(
            hass, entity_id, [(path, "image/png") for path in paths]
        )

    assert err.value.translation_key == "attachments_too_large"
    assert not _posts(aioclient_mock, CHAT_URL)


async def test_text_task_unauthorized_starts_reauth_and_reports_invalid_key(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    aioclient_mock.post(CHAT_URL, status=401, json={"error": {"message": "bad key"}})

    with pytest.raises(HomeAssistantError) as err:
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "home summary",
                "instructions": "Summarize the home state",
                "entity_id": entity_id,
            },
            blocking=True,
            return_response=True,
        )
    await hass.async_block_till_done()

    assert err.value.translation_key == "invalid_api_key"
    assert list(entry.async_get_active_flows(hass, {SOURCE_REAUTH}))


async def test_text_task_accepts_a_streamed_structured_reply(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Structured", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    aioclient_mock.post(
        CHAT_URL,
        text=sse(
            chunk({"role": "assistant"}),
            text_chunk('{"name": "A'),
            text_chunk('da", "age": 37}'),
            chunk(finish_reason="stop"),
        ),
        headers={"Content-Type": "text/event-stream"},
    )

    result = _response(
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "resident",
                "instructions": "Name the resident and their age",
                "entity_id": entity_id,
                "structure": {
                    "name": {"selector": {"text": {}}, "required": True},
                    "age": {"selector": {"number": {}}},
                },
            },
            blocking=True,
            return_response=True,
        )
    )

    assert result["data"] == {"name": "Ada", "age": 37}
    [post] = _posts(aioclient_mock, CHAT_URL)
    assert post[2]["stream"] is True


async def test_text_task_returns_a_streamed_plain_reply(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    setup_profile: Callable[..., Any],
) -> None:
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Summary", "chat-model")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    aioclient_mock.post(
        CHAT_URL,
        text=sse(
            text_chunk("The garage "),
            text_chunk("door is open."),
            chunk(finish_reason="stop"),
        ),
        headers={"Content-Type": "text/event-stream"},
    )

    result = _response(
        await hass.services.async_call(
            "ai_task",
            "generate_data",
            {
                "task_name": "summary",
                "instructions": "Summarize",
                "entity_id": entity_id,
            },
            blocking=True,
            return_response=True,
        )
    )

    assert result["data"] == "The garage door is open."


@pytest.mark.parametrize(
    ("model_id", "name", "mime_type", "expected"),
    [
        (
            "claude-haiku-5-5",
            "manual.pdf",
            "application/pdf",
            {
                "type": "file",
                "file": {
                    "filename": "manual.pdf",
                    "file_data": "data:application/pdf;base64,{data}",
                },
            },
        ),
        (
            "gemini-4-argon",
            "doorbell.mp3",
            "audio/mpeg",
            {"type": "input_audio", "input_audio": {"data": "{data}", "format": "mp3"}},
        ),
        (
            "kimi-k3",
            "porch.mov",
            "video/quicktime",
            {"type": "video_url", "video_url": {"url": "data:video/mov;base64,{data}"}},
        ),
    ],
    ids=["pdf", "audio", "video"],
)
async def test_text_task_sends_a_listed_models_declared_file_type(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
    model_id: str,
    name: str,
    mime_type: str,
    expected: dict[str, Any],
) -> None:
    models["data"] = [_listed_row(PLAN_PAYG, model_id)]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", model_id)]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "Someone rang.")
    path = tmp_path / name
    path.write_bytes(b"x" * 16)

    assert _supports_attachments(hass, entity_id)
    result = await _generate_with_attachments(hass, entity_id, [(path, mime_type)])

    assert result.data == "Someone rang."
    [post] = _posts(aioclient_mock, CHAT_URL)
    encoded = base64.b64encode(b"x" * 16).decode("ascii")
    part = json.loads(json.dumps(expected).replace("{data}", encoded))
    assert post[2]["messages"][-1]["content"][-1] == part


async def test_text_task_offers_attachments_for_a_document_only_model(
    hass: HomeAssistant,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    models["data"] = [_vision_chat_model("pdf-chat", "application/pdf")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Reader", "pdf-chat")]
    )

    assert _supports_attachments(hass, _entity_id(hass, entry, SUBENTRY_TEXT_TASK))


async def test_text_task_refuses_a_file_type_the_listed_model_omits(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
) -> None:
    models["data"] = [_listed_row(PLAN_PAYG, "kimi-k3")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_TEXT_TASK, "Writer", "kimi-k3")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_TEXT_TASK)
    _mock_chat(aioclient_mock, "unused")
    path = tmp_path / "doorbell.mp3"
    path.write_bytes(b"x" * 16)

    with pytest.raises(HomeAssistantError) as err:
        await _generate_with_attachments(hass, entity_id, [(path, "audio/mpeg")])

    assert err.value.translation_key == "unsupported_attachment_type"
    assert err.value.translation_placeholders == {"mime_type": "audio/mpeg"}
    assert not _posts(aioclient_mock, CHAT_URL)


XAI_EDITS_URL = f"{PAYG_BASE}/xai/v1/images/edits"


async def _generate_image_with_attachments(
    hass: HomeAssistant, entity_id: str, media: list[tuple[Path, str]]
) -> dict[str, Any]:
    """Run an image task whose attachments resolve to the given files."""
    resolved = [
        media_source.PlayMedia(
            url=f"http://example.com/{path.name}", mime_type=mime, path=path
        )
        for path, mime in media
    ]
    with patch(
        "homeassistant.components.media_source.async_resolve_media",
        side_effect=resolved,
    ):
        return _response(
            await ai_task.async_generate_image(
                hass,
                task_name="porch",
                entity_id=entity_id,
                instructions="Repaint the porch",
                attachments=[
                    {"media_content_id": f"media-source://media/{path.name}"}
                    for path, _mime in media
                ],
            )
        )


async def test_image_attachment_support_follows_the_models_route(
    hass: HomeAssistant,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
) -> None:
    models["data"] = [
        _listed_row(PLAN_PAYG, "gpt-image-2.5-sunburst"),
        _listed_row(PLAN_PAYG, "grok-imagine-image-2.0"),
    ]
    entry = await setup_profile(
        subentries=[
            _subentry(SUBENTRY_IMAGE_TASK, "GPT", "gpt-image-2.5-sunburst"),
            _subentry(SUBENTRY_IMAGE_TASK, "Grok", "grok-imagine-image-2.0"),
        ]
    )

    def supports(title: str) -> bool:
        return _supports_attachments(
            hass, _entity_id(hass, entry, SUBENTRY_IMAGE_TASK, title=title)
        )

    assert not supports("GPT")
    assert supports("Grok")


async def test_grok_image_task_sends_references_to_xai_edits(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    models: dict[str, Any],
    setup_profile: Callable[..., Any],
    tmp_path: Path,
) -> None:
    models["data"] = [_listed_row(PLAN_PAYG, "grok-imagine-image-2.0")]
    entry = await setup_profile(
        subentries=[_subentry(SUBENTRY_IMAGE_TASK, "Grok", "grok-imagine-image-2.0")]
    )
    entity_id = _entity_id(hass, entry, SUBENTRY_IMAGE_TASK)
    aioclient_mock.post(
        XAI_EDITS_URL,
        json={
            "data": [
                {
                    "b64_json": base64.b64encode(_png_bytes()).decode("ascii"),
                    "mime_type": "image/png",
                }
            ]
        },
    )
    (path,) = _image_files(tmp_path, [16])

    result = await _generate_image_with_attachments(
        hass, entity_id, [(path, "image/png")]
    )

    assert result["mime_type"] == "image/png"
    assert result["model"] == "grok-imagine-image-2.0"
    [post] = _posts(aioclient_mock, XAI_EDITS_URL)
    assert _session_header(post) is None
    encoded = base64.b64encode(b"x" * 16).decode("ascii")
    assert post[2] == {
        "model": "grok-imagine-image-2.0",
        "prompt": "Repaint the porch",
        "response_format": "b64_json",
        "images": [{"url": f"data:image/png;base64,{encoded}"}],
    }
