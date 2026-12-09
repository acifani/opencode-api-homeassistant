"""Shared, opt-in fixtures for OpenCode API Home Assistant tests.

Nothing here is autouse. Tests that do not need a Home Assistant instance or
mocked provider HTTP do not get them, so pure adapter tests stay unaffected.
"""

from __future__ import annotations

import email.parser
import email.policy
import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, cast

import aiohttp
import probatio
import pytest

from custom_components.opencode_api.const import PLAN_PAYG

API_KEY = "oc_sk_profile_key"
OTHER_API_KEY = "oc_sk_other_profile_key"

PAYG_MODELS_URL = "https://opencode.ai/inference/v1/models"
GO_MODELS_URL = "https://opencode.ai/inference/go/v1/models"

CHAT_MODEL_ID = "kimi-k3"
DECISION_MODEL_ID = "gpt-6-luna-decision"
IMAGE_MODEL_ID = "gpt-image-2.5-sunburst"
STT_MODEL_ID = "gpt-transcribe"
AUDIO_ONLY_STT_MODEL_ID = "grok-voice-transcribe-2.0"

# Rows copied unchanged from OpenCode's pay-as-you-go model list.
PAYG_ROWS: dict[str, dict[str, Any]] = {
    row["id"]: row
    for row in json.loads(
        (Path(__file__).parent / "fixtures" / "model_rows.json").read_text()
    )["payg"]
}


def model_record(
    model_id: str,
    model_type: str,
    protocols: tuple[str, ...],
    *,
    inputs: tuple[str, ...] = ("text",),
    outputs: tuple[str, ...] = ("text",),
    tools: bool = True,
    structured: bool = True,
    free: bool = False,
) -> dict[str, Any]:
    """Build one keyed Console model-list entry with explicit capabilities."""
    price = 0 if free else 1
    return {
        "id": model_id,
        "object": "model",
        "name": model_id,
        "type": model_type,
        "modalities": {"input": list(inputs), "output": list(outputs)},
        "capabilities": {
            "tools": {"supported": tools},
            "structured_output": structured,
        },
        "cost": {"text": {"input": {"price": price}, "output": {"price": price}}},
        "api": {
            protocol: {"base_url": "https://opencode.ai/inference/openai/v1"}
            for protocol in protocols
        },
    }


def models_payload() -> dict[str, Any]:
    """Return a valid keyed model list covering every supported feature."""
    return {
        "object": "list",
        "data": [
            model_record(CHAT_MODEL_ID, "chat", ("chat-completions",)),
            model_record(
                DECISION_MODEL_ID,
                "decision",
                ("decisions",),
                outputs=("decision",),
            ),
            model_record(
                IMAGE_MODEL_ID,
                "image",
                ("images",),
                outputs=("image/png",),
            ),
            PAYG_ROWS[STT_MODEL_ID],
            PAYG_ROWS[AUDIO_ONLY_STT_MODEL_ID],
        ],
    }


@pytest.fixture
def hass_config_dir() -> str:
    """Let HA discover the integration from the repository's custom_components."""
    return str(Path(__file__).resolve().parents[1])


@pytest.fixture
def mock_provider_http(aioclient_mock: Any) -> Any:
    """Answer keyed model-list GETs for both plans; never mock a POST."""
    payload = models_payload()
    aioclient_mock.get(PAYG_MODELS_URL, json=payload)
    aioclient_mock.get(GO_MODELS_URL, json=payload)
    return aioclient_mock


def form_input(schema: Any, values: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fill a flow form from the values given, using conservative defaults.

    Flow forms in this integration differ by step and plan, so tests supply
    only the fields they care about. Every submitted key comes from the
    schema because probatio rejects keys the schema does not declare.
    """
    supplied = dict(values or {})
    result: dict[str, Any] = {}
    for marker in schema.schema:
        name = getattr(marker, "schema", marker)
        if not isinstance(name, str):
            name = str(name)
        if name in supplied:
            result[name] = supplied[name]
            continue
        default = getattr(marker, "default", None)
        if default is not None and not _is_undefined(default):
            result[name] = default() if callable(default) else default
            continue
        if type(marker).__name__ == "Optional":
            continue
        result[name] = _default_for(name)
    return result


def _is_undefined(value: Any) -> bool:
    return value is probatio.UNDEFINED


def _default_for(name: str) -> Any:
    if name == "name" or name == "title":
        return "Test profile"
    if name == "api_key" or name == "key":
        return API_KEY
    if name == "plan":
        return PLAN_PAYG
    if name == "model":
        return CHAT_MODEL_ID
    if name == "go_chat_ack":
        return False
    return "test"


async def multipart_parts(
    form: aiohttp.FormData,
) -> dict[str, tuple[str | None, str, bytes]]:
    """Render a form as sent and return each part's filename, type and bytes."""
    payload = form()
    body = await payload.as_bytes()
    message = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        f"Content-Type: {payload.content_type}\r\n\r\n".encode() + body
    )
    return {
        str(part.get_param("name", header="content-disposition")): (
            part.get_filename(),
            part.get_content_type(),
            cast(bytes, part.get_payload(decode=True)),
        )
        for part in message.iter_parts()
    }


def post_calls(mock_client: Any) -> list[tuple[str, Any, Any, Any]]:
    return [call for call in mock_client.mock_calls if str(call[0]).lower() == "post"]


def get_calls(mock_client: Any) -> list[tuple[str, Any, Any, Any]]:
    return [call for call in mock_client.mock_calls if str(call[0]).lower() == "get"]


FlowConfigurer = Callable[[dict[str, Any], Mapping[str, Any] | None], Any]


@pytest.fixture
def submit_form(hass: Any) -> FlowConfigurer:
    """Configure a config-entry flow, filling its declared schema."""

    async def _submit(step: dict[str, Any], values: Mapping[str, Any] | None) -> Any:
        schema = step.get("data_schema")
        user_input = (
            form_input(schema, values) if schema is not None else dict(values or {})
        )
        return await hass.config_entries.flow.async_configure(
            step["flow_id"], user_input
        )

    return _submit


@pytest.fixture
def submit_subentry_form(hass: Any) -> FlowConfigurer:
    """Configure a config-subentry flow, filling its declared schema."""

    async def _submit(step: dict[str, Any], values: Mapping[str, Any] | None) -> Any:
        schema = step.get("data_schema")
        user_input = (
            form_input(schema, values) if schema is not None else dict(values or {})
        )
        return await hass.config_entries.subentries.async_configure(
            step["flow_id"], user_input
        )

    return _submit
