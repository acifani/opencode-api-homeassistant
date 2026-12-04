"""Tests for OpenCode API diagnostics."""

from __future__ import annotations

from typing import Any

import pytest
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.components.diagnostics import get_diagnostics_for_config_entry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker
from pytest_homeassistant.typing import ClientSessionGenerator

from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    CONF_PROMPT,
    DOMAIN,
    PLAN_PAYG,
    SUBENTRY_CONVERSATION,
)

from .conftest import (
    API_KEY,
    CHAT_MODEL_ID,
    DECISION_MODEL_ID,
    IMAGE_MODEL_ID,
    PAYG_MODELS_URL,
    models_payload,
)

PROMPT = "You are a secret prompt."
REDACTED = "**REDACTED**"


@pytest.mark.usefixtures("enable_custom_integrations")
async def test_diagnostics_redacts_secrets(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    """The API key and prompts never appear; plan and catalog details do."""
    aioclient_mock.get(PAYG_MODELS_URL, json=models_payload())
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "diagnostics", {})
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="OpenCode",
        data={CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG, CONF_GO_CHAT_ACK: False},
        options={CONF_PROMPT: PROMPT},
        subentries_data=(
            ConfigSubentryData(
                data={"model": CHAT_MODEL_ID, CONF_PROMPT: PROMPT},
                subentry_type=SUBENTRY_CONVERSATION,
                title="Chat",
                unique_id=None,
            ),
        ),
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result: dict[str, Any] = await get_diagnostics_for_config_entry(
        hass, hass_client, entry
    )

    assert result["data"] == {
        CONF_API_KEY: REDACTED,
        CONF_PLAN: PLAN_PAYG,
        CONF_GO_CHAT_ACK: False,
    }
    assert result["options"] == {CONF_PROMPT: REDACTED}
    assert result["plan"] == PLAN_PAYG
    assert result["enabled_subentry_types"] == [
        "conversation",
        "text_task",
        "decision",
        "image_task",
    ]
    assert result["catalog"]["conversation"]["eligible_models"] == [CHAT_MODEL_ID]
    assert result["catalog"]["decision"]["eligible_models"] == [DECISION_MODEL_ID]
    assert result["catalog"]["image_task"]["eligible_models"] == [IMAGE_MODEL_ID]
    (subentry,) = result["subentries"].values()
    assert subentry == {
        "title": "Chat",
        "subentry_type": SUBENTRY_CONVERSATION,
        "data": {"model": CHAT_MODEL_ID, CONF_PROMPT: REDACTED},
        "model_status": "eligible",
    }
    assert API_KEY not in str(result)
    assert PROMPT not in str(result)
