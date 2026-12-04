"""Regression coverage for the opencode_api domain identity.

Home Assistant keys config entries, entity registry platforms and device
identifiers by integration domain. This test drives the real managers so a
partial rename leaves a stale identity in at least one of them and fails here.
"""

from __future__ import annotations

from typing import Any

import pytest
from homeassistant.config_entries import SOURCE_USER, ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.translation import async_get_translations
from homeassistant.setup import async_setup_component

from custom_components.opencode_api.const import (
    CONF_PLAN,
    DOMAIN,
    PLAN_PAYG,
    SUBENTRY_CONVERSATION,
    SUBENTRY_TEXT_TASK,
)

from .conftest import API_KEY, CHAT_MODEL_ID

NEW_DOMAIN = "opencode_api"
ENTITY_DOMAIN_BY_SUBENTRY = {
    SUBENTRY_CONVERSATION: "conversation",
    SUBENTRY_TEXT_TASK: "ai_task",
}


@pytest.fixture(autouse=True)
async def _core_components(hass: HomeAssistant) -> None:
    """Initialize the core state the conversation platform reads at setup."""
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()


async def test_new_domain_loads_with_scoped_registry_identities(
    hass: HomeAssistant,
    enable_custom_integrations: None,
    mock_provider_http: Any,
    submit_form: Any,
    submit_subentry_form: Any,
) -> None:
    """HA loads opencode_api and owns every identity under that domain."""
    assert DOMAIN == NEW_DOMAIN

    flow = await hass.config_entries.flow.async_init(
        NEW_DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        flow,
        {"name": "Identity", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    entry = result["result"]
    await hass.async_block_till_done()

    assert entry.domain == NEW_DOMAIN
    assert hass.config_entries.async_get_entry(entry.entry_id) is entry
    assert entry.state is ConfigEntryState.LOADED

    translations = await async_get_translations(hass, "en", "config", {NEW_DOMAIN})
    assert (
        translations["component.opencode_api.config.step.user.title"]
        == "OpenCode API profile"
    )

    for kind in ENTITY_DOMAIN_BY_SUBENTRY:
        before = {sub.subentry_id for sub in entry.subentries.values()}
        sub_flow = await hass.config_entries.subentries.async_init(
            (entry.entry_id, kind), context={"source": SOURCE_USER}
        )
        assert sub_flow["type"] is FlowResultType.FORM
        sub_result = await submit_subentry_form(sub_flow, {"model": CHAT_MODEL_ID})
        assert sub_result["type"] is FlowResultType.CREATE_ENTRY
        after = {sub.subentry_id for sub in entry.subentries.values()}
        assert len(after - before) == 1

    await hass.async_block_till_done()

    expected = {
        sub.subentry_id: ENTITY_DOMAIN_BY_SUBENTRY[sub.subentry_type]
        for sub in entry.subentries.values()
        if sub.subentry_type in ENTITY_DOMAIN_BY_SUBENTRY
    }

    entity_registry = er.async_get(hass)
    device_registry = dr.async_get(hass)
    entities = er.async_entries_for_config_entry(entity_registry, entry.entry_id)
    entities_by_subentry = {
        entity.config_subentry_id: entity
        for entity in entities
        if entity.config_subentry_id in expected
    }

    assert set(entities_by_subentry) == set(expected)

    device_ids: set[str] = set()
    for subentry_id, entity_domain in expected.items():
        entity = entities_by_subentry[subentry_id]
        assert entity.domain == entity_domain
        assert entity.platform == NEW_DOMAIN
        assert entity.config_entry_id == entry.entry_id
        assert entity.unique_id == subentry_id
        assert entity.device_id is not None
        assert entity.device_id not in device_ids
        device_ids.add(entity.device_id)

        device = device_registry.async_get(entity.device_id)
        assert device is not None
        assert device.identifiers == {(NEW_DOMAIN, subentry_id)}
        assert device.config_entry_id == entry.entry_id
