"""Setup and unload coverage for the config entry lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from homeassistant.config_entries import SOURCE_REAUTH, ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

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
from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    DOMAIN,
    PLAN_PAYG,
)

from .conftest import API_KEY

_EXCEPTIONS = json.loads(
    (
        Path(__file__).parents[1]
        / "custom_components"
        / "opencode_api"
        / "translations"
        / "en.json"
    ).read_text()
)["exceptions"]

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")


def _entry() -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        title="Profile",
        data={CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG, CONF_GO_CHAT_ACK: False},
    )


async def _setup(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


def _reauth_flows(hass: HomeAssistant, entry: MockConfigEntry) -> list[Any]:
    return [
        flow
        for flow in hass.config_entries.flow.async_progress_by_handler(DOMAIN)
        if flow["context"]["source"] == SOURCE_REAUTH
        and flow["context"]["entry_id"] == entry.entry_id
    ]


@pytest.mark.parametrize(
    ("error", "state", "reauth", "translation_key"),
    [
        (
            OpenCodeAuthError("401"),
            ConfigEntryState.SETUP_ERROR,
            True,
            "invalid_api_key",
        ),
        (
            OpenCodePermissionError("403"),
            ConfigEntryState.SETUP_ERROR,
            True,
            "permission",
        ),
        (
            OpenCodeEntitlementError("403"),
            ConfigEntryState.SETUP_ERROR,
            True,
            "entitlement",
        ),
        (
            OpenCodeForbiddenError("403"),
            ConfigEntryState.SETUP_ERROR,
            False,
            "forbidden",
        ),
        (OpenCodeBudgetError("402"), ConfigEntryState.SETUP_RETRY, False, "budget"),
        (
            OpenCodeRateLimitError("429", retry_after=30),
            ConfigEntryState.SETUP_RETRY,
            False,
            "rate_limited",
        ),
        (
            OpenCodeOutageError("503"),
            ConfigEntryState.SETUP_RETRY,
            False,
            "cannot_connect",
        ),
        (
            OpenCodeResponseError("bad"),
            ConfigEntryState.SETUP_RETRY,
            False,
            "cannot_connect",
        ),
        (
            OpenCodeError("generic"),
            ConfigEntryState.SETUP_RETRY,
            False,
            "cannot_connect",
        ),
        (
            ValueError("bad catalog"),
            ConfigEntryState.SETUP_RETRY,
            False,
            "invalid_catalog",
        ),
    ],
    ids=lambda value: type(value).__name__ if isinstance(value, Exception) else None,
)
async def test_setup_failure_mapping(
    hass: HomeAssistant,
    error: Exception,
    state: ConfigEntryState,
    reauth: bool,
    translation_key: str,
) -> None:
    """Each model-list failure maps to the right retry, error or reauth outcome."""
    entry = _entry()
    with patch.object(OpenCodeClient, "async_models", side_effect=error):
        await _setup(hass, entry)

    assert entry.state is state
    assert entry.reason == _EXCEPTIONS[translation_key]["message"].rstrip(".")
    assert bool(_reauth_flows(hass, entry)) is reauth


async def test_setup_and_unload(hass: HomeAssistant, mock_provider_http: Any) -> None:
    """A valid key loads the catalog and unloads cleanly."""
    entry = _entry()
    await _setup(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.catalog is not None
    assert not _reauth_flows(hass, entry)

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.NOT_LOADED
