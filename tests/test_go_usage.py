"""Go usage coordinator, entities and setup behavior."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    ConfigEntryState,
    ConfigSubentryData,
)
from homeassistant.const import CONF_API_KEY, STATE_OFF, STATE_ON, STATE_UNAVAILABLE
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed
from pytest_homeassistant.components.diagnostics import get_diagnostics_for_config_entry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker
from pytest_homeassistant.typing import ClientSessionGenerator

from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    DOMAIN,
    GO_USAGE_UPDATE_INTERVAL,
    PLAN_GO,
    PLAN_PAYG,
    SUBENTRY_CONVERSATION,
)
from custom_components.opencode_api.coordinator import GoUsageCoordinator

from .conftest import (
    API_KEY,
    CHAT_MODEL_ID,
    GO_MODELS_URL,
    PAYG_MODELS_URL,
    models_payload,
)

USAGE_URL = "https://opencode.ai/inference/go/v1/usage"

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")


def _window(status: str, percent: int, resets_at: str) -> dict[str, Any]:
    return {"status": status, "percent": percent, "resetsAt": resets_at}


def _usage(weekly_status: str = "ok") -> dict[str, Any]:
    return {
        "usage": {
            "rolling": _window("ok", 30, "2026-11-21T15:00:00.000Z"),
            "weekly": _window(weekly_status, 60, "2026-11-23T00:00:00.000Z"),
            "monthly": _window("ok", 50, "2026-12-01T00:00:00.000Z"),
        }
    }


def _entry(plan: str = PLAN_GO) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        title="Go profile",
        data={CONF_API_KEY: API_KEY, CONF_PLAN: plan, CONF_GO_CHAT_ACK: True},
        subentries_data=(
            ConfigSubentryData(
                data={"model": CHAT_MODEL_ID},
                subentry_type=SUBENTRY_CONVERSATION,
                title="Chat",
                unique_id=None,
            ),
        ),
    )


async def _setup(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    entry: MockConfigEntry,
    **usage: Any,
) -> None:
    aioclient_mock.get(PAYG_MODELS_URL, json=models_payload())
    aioclient_mock.get(GO_MODELS_URL, json=models_payload())
    if usage:
        aioclient_mock.get(USAGE_URL, **usage)
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


def _entity_id(
    hass: HomeAssistant, domain: str, key: str, entry: MockConfigEntry
) -> str:
    entity_id = er.async_get(hass).async_get_entity_id(
        domain, DOMAIN, f"{entry.entry_id}_{key}"
    )
    assert entity_id is not None
    return entity_id


def _state(hass: HomeAssistant, domain: str, key: str, entry: MockConfigEntry) -> str:
    state = hass.states.get(_entity_id(hass, domain, key, entry))
    assert state is not None
    return state.state


def _reauth_flows(hass: HomeAssistant) -> list[Any]:
    return [
        flow
        for flow in hass.config_entries.flow.async_progress_by_handler(DOMAIN)
        if flow["context"]["source"] == SOURCE_REAUTH
    ]


async def _poll(hass: HomeAssistant) -> None:
    async_fire_time_changed(hass, dt_util.utcnow() + GO_USAGE_UPDATE_INTERVAL * 2)
    await hass.async_block_till_done()


async def test_go_profile_creates_usage_entities(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage())

    assert entry.state is ConfigEntryState.LOADED
    assert [
        _state(hass, "sensor", key, entry)
        for key in ("rolling_usage", "weekly_usage", "monthly_usage")
    ] == ["30", "60", "50"]
    assert _state(hass, "sensor", "rolling_reset", entry) == "2026-11-21T15:00:00+00:00"
    assert _state(hass, "sensor", "monthly_reset", entry) == "2026-12-01T00:00:00+00:00"
    usage_state = hass.states.get(_entity_id(hass, "sensor", "monthly_usage", entry))
    assert usage_state is not None
    assert usage_state.attributes["unit_of_measurement"] == "%"

    registry = er.async_get(hass)
    reset = registry.async_get(_entity_id(hass, "sensor", "weekly_reset", entry))
    assert reset is not None
    assert reset.entity_category == "diagnostic"
    assert reset.config_subentry_id is None
    usage = registry.async_get(_entity_id(hass, "sensor", "weekly_usage", entry))
    assert usage is not None
    assert usage.entity_category is None

    device = dr.async_get(hass).async_get_device_by_identifier(
        (DOMAIN, entry.entry_id), entry.entry_id
    )
    assert device is not None
    assert (device.name, device.model, device.manufacturer) == (
        "Go profile",
        "OpenCode Go",
        "OpenCode",
    )
    assert device.entry_type is dr.DeviceEntryType.SERVICE


async def test_payg_profile_has_no_usage_entities(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry(PLAN_PAYG)
    await _setup(hass, aioclient_mock, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.go_usage is None
    assert not hass.states.async_entity_ids("sensor")
    assert not hass.states.async_entity_ids("binary_sensor")
    assert all(USAGE_URL not in str(call) for call in aioclient_mock.mock_calls)


@pytest.mark.parametrize(
    ("weekly_status", "expected"), [("ok", STATE_OFF), ("rate-limited", STATE_ON)]
)
async def test_limit_reached_binary_sensor(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    weekly_status: str,
    expected: str,
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage(weekly_status))

    state = hass.states.get(
        _entity_id(hass, "binary_sensor", "usage_limit_reached", entry)
    )
    assert state is not None
    assert state.state == expected
    assert state.attributes["device_class"] == "problem"


async def test_partial_body_yields_unknown_values(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(
        hass, aioclient_mock, entry, json={"usage": {"rolling": {"percent": 1}}}
    )

    assert _state(hass, "binary_sensor", "usage_limit_reached", entry) == "unknown"
    assert _state(hass, "sensor", "rolling_usage", entry) == "1"
    assert _state(hass, "sensor", "rolling_reset", entry) == "unknown"
    assert _state(hass, "sensor", "weekly_usage", entry) == "unknown"


async def test_transient_usage_failure_does_not_block_setup(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, status=503)

    assert entry.state is ConfigEntryState.LOADED
    assert hass.states.async_entity_ids("conversation")
    assert _state(hass, "sensor", "rolling_usage", entry) == STATE_UNAVAILABLE

    aioclient_mock.clear_requests()
    aioclient_mock.get(USAGE_URL, json=_usage())
    await _poll(hass)

    assert _state(hass, "sensor", "rolling_usage", entry) == "30"


async def test_later_failure_makes_entities_unavailable(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage())

    aioclient_mock.clear_requests()
    aioclient_mock.get(USAGE_URL, status=429, headers={"Retry-After": "30"})
    await _poll(hass)

    assert _state(hass, "sensor", "weekly_usage", entry) == STATE_UNAVAILABLE
    assert (
        _state(hass, "binary_sensor", "usage_limit_reached", entry) == STATE_UNAVAILABLE
    )
    assert entry.state is ConfigEntryState.LOADED


async def test_usage_auth_failure_at_setup_starts_reauth(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, status=401)

    assert entry.state is ConfigEntryState.SETUP_ERROR
    assert len(_reauth_flows(hass)) == 1


async def test_usage_entitlement_failure_only_disables_usage_entities(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(
        hass,
        aioclient_mock,
        entry,
        status=403,
        json={"error": {"type": "EntitlementError"}},
    )

    assert entry.state is ConfigEntryState.LOADED
    assert not _reauth_flows(hass)
    assert _state(hass, "sensor", "rolling_usage", entry) == STATE_UNAVAILABLE


async def test_usage_auth_failure_after_setup_starts_reauth(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage())

    aioclient_mock.clear_requests()
    aioclient_mock.get(USAGE_URL, status=401)
    await _poll(hass)

    assert len(_reauth_flows(hass)) == 1
    assert _state(hass, "sensor", "rolling_usage", entry) == STATE_UNAVAILABLE


async def test_coordinator_interval_defaults_and_overrides(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage())
    coordinator = entry.runtime_data.go_usage
    assert coordinator is not None
    assert coordinator.update_interval == GO_USAGE_UPDATE_INTERVAL
    custom = GoUsageCoordinator(
        hass, entry, entry.runtime_data.client, timedelta(minutes=15)
    )
    assert custom.update_interval == timedelta(minutes=15)


async def test_unload_makes_usage_entities_unavailable(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage())

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.NOT_LOADED
    assert _state(hass, "sensor", "rolling_usage", entry) == STATE_UNAVAILABLE


async def test_diagnostics_include_usage(
    hass: HomeAssistant,
    hass_client: ClientSessionGenerator,
    aioclient_mock: AiohttpClientMocker,
) -> None:
    assert await async_setup_component(hass, "diagnostics", {})
    entry = _entry()
    await _setup(hass, aioclient_mock, entry, json=_usage("rate-limited"))

    result: dict[str, Any] = await get_diagnostics_for_config_entry(
        hass, hass_client, entry
    )

    assert result["go_usage"]["last_update_success"] is True
    assert result["go_usage"]["data"]["weekly"]["status"] == "rate-limited"
    assert result["go_usage"]["data"]["rolling"]["percent"] == 30
    assert API_KEY not in str(result)
