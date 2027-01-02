"""Config-flow and setup lifecycle coverage for independent profiles.

Every provider response is mocked. Setup validation is a keyed GET; no test
here issues a paid POST. Errors, plans and subentry availability are checked
through the real Home Assistant config-entry and config-subentry managers.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from aiohttp import ClientConnectionError
from homeassistant.components import conversation
from homeassistant.config_entries import (
    SIGNAL_CONFIG_ENTRY_CHANGED,
    SOURCE_REAUTH,
    SOURCE_RECONFIGURE,
    SOURCE_USER,
    ConfigEntry,
    ConfigEntryChange,
    ConfigEntryState,
    ConfigSubentryData,
)
from homeassistant.const import CONF_API_KEY, CONF_LLM_HASS_API, CONF_MODEL
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import FlowResultType, InvalidData
from homeassistant.helpers import llm
from homeassistant.helpers.dispatcher import async_dispatcher_connect
from homeassistant.helpers.json import json_bytes
from homeassistant.helpers.selector import (
    SelectSelector,
    TemplateSelector,
    TextSelector,
)
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMockResponse

from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    CONF_PROMPT,
    CONF_REASONING_EFFORT,
    CONF_TEMPERATURE,
    DOMAIN,
    MODELS_PAGE_URLS,
    PLAN_GO,
    PLAN_PAYG,
    SUBENTRY_CONVERSATION,
    SUBENTRY_DECISION,
    SUBENTRY_IMAGE_TASK,
    SUBENTRY_STT,
    SUBENTRY_TEXT_TASK,
    enabled_subentry_types,
)

from .conftest import (
    API_KEY,
    AUDIO_ONLY_STT_MODEL_ID,
    CHAT_MODEL_ID,
    DECISION_MODEL_ID,
    GO_MODELS_URL,
    IMAGE_MODEL_ID,
    OTHER_API_KEY,
    PAYG_MODELS_URL,
    STT_MODEL_ID,
    get_calls,
    model_record,
    models_payload,
    post_calls,
)


@pytest.fixture(autouse=True)
async def _core_components(hass: HomeAssistant) -> None:
    """Initialize core state and exposed entities required by conversation."""
    assert await async_setup_component(hass, "homeassistant", {})
    await hass.async_block_till_done()


def _entry(
    *,
    api_key: str = API_KEY,
    plan: str = PLAN_PAYG,
    go_chat_ack: bool = False,
    title: str = "Profile",
    subentries: list[ConfigSubentryData] | None = None,
) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        title=title,
        subentries_data=subentries,
        data={
            CONF_API_KEY: api_key,
            CONF_PLAN: plan,
            CONF_GO_CHAT_ACK: go_chat_ack,
        },
    )


async def _setup(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


def _get_count(mock_client: Any, url: str) -> int:
    return sum(1 for call in get_calls(mock_client) if str(call[1]) == url)


async def test_payg_setup_uses_payg_endpoint_without_posting(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.plan == PLAN_PAYG
    assert entry.runtime_data.subentry_types == (
        SUBENTRY_CONVERSATION,
        SUBENTRY_TEXT_TASK,
        SUBENTRY_DECISION,
        SUBENTRY_IMAGE_TASK,
        SUBENTRY_STT,
    )
    assert _get_count(mock_provider_http, PAYG_MODELS_URL) == 1
    assert _get_count(mock_provider_http, GO_MODELS_URL) == 0
    assert post_calls(mock_provider_http) == []


async def test_go_setup_uses_go_endpoint_without_posting(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry(plan=PLAN_GO, go_chat_ack=True)
    await _setup(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.plan == PLAN_GO
    assert entry.runtime_data.subentry_types == (
        SUBENTRY_CONVERSATION,
        SUBENTRY_TEXT_TASK,
        SUBENTRY_DECISION,
    )
    assert SUBENTRY_IMAGE_TASK not in entry.runtime_data.subentry_types
    assert _get_count(mock_provider_http, GO_MODELS_URL) == 1
    assert _get_count(mock_provider_http, PAYG_MODELS_URL) == 0
    assert post_calls(mock_provider_http) == []


async def test_go_without_acknowledgement_allows_decisions_only(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry(plan=PLAN_GO, go_chat_ack=False)
    await _setup(hass, entry)

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.subentry_types == (SUBENTRY_DECISION,)
    assert enabled_subentry_types(PLAN_GO, go_chat_ack=False) == (SUBENTRY_DECISION,)
    assert post_calls(mock_provider_http) == []


async def test_independent_profiles_keep_separate_clients_and_catalogs(
    hass: HomeAssistant, aioclient_mock: Any
) -> None:
    payg_payload = models_payload()
    go_chat_model = "claude-haiku-5-5"
    go_payload = {
        "object": "list",
        "data": [model_record(go_chat_model, "chat", ("messages",))],
    }
    aioclient_mock.get(PAYG_MODELS_URL, json=payg_payload)
    aioclient_mock.get(GO_MODELS_URL, json=go_payload)

    payg = _entry(api_key=API_KEY, plan=PLAN_PAYG, title="PAYG")
    go = _entry(api_key=OTHER_API_KEY, plan=PLAN_GO, go_chat_ack=True, title="Go")
    for entry in (payg, go):
        entry.add_to_hass(hass)
        if entry.state is ConfigEntryState.NOT_LOADED:
            assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    assert payg.state is ConfigEntryState.LOADED
    assert go.state is ConfigEntryState.LOADED
    assert payg.runtime_data is not go.runtime_data
    assert payg.runtime_data.client is not go.runtime_data.client
    assert payg.runtime_data.plan == PLAN_PAYG
    assert go.runtime_data.plan == PLAN_GO
    assert {
        model.id for model in payg.runtime_data.catalog.models_for("conversation")
    } == {CHAT_MODEL_ID}
    assert {
        model.id for model in go.runtime_data.catalog.models_for("conversation")
    } == {go_chat_model}
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 1
    assert _get_count(aioclient_mock, GO_MODELS_URL) == 1
    assert post_calls(aioclient_mock) == []

    assert await hass.config_entries.async_unload(payg.entry_id)
    await hass.async_block_till_done()
    assert payg.state is ConfigEntryState.NOT_LOADED
    assert go.state is ConfigEntryState.LOADED


async def test_update_and_reload_rebuild_profile_without_posting(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    first_runtime = entry.runtime_data
    first_client = first_runtime.client

    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_API_KEY: OTHER_API_KEY}
    )
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data is not first_runtime
    assert entry.runtime_data.client is not first_client
    assert _get_count(mock_provider_http, PAYG_MODELS_URL) >= 2
    assert post_calls(mock_provider_http) == []

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.NOT_LOADED
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED
    assert post_calls(mock_provider_http) == []


async def test_user_flow_creates_payg_profile(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["type"] is FlowResultType.FORM

    result = await submit_form(
        result,
        {"name": "Home PAYG", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_API_KEY] == API_KEY
    assert result["data"][CONF_PLAN] == PLAN_PAYG

    await hass.async_block_till_done()
    entry = result["result"]
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.subentry_types == enabled_subentry_types(
        PLAN_PAYG, go_chat_ack=False
    )
    assert _get_count(mock_provider_http, PAYG_MODELS_URL) >= 1
    assert _get_count(mock_provider_http, GO_MODELS_URL) == 0
    assert post_calls(mock_provider_http) == []


async def test_blank_profile_name_uses_product_display_name(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {"name": "", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "OpenCode API"

    await hass.async_block_till_done()
    assert result["result"].state is ConfigEntryState.LOADED
    assert post_calls(mock_provider_http) == []


async def test_user_flow_creates_go_profile_with_explicit_ack(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {
            "name": "Home Go",
            CONF_API_KEY: API_KEY,
            CONF_PLAN: PLAN_GO,
            CONF_GO_CHAT_ACK: True,
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_PLAN] == PLAN_GO
    assert result["data"][CONF_GO_CHAT_ACK] is True

    await hass.async_block_till_done()
    entry = result["result"]
    assert entry.state is ConfigEntryState.LOADED
    assert SUBENTRY_CONVERSATION in entry.runtime_data.subentry_types
    assert _get_count(mock_provider_http, GO_MODELS_URL) >= 1
    assert _get_count(mock_provider_http, PAYG_MODELS_URL) == 0
    assert post_calls(mock_provider_http) == []


async def test_same_key_can_back_go_and_payg_profiles(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    """One workspace key may serve a Go profile and a PAYG profile."""
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {
            "name": "Same key PAYG",
            CONF_API_KEY: API_KEY,
            CONF_PLAN: PLAN_PAYG,
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    payg_entry = result["result"]

    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {
            "name": "Same key Go",
            CONF_API_KEY: API_KEY,
            CONF_PLAN: PLAN_GO,
            CONF_GO_CHAT_ACK: True,
        },
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    go_entry = result["result"]
    await hass.async_block_till_done()

    assert payg_entry.state is ConfigEntryState.LOADED
    assert go_entry.state is ConfigEntryState.LOADED
    assert payg_entry.runtime_data.plan == PLAN_PAYG
    assert go_entry.runtime_data.plan == PLAN_GO
    assert payg_entry.runtime_data.client is not go_entry.runtime_data.client
    assert _get_count(mock_provider_http, PAYG_MODELS_URL) >= 1
    assert _get_count(mock_provider_http, GO_MODELS_URL) >= 1
    assert post_calls(mock_provider_http) == []

    # Reauth keeps the key and plan, so the other plan's profile is not a clash.
    result = await hass.config_entries.flow.async_init(
        DOMAIN,
        context={"source": SOURCE_REAUTH, "entry_id": payg_entry.entry_id},
        data={CONF_API_KEY: API_KEY},
    )
    assert result["type"] is FlowResultType.FORM
    result = await submit_form(result, {CONF_API_KEY: API_KEY})
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    await hass.async_block_till_done()
    assert payg_entry.state is ConfigEntryState.LOADED

    # The same key and the same plan is still a duplicate.
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {
            "name": "Duplicate PAYG",
            CONF_API_KEY: API_KEY,
            CONF_PLAN: PLAN_PAYG,
        },
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "already_configured"


async def test_user_flow_go_without_ack_stays_decision_only(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {
            "name": "Go decisions",
            CONF_API_KEY: API_KEY,
            CONF_PLAN: PLAN_GO,
            CONF_GO_CHAT_ACK: False,
        },
    )
    if result["type"] is FlowResultType.FORM:
        assert result.get("errors")
        result = await submit_form(
            result,
            {
                "name": "Go decisions",
                CONF_API_KEY: API_KEY,
                CONF_PLAN: PLAN_GO,
                CONF_GO_CHAT_ACK: True,
            },
        )
    assert result["type"] is FlowResultType.CREATE_ENTRY

    await hass.async_block_till_done()
    entry = result["result"]
    assert entry.state is ConfigEntryState.LOADED
    if entry.data.get(CONF_GO_CHAT_ACK, False):
        assert SUBENTRY_CONVERSATION in entry.runtime_data.subentry_types
    else:
        assert entry.runtime_data.subentry_types == (SUBENTRY_DECISION,)
    assert post_calls(mock_provider_http) == []


async def test_user_flow_rejects_invalid_api_key(
    hass: HomeAssistant, aioclient_mock: Any, submit_form: Any
) -> None:
    aioclient_mock.get(
        PAYG_MODELS_URL,
        status=401,
        json={"error": {"type": "invalid_key", "message": "bad key"}},
    )
    aioclient_mock.get(
        GO_MODELS_URL,
        status=401,
        json={"error": {"type": "invalid_key", "message": "bad key"}},
    )
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {"name": "Bad key", CONF_API_KEY: "oc_sk_invalid", CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.FORM
    error = result["errors"].get("base")
    assert error in {"invalid_api_key", "invalid_auth"}
    assert post_calls(aioclient_mock) == []


async def test_user_flow_rejects_unreachable_provider(
    hass: HomeAssistant, aioclient_mock: Any, submit_form: Any
) -> None:
    aioclient_mock.get(PAYG_MODELS_URL, exc=ClientConnectionError("offline"))
    aioclient_mock.get(GO_MODELS_URL, exc=ClientConnectionError("offline"))
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {"name": "Offline", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"].get("base") in {"cannot_connect", "unknown"}
    assert post_calls(aioclient_mock) == []


async def test_user_flow_rejects_invalid_catalog(
    hass: HomeAssistant, aioclient_mock: Any, submit_form: Any
) -> None:
    aioclient_mock.get(PAYG_MODELS_URL, json={"object": "list"})
    aioclient_mock.get(GO_MODELS_URL, json={"object": "list"})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {"name": "Bad catalog", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.FORM
    assert result["errors"].get("base") in {"invalid_catalog", "unknown"}
    assert post_calls(aioclient_mock) == []


async def test_reauth_updates_key_and_reloads_profile(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    old_client = entry.runtime_data.client

    result = await entry.start_reauth_flow(hass, data={CONF_API_KEY: OTHER_API_KEY})
    assert result["type"] is FlowResultType.FORM
    result = await submit_form(
        result,
        {
            CONF_API_KEY: OTHER_API_KEY,
            CONF_PLAN: entry.data[CONF_PLAN],
            "name": entry.title,
        },
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert entry.data[CONF_API_KEY] == OTHER_API_KEY
    assert entry.state is ConfigEntryState.LOADED
    assert entry.runtime_data.client is not old_client
    assert post_calls(mock_provider_http) == []


async def test_reauth_rejects_invalid_key_and_keeps_entry(
    hass: HomeAssistant, aioclient_mock: Any, submit_form: Any
) -> None:
    model_list = _ModelList(aioclient_mock, models_payload())
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    before = dict(entry.data)
    runtime = entry.runtime_data

    model_list.fail_status(401)
    result = await entry.start_reauth_flow(hass)
    assert result["type"] is FlowResultType.FORM
    result = await submit_form(result, {CONF_API_KEY: OTHER_API_KEY})

    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] == "reauth_confirm"
    assert result["errors"] == {"base": "invalid_api_key"}
    assert dict(entry.data) == before
    assert entry.runtime_data is runtime
    assert post_calls(aioclient_mock) == []


def _field_names(result: Any) -> set[str]:
    return {
        str(getattr(marker, "schema", marker))
        for marker in result["data_schema"].schema
    }


async def test_reconfigure_blocks_removing_go_ack_while_subentries_need_it(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    entry = _entry(
        plan=PLAN_GO,
        go_chat_ack=True,
        subentries=[
            ConfigSubentryData(
                data={CONF_MODEL: CHAT_MODEL_ID},
                subentry_type=SUBENTRY_CONVERSATION,
                title="Kitchen assistant",
                unique_id=None,
            ),
        ],
    )
    await _setup(hass, entry)
    before = dict(entry.data)

    result = await entry.start_reconfigure_flow(hass)
    result = await submit_form(result, {"name": "Go", CONF_GO_CHAT_ACK: False})

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "subentries_not_supported"
    assert "Kitchen assistant" in result["description_placeholders"]["subentries"]
    assert dict(entry.data) == before


async def test_reconfigure_toggles_go_ack_on_go_profile(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    entry = _entry(plan=PLAN_GO, go_chat_ack=False)
    await _setup(hass, entry)

    for acknowledged in (True, False):
        result = await entry.start_reconfigure_flow(hass)
        assert _field_names(result) == {"name", CONF_API_KEY, CONF_GO_CHAT_ACK}
        result = await submit_form(
            result, {"name": "Go", CONF_GO_CHAT_ACK: acknowledged}
        )
        assert result["type"] is FlowResultType.ABORT
        assert result["reason"] == "reconfigure_successful"
        assert entry.data[CONF_GO_CHAT_ACK] is acknowledged
        assert entry.data[CONF_PLAN] == PLAN_GO
        assert entry.data[CONF_API_KEY] == API_KEY
    assert post_calls(mock_provider_http) == []


@pytest.mark.parametrize("plan", [PLAN_PAYG, PLAN_GO])
async def test_reconfigure_cannot_change_the_plan(
    hass: HomeAssistant, mock_provider_http: Any, plan: str
) -> None:
    entry = _entry(plan=plan)
    await _setup(hass, entry)
    other = PLAN_GO if plan == PLAN_PAYG else PLAN_PAYG

    result = await entry.start_reconfigure_flow(hass)
    assert CONF_PLAN not in _field_names(result)

    with pytest.raises(InvalidData):
        await hass.config_entries.flow.async_configure(
            result["flow_id"], {"name": "Renamed", CONF_PLAN: other}
        )

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {"name": "Renamed"}
    )
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data[CONF_PLAN] == plan
    assert entry.title == "Renamed"


async def test_reconfigure_payg_profile_has_no_go_ack_field(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await entry.start_reconfigure_flow(hass)
    assert _field_names(result) == {"name", CONF_API_KEY}

    with pytest.raises(InvalidData):
        await hass.config_entries.flow.async_configure(
            result["flow_id"], {"name": "Renamed", CONF_GO_CHAT_ACK: True}
        )
    assert entry.data[CONF_GO_CHAT_ACK] is False


async def test_reconfigure_never_suggests_existing_key(
    hass: HomeAssistant, mock_provider_http: Any, submit_form: Any
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await entry.start_reconfigure_flow(hass)
    assert result["type"] is FlowResultType.FORM
    schema = result["data_schema"]
    assert schema is not None
    fields = schema.schema
    assert API_KEY not in repr(fields)
    assert all(
        API_KEY not in repr(getattr(field, "description", None)) for field in fields
    )
    result = await submit_form(result, {"name": "Renamed"})
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.title == "Renamed"
    assert entry.data[CONF_API_KEY] == API_KEY
    assert post_calls(mock_provider_http) == []


async def test_subentries_stay_discoverable_in_config_entry_events(
    hass: HomeAssistant,
    mock_provider_http: Any,
    submit_form: Any,
    submit_subentry_form: Any,
) -> None:
    expected_types = {
        SUBENTRY_CONVERSATION,
        SUBENTRY_TEXT_TASK,
        SUBENTRY_DECISION,
        SUBENTRY_IMAGE_TASK,
        SUBENTRY_STT,
    }
    snapshots: list[tuple[ConfigEntryChange, bool, dict[str, Any]]] = []

    @callback
    def observe(change: ConfigEntryChange, entry: ConfigEntry) -> None:
        if entry.domain == DOMAIN:
            data = json.loads(json_bytes(entry.as_json_fragment))
            snapshots.append((change, hasattr(entry, "runtime_data"), data))

    unsubscribe = async_dispatcher_connect(hass, SIGNAL_CONFIG_ENTRY_CHANGED, observe)
    try:
        flow = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        result = await submit_form(
            flow,
            {"name": "Go", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_GO},
        )
        assert result["type"] is FlowResultType.CREATE_ENTRY
        entry = result["result"]
        added, had_runtime, data = snapshots[0]
        assert added is ConfigEntryChange.ADDED
        assert not had_runtime
        assert set(data["supported_subentry_types"]) == expected_types

        async def open_subentry(kind: str) -> Any:
            return await hass.config_entries.subentries.async_init(
                (entry.entry_id, kind), context={"source": SOURCE_USER}
            )

        assert (await open_subentry(SUBENTRY_DECISION))["type"] is FlowResultType.FORM
        assert (await open_subentry(SUBENTRY_CONVERSATION))["reason"] == "unsupported"
        assert (await open_subentry(SUBENTRY_IMAGE_TASK))["reason"] == "unsupported"
        assert (await open_subentry(SUBENTRY_STT))["reason"] == "unsupported"

        previous_events = len(snapshots)
        flow = await hass.config_entries.flow.async_init(
            DOMAIN,
            context={"source": SOURCE_RECONFIGURE, "entry_id": entry.entry_id},
        )
        result = await submit_form(flow, {"name": "Go", CONF_GO_CHAT_ACK: True})
        assert result["reason"] == "reconfigure_successful"
        await hass.async_block_till_done()
        assert len(snapshots) > previous_events
        updated, has_runtime, data = snapshots[-1]
        assert updated is ConfigEntryChange.UPDATED
        assert has_runtime
        assert data["entry_id"] == entry.entry_id
        assert data["state"] == "loaded"
        assert set(data["supported_subentry_types"]) == expected_types
        subentry_flow = await open_subentry(SUBENTRY_CONVERSATION)
        assert subentry_flow["type"] is FlowResultType.FORM
        subentry_result = await submit_subentry_form(
            subentry_flow, {"model": CHAT_MODEL_ID}
        )
        assert subentry_result["type"] is FlowResultType.CREATE_ENTRY
        await hass.async_block_till_done()
        assert post_calls(mock_provider_http) == []
    finally:
        unsubscribe()


async def test_prompt_forms_match_their_rendering_behavior(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry()
    await _setup(hass, entry)
    for kind, expected_selector in (
        (SUBENTRY_CONVERSATION, TemplateSelector),
        (SUBENTRY_TEXT_TASK, TextSelector),
    ):
        flow = await hass.config_entries.subentries.async_init(
            (entry.entry_id, kind), context={"source": SOURCE_USER}
        )
        assert flow["type"] is FlowResultType.FORM
        schema = flow["data_schema"]
        assert schema is not None
        assert isinstance(schema.schema[CONF_PROMPT], expected_selector)


def _prompt_suggestion(flow: Any) -> Any:
    schema = flow["data_schema"]
    assert schema is not None
    marker = next(key for key in schema.schema if key == CONF_PROMPT)
    return (marker.description or {}).get("suggested_value")


async def test_new_conversation_suggests_default_instructions(
    hass: HomeAssistant, mock_provider_http: Any
) -> None:
    entry = _entry()
    await _setup(hass, entry)
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION), context={"source": SOURCE_USER}
    )
    assert _prompt_suggestion(flow) == llm.DEFAULT_INSTRUCTIONS_PROMPT
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TEXT_TASK), context={"source": SOURCE_USER}
    )
    assert _prompt_suggestion(flow) is None


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ({"prompt": "Be brief."}, "Be brief."),
        ({}, llm.DEFAULT_INSTRUCTIONS_PROMPT),
    ],
)
async def test_reconfigure_conversation_instructions_suggestion(
    hass: HomeAssistant,
    mock_provider_http: Any,
    stored: dict[str, str],
    expected: str,
) -> None:
    entry = _entry()
    await _setup(hass, entry)
    flow = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_CONVERSATION), context={"source": SOURCE_USER}
    )
    created = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {"model": CHAT_MODEL_ID, **stored}
    )
    assert created["type"] is FlowResultType.CREATE_ENTRY
    subentry_id = next(iter(entry.subentries))
    assert entry.subentries[subentry_id].data.get("prompt") == stored.get("prompt")
    reconfigure = await entry.start_subentry_reconfigure_flow(hass, subentry_id)
    assert _prompt_suggestion(reconfigure) == expected


async def test_subentry_flows_create_repeatable_entities(
    hass: HomeAssistant,
    mock_provider_http: Any,
    submit_form: Any,
    submit_subentry_form: Any,
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await submit_form(
        result,
        {"name": "Subentries", CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG},
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    entry = result["result"]

    for _ in range(2):
        subentry_result = await hass.config_entries.subentries.async_init(
            (entry.entry_id, SUBENTRY_CONVERSATION),
            context={"source": SOURCE_USER},
        )
        assert subentry_result["type"] is FlowResultType.FORM
        subentry_result = await submit_subentry_form(
            subentry_result, {"model": CHAT_MODEL_ID}
        )
        assert subentry_result["type"] is FlowResultType.CREATE_ENTRY

    conversation_subentries = [
        subentry
        for subentry in entry.subentries.values()
        if subentry.subentry_type == SUBENTRY_CONVERSATION
    ]
    assert len(conversation_subentries) == 2
    assert len({subentry.subentry_id for subentry in conversation_subentries}) == 2
    assert conversation.async_get_agent(hass, entry.entry_id) is None
    assert post_calls(mock_provider_http) == []


class _ModelList:
    """A swappable keyed model list answering both plan endpoints."""

    def __init__(self, mock_client: Any, payload: dict[str, Any]) -> None:
        self._payload = payload
        self._error: Exception | None = None
        self._status = 200

        async def answer(method: str, url: Any, _data: Any) -> Any:
            if self._error is not None:
                raise self._error
            if self._status != 200:
                return AiohttpClientMockResponse(
                    method, url, status=self._status, json={"error": "test failure"}
                )
            return AiohttpClientMockResponse(method, url, json=self._payload)

        for models_url in (PAYG_MODELS_URL, GO_MODELS_URL):
            mock_client.get(models_url, side_effect=answer)

    def set(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self._error = None
        self._status = 200

    def fail(self, error: Exception) -> None:
        self._error = error

    def fail_status(self, status: int) -> None:
        self._status = status


@pytest.fixture
def model_list(aioclient_mock: Any) -> _ModelList:
    """Answer each keyed model-list GET with the current test payload."""
    return _ModelList(aioclient_mock, models_payload())


def _payload(*records: dict[str, Any]) -> dict[str, Any]:
    return {"object": "list", "data": list(records)}


def _chat(model_id: str, *, tools: bool = True) -> dict[str, Any]:
    return model_record(model_id, "chat", ("chat-completions",), tools=tools)


def _image(model_id: str) -> dict[str, Any]:
    return model_record(model_id, "image", ("images",), outputs=("image/png",))


def _incomplete(model_id: str) -> dict[str, Any]:
    """A provider row that keeps an ID but omits every capability detail."""
    return {"id": model_id, "object": "model"}


def _model_field(schema: Any) -> tuple[Any, Any]:
    for marker, validator in schema.schema.items():
        if getattr(marker, "schema", marker) == CONF_MODEL:
            return marker, validator
    raise AssertionError("the picker form has no model field")


def _model_options(schema: Any) -> set[str]:
    _marker, validator = _model_field(schema)
    assert isinstance(validator, SelectSelector)
    return {option["value"] for option in validator.config["options"]}


def _model_default(schema: Any) -> Any:
    default = getattr(_model_field(schema)[0], "default", None)
    if default is None or type(default).__name__ in {"Undefined", "undefined"}:
        return None
    return default() if callable(default) else default


async def _open_add(hass: HomeAssistant, entry: MockConfigEntry, kind: str) -> Any:
    return await hass.config_entries.subentries.async_init(
        (entry.entry_id, kind), context={"source": SOURCE_USER}
    )


async def _open_reconfigure(
    hass: HomeAssistant, entry: MockConfigEntry, kind: str, subentry_id: str
) -> Any:
    return await hass.config_entries.subentries.async_init(
        (entry.entry_id, kind),
        context={"source": SOURCE_RECONFIGURE, "subentry_id": subentry_id},
    )


def _subentries(entry: MockConfigEntry, kind: str) -> list[Any]:
    return [s for s in entry.subentries.values() if s.subentry_type == kind]


def _snapshot(entry: MockConfigEntry) -> tuple[Any, ...]:
    """Capture everything a picker must not change while it is only open."""
    return (
        dict(entry.data),
        entry.title,
        entry.runtime_data,
        {
            subentry_id: (
                subentry.subentry_type,
                subentry.title,
                dict(subentry.data),
            )
            for subentry_id, subentry in entry.subentries.items()
        },
    )


async def test_picker_open_fetches_a_fresh_plan_catalog_once(
    hass: HomeAssistant, aioclient_mock: Any, model_list: _ModelList
) -> None:
    """Opening the picker uses a new keyed snapshot, not the setup catalog."""
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    runtime = entry.runtime_data
    before = _snapshot(entry)

    model_list.set(_payload(_chat("new-chat-model")))
    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)

    assert result["type"] is FlowResultType.FORM
    assert _model_options(result["data_schema"]) == {"new-chat-model"}
    assert _model_default(result["data_schema"]) == "new-chat-model"
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2
    assert _get_count(aioclient_mock, GO_MODELS_URL) == 0
    assert get_calls(aioclient_mock)[-1][3]["Authorization"] == f"Bearer {API_KEY}"
    assert result["step_id"] == "init"
    assert _snapshot(entry) == before
    assert entry.runtime_data is runtime
    assert post_calls(aioclient_mock) == []


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        (SUBENTRY_CONVERSATION, {CHAT_MODEL_ID}),
        (SUBENTRY_TEXT_TASK, {CHAT_MODEL_ID}),
        (SUBENTRY_DECISION, {DECISION_MODEL_ID}),
        (SUBENTRY_IMAGE_TASK, {IMAGE_MODEL_ID}),
        (SUBENTRY_STT, {STT_MODEL_ID, AUDIO_ONLY_STT_MODEL_ID}),
    ],
)
async def test_picker_offers_only_models_for_its_task(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    kind: str,
    expected: set[str],
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, kind)

    assert result["type"] is FlowResultType.FORM
    assert _model_options(result["data_schema"]) == expected
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2
    assert _get_count(aioclient_mock, GO_MODELS_URL) == 0
    assert post_calls(aioclient_mock) == []


async def test_stt_subentry_saves_its_prompt(
    hass: HomeAssistant, mock_provider_http: Any, submit_subentry_form: Any
) -> None:
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, SUBENTRY_STT)
    result = await submit_subentry_form(
        result,
        {"name": "Voice", CONF_MODEL: STT_MODEL_ID, CONF_PROMPT: "Names: Aoife"},
    )

    assert result["type"] is FlowResultType.CREATE_ENTRY
    (subentry,) = entry.subentries.values()
    assert subentry.subentry_type == SUBENTRY_STT
    assert subentry.title == "Voice"
    assert dict(subentry.data) == {
        CONF_MODEL: STT_MODEL_ID,
        CONF_PROMPT: "Names: Aoife",
    }
    assert post_calls(mock_provider_http) == []


async def test_go_picker_uses_the_go_catalog(
    hass: HomeAssistant, aioclient_mock: Any, model_list: _ModelList
) -> None:
    entry = _entry(plan=PLAN_GO, go_chat_ack=True)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, SUBENTRY_DECISION)

    assert result["type"] is FlowResultType.FORM
    assert _model_options(result["data_schema"]) == {DECISION_MODEL_ID}
    assert _get_count(aioclient_mock, GO_MODELS_URL) == 2
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 0
    assert post_calls(aioclient_mock) == []


@pytest.mark.parametrize("plan", [PLAN_PAYG, PLAN_GO])
async def test_picker_links_the_plans_model_page(
    hass: HomeAssistant, model_list: _ModelList, plan: str
) -> None:
    entry = _entry(plan=plan, go_chat_ack=True)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, SUBENTRY_DECISION)

    assert result["type"] is FlowResultType.FORM
    assert result["description_placeholders"] == {"models_url": MODELS_PAGE_URLS[plan]}


async def test_picker_labels_beta_models(
    hass: HomeAssistant, model_list: _ModelList
) -> None:
    model_list.set(
        _payload(
            {**_chat("beta-model"), "name": "Beta Model", "status": "beta"},
            {**_chat("odd-model"), "name": "Odd Model", "status": "unlisted"},
            {**_chat(CHAT_MODEL_ID), "name": "Stable Model"},
        )
    )
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)

    _marker, validator = _model_field(result["data_schema"])
    assert isinstance(validator, SelectSelector)
    assert {
        option["value"]: option["label"] for option in validator.config["options"]
    } == {
        "beta-model": "Beta Model (beta)",
        "odd-model": "Odd Model",
        CHAT_MODEL_ID: "Stable Model",
    }


async def test_picker_invalid_submit_reuses_the_open_snapshot(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    submit_subentry_form: Any,
) -> None:
    """An invalid tool choice errors without a second model-list GET."""
    model_list.set(_payload(_chat(CHAT_MODEL_ID, tools=False)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    before = _snapshot(entry)

    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)
    assert result["type"] is FlowResultType.FORM
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2

    result = await submit_subentry_form(
        result, {CONF_MODEL: CHAT_MODEL_ID, CONF_LLM_HASS_API: ["assist"]}
    )

    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {CONF_MODEL: "tools_not_supported"}
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2
    assert _snapshot(entry) == before

    result = await submit_subentry_form(result, {CONF_MODEL: CHAT_MODEL_ID})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert (
        _subentries(entry, SUBENTRY_CONVERSATION)[0].data[CONF_MODEL] == CHAT_MODEL_ID
    )
    assert post_calls(aioclient_mock) == []


@pytest.mark.parametrize(
    ("fresh_catalog", "reason"),
    [
        (_payload(_image(IMAGE_MODEL_ID)), "no_models"),
        (_payload(_incomplete("mystery-model")), "incomplete_catalog"),
    ],
)
async def test_picker_distinguishes_no_matches_from_incomplete_rows(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    fresh_catalog: dict[str, Any],
    reason: str,
) -> None:
    """A complete mismatch aborts no_models; a bare provider ID does not."""
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    before = _snapshot(entry)

    model_list.set(fresh_catalog)
    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == reason
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2
    assert _snapshot(entry) == before
    assert post_calls(aioclient_mock) == []


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (ClientConnectionError("offline"), "cannot_connect"),
        ({"object": "list"}, "invalid_catalog"),
    ],
)
async def test_picker_distinguishes_refresh_failures(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    failure: Any,
    reason: str,
) -> None:
    """An unreachable and an unreadable refresh keep distinct abort reasons."""
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    before = _snapshot(entry)

    if isinstance(failure, Exception):
        model_list.fail(failure)
    else:
        model_list.set(failure)
    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == reason
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2
    assert _snapshot(entry) == before
    assert entry.state is ConfigEntryState.LOADED
    assert post_calls(aioclient_mock) == []


async def test_picker_auth_failure_starts_reauth(
    hass: HomeAssistant, aioclient_mock: Any, model_list: _ModelList
) -> None:
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    before = _snapshot(entry)

    model_list.fail_status(401)
    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)
    await hass.async_block_till_done()

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_required"
    assert any(
        flow["handler"] == DOMAIN and flow["context"]["source"] == "reauth"
        for flow in hass.config_entries.flow.async_progress()
    )
    assert _snapshot(entry) == before
    assert post_calls(aioclient_mock) == []


async def test_picker_mixed_catalog_offers_eligible_models_and_notes_partial_metadata(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    submit_subentry_form: Any,
) -> None:
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    model_list.set(_payload(_chat(CHAT_MODEL_ID), _incomplete("mystery-model")))
    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)

    assert result["type"] is FlowResultType.FORM
    assert _model_options(result["data_schema"]) == {CHAT_MODEL_ID}
    assert result["step_id"] == "init_partial"
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == 2

    result = await submit_subentry_form(result, {CONF_MODEL: CHAT_MODEL_ID})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert post_calls(aioclient_mock) == []


async def test_picker_aborts_when_profile_credentials_change_mid_flow(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    submit_subentry_form: Any,
) -> None:
    """A form opened before a key change must not save against the new profile."""
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)
    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)
    assert result["type"] is FlowResultType.FORM

    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_API_KEY: OTHER_API_KEY}
    )
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.LOADED

    result = await submit_subentry_form(result, {CONF_MODEL: CHAT_MODEL_ID})

    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "profile_changed"
    assert _subentries(entry, SUBENTRY_CONVERSATION) == []
    assert post_calls(aioclient_mock) == []


async def test_reconfigure_missing_model_needs_explicit_replacement_and_reloads(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    submit_subentry_form: Any,
) -> None:
    """A vanished saved model is never replaced silently, but a new one can be saved."""
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)
    assert result["type"] is FlowResultType.FORM
    result = await submit_subentry_form(result, {CONF_MODEL: CHAT_MODEL_ID})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    subentry = _subentries(entry, SUBENTRY_CONVERSATION)[0]
    saved = dict(subentry.data)
    runtime = entry.runtime_data
    gets_after_add = _get_count(aioclient_mock, PAYG_MODELS_URL)

    replacement = "replacement-chat-model"
    model_list.set(_payload(_chat(replacement)))
    result = await _open_reconfigure(
        hass, entry, SUBENTRY_CONVERSATION, subentry.subentry_id
    )

    assert result["type"] is FlowResultType.FORM
    assert _model_options(result["data_schema"]) == {replacement}
    assert _model_default(result["data_schema"]) is None
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == gets_after_add + 1
    assert dict(subentry.data) == saved
    assert entry.runtime_data is runtime

    # An explicit replacement saves; HA's update listener reloads the profile.
    result = await submit_subentry_form(result, {CONF_MODEL: replacement})
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()

    assert entry.state is ConfigEntryState.LOADED
    assert dict(subentry.data)[CONF_MODEL] == replacement
    assert entry.runtime_data is not runtime
    assert {
        model.id for model in entry.runtime_data.catalog.models_for("conversation")
    } == {replacement}
    assert _get_count(aioclient_mock, PAYG_MODELS_URL) == gets_after_add + 2
    assert post_calls(aioclient_mock) == []


async def test_reconfigure_keeps_saved_model_when_a_new_one_appears(
    hass: HomeAssistant,
    aioclient_mock: Any,
    model_list: _ModelList,
    submit_subentry_form: Any,
) -> None:
    """A newly listed model never becomes the default for an existing task."""
    model_list.set(_payload(_chat(CHAT_MODEL_ID)))
    entry = _entry(plan=PLAN_PAYG)
    await _setup(hass, entry)

    result = await _open_add(hass, entry, SUBENTRY_CONVERSATION)
    assert result["type"] is FlowResultType.FORM
    result = await submit_subentry_form(result, {CONF_MODEL: CHAT_MODEL_ID})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    subentry = _subentries(entry, SUBENTRY_CONVERSATION)[0]

    model_list.set(_payload(_chat(CHAT_MODEL_ID), _chat("newly-listed-model")))
    result = await _open_reconfigure(
        hass, entry, SUBENTRY_CONVERSATION, subentry.subentry_id
    )

    assert result["type"] is FlowResultType.FORM
    assert _model_options(result["data_schema"]) == {
        CHAT_MODEL_ID,
        "newly-listed-model",
    }
    assert _model_default(result["data_schema"]) == CHAT_MODEL_ID

    result = await submit_subentry_form(result, {})
    assert result["type"] is FlowResultType.ABORT
    assert dict(subentry.data)[CONF_MODEL] == CHAT_MODEL_ID
    assert post_calls(aioclient_mock) == []


def _reasoning_chat(model_id: str, *efforts: str) -> dict[str, Any]:
    row = _chat(model_id)
    row["capabilities"]["reasoning"] = {"supported": True, "effort": list(efforts)}
    return row


def _effort_field(flow: Any) -> tuple[list[str], str]:
    """Return the offered effort levels and the preselected one."""
    [(marker, selector)] = flow["data_schema"].schema.items()
    assert marker == CONF_REASONING_EFFORT
    options = selector.config["options"]
    default = marker.default()
    assert isinstance(options, list)
    levels: list[str] = []
    for item in options:
        assert isinstance(item, str)
        levels.append(item)
    assert isinstance(default, str)
    return levels, default


@pytest.mark.parametrize("kind", [SUBENTRY_CONVERSATION, SUBENTRY_TEXT_TASK])
async def test_model_step_saves_changes_and_clears_the_effort(
    hass: HomeAssistant,
    model_list: _ModelList,
    submit_subentry_form: Any,
    kind: str,
) -> None:
    model_list.set(
        _payload(
            _reasoning_chat("thinker", "low", "max"),
            _reasoning_chat("other", "none", "high"),
            _chat("plain"),
        )
    )
    entry = _entry()
    await _setup(hass, entry)

    flow = await _open_add(hass, entry, kind)
    flow = await submit_subentry_form(flow, {"name": "Mine", CONF_MODEL: "thinker"})
    assert flow["step_id"] == "model"
    assert _effort_field(flow) == (["auto", "low", "max"], "auto")
    result = await submit_subentry_form(flow, {CONF_REASONING_EFFORT: "max"})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()
    [subentry] = _subentries(entry, kind)
    assert subentry.title == "Mine"
    assert subentry.data[CONF_MODEL] == "thinker"
    assert subentry.data[CONF_REASONING_EFFORT] == "max"

    async def reconfigure(model: str) -> Any:
        flow = await _open_reconfigure(hass, entry, kind, subentry.subentry_id)
        return await submit_subentry_form(flow, {CONF_MODEL: model})

    # A level the new model does not declare is not carried over.
    assert _effort_field(await reconfigure("other")) == (
        ["auto", "none", "high"],
        "auto",
    )

    flow = await reconfigure("thinker")
    assert _effort_field(flow) == (["auto", "low", "max"], "max")
    result = await submit_subentry_form(flow, {CONF_REASONING_EFFORT: "auto"})
    assert result["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()
    assert CONF_REASONING_EFFORT not in entry.subentries[subentry.subentry_id].data

    # A model without settings saves straight from the first step.
    result = await reconfigure("plain")
    assert result["reason"] == "reconfigure_successful"


async def test_model_step_aborts_when_the_profile_key_changes(
    hass: HomeAssistant, model_list: _ModelList, submit_subentry_form: Any
) -> None:
    model_list.set(_payload(_reasoning_chat("thinker", "low")))
    entry = _entry()
    await _setup(hass, entry)
    flow = await _open_add(hass, entry, SUBENTRY_TEXT_TASK)
    flow = await submit_subentry_form(flow, {CONF_MODEL: "thinker"})

    hass.config_entries.async_update_entry(
        entry, data={**entry.data, CONF_API_KEY: OTHER_API_KEY}
    )
    await hass.async_block_till_done()

    result = await submit_subentry_form(flow, {CONF_REASONING_EFFORT: "low"})
    assert result["reason"] == "profile_changed"
    assert _subentries(entry, SUBENTRY_TEXT_TASK) == []


async def test_model_step_offers_temperature_on_its_own(
    hass: HomeAssistant, model_list: _ModelList, submit_subentry_form: Any
) -> None:
    row = _chat("warm")
    row["capabilities"]["temperature"] = True
    model_list.set(_payload(row))
    entry = _entry()
    await _setup(hass, entry)

    flow = await _open_add(hass, entry, SUBENTRY_TEXT_TASK)
    flow = await submit_subentry_form(flow, {CONF_MODEL: "warm"})
    assert list(flow["data_schema"].schema) == [CONF_TEMPERATURE]
    result = await submit_subentry_form(flow, {CONF_TEMPERATURE: 0})
    assert result["type"] is FlowResultType.CREATE_ENTRY

    [subentry] = _subentries(entry, SUBENTRY_TEXT_TASK)
    assert subentry.data[CONF_TEMPERATURE] == 0


async def test_gpt_temperature_needs_reasoning_turned_off(
    hass: HomeAssistant, model_list: _ModelList, submit_subentry_form: Any
) -> None:
    row = _reasoning_chat("gpt-test", "none", "low")
    row["capabilities"]["temperature"] = True
    model_list.set(_payload(row))
    entry = _entry()
    await _setup(hass, entry)
    flow = await _open_add(hass, entry, SUBENTRY_CONVERSATION)
    flow = await submit_subentry_form(flow, {CONF_MODEL: "gpt-test"})

    for effort in ({}, {CONF_REASONING_EFFORT: "low"}):
        flow = await hass.config_entries.subentries.async_configure(
            flow["flow_id"], {CONF_TEMPERATURE: 0.5, **effort}
        )
        assert flow["errors"] == {CONF_TEMPERATURE: "temperature_needs_no_reasoning"}

    result = await hass.config_entries.subentries.async_configure(
        flow["flow_id"], {CONF_TEMPERATURE: 0.5, CONF_REASONING_EFFORT: "none"}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
