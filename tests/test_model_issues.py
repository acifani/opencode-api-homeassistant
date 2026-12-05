from __future__ import annotations

from typing import Any

import pytest
from homeassistant.config_entries import SOURCE_REAUTH, ConfigSubentryData
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import issue_registry as ir
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
from pytest_homeassistant.common import MockConfigEntry, async_fire_time_changed
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker

from custom_components.opencode_api.const import (
    CATALOG_UPDATE_INTERVAL,
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    DOMAIN,
    MODELS_PAGE_URLS,
    PLAN_GO,
    PLAN_PAYG,
    SUBENTRY_CONVERSATION,
    SUBENTRY_DECISION,
)

from .conftest import (
    API_KEY,
    CHAT_MODEL_ID,
    DECISION_MODEL_ID,
    GO_MODELS_URL,
    PAYG_MODELS_URL,
    models_payload,
)

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")

GONE_MODEL_ID = "retired-model"


def _entry(*subentries: tuple[str, str], plan: str = PLAN_PAYG) -> MockConfigEntry:
    return MockConfigEntry(
        domain=DOMAIN,
        title="Profile",
        data={CONF_API_KEY: API_KEY, CONF_PLAN: plan, CONF_GO_CHAT_ACK: False},
        subentries_data=tuple(
            ConfigSubentryData(
                data={CONF_MODEL: model},
                subentry_type=subentry_type,
                title=f"{subentry_type} {model}",
                unique_id=None,
            )
            for subentry_type, model in subentries
        ),
    )


def _payload(*, without: str | None = None) -> dict[str, Any]:
    payload = models_payload()
    payload["data"] = [model for model in payload["data"] if model["id"] != without]
    return payload


def _answer_models(aioclient_mock: AiohttpClientMocker, **response: Any) -> None:
    aioclient_mock.clear_requests()
    aioclient_mock.get(PAYG_MODELS_URL, **response)
    aioclient_mock.get(GO_MODELS_URL, **response)


async def _setup(hass: HomeAssistant, entry: MockConfigEntry) -> None:
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


async def _refresh(hass: HomeAssistant) -> None:
    async_fire_time_changed(hass, dt_util.utcnow() + CATALOG_UPDATE_INTERVAL * 2)
    await hass.async_block_till_done()


def _issue_ids(hass: HomeAssistant) -> set[str]:
    return {
        issue_id for domain, issue_id in ir.async_get(hass).issues if domain == DOMAIN
    }


def _subentry_id(entry: MockConfigEntry, model: str) -> str:
    (subentry_id,) = (
        subentry.subentry_id
        for subentry in entry.subentries.values()
        if subentry.data[CONF_MODEL] == model
    )
    return subentry_id


def _issue_id(entry: MockConfigEntry, model: str) -> str:
    return f"model_unavailable_{entry.entry_id}_{_subentry_id(entry, model)}"


@pytest.mark.parametrize("plan", [PLAN_PAYG, PLAN_GO])
async def test_absent_model_raises_issue_at_setup(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, plan: str
) -> None:
    _answer_models(aioclient_mock, json=_payload())
    entry = _entry(
        (SUBENTRY_DECISION, DECISION_MODEL_ID),
        (SUBENTRY_DECISION, GONE_MODEL_ID),
        plan=plan,
    )
    await _setup(hass, entry)

    issue_id = _issue_id(entry, GONE_MODEL_ID)
    assert _issue_ids(hass) == {issue_id}
    issue = ir.async_get(hass).async_get_issue(DOMAIN, issue_id)
    assert issue is not None
    assert issue.translation_key == "model_unavailable"
    assert issue.severity is ir.IssueSeverity.WARNING
    assert not issue.is_fixable
    assert issue.learn_more_url == MODELS_PAGE_URLS[plan]
    assert issue.translation_placeholders == {
        "model": GONE_MODEL_ID,
        "subentry": f"{SUBENTRY_DECISION} {GONE_MODEL_ID}",
        "profile": "Profile",
    }


async def test_refresh_raises_and_clears_issue(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    _answer_models(aioclient_mock, json=_payload())
    entry = _entry((SUBENTRY_CONVERSATION, CHAT_MODEL_ID))
    await _setup(hass, entry)
    assert not _issue_ids(hass)

    _answer_models(aioclient_mock, json=_payload(without=CHAT_MODEL_ID))
    await _refresh(hass)

    assert aioclient_mock.call_count == 1
    assert _issue_ids(hass) == {_issue_id(entry, CHAT_MODEL_ID)}
    assert not entry.runtime_data.catalog.models_for("conversation")

    _answer_models(aioclient_mock, json=_payload())
    await _refresh(hass)

    assert not _issue_ids(hass)
    assert entry.runtime_data.catalog.models_for("conversation")


@pytest.mark.parametrize(
    "response",
    [{"status": 503}, {"json": {"object": "list", "data": []}}],
    ids=["outage", "empty"],
)
async def test_failed_refresh_keeps_catalog_and_issues(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, response: dict[str, Any]
) -> None:
    _answer_models(aioclient_mock, json=_payload())
    entry = _entry(
        (SUBENTRY_CONVERSATION, CHAT_MODEL_ID),
        (SUBENTRY_DECISION, GONE_MODEL_ID),
    )
    await _setup(hass, entry)
    catalog = entry.runtime_data.catalog
    issues = _issue_ids(hass)

    _answer_models(aioclient_mock, **response)
    await _refresh(hass)

    assert aioclient_mock.call_count == 1
    assert entry.runtime_data.catalog is catalog
    assert _issue_ids(hass) == issues == {_issue_id(entry, GONE_MODEL_ID)}


async def test_rejected_key_on_refresh_starts_reauth(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    _answer_models(aioclient_mock, json=_payload())
    entry = _entry((SUBENTRY_CONVERSATION, CHAT_MODEL_ID))
    await _setup(hass, entry)

    _answer_models(aioclient_mock, status=401)
    await _refresh(hass)

    assert [
        flow
        for flow in hass.config_entries.flow.async_progress_by_handler(DOMAIN)
        if flow["context"]["source"] == SOURCE_REAUTH
    ]
    assert not _issue_ids(hass)


async def test_removed_subentry_issue_is_swept(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    _answer_models(aioclient_mock, json=_payload())
    entry = _entry(
        (SUBENTRY_CONVERSATION, CHAT_MODEL_ID),
        (SUBENTRY_DECISION, GONE_MODEL_ID),
    )
    await _setup(hass, entry)
    assert _issue_ids(hass)

    assert hass.config_entries.async_remove_subentry(
        entry, _subentry_id(entry, GONE_MODEL_ID)
    )
    await hass.async_block_till_done()

    assert not _issue_ids(hass)


async def test_removed_entry_issues_are_deleted(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    _answer_models(aioclient_mock, json=_payload())
    entry = _entry((SUBENTRY_DECISION, GONE_MODEL_ID))
    await _setup(hass, entry)
    assert _issue_ids(hass)

    await hass.config_entries.async_remove(entry.entry_id)
    await hass.async_block_till_done()

    assert not _issue_ids(hass)
