"""Repair issues for subentries whose model OpenCode no longer lists."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import issue_registry as ir

from .catalog import Catalog, ModelStatus
from .const import DOMAIN, MODELS_PAGE_URLS

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import OpenCodeConfigEntry


def _issue_prefix(entry: OpenCodeConfigEntry) -> str:
    return f"model_unavailable_{entry.entry_id}_"


def _model_absent(catalog: Catalog, subentry: ConfigSubentry) -> bool:
    model = subentry.data.get(CONF_MODEL)
    if not isinstance(model, str) or not model:
        return False
    try:
        return catalog.model_status(model, subentry.subentry_type) is ModelStatus.ABSENT
    except ValueError:
        # A subentry type the catalog has no feature rule for.
        return False


@callback
def async_update_model_issues(hass: HomeAssistant, entry: OpenCodeConfigEntry) -> None:
    """Raise or clear each subentry's issue from the latest model list."""
    runtime = entry.runtime_data
    coordinator = runtime.catalog_coordinator
    # A failed refresh kept the previous list, which says nothing new.
    if coordinator is None or not coordinator.last_update_success:
        return
    catalog = coordinator.data
    prefix = _issue_prefix(entry)
    current: set[str] = set()
    for subentry in entry.subentries.values():
        issue_id = f"{prefix}{subentry.subentry_id}"
        current.add(issue_id)
        if _model_absent(catalog, subentry):
            ir.async_create_issue(
                hass,
                DOMAIN,
                issue_id,
                is_fixable=False,
                severity=ir.IssueSeverity.WARNING,
                translation_key="model_unavailable",
                translation_placeholders={
                    "model": subentry.data[CONF_MODEL],
                    "subentry": subentry.title,
                    "profile": entry.title,
                },
                learn_more_url=MODELS_PAGE_URLS[runtime.plan],
            )
        else:
            ir.async_delete_issue(hass, DOMAIN, issue_id)
    _async_delete_issues(hass, prefix, keep=current)


@callback
def async_remove_model_issues(hass: HomeAssistant, entry: OpenCodeConfigEntry) -> None:
    _async_delete_issues(hass, _issue_prefix(entry), keep=set())


@callback
def _async_delete_issues(hass: HomeAssistant, prefix: str, *, keep: set[str]) -> None:
    """Delete this domain's issues under prefix, such as a removed subentry's."""
    for domain, issue_id in list(ir.async_get(hass).issues):
        if domain == DOMAIN and issue_id.startswith(prefix) and issue_id not in keep:
            ir.async_delete_issue(hass, DOMAIN, issue_id)
