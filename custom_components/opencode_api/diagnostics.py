"""Diagnostics support for OpenCode API."""

from dataclasses import asdict
from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.core import HomeAssistant

from . import OpenCodeConfigEntry
from .catalog import Catalog
from .const import CONF_PROMPT
from .coordinator import GoUsageCoordinator

TO_REDACT = {CONF_API_KEY, CONF_PROMPT}


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: OpenCodeConfigEntry
) -> dict[str, Any]:
    """Return diagnostics for a config entry."""
    runtime = entry.runtime_data
    catalog = runtime.catalog
    return {
        "data": async_redact_data(entry.data, TO_REDACT),
        "options": async_redact_data(entry.options, TO_REDACT),
        "plan": runtime.plan,
        "enabled_subentry_types": list(runtime.subentry_types),
        "go_usage": _usage(runtime.go_usage),
        "catalog": {
            feature: {
                "eligible_models": [model.id for model in catalog.models_for(feature)],
                "has_incomplete_models": catalog.has_incomplete_models_for(feature),
            }
            for feature in runtime.subentry_types
        },
        "subentries": {
            subentry.subentry_id: {
                "title": subentry.title,
                "subentry_type": subentry.subentry_type,
                "data": async_redact_data(subentry.data, TO_REDACT),
                "model_status": _model_status(catalog, subentry),
            }
            for subentry in entry.subentries.values()
        },
    }


def _usage(coordinator: GoUsageCoordinator | None) -> dict[str, Any] | None:
    """Return the usage coordinator's state; None for plans without usage."""
    if coordinator is None:
        return None
    return {
        "last_update_success": coordinator.last_update_success,
        "data": None if coordinator.data is None else asdict(coordinator.data),
    }


def _model_status(catalog: Catalog, subentry: ConfigSubentry) -> str | None:
    """Return how the catalog classifies the subentry's configured model."""
    model_id = subentry.data.get(CONF_MODEL)
    if not isinstance(model_id, str):
        return None
    try:
        return catalog.model_status(model_id, subentry.subentry_type).value
    except ValueError:
        # A subentry type the catalog has no feature rule for.
        return None
