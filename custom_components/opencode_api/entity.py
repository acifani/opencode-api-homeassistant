"""Shared base for entities that report a profile's OpenCode Go usage."""

from __future__ import annotations

from typing import TYPE_CHECKING

from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import DOMAIN
from .coordinator import GoUsageCoordinator

if TYPE_CHECKING:
    from . import OpenCodeConfigEntry


class GoUsageEntity(CoordinatorEntity[GoUsageCoordinator]):
    """An entity on the profile-level OpenCode Go service device."""

    _attr_has_entity_name = True

    def __init__(self, entry: OpenCodeConfigEntry, key: str) -> None:
        """Bind the entity to the profile's usage coordinator."""
        assert entry.runtime_data.go_usage is not None
        super().__init__(entry.runtime_data.go_usage)
        self._attr_translation_key = key
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            manufacturer="OpenCode",
            model="OpenCode Go",
            entry_type=dr.DeviceEntryType.SERVICE,
        )
