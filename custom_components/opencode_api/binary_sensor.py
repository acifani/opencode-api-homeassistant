"""Limit-reached binary sensor for OpenCode Go profiles."""

from __future__ import annotations

from typing import override

from homeassistant.components.binary_sensor import (
    BinarySensorDeviceClass,
    BinarySensorEntity,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import OpenCodeConfigEntry
from .entity import GoUsageEntity

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenCodeConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add the limit-reached sensor to Go profiles."""
    if config_entry.runtime_data.go_usage is None:
        return
    async_add_entities([GoUsageLimitReached(config_entry)])


class GoUsageLimitReached(GoUsageEntity, BinarySensorEntity):
    """On while any usage window is rate limited."""

    # A used-up limit blocks Go requests, which is a condition to fix or wait
    # out, so it fits the problem class better than a plain state.
    _attr_device_class = BinarySensorDeviceClass.PROBLEM

    def __init__(self, entry: OpenCodeConfigEntry) -> None:
        """Create the sensor."""
        super().__init__(entry, "usage_limit_reached")
        self._update_state()

    def _update_state(self) -> None:
        """On if any window is rate limited; unknown if none reported a status."""
        usage = self.coordinator.data
        if usage is None:
            return
        windows = (usage.rolling, usage.weekly, usage.monthly)
        if all(window.status is None for window in windows):
            self._attr_is_on = None
        else:
            self._attr_is_on = any(window.rate_limited for window in windows)

    @callback
    @override
    def _handle_coordinator_update(self) -> None:
        self._update_state()
        super()._handle_coordinator_update()
