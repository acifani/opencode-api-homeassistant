"""Usage and reset-time sensors for OpenCode Go profiles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import override

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import PERCENTAGE, EntityCategory
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import OpenCodeConfigEntry
from .client import GoUsage
from .entity import GoUsageEntity

PARALLEL_UPDATES = 0


@dataclass(frozen=True, kw_only=True)
class GoUsageSensorDescription(SensorEntityDescription):
    """A sensor reading one value from the usage meters."""

    value_fn: Callable[[GoUsage], int | datetime | None]


def _description(window: str) -> tuple[GoUsageSensorDescription, ...]:
    return (
        GoUsageSensorDescription(
            key=f"{window}_usage",
            translation_key=f"{window}_usage",
            native_unit_of_measurement=PERCENTAGE,
            state_class=SensorStateClass.MEASUREMENT,
            suggested_display_precision=0,
            value_fn=lambda usage: getattr(usage, window).percent,
        ),
        GoUsageSensorDescription(
            key=f"{window}_reset",
            translation_key=f"{window}_reset",
            device_class=SensorDeviceClass.TIMESTAMP,
            entity_category=EntityCategory.DIAGNOSTIC,
            value_fn=lambda usage: getattr(usage, window).resets_at,
        ),
    )


DESCRIPTIONS = tuple(
    description
    for window in ("rolling", "weekly", "monthly")
    for description in _description(window)
)


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenCodeConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add usage sensors to Go profiles."""
    if config_entry.runtime_data.go_usage is None:
        return
    async_add_entities(
        GoUsageSensor(config_entry, description) for description in DESCRIPTIONS
    )


class GoUsageSensor(GoUsageEntity, SensorEntity):
    """One usage percentage or reset time."""

    def __init__(
        self, entry: OpenCodeConfigEntry, description: GoUsageSensorDescription
    ) -> None:
        """Create the sensor from its description."""
        super().__init__(entry, description.key)
        self.entity_description = description
        self._value_fn = description.value_fn
        self._update_value()

    def _update_value(self) -> None:
        if self.coordinator.data is not None:
            self._attr_native_value = self._value_fn(self.coordinator.data)

    @callback
    @override
    def _handle_coordinator_update(self) -> None:
        self._update_value()
        super()._handle_coordinator_update()
