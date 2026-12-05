"""Poll OpenCode Go usage for a profile."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed

from .client import GoUsage, OpenCodeClient, OpenCodeError, OpenCodeRateLimitError
from .const import DOMAIN, GO_USAGE_UPDATE_INTERVAL

if TYPE_CHECKING:
    from . import OpenCodeConfigEntry

_LOGGER = logging.getLogger(__name__)

_AUTH_KEYS = {"auth": "invalid_api_key"}
# A missing Go entitlement only takes the usage entities offline; it is not
# something a new key necessarily fixes, and usage must not block the profile.
_FAILURE_KEYS = {
    "entitlement": "entitlement",
    "rate_limit": "rate_limited",
    "response": "invalid_response",
}


class GoUsageCoordinator(DataUpdateCoordinator[GoUsage]):
    """Fetch the Go usage meters on a fixed interval."""

    config_entry: OpenCodeConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry: OpenCodeConfigEntry,
        client: OpenCodeClient,
        update_interval: timedelta = GO_USAGE_UPDATE_INTERVAL,
    ) -> None:
        """Bind the coordinator to a profile's client."""
        super().__init__(
            hass,
            _LOGGER,
            config_entry=config_entry,
            name=f"{DOMAIN} Go usage",
            update_interval=update_interval,
        )
        self._client = client

    async def _async_update_data(self) -> GoUsage:
        try:
            return await self._client.async_go_usage()
        except OpenCodeError as err:
            if err.kind in _AUTH_KEYS:
                raise ConfigEntryAuthFailed(
                    translation_domain=DOMAIN, translation_key=_AUTH_KEYS[err.kind]
                ) from err
            raise UpdateFailed(
                translation_domain=DOMAIN,
                translation_key=_FAILURE_KEYS.get(err.kind, "cannot_connect"),
                retry_after=(
                    err.retry_after if isinstance(err, OpenCodeRateLimitError) else None
                ),
            ) from err
