"""Poll OpenCode Go usage for a profile."""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import TYPE_CHECKING, override

from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator, UpdateFailed

from .catalog import Catalog, InvalidCatalogPayload
from .client import GoUsage, OpenCodeClient, OpenCodeError, OpenCodeRateLimitError
from .const import CATALOG_UPDATE_INTERVAL, DOMAIN, GO_USAGE_UPDATE_INTERVAL, Plan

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


# Matches setup: a key that can no longer list models needs replacing.
_CATALOG_AUTH_KEYS = {
    "auth": "invalid_api_key",
    "permission": "permission",
    "entitlement": "entitlement",
}
_CATALOG_FAILURE_KEYS = {
    "forbidden": "forbidden",
    "budget": "budget",
    "rate_limit": "rate_limited",
}


class CatalogCoordinator(DataUpdateCoordinator[Catalog]):
    """Keep a profile's model list current after setup.

    A failed refresh keeps the previous list, so entities and repairs never act
    on a transient outage.
    """

    config_entry: OpenCodeConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry: OpenCodeConfigEntry,
        client: OpenCodeClient,
        plan: Plan,
        catalog: Catalog,
    ) -> None:
        super().__init__(
            hass,
            _LOGGER,
            config_entry=config_entry,
            name=f"{DOMAIN} models",
            update_interval=CATALOG_UPDATE_INTERVAL,
        )
        self._client = client
        self._plan = plan
        self.data = catalog

    @override
    async def _async_update_data(self) -> Catalog:
        try:
            catalog = Catalog.from_response(
                await self._client.async_models(), plan=self._plan
            )
        except OpenCodeError as err:
            if err.kind in _CATALOG_AUTH_KEYS:
                raise ConfigEntryAuthFailed(
                    translation_domain=DOMAIN,
                    translation_key=_CATALOG_AUTH_KEYS[err.kind],
                ) from err
            raise UpdateFailed(
                translation_domain=DOMAIN,
                translation_key=_CATALOG_FAILURE_KEYS.get(err.kind, "cannot_connect"),
                retry_after=(
                    err.retry_after if isinstance(err, OpenCodeRateLimitError) else None
                ),
            ) from err
        except InvalidCatalogPayload as err:
            raise UpdateFailed(
                translation_domain=DOMAIN, translation_key="invalid_catalog"
            ) from err
        if catalog.is_empty:
            # An empty list is far likelier an upstream fault than every model
            # being withdrawn; accepting it would flag every subentry.
            raise UpdateFailed(
                translation_domain=DOMAIN, translation_key="invalid_catalog"
            )
        return catalog


class GoUsageCoordinator(DataUpdateCoordinator[GoUsage]):
    config_entry: OpenCodeConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        config_entry: OpenCodeConfigEntry,
        client: OpenCodeClient,
        update_interval: timedelta = GO_USAGE_UPDATE_INTERVAL,
    ) -> None:
        super().__init__(
            hass,
            _LOGGER,
            config_entry=config_entry,
            name=f"{DOMAIN} Go usage",
            update_interval=update_interval,
        )
        self._client = client

    @override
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
