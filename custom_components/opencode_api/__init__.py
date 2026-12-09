from dataclasses import dataclass, replace
from functools import partial

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_API_KEY, Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryError,
    ConfigEntryNotReady,
)
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .catalog import Catalog
from .client import OpenCodeClient, OpenCodeError, OpenCodeRateLimitError
from .const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    DOMAIN,
    PLAN_GO,
    Plan,
    enabled_subentry_types,
)
from .coordinator import CatalogCoordinator, GoUsageCoordinator
from .model_issues import async_remove_model_issues, async_update_model_issues

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)
# Every platform is always forwarded; the usage platforms add no entities
# unless the profile has a usage coordinator, so unload stays symmetric.
PLATFORMS = (
    Platform.CONVERSATION,
    Platform.AI_TASK,
    Platform.STT,
    Platform.SENSOR,
    Platform.BINARY_SENSOR,
)


@dataclass(frozen=True, slots=True)
class RuntimeData:
    client: OpenCodeClient
    initial_catalog: Catalog
    plan: Plan
    subentry_types: tuple[str, ...]
    go_usage: GoUsageCoordinator | None = None
    catalog_coordinator: CatalogCoordinator | None = None

    @property
    def catalog(self) -> Catalog:
        """Return the newest model list this profile has fetched."""
        if self.catalog_coordinator is None:
            return self.initial_catalog
        return self.catalog_coordinator.data


type OpenCodeConfigEntry = ConfigEntry[RuntimeData]


async def async_load_profile(
    hass: HomeAssistant, *, api_key: str, plan: Plan, go_chat_ack: bool = False
) -> RuntimeData:
    """Load a profile using only the keyed, non-inference model list."""
    client = OpenCodeClient(async_get_clientsession(hass), api_key=api_key, plan=plan)
    catalog = Catalog.from_response(await client.async_models(), plan=plan)
    return RuntimeData(
        client=client,
        initial_catalog=catalog,
        plan=plan,
        subentry_types=enabled_subentry_types(plan, go_chat_ack=go_chat_ack),
    )


async def async_setup_entry(hass: HomeAssistant, entry: OpenCodeConfigEntry) -> None:
    try:
        entry.runtime_data = await async_load_profile(
            hass,
            api_key=entry.data[CONF_API_KEY],
            plan=entry.data[CONF_PLAN],
            go_chat_ack=entry.data.get(CONF_GO_CHAT_ACK, False),
        )
    except OpenCodeRateLimitError as err:
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN,
            translation_key="rate_limited",
            retry_after=err.retry_after,
        ) from err
    except OpenCodeError as err:
        if err.kind == "auth":
            raise ConfigEntryAuthFailed(
                translation_domain=DOMAIN, translation_key="invalid_api_key"
            ) from err
        if err.kind in {"permission", "entitlement"}:
            raise ConfigEntryAuthFailed(
                translation_domain=DOMAIN, translation_key=err.kind
            ) from err
        if err.kind == "forbidden":
            raise ConfigEntryError(
                translation_domain=DOMAIN, translation_key=err.kind
            ) from err
        if err.kind == "budget":
            raise ConfigEntryNotReady(
                translation_domain=DOMAIN, translation_key=err.kind
            ) from err
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN, translation_key="cannot_connect"
        ) from err
    except ValueError as err:
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN, translation_key="invalid_catalog"
        ) from err

    runtime = entry.runtime_data
    catalog_coordinator = CatalogCoordinator(
        hass, entry, runtime.client, runtime.plan, runtime.initial_catalog
    )
    entry.runtime_data = replace(runtime, catalog_coordinator=catalog_coordinator)

    if entry.runtime_data.plan == PLAN_GO:
        # Usage is auxiliary: a transient failure leaves its entities
        # unavailable but must not keep the AI platforms from loading. The key
        # was just accepted by the model list, so a rejection here still means
        # it needs reauthentication.
        coordinator = GoUsageCoordinator(hass, entry, entry.runtime_data.client)
        await coordinator.async_refresh()
        if isinstance(coordinator.last_exception, ConfigEntryAuthFailed):
            raise coordinator.last_exception
        entry.runtime_data = replace(entry.runtime_data, go_usage=coordinator)

    # The listener also starts the coordinator's refresh schedule, which runs
    # only while something listens.
    update_issues = partial(async_update_model_issues, hass, entry)
    entry.async_on_unload(catalog_coordinator.async_add_listener(update_issues))
    update_issues()

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))


async def _async_reload_entry(hass: HomeAssistant, entry: OpenCodeConfigEntry) -> None:
    """Apply profile and subentry edits."""
    await hass.config_entries.async_reload(entry.entry_id)


async def async_remove_entry(hass: HomeAssistant, entry: OpenCodeConfigEntry) -> None:
    async_remove_model_issues(hass, entry)


async def async_unload_entry(hass: HomeAssistant, entry: OpenCodeConfigEntry) -> None:
    """Unload the profile's platforms; HA owns the shared HTTP session."""
    await hass.config_entries.async_unload_platforms_or_raise(entry, PLATFORMS)
