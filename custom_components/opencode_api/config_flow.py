"""Config and subentry flows for OpenCode API.

A profile is one named, independent Console credential bound to one plan.
Setup validation uses only the keyed model-list GET, so the flow never spends
credits on a generation request. Each subentry is one repeatable capability
(conversation, text task, decision, image task or speech-to-text) that the profile's plan and
Go acknowledgment allow.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, cast, override

import probatio
from homeassistant import data_entry_flow
from homeassistant.config_entries import (
    SOURCE_USER,
    ConfigEntry,
    ConfigEntryState,
    ConfigFlow,
    ConfigFlowResult,
    ConfigSubentryFlow,
    SubentryFlowResult,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_NAME,
)
from homeassistant.core import callback
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
    TextSelector,
    TextSelectorConfig,
)

from . import RuntimeData, async_load_profile
from .catalog import Catalog, ModelRecord, ModelStatus
from .chat import accepts_temperature
from .client import OpenCodeAuthError, OpenCodeClient, OpenCodeError
from .const import (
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
    Plan,
)

_LOGGER = logging.getLogger(__name__)

DEFAULT_PROFILE_NAME = "OpenCode API"

GO_CLIENT_RULES_URL = "https://opencode.ai/docs/console/go/#where-can-i-use-it"
CONSOLE_TERMS_URL = (
    "https://opencode.ai/legal/terms-of-service"
    "#are-there-restrictions-in-how-i-can-use-the-services"
)

_DEFAULT_TITLES = {
    SUBENTRY_CONVERSATION: "OpenCode conversation",
    SUBENTRY_TEXT_TASK: "OpenCode text task",
    SUBENTRY_DECISION: "OpenCode decision",
    SUBENTRY_IMAGE_TASK: "OpenCode image task",
    SUBENTRY_STT: "OpenCode speech-to-text",
}

_CHAT_SUBENTRIES = (SUBENTRY_CONVERSATION, SUBENTRY_TEXT_TASK)
_PROMPT_SUBENTRIES = (SUBENTRY_CONVERSATION, SUBENTRY_TEXT_TASK, SUBENTRY_STT)

# The form's name for "send no effort"; it is never stored.
_EFFORT_AUTO = "auto"

_ERROR_KEYS = {
    "auth": "invalid_api_key",
    "permission": "permission",
    "entitlement": "entitlement",
    "forbidden": "forbidden",
    "budget": "budget",
    "rate_limit": "rate_limited",
    "outage": "cannot_connect",
}


def _plan_selector():
    return SelectSelector(
        SelectSelectorConfig(
            options=[PLAN_PAYG, PLAN_GO],
            translation_key=CONF_PLAN,
            mode=SelectSelectorMode.DROPDOWN,
        )
    )


def _profile_schema() -> probatio.Schema:
    return probatio.Schema(
        {
            probatio.Required(CONF_NAME): str,
            probatio.Required(probatio.Secret(CONF_API_KEY)): str,
            probatio.Required(CONF_PLAN, default=PLAN_PAYG): probatio.All(
                _plan_selector(), probatio.In([PLAN_PAYG, PLAN_GO])
            ),
            data_entry_flow.Optional(
                CONF_GO_CHAT_ACK,
                default=False,
                visible={"field": CONF_PLAN, "value": PLAN_GO},
            ): BooleanSelector(),
        }
    )


def _reconfigure_schema(plan: Plan) -> probatio.Schema:
    """Return the reconfigure form: the plan is fixed, so it is never offered."""
    schema: dict[Any, Any] = {
        probatio.Required(CONF_NAME): str,
        probatio.Optional(probatio.Secret(CONF_API_KEY)): str,
    }
    if plan == PLAN_GO:
        schema[probatio.Optional(CONF_GO_CHAT_ACK, default=False)] = BooleanSelector()
    return probatio.Schema(schema)


def _reauth_schema() -> probatio.Schema:
    return probatio.Schema({probatio.Required(probatio.Secret(CONF_API_KEY)): str})


def _valid_api_key(value: str) -> bool:
    return (
        bool(value)
        and value.isprintable()
        and not any(char.isspace() for char in value)
    )


def _profile_match(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return the identity of a profile: one key may serve both plans."""
    return {CONF_API_KEY: data[CONF_API_KEY], CONF_PLAN: data[CONF_PLAN]}


def _normalize_profile(user_input: Mapping[str, Any]) -> dict[str, Any]:
    """Return storable profile data, hiding the Go acknowledgment off Go."""
    plan = cast(Plan, user_input.get(CONF_PLAN, PLAN_PAYG))
    return {
        CONF_NAME: str(user_input.get(CONF_NAME, "")).strip() or DEFAULT_PROFILE_NAME,
        CONF_API_KEY: str(user_input.get(CONF_API_KEY, "")).strip(),
        CONF_PLAN: plan,
        CONF_GO_CHAT_ACK: plan == PLAN_GO
        and bool(user_input.get(CONF_GO_CHAT_ACK, False)),
    }


def _error_key(err: OpenCodeError) -> str:
    return _ERROR_KEYS.get(err.kind, "unknown")


def _api_ids(value: Any) -> list[str]:
    """Return the selected LLM API ids whether HA stored a string or a list."""
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [item for item in value if isinstance(item, str) and item]
    return []


# The Console docs don't define model statuses, so only known ones are shown.
_LABELED_STATUSES = frozenset({"beta"})


def _model_label(record: ModelRecord) -> str:
    if record.status in _LABELED_STATUSES:
        return f"{record.name} ({record.status})"
    return record.name


def _model_options(records: tuple[ModelRecord, ...]) -> list[SelectOptionDict]:
    return [
        SelectOptionDict(value=record.id, label=_model_label(record))
        for record in records
    ]


class OpenCodeApiConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = 1

    @classmethod
    @callback
    @override
    def async_get_supported_subentry_types(
        cls, config_entry: ConfigEntry
    ) -> dict[str, type[ConfigSubentryFlow]]:
        """Declare the flow types HA caches before the profile loads."""
        return {
            subentry_type: OpenCodeApiSubentryFlow for subentry_type in _DEFAULT_TITLES
        }

    async def _async_validate(
        self, data: Mapping[str, Any]
    ) -> tuple[str | None, RuntimeData | None]:
        """Load the profile through the keyed GET and return a flow error key."""
        try:
            runtime = await async_load_profile(
                self.hass,
                api_key=data[CONF_API_KEY],
                plan=cast(Plan, data[CONF_PLAN]),
                go_chat_ack=data[CONF_GO_CHAT_ACK],
            )
        except OpenCodeError as err:
            return _error_key(err), None
        except ValueError:
            return "invalid_catalog", None
        except Exception:
            _LOGGER.exception("Unexpected error validating an OpenCode profile")
            return "unknown", None
        return None, runtime

    def _async_update(
        self, entry: ConfigEntry, *, data: Mapping[str, Any], title: str
    ) -> ConfigFlowResult:
        """Update the profile, letting its reload listener do the reload."""
        if entry.update_listeners:
            return self.async_update_and_abort(entry, title=title, data=data)
        return self.async_update_reload_and_abort(entry, title=title, data=data)

    @override
    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Create a profile after a non-billed keyed model-list check."""
        errors: dict[str, str] = {}
        if user_input is not None:
            data = _normalize_profile(user_input)
            if not _valid_api_key(data[CONF_API_KEY]):
                errors[CONF_API_KEY] = "invalid_api_key"
            else:
                self._async_abort_entries_match(_profile_match(data))
                error, _runtime = await self._async_validate(data)
                if error is not None:
                    errors["base"] = error
                else:
                    return self.async_create_entry(title=data[CONF_NAME], data=data)
        return self.async_show_form(
            step_id="user",
            data_schema=_profile_schema(),
            errors=errors or None,
            description_placeholders={
                "go_rules_url": GO_CLIENT_RULES_URL,
                "terms_url": CONSOLE_TERMS_URL,
            },
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Change the name, key or Go acknowledgment of a profile."""
        entry = self._get_reconfigure_entry()
        plan = cast(Plan, entry.data.get(CONF_PLAN, PLAN_PAYG))
        errors: dict[str, str] = {}
        if user_input is not None:
            data = _normalize_profile({**user_input, CONF_PLAN: plan})
            if not data[CONF_API_KEY]:
                data[CONF_API_KEY] = entry.data[CONF_API_KEY]
            if not _valid_api_key(data[CONF_API_KEY]):
                errors[CONF_API_KEY] = "invalid_api_key"
            else:
                self._async_abort_entries_match(_profile_match(data))
                error, runtime = await self._async_validate(data)
                if error is not None:
                    errors["base"] = error
                else:
                    assert runtime is not None
                    blocked = [
                        subentry.title
                        for subentry in entry.subentries.values()
                        if subentry.subentry_type not in runtime.subentry_types
                    ]
                    if blocked:
                        return self.async_abort(
                            reason="subentries_not_supported",
                            description_placeholders={
                                "subentries": ", ".join(sorted(blocked))
                            },
                        )
                    return self._async_update(entry, data=data, title=data[CONF_NAME])
        current = {
            CONF_NAME: entry.data.get(CONF_NAME, entry.title),
            CONF_GO_CHAT_ACK: entry.data.get(CONF_GO_CHAT_ACK, False),
        }
        return self.async_show_form(
            step_id="reconfigure",
            data_schema=self.add_suggested_values_to_schema(
                _reconfigure_schema(plan), current
            ),
            errors=errors or None,
            description_placeholders={"go_rules_url": GO_CLIENT_RULES_URL},
        )

    async def async_step_reauth(
        self, entry_data: Mapping[str, Any]
    ) -> ConfigFlowResult:
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Replace the key without changing the profile's plan or subentries."""
        entry = self._get_reauth_entry()
        errors: dict[str, str] = {}
        if user_input is not None:
            api_key = str(user_input.get(CONF_API_KEY, "")).strip()
            data = {
                CONF_NAME: entry.data.get(CONF_NAME, entry.title),
                CONF_API_KEY: api_key,
                CONF_PLAN: entry.data.get(CONF_PLAN, PLAN_PAYG),
                CONF_GO_CHAT_ACK: entry.data.get(CONF_GO_CHAT_ACK, False),
            }
            if not _valid_api_key(api_key):
                errors[CONF_API_KEY] = "invalid_api_key"
            else:
                self._async_abort_entries_match(_profile_match(data))
                error, _runtime = await self._async_validate(data)
                if error is not None:
                    errors["base"] = error
                else:
                    if entry.update_listeners:
                        return self.async_update_and_abort(
                            entry, data_updates={CONF_API_KEY: api_key}
                        )
                    return self.async_update_reload_and_abort(
                        entry, data_updates={CONF_API_KEY: api_key}
                    )
        return self.async_show_form(
            step_id="reauth_confirm",
            data_schema=_reauth_schema(),
            errors=errors or None,
        )


class OpenCodeApiSubentryFlow(ConfigSubentryFlow):
    """Add or reconfigure one capability on an existing profile."""

    _catalog: Catalog | None = None
    _catalog_scope: tuple[str, str] | None = None
    _record: ModelRecord
    _title: str
    _data: dict[str, Any]

    @property
    def _is_new(self) -> bool:
        return self.source == SOURCE_USER

    @staticmethod
    def _credential_scope(data: Mapping[str, Any]) -> tuple[str, str]:
        """Return the key and plan that key a catalog, as immutable data."""
        return (str(data.get(CONF_API_KEY, "")), str(data.get(CONF_PLAN, "")))

    def _schema(
        self,
        existing: Mapping[str, Any],
        records: tuple[ModelRecord, ...],
    ) -> probatio.Schema:
        subentry_type = self._subentry_type
        schema: dict[Any, Any] = {}
        if self._is_new:
            schema[
                probatio.Required(CONF_NAME, default=_DEFAULT_TITLES[subentry_type])
            ] = str

        options = _model_options(records)
        valid_ids = {option["value"] for option in options}
        existing_model = existing.get(CONF_MODEL)
        if self._is_new:
            model_marker = probatio.Required(CONF_MODEL, default=records[0].id)
        elif isinstance(existing_model, str) and existing_model in valid_ids:
            model_marker = probatio.Required(CONF_MODEL, default=existing_model)
        else:
            model_marker = probatio.Required(CONF_MODEL)
        schema[model_marker] = SelectSelector(
            SelectSelectorConfig(
                options=options,
                mode=SelectSelectorMode.DROPDOWN,
                sort=True,
            )
        )

        if subentry_type == SUBENTRY_CONVERSATION:
            api_options = [
                SelectOptionDict(label=api.name, value=api.id)
                for api in llm.async_get_apis(self.hass)
            ]
            known = {option["value"] for option in api_options}
            suggested = _api_ids(existing.get(CONF_LLM_HASS_API))
            suggested = [api_id for api_id in suggested if api_id in known]
            schema[
                probatio.Optional(
                    CONF_LLM_HASS_API,
                    description={"suggested_value": suggested} if suggested else None,
                )
            ] = SelectSelector(
                SelectSelectorConfig(
                    options=api_options,
                    multiple=True,
                    mode=SelectSelectorMode.LIST,
                )
            )
        if subentry_type in _PROMPT_SUBENTRIES:
            if subentry_type == SUBENTRY_CONVERSATION:
                prompt = existing.get(CONF_PROMPT, llm.DEFAULT_INSTRUCTIONS_PROMPT)
            else:
                prompt = existing.get(CONF_PROMPT)
            schema[
                probatio.Optional(
                    CONF_PROMPT,
                    description={"suggested_value": prompt} if prompt else None,
                )
            ] = (
                TemplateSelector()
                if subentry_type == SUBENTRY_CONVERSATION
                else TextSelector(TextSelectorConfig(multiline=True))
            )

        return probatio.Schema(schema)

    def _abort_reason(self, entry: ConfigEntry) -> str | None:
        """Return why the profile can no longer back this flow, if it cannot."""
        if entry.state is not ConfigEntryState.LOADED:
            return "entry_not_loaded"
        runtime = getattr(entry, "runtime_data", None)
        if runtime is None or self._subentry_type not in runtime.subentry_types:
            return "unsupported"
        if (
            self._catalog is not None
            and self._credential_scope(entry.data) != self._catalog_scope
        ):
            return "profile_changed"
        return None

    def _existing(self) -> Mapping[str, Any]:
        return {} if self._is_new else self._get_reconfigure_subentry().data

    def _save(self) -> SubentryFlowResult:
        if self._is_new:
            return self.async_create_entry(title=self._title, data=self._data)
        return self.async_update_and_abort(
            self._get_entry(), self._get_reconfigure_subentry(), data=self._data
        )

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        return await self.async_step_init(user_input)

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Change one capability's model, tools or prompt."""
        return await self.async_step_init(user_input)

    async def async_step_init_partial(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Handle the form variant that notes models missing capability details."""
        return await self.async_step_init(user_input)

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Show and save the capability form from one catalog snapshot."""
        entry = self._get_entry()
        if reason := self._abort_reason(entry):
            return self.async_abort(reason=reason)

        entry_data = entry.data
        if self._catalog is None:
            plan = cast(Plan, entry_data[CONF_PLAN])
            client = OpenCodeClient(
                async_get_clientsession(self.hass),
                api_key=entry_data[CONF_API_KEY],
                plan=plan,
            )
            try:
                self._catalog = Catalog.from_response(
                    await client.async_models(), plan=plan
                )
            except OpenCodeAuthError:
                entry.async_start_reauth_if_available(self.hass)
                return self.async_abort(reason="reauth_required")
            except OpenCodeError as err:
                return self.async_abort(reason=_error_key(err))
            except ValueError:
                return self.async_abort(reason="invalid_catalog")
            self._catalog_scope = self._credential_scope(entry_data)

        catalog = self._catalog
        records = catalog.models_for(self._subentry_type)
        incomplete = catalog.has_incomplete_models_for(self._subentry_type)
        if not records:
            if incomplete:
                return self.async_abort(reason="incomplete_catalog")
            return self.async_abort(reason="no_models")

        errors: dict[str, str] = {}
        if user_input is not None:
            model = str(user_input.get(CONF_MODEL, ""))
            api_ids = (
                _api_ids(user_input.get(CONF_LLM_HASS_API))
                if self._subentry_type == SUBENTRY_CONVERSATION
                else []
            )
            record = catalog.model_for(model, self._subentry_type)
            if record is None:
                errors[CONF_MODEL] = "model_not_supported"
            elif api_ids:
                tools_status = catalog.model_status(
                    model, self._subentry_type, tools=True
                )
                if tools_status is ModelStatus.INCOMPLETE:
                    errors[CONF_MODEL] = "model_capabilities_incomplete"
                elif tools_status is not ModelStatus.ELIGIBLE:
                    errors[CONF_MODEL] = "tools_not_supported"
            if record is not None and not errors:
                data: dict[str, Any] = {CONF_MODEL: model}
                if api_ids:
                    data[CONF_LLM_HASS_API] = api_ids
                prompt = user_input.get(CONF_PROMPT)
                if (
                    self._subentry_type in _PROMPT_SUBENTRIES
                    and isinstance(prompt, str)
                    and prompt.strip()
                ):
                    data[CONF_PROMPT] = prompt
                self._record = record
                self._title = (
                    str(user_input.get(CONF_NAME, "")).strip()
                    or _DEFAULT_TITLES[self._subentry_type]
                )
                self._data = data
                if self._subentry_type in _CHAT_SUBENTRIES and (
                    record.efforts or record.temperature
                ):
                    return await self.async_step_model()
                return self._save()

        return self.async_show_form(
            step_id="init_partial" if incomplete else "init",
            data_schema=self._schema(self._existing(), records),
            errors=errors or None,
            description_placeholders={
                "models_url": MODELS_PAGE_URLS[entry_data[CONF_PLAN]]
            },
        )

    async def async_step_model(
        self, user_input: dict[str, Any] | None = None
    ) -> SubentryFlowResult:
        """Offer the settings the chosen model declares, then save."""
        if reason := self._abort_reason(self._get_entry()):
            return self.async_abort(reason=reason)
        record = self._record
        errors: dict[str, str] = {}
        if user_input is not None:
            if user_input.get(CONF_REASONING_EFFORT) == _EFFORT_AUTO:
                user_input.pop(CONF_REASONING_EFFORT)
            if CONF_TEMPERATURE in user_input and not accepts_temperature(
                record, user_input.get(CONF_REASONING_EFFORT)
            ):
                errors[CONF_TEMPERATURE] = "temperature_needs_no_reasoning"
            else:
                self._data.update(user_input)
                return self._save()

        values = self._existing() if user_input is None else user_input
        schema: dict[Any, Any] = {}
        if record.efforts:
            effort = values.get(CONF_REASONING_EFFORT)
            schema[
                probatio.Optional(
                    CONF_REASONING_EFFORT,
                    default=effort if effort in record.efforts else _EFFORT_AUTO,
                )
            ] = SelectSelector(
                SelectSelectorConfig(
                    options=[_EFFORT_AUTO, *record.efforts],
                    translation_key=CONF_REASONING_EFFORT,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            )
        if record.temperature:
            schema[
                probatio.Optional(
                    CONF_TEMPERATURE,
                    description={"suggested_value": values.get(CONF_TEMPERATURE)},
                )
            ] = NumberSelector(
                NumberSelectorConfig(
                    min=0, max=2, step=0.1, mode=NumberSelectorMode.BOX
                )
            )
        return self.async_show_form(
            step_id="model",
            data_schema=probatio.Schema(schema),
            errors=errors or None,
            description_placeholders={"model": record.name},
        )
