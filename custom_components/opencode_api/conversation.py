"""Expose OpenCode API models to Home Assistant Assist."""

from __future__ import annotations

from functools import partial
from typing import Literal, override

from homeassistant.components import conversation
from homeassistant.config_entries import ConfigSubentry
from homeassistant.const import CONF_LLM_HASS_API, CONF_MODEL, CONF_PROMPT, MATCH_ALL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from . import OpenCodeConfigEntry
from .catalog import ModelRecord
from .chat import async_chat, async_run_chat_log
from .const import DOMAIN, SUBENTRY_CONVERSATION

PARALLEL_UPDATES = 0


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenCodeConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Add one conversation agent for each conversation subentry."""
    if SUBENTRY_CONVERSATION not in config_entry.runtime_data.subentry_types:
        return

    for subentry in config_entry.subentries.values():
        if subentry.subentry_type != SUBENTRY_CONVERSATION:
            continue

        async_add_entities(
            [OpenCodeConversationEntity(config_entry, subentry)],
            config_subentry_id=subentry.subentry_id,
        )


class OpenCodeConversationEntity(conversation.ConversationEntity):
    """An OpenCode model exposed to Assist as a conversation agent."""

    _attr_supports_streaming = True
    _attr_has_entity_name = True
    _attr_name = None

    def __init__(self, entry: OpenCodeConfigEntry, subentry: ConfigSubentry) -> None:
        """Bind the entity to its profile and conversation subentry."""
        self.entry = entry
        self.subentry = subentry
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenCode",
            model=subentry.data.get(CONF_MODEL) or "OpenCode",
            entry_type=dr.DeviceEntryType.SERVICE,
        )
        # Tools are opt in. Without an LLM API the agent only talks; it must
        # not claim it can control Home Assistant.
        if subentry.data.get(CONF_LLM_HASS_API):
            self._attr_supported_features = (
                conversation.ConversationEntityFeature.CONTROL
            )

    @property
    @override
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return every language; the provider does the language handling."""
        return MATCH_ALL

    @override
    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Answer one user turn with the configured model."""
        options = self.subentry.data

        record = self._resolve_model(chat_log)

        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                options.get(CONF_LLM_HASS_API),
                options.get(CONF_PROMPT),
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        await self._async_handle_chat_log(chat_log, record)

        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_handle_chat_log(
        self, chat_log: conversation.ChatLog, record: ModelRecord
    ) -> None:
        """Run completion turns until HA has no tool call left to answer."""
        await async_run_chat_log(
            self.entry,
            chat_log,
            self.entity_id,
            partial(
                async_chat,
                self.entry.runtime_data.client,
                chat_log,
                model=record.id,
                allowed_image_mime_types=record.image_input_mime_types,
            ),
        )

    def _resolve_model(self, chat_log: conversation.ChatLog) -> ModelRecord:
        """Return a model record the catalog still advertises for this turn.

        A subentry records the model chosen in the config flow. The catalog is
        fetched at setup, and capabilities are checked on every turn because
        tools are opt in and a user can attach an image later. The returned
        record also carries the image media types the model accepts.
        """
        options = self.subentry.data
        tools = bool(options.get(CONF_LLM_HASS_API))
        image_input = any(
            getattr(content, "attachments", None)
            for content in chat_log.content
            if content.role == "user"
        )

        eligible = self.entry.runtime_data.catalog.models_for(
            "conversation", tools=tools, image_input=image_input
        )
        configured = options.get(CONF_MODEL)

        if configured:
            for record in eligible:
                if record.id == configured:
                    return record
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="conversation_model_unavailable",
                translation_placeholders={
                    "model": configured,
                    "plan": self.entry.runtime_data.plan,
                },
            )

        if not eligible:
            raise HomeAssistantError(
                translation_domain=DOMAIN, translation_key="conversation_no_model"
            )

        return eligible[0]
