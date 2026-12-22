"""Native AI Task entities for OpenCode API.

Text and structured data use the shared Chat Completions adapter, typed
evaluation uses the Decisions adapter, and image generation uses the PAYG-only
Images adapter. Every entity is bound to one configuration subentry: its model
must be advertised by that profile's catalog, and the subentry type must be
allowed by the profile's plan and Go eligibility acknowledgment.

The entity is registered even when the configured model is absent or its
metadata is incomplete. A task then verifies the model once against a fresh
catalog read, so a model that returns works through the same entity without a
manual reload. The configured model is never replaced.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import partial
from json import JSONDecodeError
from typing import TYPE_CHECKING, Any, TypedDict, Unpack, override

import probatio
from homeassistant.components import ai_task, conversation
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import llm
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.json import json_dumps

from . import OpenCodeConfigEntry
from .catalog import Catalog, InvalidCatalogPayload, ModelRecord, ModelStatus
from .chat import async_chat, async_run_chat_log, model_settings, provider_error
from .client import OpenCodeError
from .const import (
    CONF_PROMPT,
    DOMAIN,
    PLAN_PAYG,
    SUBENTRY_DECISION,
    SUBENTRY_IMAGE_TASK,
    SUBENTRY_TEXT_TASK,
)
from .decisions import async_evaluate
from .images import accepts_references, async_generate_image
from .media import (
    AttachmentError,
    image_types,
    mime_types_of,
    normalize_mime_type,
)

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import RuntimeData

PARALLEL_UPDATES = 0

_FEATURE_LABELS = {
    SUBENTRY_TEXT_TASK: "text tasks",
    SUBENTRY_DECISION: "decision tasks",
    SUBENTRY_IMAGE_TASK: "image tasks",
}
_REQUIREMENT_LABELS = {
    "attachment_types": "attachments",
    "tools": "Home Assistant tools",
}


class _Requirements(TypedDict, total=False):
    """Optional capabilities a task asks of its model, as Catalog takes them."""

    tools: bool
    attachment_types: frozenset[str]


def _model_id(subentry: ConfigSubentry) -> str | None:
    """Return the subentry's model ID, or None when it is unusable."""
    model = subentry.data.get(CONF_MODEL)
    return model if isinstance(model, str) and model else None


class OpenCodeAITaskEntity(ai_task.AITaskEntity):
    """Shared subentry identity and model resolution for AI Task entities."""

    _attr_has_entity_name = True
    _attr_name = None

    def __init__(
        self,
        entry: OpenCodeConfigEntry,
        subentry: ConfigSubentry,
        model_id: str,
    ) -> None:
        self.entry = entry
        self.subentry = subentry
        self.model_id = model_id
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenCode",
            model=model_id,
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def _prompt(self) -> str | None:
        prompt = self.subentry.data.get(CONF_PROMPT)
        return prompt if isinstance(prompt, str) and prompt.strip() else None

    async def _async_refresh_catalog(self, runtime: RuntimeData) -> Catalog:
        """Read the catalog once to verify a model the current snapshot lacks."""
        try:
            catalog = Catalog.from_response(
                await runtime.client.async_models(), plan=runtime.plan
            )
        except OpenCodeError as err:
            raise provider_error(self.entry, self.hass, err) from err
        except InvalidCatalogPayload as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN, translation_key="invalid_catalog"
            ) from err
        if runtime.catalog_coordinator is not None and not catalog.is_empty:
            runtime.catalog_coordinator.async_set_updated_data(catalog)
        return catalog

    async def _async_resolve(
        self, runtime: RuntimeData, feature: str, **requirements: Unpack[_Requirements]
    ) -> tuple[Catalog, ModelRecord]:
        """Verify the configured model for one task and return its record.

        The current snapshot is used while it proves the model. A model that is
        absent, incomplete, or incompatible in that snapshot triggers at most one
        fresh, keyed catalog read for this task; the profile and the configured
        model are never changed. A known optional capability mismatch on an
        otherwise eligible model fails without that read.
        """
        catalog = runtime.catalog
        record = catalog.model_for(self.model_id, feature, **requirements)
        if record is not None:
            return catalog, record

        status = catalog.model_status(self.model_id, feature, **requirements)
        if (
            status is not ModelStatus.INCOMPATIBLE
            or catalog.model_status(self.model_id, feature) is not ModelStatus.ELIGIBLE
        ):
            catalog = await self._async_refresh_catalog(runtime)
            record = catalog.model_for(self.model_id, feature, **requirements)
            if record is not None:
                return catalog, record
            status = catalog.model_status(self.model_id, feature, **requirements)
        raise self._model_error(catalog, status, feature, requirements)

    def _model_error(
        self,
        catalog: Catalog,
        status: ModelStatus,
        feature: str,
        requirements: _Requirements,
    ) -> HomeAssistantError:
        placeholders = {
            "model": self.model_id,
            "feature": _FEATURE_LABELS[feature],
        }
        attachment_types = requirements.get("attachment_types")
        if status is ModelStatus.INCOMPATIBLE and attachment_types:
            # When attachments are the only mismatch, name the refused types.
            base = catalog.model_for(
                self.model_id, feature, tools=requirements.get("tools", False)
            )
            if base is not None:
                declared = {
                    normalize_mime_type(item) for item in base.attachment_mime_types
                }
                return AttachmentError(
                    translation_key="unsupported_attachment_type",
                    translation_placeholders={
                        "mime_type": ", ".join(
                            item or "unknown"
                            for item in sorted(attachment_types - declared)
                        )
                    },
                )
        requested: dict[str, Any] = dict(requirements)
        if status is ModelStatus.ABSENT:
            key = "model_absent"
        else:
            affected = (
                ", ".join(
                    label
                    for requirement, label in _REQUIREMENT_LABELS.items()
                    if requested.get(requirement)
                    and catalog.model_status(
                        self.model_id, feature, **{requirement: requested[requirement]}
                    )
                    is status
                )
                if catalog.model_status(self.model_id, feature) is ModelStatus.ELIGIBLE
                else ""
            )
            if affected:
                placeholders["capability"] = affected
            if status is ModelStatus.INCOMPLETE:
                key = "model_capability_unpublished" if affected else "model_incomplete"
            else:
                key = (
                    "model_capability_unsupported" if affected else "model_incompatible"
                )
        return HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key=key,
            translation_placeholders=placeholders,
        )


class OpenCodeTextTaskEntity(OpenCodeAITaskEntity):
    """Generate text or structured data with a chat model."""

    def __init__(
        self,
        entry: OpenCodeConfigEntry,
        subentry: ConfigSubentry,
        model_id: str,
        record: ModelRecord | None,
    ) -> None:
        """Allow attachments unless the verified model accepts no file type."""
        super().__init__(entry, subentry, model_id)
        features = ai_task.AITaskEntityFeature.GENERATE_DATA
        # An unverified model still accepts attachments so the task can verify
        # it and report an actionable error instead of HA rejecting the call.
        if record is None or record.attachment_mime_types:
            features |= ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        self._attr_supported_features = features

    def _prepare_prompt(
        self, chat_log: conversation.ChatLog, structure: probatio.Schema | None
    ) -> None:
        """Apply the optional subentry prompt and structured-output instructions."""
        parts: list[str] = []
        if prompt := self._prompt:
            parts.append(prompt)
        if structure is not None:
            serializer = (
                chat_log.llm_api.custom_serializer
                if chat_log.llm_api
                else llm.selector_serializer
            )
            schema = probatio.to_openapi(
                structure,
                custom_serializer=serializer,
                openapi_version="3.1.0",
            )
            parts.append(
                "Return one JSON object that matches this JSON schema and nothing "
                f"else:\n{json_dumps(schema)}"
            )
        if parts:
            head = chat_log.content[0]
            existing = (
                head.content if isinstance(head, conversation.SystemContent) else ""
            )
            chat_log.content[0] = conversation.SystemContent(
                content="\n".join(filter(None, (existing, *parts)))
            )

    @override
    async def _async_generate_data(
        self,
        task: ai_task.GenDataTask,
        chat_log: conversation.ChatLog,
    ) -> ai_task.GenDataTaskResult:
        """Run a bounded Chat Completions turn, including tool calls."""
        structure = task.structure
        runtime = self.entry.runtime_data
        tools_requested = chat_log.llm_api is not None and bool(chat_log.llm_api.tools)
        _catalog, record = await self._async_resolve(
            runtime,
            SUBENTRY_TEXT_TASK,
            attachment_types=mime_types_of(task.attachments or ()),
            tools=tools_requested,
        )
        self._prepare_prompt(chat_log, structure)
        extra_body = model_settings(record, self.subentry.data)
        if structure is not None:
            extra_body["response_format"] = {"type": "json_object"}
        tools: Iterable[Any] = chat_log.llm_api.tools if tools_requested else ()

        await async_run_chat_log(
            self.entry,
            chat_log,
            self.entity_id,
            partial(
                async_chat,
                runtime.client,
                chat_log,
                model=self.model_id,
                tools=tools,
                extra_body=extra_body,
                attachment_mime_types=record.attachment_mime_types,
            ),
        )

        if not isinstance(chat_log.content[-1], conversation.AssistantContent):
            raise HomeAssistantError(
                translation_domain=DOMAIN, translation_key="invalid_response"
            )
        text = chat_log.content[-1].content or ""
        if structure is None:
            return ai_task.GenDataTaskResult(
                conversation_id=chat_log.conversation_id,
                data=text,
            )
        try:
            data = json.loads(text)
        except JSONDecodeError as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN, translation_key="invalid_json"
            ) from err
        try:
            validated = structure(data)
        except probatio.Invalid as err:
            raise HomeAssistantError(
                translation_domain=DOMAIN, translation_key="invalid_structure"
            ) from err
        return ai_task.GenDataTaskResult(
            conversation_id=chat_log.conversation_id,
            data=validated,
        )


class OpenCodeEvaluationEntity(OpenCodeAITaskEntity):
    """Evaluate typed questions through the Decisions protocol."""

    def __init__(
        self,
        entry: OpenCodeConfigEntry,
        subentry: ConfigSubentry,
        model_id: str,
        record: ModelRecord | None,
    ) -> None:
        """Allow attachments unless the verified model accepts no image type."""
        super().__init__(entry, subentry, model_id)
        features = ai_task.AITaskEntityFeature.EVALUATE
        if record is None or image_types(record.attachment_mime_types):
            features |= ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        self._attr_supported_features = features

    @override
    async def _async_evaluate(
        self, task: ai_task.EvaluationTask
    ) -> ai_task.EvaluationTaskResult:
        """Return native typed answers with probabilities."""
        runtime = self.entry.runtime_data
        _catalog, record = await self._async_resolve(
            runtime,
            SUBENTRY_DECISION,
            attachment_types=mime_types_of(task.attachments or ()),
        )
        try:
            return await async_evaluate(
                runtime.client,
                self.model_id,
                task,
                attachment_mime_types=record.attachment_mime_types,
            )
        except OpenCodeError as err:
            raise provider_error(self.entry, self.hass, err) from err


class OpenCodeImageTaskEntity(OpenCodeAITaskEntity):
    """Generate images on PAYG with an image model."""

    def __init__(
        self,
        entry: OpenCodeConfigEntry,
        subentry: ConfigSubentry,
        model_id: str,
        record: ModelRecord | None,
    ) -> None:
        """Allow attachments unless the verified model's route takes no references."""
        super().__init__(entry, subentry, model_id)
        features = ai_task.AITaskEntityFeature.GENERATE_IMAGE
        if record is None or accepts_references(record):
            features |= ai_task.AITaskEntityFeature.SUPPORT_ATTACHMENTS
        self._attr_supported_features = features

    @override
    async def _async_generate_image(
        self, task: ai_task.GenImageTask, chat_log: conversation.ChatLog
    ) -> ai_task.GenImageTaskResult:
        """Decode inline image data into a native AI Task result."""
        runtime = self.entry.runtime_data
        _catalog, record = await self._async_resolve(
            runtime,
            SUBENTRY_IMAGE_TASK,
            attachment_types=mime_types_of(task.attachments or ()),
        )
        try:
            result = await async_generate_image(
                runtime.client,
                record,
                task,
                conversation_id=chat_log.conversation_id,
            )
        except OpenCodeError as err:
            raise provider_error(self.entry, self.hass, err) from err
        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(
                agent_id=self.entity_id,
                content="Generated an image.",
            )
        )
        return result


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenCodeConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one AI Task entity per permitted subentry."""
    runtime = config_entry.runtime_data
    entities: list[tuple[str, ai_task.AITaskEntity]] = []
    for subentry in config_entry.subentries.values():
        kind = subentry.subentry_type
        if kind not in runtime.subentry_types:
            continue
        if kind == SUBENTRY_TEXT_TASK:
            feature, entity_type = SUBENTRY_TEXT_TASK, OpenCodeTextTaskEntity
        elif kind == SUBENTRY_DECISION:
            feature, entity_type = SUBENTRY_DECISION, OpenCodeEvaluationEntity
        elif kind == SUBENTRY_IMAGE_TASK and runtime.plan == PLAN_PAYG:
            feature, entity_type = SUBENTRY_IMAGE_TASK, OpenCodeImageTaskEntity
        else:
            continue
        model_id = _model_id(subentry)
        if model_id is None:
            continue
        record = next(
            (
                item
                for item in runtime.catalog.models_for(feature)
                if item.id == model_id
            ),
            None,
        )
        entities.append(
            (
                subentry.subentry_id,
                entity_type(config_entry, subentry, model_id, record),
            )
        )

    for subentry_id, entity in entities:
        async_add_entities([entity], config_subentry_id=subentry_id)
