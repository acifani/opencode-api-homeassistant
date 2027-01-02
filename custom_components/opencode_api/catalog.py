"""Parse the Console model list and select models by Home Assistant feature."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from .const import PLAN_GO, PLAN_PAYG, Plan
from .media import declared_attachment_types, normalize_mime_type

_OPENAI_V1_BASE_URL = "https://opencode.ai/inference/openai/v1"
_XAI_V1_BASE_URL = "https://opencode.ai/inference/xai/v1"
_GOOGLE_V1BETA_BASE_URL = "https://opencode.ai/inference/google/v1beta"
_TEXT_PROTOCOLS = ("chat-completions", "messages", "responses", "generate-content")


class InvalidCatalogPayload(ValueError):
    pass


class ModelStatus(StrEnum):
    """How one model relates to a feature and the capabilities it requires."""

    ABSENT = "absent"
    INCOMPATIBLE = "incompatible"
    INCOMPLETE = "incomplete"
    ELIGIBLE = "eligible"


@dataclass(frozen=True, slots=True)
class ModelRecord:
    """An eligible model as offered to a Home Assistant entity."""

    id: str
    name: str
    protocol: str
    # The declared spelling of every non-text input type the model accepts.
    attachment_mime_types: frozenset[str]
    # The declared base URL of the route the model was selected for, or None
    # when the model declares none.
    base_url: str | None
    status: str | None = None
    # The declared reasoning effort levels, in the provider's order.
    efforts: tuple[str, ...] = ()
    temperature: bool = False


@dataclass(frozen=True, slots=True)
class _Model:
    id: str
    name: str
    model_type: str | None
    protocols: frozenset[str]
    malformed_protocols: frozenset[str]
    base_urls: Mapping[str, str]
    inputs: frozenset[str] | None
    outputs: frozenset[str] | None
    tools: bool | None
    free: bool
    status: str | None = None
    efforts: tuple[str, ...] = ()
    temperature: bool = False


@dataclass(frozen=True, slots=True)
class _FeatureRule:
    types: frozenset[str]
    protocols: tuple[str, ...]
    output: str
    payg_only: bool = False
    # Routes this integration can call. None accepts any declared route.
    base_urls: frozenset[str] | None = None
    # Transcription models take audio and may declare no text input at all.
    required_input: str = "text"


_CHAT = _FeatureRule(frozenset({"chat"}), _TEXT_PROTOCOLS, "text")
_FEATURES: dict[str, _FeatureRule] = {
    "conversation": _CHAT,
    "text_task": _CHAT,
    "decision": _FeatureRule(
        frozenset({"decision"}), ("decisions", "systemone"), "decision"
    ),
    "image_task": _FeatureRule(
        frozenset({"image"}),
        ("images",),
        "image/",
        payg_only=True,
        base_urls=frozenset(
            {_OPENAI_V1_BASE_URL, _XAI_V1_BASE_URL, _GOOGLE_V1BETA_BASE_URL}
        ),
    ),
    # The speech-to-text entity sends WAV, which every voice satellite produces.
    "stt": _FeatureRule(
        frozenset({"transcription"}),
        ("transcriptions",),
        "text",
        payg_only=True,
        base_urls=frozenset({_OPENAI_V1_BASE_URL}),
        required_input="audio/wav",
    ),
}


def _strings(value: Any) -> frozenset[str] | None:
    """Return declared strings, or None when the field is missing or malformed.

    A list with some strings keeps them, matching the parser's historical
    tolerance, but a non-empty list with no strings is unusable metadata.
    """
    if not isinstance(value, (list, tuple)):
        return None
    strings = frozenset(item for item in value if isinstance(item, str))
    if value and not strings:
        return None
    return strings


def _output_matches(outputs: frozenset[str], expected: str) -> bool:
    if expected in outputs:
        return True
    return expected.endswith("/") and any(
        output.startswith(expected) for output in outputs
    )


def _price(value: Any) -> float | None:
    if not isinstance(value, dict):
        return None
    price = value.get("price")
    return price if type(price) is int or type(price) is float else None


def _is_free(cost: Any) -> bool:
    if not isinstance(cost, dict) or not isinstance(cost.get("text"), dict):
        return False
    text = cost["text"]
    input_price = _price(text.get("input"))
    output_price = _price(text.get("output"))
    return input_price == 0 and output_price == 0


def _parse_model(raw: Any) -> _Model | None:
    """Parse one models.dev v2 entry; skip entries without a usable identity.

    Capability metadata is optional. A row with a valid ID but missing or
    malformed type, API or modalities stays in the catalog so its provider ID
    is retained and can be reported as incomplete for a feature.
    """
    if not isinstance(raw, dict):
        return None
    model_id = raw.get("id")
    if not isinstance(model_id, str) or not model_id:
        return None

    model_type = raw.get("type")
    if not isinstance(model_type, str) or not model_type:
        model_type = None

    name = raw.get("name")
    if not isinstance(name, str) or not name:
        name = model_id

    api = raw.get("api")
    protocols: frozenset[str] = frozenset()
    malformed_protocols: frozenset[str] = frozenset()
    if isinstance(api, dict):
        protocols = frozenset(
            key
            for key, value in api.items()
            if isinstance(key, str) and isinstance(value, dict)
        )
        malformed_protocols = frozenset(
            key
            for key, value in api.items()
            if isinstance(key, str) and not isinstance(value, dict)
        )
    base_urls: dict[str, str] = {}
    if isinstance(api, dict):
        for key in protocols:
            base_url = api[key].get("base_url")
            if isinstance(base_url, str) and base_url:
                base_urls[key] = base_url

    modalities = raw.get("modalities")
    inputs = _strings(modalities.get("input")) if isinstance(modalities, dict) else None
    outputs = (
        _strings(modalities.get("output")) if isinstance(modalities, dict) else None
    )

    capabilities = raw.get("capabilities")
    tools = None
    if isinstance(capabilities, dict):
        tool_entry = capabilities.get("tools")
        if isinstance(tool_entry, dict) and isinstance(
            tool_entry.get("supported"), bool
        ):
            tools = tool_entry["supported"]
    efforts: tuple[str, ...] = ()
    temperature = False
    if isinstance(capabilities, dict):
        temperature = capabilities.get("temperature") is True
        reasoning = capabilities.get("reasoning")
        if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), list):
            efforts = tuple(
                level
                for level in reasoning["effort"]
                if isinstance(level, str) and level
            )

    status = raw.get("status")

    return _Model(
        id=model_id,
        name=name,
        model_type=model_type,
        protocols=protocols,
        malformed_protocols=malformed_protocols,
        base_urls=MappingProxyType(base_urls),
        inputs=inputs,
        outputs=outputs,
        tools=tools,
        free=_is_free(raw.get("cost")),
        status=status if isinstance(status, str) and status else None,
        efforts=efforts,
        temperature=temperature,
    )


class Catalog:
    """The model list returned by one profile's plan-specific inference endpoint."""

    def __init__(self, models: tuple[_Model, ...], *, plan: Plan = PLAN_PAYG) -> None:
        if plan not in (PLAN_GO, PLAN_PAYG):
            raise ValueError(f"unknown plan: {plan}")
        self._models = models
        self._plan = plan
        grouped: dict[str, list[_Model]] = {}
        for model in models:
            grouped.setdefault(model.id, []).append(model)
        self._by_id: dict[str, tuple[_Model, ...]] = {
            model_id: tuple(rows) for model_id, rows in grouped.items()
        }

    @property
    def is_empty(self) -> bool:
        return not self._models

    @classmethod
    def from_response(cls, payload: Any, *, plan: Plan = PLAN_PAYG) -> Catalog:
        """Parse an OpenAI list-shaped model payload into a catalog."""
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise InvalidCatalogPayload("invalid model catalog payload")
        models = tuple(
            parsed
            for raw in payload["data"]
            if (parsed := _parse_model(raw)) is not None
        )
        return cls(models, plan=plan)

    def models_for(
        self,
        feature: str,
        *,
        tools: bool = False,
        attachment_types: frozenset[str] = frozenset(),
    ) -> tuple[ModelRecord, ...]:
        """Return models that explicitly support a feature and every requirement.

        ``attachment_types`` holds normalized MIME types; the model must declare
        every one of them. Each ID is listed once, using its first eligible row,
        matching model_for.
        """
        rule = _feature_rule(feature)
        records: dict[str, ModelRecord] = {}
        for model in self._models:
            if model.id not in records and (
                self._status_for(
                    model,
                    rule,
                    tools=tools,
                    attachment_types=attachment_types,
                )
                is ModelStatus.ELIGIBLE
            ):
                records[model.id] = self._record(model, rule)
        return tuple(records.values())

    def model_status(
        self,
        model_id: str,
        feature: str,
        *,
        tools: bool = False,
        attachment_types: frozenset[str] = frozenset(),
    ) -> ModelStatus:
        """Classify one provider ID for a feature and the capabilities it requires.

        Rows that repeat an ID are aggregated: any eligible row makes the ID
        eligible, otherwise any incomplete row makes it incomplete, and only
        then is it incompatible. ABSENT means no row carries the ID.
        """
        rule = _feature_rule(feature)
        group = self._by_id.get(model_id)
        if group is None:
            return ModelStatus.ABSENT
        return self._status_for_group(
            group,
            rule,
            tools=tools,
            attachment_types=attachment_types,
        )

    def model_for(
        self,
        model_id: str,
        feature: str,
        *,
        tools: bool = False,
        attachment_types: frozenset[str] = frozenset(),
    ) -> ModelRecord | None:
        """Return the first eligible duplicate row's record, or None."""
        rule = _feature_rule(feature)
        for model in self._by_id.get(model_id, ()):
            if (
                self._status_for(
                    model,
                    rule,
                    tools=tools,
                    attachment_types=attachment_types,
                )
                is ModelStatus.ELIGIBLE
            ):
                return self._record(model, rule)
        return None

    def has_incomplete_models_for(
        self,
        feature: str,
        *,
        tools: bool = False,
        attachment_types: frozenset[str] = frozenset(),
    ) -> bool:
        """Return whether a known ID might serve the feature once metadata is filled in.

        Statuses are aggregated per ID, so an incomplete duplicate row does not
        claim an ID is missing while another row makes the same ID eligible.
        """
        rule = _feature_rule(feature)
        return any(
            self._status_for_group(
                group,
                rule,
                tools=tools,
                attachment_types=attachment_types,
            )
            is ModelStatus.INCOMPLETE
            for group in self._by_id.values()
        )

    def _status_for_group(
        self,
        group: tuple[_Model, ...],
        rule: _FeatureRule,
        *,
        tools: bool,
        attachment_types: frozenset[str],
    ) -> ModelStatus:
        """Aggregate duplicate rows for one ID; the best row decides."""
        incomplete = False
        for model in group:
            status = self._status_for(
                model,
                rule,
                tools=tools,
                attachment_types=attachment_types,
            )
            if status is ModelStatus.ELIGIBLE:
                return ModelStatus.ELIGIBLE
            if status is ModelStatus.INCOMPLETE:
                incomplete = True
        return ModelStatus.INCOMPLETE if incomplete else ModelStatus.INCOMPATIBLE

    def _status_for(
        self,
        model: _Model,
        rule: _FeatureRule,
        *,
        tools: bool,
        attachment_types: frozenset[str],
    ) -> ModelStatus:
        """Classify one parsed model; an explicit mismatch beats unknown metadata."""
        if rule.payg_only and self._plan != PLAN_PAYG:
            return ModelStatus.INCOMPATIBLE

        unknown = False

        if model.model_type is not None and model.model_type not in rule.types:
            return ModelStatus.INCOMPATIBLE
        if model.model_type is None:
            unknown = True
        # OpenCode: "Free-tier chat models require OpenCode; use paid models or
        # Go from other clients" (https://opencode.ai/docs/console/models). Go
        # lists its free chat models as Go models, so they stay on Go.
        if model.model_type == "chat" and self._plan == PLAN_PAYG and model.free:
            return ModelStatus.INCOMPATIBLE

        declared = [
            protocol for protocol in rule.protocols if protocol in model.protocols
        ]
        if (
            declared
            and rule.base_urls is not None
            and not any(
                model.base_urls.get(protocol) in rule.base_urls for protocol in declared
            )
        ):
            if any(protocol not in model.base_urls for protocol in declared):
                # A route without a base URL may still be one this integration
                # can call.
                unknown = True
            else:
                return ModelStatus.INCOMPATIBLE

        if not declared:
            if (
                any(
                    protocol in model.malformed_protocols for protocol in rule.protocols
                )
                or not model.protocols
            ):
                # The feature's key is present but its route entry is not an
                # object, or the API field itself is unusable. Neither verifies
                # the route; both leave the model incomplete rather than
                # incompatible.
                unknown = True
            else:
                return ModelStatus.INCOMPATIBLE

        if model.inputs is None:
            unknown = True
        elif rule.required_input not in {
            normalize_mime_type(item) for item in model.inputs
        }:
            return ModelStatus.INCOMPATIBLE

        if model.outputs is None:
            unknown = True
        elif not _output_matches(model.outputs, rule.output):
            return ModelStatus.INCOMPATIBLE

        if (
            attachment_types
            and model.inputs is not None
            and not attachment_types
            <= {normalize_mime_type(item) for item in model.inputs}
        ):
            return ModelStatus.INCOMPATIBLE

        if tools:
            if model.tools is None:
                unknown = True
            elif model.tools is not True:
                return ModelStatus.INCOMPATIBLE

        return ModelStatus.INCOMPLETE if unknown else ModelStatus.ELIGIBLE

    @staticmethod
    def _record(model: _Model, rule: _FeatureRule) -> ModelRecord:
        """Build the entity-facing record for a model already known to be eligible."""
        # Console translates text requests across API families and accepts the
        # OpenAI Decisions format for System One models, so the record names the
        # feature's canonical protocol rather than the model's declared one.
        return ModelRecord(
            id=model.id,
            name=model.name,
            protocol=rule.protocols[0],
            attachment_mime_types=declared_attachment_types(model.inputs or ()),
            base_url=_route_base_url(model, rule),
            status=model.status,
            efforts=model.efforts,
            temperature=model.temperature,
        )


def _route_base_url(model: _Model, rule: _FeatureRule) -> str | None:
    """Return the base URL of the first declared route the rule accepts."""
    for protocol in rule.protocols:
        if protocol not in model.protocols:
            continue
        base_url = model.base_urls.get(protocol)
        if rule.base_urls is None or base_url in rule.base_urls:
            return base_url
    return None


def _feature_rule(feature: str) -> _FeatureRule:
    rule = _FEATURES.get(feature)
    if rule is None:
        raise ValueError(f"unknown feature: {feature}")
    return rule
