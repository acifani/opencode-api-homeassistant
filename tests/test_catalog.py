import json
from pathlib import Path
from typing import Any, cast

import pytest

from custom_components.opencode_api.catalog import Catalog, ModelRecord, ModelStatus
from custom_components.opencode_api.const import PLAN_GO, PLAN_PAYG, Plan


def model(
    model_id: str,
    *,
    name: str | None = None,
    model_type: str = "chat",
    protocols: tuple[str, ...] = ("chat-completions",),
    inputs: tuple[str, ...] = ("text",),
    outputs: tuple[str, ...] = ("text",),
    tools: bool | None = True,
    input_price: float | None = 2,
    output_price: float | None = 10,
    base_url: str = "https://opencode.ai/inference/openai/v1",
) -> dict[str, Any]:
    capabilities: dict[str, Any] = {}
    if tools is not None:
        capabilities["tools"] = {"supported": tools}
    return {
        "id": model_id,
        "object": "model",
        "name": name or model_id,
        "type": model_type,
        "modalities": {"input": list(inputs), "output": list(outputs)},
        "capabilities": capabilities,
        "cost": {
            "text": {
                "input": {} if input_price is None else {"price": input_price},
                "output": {} if output_price is None else {"price": output_price},
            }
        },
        "api": {protocol: {"base_url": base_url} for protocol in protocols},
    }


def catalog(*models: Any, plan: Plan = PLAN_PAYG) -> Catalog:
    return Catalog.from_response({"object": "list", "data": list(models)}, plan=plan)


def ids(models: tuple[ModelRecord, ...]) -> tuple[str, ...]:
    return tuple(item.id for item in models)


def test_from_response_returns_ids_and_display_names() -> None:
    subject = catalog(
        model("claude-sonnet-5-5", name="Claude Sonnet 5.5"),
        model("gpt-6.1-sol", name="GPT 6.1 Sol"),
    )

    result = subject.models_for("conversation")

    assert [(item.id, item.name) for item in result] == [
        ("claude-sonnet-5-5", "Claude Sonnet 5.5"),
        ("gpt-6.1-sol", "GPT 6.1 Sol"),
    ]


def test_model_name_falls_back_to_id() -> None:
    subject = catalog(model("unnamed"))

    assert subject.models_for("conversation")[0].name == "unnamed"


@pytest.mark.parametrize("plan", [PLAN_GO, PLAN_PAYG])
def test_text_uses_gateway_translation_without_bypassing_capabilities(
    plan: Plan,
) -> None:
    subject = catalog(
        model("native", protocols=("chat-completions",)),
        model("responses", protocols=("responses",)),
        model("anthropic", protocols=("messages",), tools=False),
        model("gemini", protocols=("generate-content",)),
        model("unsupported", protocols=("unknown",)),
        plan=plan,
    )

    assert ids(subject.models_for("conversation", tools=True)) == (
        "native",
        "responses",
        "gemini",
    )
    assert [
        (record.id, record.protocol)
        for record in subject.models_for("text_task", tools=True)
    ] == [
        ("native", "chat-completions"),
        ("responses", "chat-completions"),
        ("gemini", "chat-completions"),
    ]
    assert ids(subject.models_for("conversation")) == (
        "native",
        "responses",
        "anthropic",
        "gemini",
    )


def test_conversation_requires_declared_text_input_and_output() -> None:
    subject = catalog(
        model("text-both", inputs=("text",), outputs=("text",)),
        model("no-input", inputs=(), outputs=("text",)),
        model("no-output", inputs=("text",), outputs=("embedding",)),
    )

    assert ids(subject.models_for("conversation")) == ("text-both",)


def test_tools_requires_explicit_support() -> None:
    subject = catalog(
        model("tools-true", tools=True),
        model("tools-false", tools=False),
        model("tools-unknown", tools=None),
    )

    assert ids(subject.models_for("conversation", tools=True)) == ("tools-true",)
    assert ids(subject.models_for("conversation")) == (
        "tools-true",
        "tools-false",
        "tools-unknown",
    )


def test_attachment_types_must_all_be_declared() -> None:
    subject = catalog(
        model("text-only", inputs=("text",)),
        model("image-ready", inputs=("text", "image/jpeg")),
        model("pdf-ready", inputs=("text", "image/jpeg", "application/pdf")),
    )

    assert ids(
        subject.models_for("text_task", attachment_types=frozenset({"image/jpeg"}))
    ) == ("image-ready", "pdf-ready")
    assert ids(
        subject.models_for(
            "text_task", attachment_types=frozenset({"image/jpeg", "application/pdf"})
        )
    ) == ("pdf-ready",)
    assert ids(subject.models_for("text_task")) == (
        "text-only",
        "image-ready",
        "pdf-ready",
    )


def test_attachment_types_match_declared_aliases() -> None:
    subject = catalog(
        model("spelled-short", inputs=("text", "video/mov", "audio/mp3")),
        model("spelled-iana", inputs=("text", "video/quicktime", "audio/mpeg")),
    )
    from_home_assistant = frozenset({"video/quicktime", "audio/mpeg"})

    assert ids(
        subject.models_for("text_task", attachment_types=from_home_assistant)
    ) == ("spelled-short", "spelled-iana")


def test_feature_requires_its_model_type() -> None:
    subject = catalog(
        model("chat", model_type="chat"),
        model(
            "decision",
            model_type="decision",
            protocols=("systemone",),
            outputs=("decision",),
        ),
        model(
            "image", model_type="image", protocols=("images",), outputs=("image/png",)
        ),
        model("embedding", model_type="embedding", outputs=("embedding",)),
    )

    assert ids(subject.models_for("conversation")) == ("chat",)
    assert ids(subject.models_for("decision")) == ("decision",)
    assert ids(subject.models_for("image_task")) == ("image",)


def test_decision_requires_decision_protocol_and_output() -> None:
    subject = catalog(
        model(
            "systemone",
            model_type="decision",
            protocols=("systemone",),
            outputs=("decision",),
        ),
        model(
            "openai-decisions",
            model_type="decision",
            protocols=("decisions",),
            outputs=("decision",),
        ),
        model(
            "wrong-protocol",
            model_type="decision",
            protocols=("chat-completions",),
            outputs=("decision",),
        ),
        model(
            "wrong-output",
            model_type="decision",
            protocols=("systemone",),
            outputs=("text",),
        ),
    )

    assert [
        (record.id, record.protocol) for record in subject.models_for("decision")
    ] == [("systemone", "decisions"), ("openai-decisions", "decisions")]


def test_record_lists_every_declared_attachment_type() -> None:
    subject = catalog(
        model(
            "mixed", inputs=("text", "image/png", "image/tiff", "audio", "audio/mp3")
        ),
    )

    [mixed] = subject.models_for("text_task")
    assert mixed.attachment_mime_types == {"image/png", "image/tiff", "audio/mp3"}


def test_image_task_requires_image_protocol_and_output() -> None:
    subject = catalog(
        model(
            "images", model_type="image", protocols=("images",), outputs=("image/png",)
        ),
        model(
            "no-image-output",
            model_type="image",
            protocols=("images",),
            outputs=("text",),
        ),
        model(
            "wrong-protocol",
            model_type="image",
            protocols=("generate-content",),
            outputs=("image/png",),
        ),
    )

    assert ids(subject.models_for("image_task")) == ("images",)


def test_image_task_offers_only_payg_openai_xai_and_google_images_routes() -> None:
    images = [
        model(
            name,
            model_type="image",
            protocols=("images",),
            outputs=("image/png",),
            base_url=base_url,
        )
        for name, base_url in [
            ("openai", "https://opencode.ai/inference/openai/v1"),
            ("gemini", "https://opencode.ai/inference/google/v1beta"),
            ("grok", "https://opencode.ai/inference/xai/v1"),
            ("external", "https://example.test/inference/openai/v1"),
        ]
    ]

    assert ids(catalog(*images, plan=PLAN_PAYG).models_for("image_task")) == (
        "openai",
        "gemini",
        "grok",
    )
    assert catalog(*images, plan=PLAN_GO).models_for("image_task") == ()


def test_payg_non_chat_free_decision_remains_eligible() -> None:
    subject = catalog(
        model("free-chat", input_price=0, output_price=0),
        model(
            "jev-1.13-free",
            model_type="decision",
            protocols=("systemone",),
            outputs=("decision",),
            input_price=0,
            output_price=0,
        ),
    )

    assert subject.models_for("conversation") == ()
    assert ids(subject.models_for("decision")) == ("jev-1.13-free",)


def test_payg_free_tier_is_excluded() -> None:
    subject = catalog(
        model("paid", input_price=2, output_price=10),
        model("free", input_price=0, output_price=0),
        model("partially-free", input_price=0.042, output_price=0),
        model("missing-price", input_price=None, output_price=None),
    )

    assert ids(subject.models_for("conversation")) == (
        "paid",
        "partially-free",
        "missing-price",
    )


def test_free_tier_filter_is_plan_specific() -> None:
    free = model("beam-contributor", model_type="chat", input_price=0, output_price=0)

    assert ids(catalog(free).models_for("conversation")) == ()
    assert ids(catalog(free, plan=PLAN_GO).models_for("conversation")) == (
        "beam-contributor",
    )


def test_unknown_feature_is_rejected() -> None:
    with pytest.raises(ValueError):
        catalog(model("chat")).models_for("embedding")


def test_invalid_payload_is_rejected() -> None:
    with pytest.raises(ValueError):
        Catalog.from_response({"data": "not-a-list"})
    with pytest.raises(ValueError):
        Catalog.from_response([])


def test_unknown_plan_is_rejected() -> None:
    with pytest.raises(ValueError):
        catalog(model("chat"), plan=cast(Plan, "byok"))


def test_malformed_model_entries_are_skipped() -> None:
    subject = catalog(
        {"type": "chat"},
        model("valid"),
        None,
    )

    assert ids(subject.models_for("conversation")) == ("valid",)


def test_missing_optional_metadata_does_not_block_plain_chat() -> None:
    subject = catalog(model("plain", tools=None))

    assert subject.model_status("plain", "conversation") is ModelStatus.ELIGIBLE
    assert subject.has_incomplete_models_for("conversation") is False
    assert ids(subject.models_for("conversation")) == ("plain",)


def test_mixed_catalog_triages_all_four_statuses() -> None:
    subject = catalog(
        model("ready", tools=True),
        {"id": "basic", "name": "basic", "object": "model", "owned_by": "opencode"},
        model("no-tools", tools=False),
    )
    assert (
        subject.model_status("ready", "conversation", tools=True)
        is ModelStatus.ELIGIBLE
    )
    assert subject.model_status("basic", "conversation") is ModelStatus.INCOMPLETE
    assert (
        subject.model_status("no-tools", "conversation", tools=True)
        is ModelStatus.INCOMPATIBLE
    )
    assert (
        subject.model_status("missing", "conversation", tools=True)
        is ModelStatus.ABSENT
    )
    assert subject.has_incomplete_models_for("conversation", tools=True) is True
    assert ids(subject.models_for("conversation", tools=True)) == ("ready",)


def test_list_and_lookup_agree_when_provider_repeats_an_id() -> None:
    subject = catalog(
        model("repeated", tools=True),
        model("repeated", tools=False),
        {"id": "repeated"},
    )

    [eligible] = subject.models_for("conversation", tools=True)
    assert subject.model_for("repeated", "conversation", tools=True) == eligible
    assert (
        subject.model_status("repeated", "conversation", tools=True)
        is ModelStatus.ELIGIBLE
    )
    assert not subject.has_incomplete_models_for("conversation", tools=True)


def test_repeated_id_is_listed_once_when_a_later_row_is_eligible() -> None:
    subject = catalog(
        model("repeated", name="Ineligible", tools=False),
        model("repeated", name="Eligible", tools=True),
    )

    [record] = subject.models_for("conversation", tools=True)
    assert record.name == "Eligible"
    assert subject.model_for("repeated", "conversation", tools=True) == record


def test_repeated_id_is_listed_once_when_every_row_is_eligible() -> None:
    subject = catalog(
        model("repeated", name="First"),
        model("other"),
        model("repeated", name="Second"),
    )

    records = subject.models_for("conversation")
    assert ids(records) == ("repeated", "other")
    assert records[0].name == "First"
    assert subject.model_for("repeated", "conversation") == records[0]


def test_unreadable_route_metadata_does_not_verify_a_model() -> None:
    subject = catalog(
        model("unreadable") | {"api": {"chat-completions": None}},
        model("other-route", protocols=("embeddings",)),
    )

    assert subject.model_status("unreadable", "conversation") is ModelStatus.INCOMPLETE
    assert (
        subject.model_status("other-route", "conversation") is ModelStatus.INCOMPATIBLE
    )
    assert subject.models_for("conversation") == ()


def test_explicit_mismatch_takes_precedence_over_unknown() -> None:
    subject = catalog(model("text-only", inputs=("text",), tools=None))
    images = frozenset({"image/png"})

    assert (
        subject.model_status(
            "text-only", "conversation", tools=True, attachment_types=images
        )
        is ModelStatus.INCOMPATIBLE
    )
    assert (
        subject.has_incomplete_models_for(
            "conversation", tools=True, attachment_types=images
        )
        is False
    )


def test_unknown_and_false_capabilities_are_distinguished() -> None:
    subject = catalog(
        model("unknown", tools=None),
        model("false", tools=False),
    )

    assert (
        subject.model_status("unknown", "conversation", tools=True)
        is ModelStatus.INCOMPLETE
    )
    assert (
        subject.model_status("false", "conversation", tools=True)
        is ModelStatus.INCOMPATIBLE
    )
    assert subject.has_incomplete_models_for("conversation", tools=True) is True
    assert subject.models_for("conversation", tools=True) == ()


def test_attachment_capability_comes_from_documented_modalities() -> None:
    subject = catalog(
        model("image-ready", inputs=("text", "image/jpeg"), tools=None),
        model("text-only", inputs=("text",), tools=None),
    )
    jpeg = frozenset({"image/jpeg"})

    assert (
        subject.model_status("image-ready", "conversation", attachment_types=jpeg)
        is ModelStatus.ELIGIBLE
    )
    assert (
        subject.model_status("text-only", "conversation", attachment_types=jpeg)
        is ModelStatus.INCOMPATIBLE
    )
    assert ids(subject.models_for("conversation", attachment_types=jpeg)) == (
        "image-ready",
    )


def test_incompleteness_is_scoped_to_the_feature() -> None:
    subject = catalog(
        model(
            "decision-basic",
            model_type="decision",
            protocols=("systemone",),
            outputs=("decision",),
            tools=None,
        ),
    )

    assert (
        subject.model_status("decision-basic", "conversation", tools=True)
        is ModelStatus.INCOMPATIBLE
    )
    assert subject.has_incomplete_models_for("conversation", tools=True) is False
    assert (
        subject.model_status("decision-basic", "decision", tools=True)
        is ModelStatus.INCOMPLETE
    )
    assert subject.has_incomplete_models_for("decision", tools=True) is True


def test_empty_catalog_is_healthy() -> None:
    subject = catalog()

    assert subject.models_for("conversation") == ()
    assert subject.has_incomplete_models_for("conversation") is False
    assert subject.has_incomplete_models_for("conversation", tools=True) is False
    assert subject.model_status("missing", "conversation") is ModelStatus.ABSENT


def test_catalog_without_unknown_capabilities_is_healthy() -> None:
    subject = catalog(
        model("ready", tools=True),
        model("no-tools", tools=False),
    )

    assert subject.has_incomplete_models_for("conversation", tools=True) is False


# Rows copied unchanged from OpenCode's live model lists for each plan.
_ROWS: dict[str, list[dict[str, Any]]] = json.loads(
    (Path(__file__).parent / "fixtures" / "model_rows.json").read_text()
)


def listed(plan: Plan) -> Catalog:
    return catalog(*_ROWS[plan], plan=plan)


def test_listed_image_task_offers_the_openai_xai_and_google_images_routes() -> None:
    subject = listed(PLAN_PAYG)

    assert [
        (record.id, record.base_url) for record in subject.models_for("image_task")
    ] == [
        ("gpt-image-2.5-sunburst", "https://opencode.ai/inference/openai/v1"),
        ("grok-imagine-image-2.0", "https://opencode.ai/inference/xai/v1"),
        ("gemini-nano-banana-2.1", "https://opencode.ai/inference/google/v1beta"),
    ]


@pytest.mark.parametrize(
    ("plan", "base_url"),
    [
        (PLAN_PAYG, "https://opencode.ai/inference/systemone/v1"),
        (PLAN_GO, "https://opencode.ai/inference/go/systemone/v1"),
    ],
)
def test_listed_decision_record_keeps_the_declared_route(
    plan: Plan, base_url: str
) -> None:
    record = listed(plan).model_for("gemini-decision-1", "decision")

    assert record is not None
    assert record.protocol == "decisions"
    assert record.base_url == base_url
    assert {"image/png", "audio/mp3", "audio/mpeg", "video/mov", "application/pdf"} <= (
        record.attachment_mime_types
    )
    assert "text" not in record.attachment_mime_types


def test_listed_decision_attachments_follow_each_models_declared_types() -> None:
    subject = listed(PLAN_GO)
    audio = frozenset({"audio/wav"})
    quicktime = frozenset({"video/quicktime"})

    assert (
        subject.model_status("gemini-decision-1", "decision", attachment_types=audio)
        is ModelStatus.ELIGIBLE
    )
    assert (
        subject.model_status(
            "gemini-decision-1", "decision", attachment_types=quicktime
        )
        is ModelStatus.ELIGIBLE
    )
    assert (
        subject.model_status("gpt-6-luna-decision", "decision", attachment_types=audio)
        is ModelStatus.INCOMPATIBLE
    )
    assert (
        subject.model_status(
            "jev-1.14", "decision", attachment_types=frozenset({"image/webp"})
        )
        is ModelStatus.INCOMPATIBLE
    )


def test_image_route_without_a_base_url_is_incomplete() -> None:
    row = model(
        "unrouted", model_type="image", protocols=("images",), outputs=("image/png",)
    )
    del row["api"]["images"]["base_url"]
    subject = catalog(row)

    assert subject.model_status("unrouted", "image_task") is ModelStatus.INCOMPLETE
    assert subject.has_incomplete_models_for("image_task") is True


def test_routes_are_only_checked_for_features_that_restrict_them() -> None:
    subject = catalog(
        model("elsewhere", base_url="https://example.test/inference/openai/v1"),
    )

    [record] = subject.models_for("conversation")
    assert record.base_url == "https://example.test/inference/openai/v1"


def test_listed_efforts_keep_the_providers_levels_and_order() -> None:
    subject = listed(PLAN_PAYG)
    rows = {row["id"]: row for row in _ROWS[PLAN_PAYG]}

    for record in subject.models_for("conversation"):
        declared = rows[record.id]["capabilities"]["reasoning"].get("effort", [])
        assert record.efforts == tuple(declared)


@pytest.mark.parametrize("reasoning", [None, {}, {"effort": "high"}, {"effort": [1]}])
def test_unusable_effort_metadata_offers_no_levels(reasoning: Any) -> None:
    row = model("chat")
    row["capabilities"]["reasoning"] = reasoning

    [record] = catalog(row).models_for("conversation")
    assert record.efforts == ()


@pytest.mark.parametrize(
    ("declared", "expected"), [(True, True), (False, False), (None, False)]
)
def test_temperature_needs_explicit_support(declared: Any, expected: bool) -> None:
    row = model("chat")
    row["capabilities"]["temperature"] = declared

    [record] = catalog(row).models_for("conversation")
    assert record.temperature is expected


def test_stt_offers_payg_transcription_models_including_audio_only_ones() -> None:
    rows = [row for row in _ROWS["payg"] if row["type"] == "transcription"]

    assert ids(catalog(*rows).models_for("stt")) == (
        "gpt-transcribe",
        "grok-voice-transcribe-2.0",
    )
    assert not catalog(*rows, plan=PLAN_GO).models_for("stt")
