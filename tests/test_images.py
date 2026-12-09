from __future__ import annotations

import base64
from collections.abc import Mapping
from pathlib import Path
from struct import pack
from typing import Any

import pytest
from homeassistant.components import ai_task
from homeassistant.components.conversation import Attachment
from homeassistant.exceptions import HomeAssistantError

from custom_components.opencode_api.catalog import ModelRecord
from custom_components.opencode_api.images import async_generate_image

# Declared types and routes as OpenCode's live model list gives them.
MODEL = ModelRecord(
    id="gpt-image-2.5-sunburst",
    name="GPT Image 2.5 Sunburst",
    protocol="images",
    attachment_mime_types=frozenset({"image/jpeg", "image/png", "image/webp"}),
    base_url="https://opencode.ai/inference/openai/v1",
)
GROK = ModelRecord(
    id="grok-imagine-image-2.0",
    name="Grok Imagine Image 2.0",
    protocol="images",
    attachment_mime_types=frozenset({"image/jpeg", "image/png", "image/webp"}),
    base_url="https://opencode.ai/inference/xai/v1",
)
NANO = ModelRecord(
    id="gemini-nano-banana-2.1",
    name="Nano Banana 2.1",
    protocol="images",
    attachment_mime_types=frozenset(
        {
            "image/png",
            "image/jpeg",
            "image/webp",
            "image/heic",
            "image/heif",
            "video/mp4",
            "video/mpeg",
            "video/mov",
            "video/avi",
            "video/x-flv",
            "video/mpg",
            "video/webm",
            "video/wmv",
            "video/3gpp",
            "application/pdf",
        }
    ),
    base_url="https://opencode.ai/inference/google/v1beta",
)
NANO_PATH = "google/v1beta/models/gemini-nano-banana-2.1:generateContent"
PROMPT = "A mountain at sunrise"
CONVERSATION_ID = "01JTESTCONVERSATION0000000"


def task(**kwargs: Any) -> ai_task.GenImageTask:
    return ai_task.GenImageTask(name="image", instructions=PROMPT, **kwargs)


def png(width: int, height: int) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + b"\x00\x00\x00\x0dIHDR"
        + pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        + b"\x00\x00\x00\x00"
    )


def image_response(raw: bytes, **extra: Any) -> dict[str, Any]:
    return {
        "data": [
            {
                "b64_json": base64.b64encode(raw).decode("ascii"),
                **extra,
            }
        ]
    }


class FakeClient:
    """Records calls and returns a fixed response, without any network."""

    def __init__(self, response: Any = None, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, Mapping[str, Any], str | None]] = []
        self.response = response
        self.error = error

    async def async_request(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        session_id: str | None = None,
    ) -> Any:
        self.calls.append((path, payload, session_id))
        if self.error is not None:
            raise self.error
        return self.response


async def test_request_uses_images_path_and_documented_payload() -> None:
    client = FakeClient(image_response(png(1, 1)))

    await async_generate_image(client, MODEL, task(), conversation_id=CONVERSATION_ID)

    assert client.calls == [("images", {"model": MODEL.id, "prompt": PROMPT}, None)]


async def test_decodes_inline_png_into_ha_result() -> None:
    raw = png(3, 5)
    client = FakeClient(
        image_response(raw, revised_prompt="A bright mountain at sunrise")
    )

    result = await async_generate_image(
        client, MODEL, task(), conversation_id=CONVERSATION_ID
    )

    assert result.image_data == raw
    assert result.mime_type == "image/png"
    assert (result.width, result.height) == (3, 5)
    assert result.model == MODEL.id
    assert result.revised_prompt == "A bright mountain at sunrise"
    assert result.conversation_id == CONVERSATION_ID


async def test_reference_images_are_rejected_before_a_request() -> None:
    client = FakeClient(image_response(png(1, 1)))

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, MODEL, task(attachments=[object()]), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == "image_references_unsupported"
    assert client.calls == []


@pytest.mark.parametrize(
    "response",
    [None, {}, {"data": []}, {"data": "not a list"}, {"data": [None]}],
)
async def test_missing_image_is_rejected(response: Any) -> None:
    client = FakeClient(response)

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, MODEL, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == (
        "invalid_response" if response is None else "invalid_image"
    )


async def test_url_only_image_is_rejected_without_fetching() -> None:
    client = FakeClient({"data": [{"url": "https://example.test/image.png"}]})

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, MODEL, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == "invalid_image"
    assert len(client.calls) == 1


async def test_invalid_base64_is_rejected() -> None:
    client = FakeClient({"data": [{"b64_json": "not base64!!"}]})

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, MODEL, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == "invalid_image"


async def test_unrecognized_bytes_are_not_labeled_png() -> None:
    client = FakeClient(image_response(b"<svg>image</svg>"))

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, MODEL, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == "invalid_image"


async def test_jpeg_signature_sets_mime_type() -> None:
    raw = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 24
    client = FakeClient(image_response(raw))

    result = await async_generate_image(
        client, MODEL, task(), conversation_id=CONVERSATION_ID
    )

    assert result.mime_type == "image/jpeg"
    assert (result.width, result.height) == (None, None)


async def test_transport_errors_propagate_unchanged() -> None:
    failure = RuntimeError("connection lost")
    client = FakeClient(error=failure)

    with pytest.raises(RuntimeError) as excinfo:
        await async_generate_image(
            client, MODEL, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value is failure
    assert len(client.calls) == 1


def references(tmp_path: Path, count: int) -> list[Attachment]:
    paths = []
    for index in range(count):
        path = tmp_path / f"reference_{index}.png"
        path.write_bytes(png(1, 1))
        paths.append(
            Attachment(
                media_content_id=f"media-source://media/{path.name}",
                mime_type="image/png",
                path=path,
            )
        )
    return paths


async def test_grok_generation_asks_for_inline_data() -> None:
    client = FakeClient(image_response(png(1, 1)))

    await async_generate_image(client, GROK, task(), conversation_id=CONVERSATION_ID)

    assert client.calls == [
        (
            "xai/v1/images/generations",
            {"model": GROK.id, "prompt": PROMPT, "response_format": "b64_json"},
            None,
        )
    ]


async def test_grok_references_go_to_edits_as_data_urls(tmp_path: Path) -> None:
    path = tmp_path / "porch.jpg"
    path.write_bytes(b"jpeg")
    client = FakeClient(image_response(png(1, 1)))

    await async_generate_image(
        client,
        GROK,
        # Home Assistant may say image/jpg; the model declares image/jpeg.
        task(
            attachments=[
                Attachment(
                    media_content_id="media-source://media/porch.jpg",
                    mime_type="image/jpg",
                    path=path,
                )
            ]
        ),
        conversation_id=CONVERSATION_ID,
    )

    assert client.calls == [
        (
            "xai/v1/images/edits",
            {
                "model": GROK.id,
                "prompt": PROMPT,
                "response_format": "b64_json",
                "images": [{"url": "data:image/jpeg;base64,anBlZw=="}],
            },
            None,
        )
    ]


async def test_grok_refuses_more_references_than_the_attachment_limit(
    tmp_path: Path,
) -> None:
    client = FakeClient(image_response(png(1, 1)))

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client,
            GROK,
            task(attachments=references(tmp_path, 5)),
            conversation_id=CONVERSATION_ID,
        )

    assert excinfo.value.translation_key == "too_many_attachments"
    assert client.calls == []


@pytest.mark.parametrize(
    ("declared", "expected"),
    [("image/jpeg", "image/jpeg"), ("text/html", "image/png"), (None, "image/png")],
)
async def test_response_mime_type_is_preferred_when_it_names_an_image(
    declared: str | None, expected: str
) -> None:
    client = FakeClient(image_response(png(1, 1), mime_type=declared))

    result = await async_generate_image(
        client, GROK, task(), conversation_id=CONVERSATION_ID
    )

    assert result.mime_type == expected


def inline_part(raw: bytes, mime_type: str, **extra: Any) -> dict[str, Any]:
    return {
        "inlineData": {
            "mimeType": mime_type,
            "data": base64.b64encode(raw).decode("ascii"),
        },
        **extra,
    }


def candidate(*parts: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "candidates": [{"content": {"role": "model", "parts": list(parts)}, **extra}]
    }


async def test_nano_banana_asks_generate_content_for_text_and_image() -> None:
    client = FakeClient(candidate(inline_part(png(1, 1), "image/png")))

    await async_generate_image(client, NANO, task(), conversation_id=CONVERSATION_ID)

    assert client.calls == [
        (
            NANO_PATH,
            {
                "contents": [{"role": "user", "parts": [{"text": PROMPT}]}],
                "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
            },
            None,
        )
    ]


async def test_nano_banana_references_go_inline_after_the_prompt(
    tmp_path: Path,
) -> None:
    path = tmp_path / "porch.jpg"
    path.write_bytes(b"jpeg")
    client = FakeClient(candidate(inline_part(png(1, 1), "image/png")))

    await async_generate_image(
        client,
        NANO,
        task(
            attachments=[
                Attachment(
                    media_content_id="media-source://media/porch.jpg",
                    mime_type="image/jpg",
                    path=path,
                )
            ]
        ),
        conversation_id=CONVERSATION_ID,
    )

    assert client.calls[0][1]["contents"] == [
        {
            "role": "user",
            "parts": [
                {"text": PROMPT},
                {"inlineData": {"mimeType": "image/jpeg", "data": "anBlZw=="}},
            ],
        }
    ]


async def test_nano_banana_returns_the_final_image_and_ignores_text() -> None:
    final = b"\xff\xd8\xff\xe0\x00\x10JFIF" + b"\x00" * 24
    client = FakeClient(
        candidate(
            {"text": "Here is your mountain."},
            inline_part(png(2, 2), "image/png", thought=True),
            inline_part(final, "image/jpeg"),
            finishReason="STOP",
        )
    )

    result = await async_generate_image(
        client, NANO, task(), conversation_id=CONVERSATION_ID
    )

    assert result.image_data == final
    assert result.mime_type == "image/jpeg"
    assert result.model == NANO.id
    assert result.revised_prompt is None


@pytest.mark.parametrize(
    "response",
    [
        {"promptFeedback": {"blockReason": "SAFETY"}},
        {"candidates": [], "promptFeedback": {}},
    ],
)
async def test_nano_banana_blocked_prompt_is_reported(response: Any) -> None:
    client = FakeClient(response)

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, NANO, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == "image_prompt_blocked"


@pytest.mark.parametrize(
    "response",
    [
        candidate({"text": "I can only describe that."}, finishReason="STOP"),
        {"candidates": [{"finishReason": "NO_IMAGE"}]},
        candidate(inline_part(png(1, 1), "image/png"), finishReason="IMAGE_SAFETY"),
    ],
)
async def test_nano_banana_reply_without_an_image_is_reported(response: Any) -> None:
    client = FakeClient(response)

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client, NANO, task(), conversation_id=CONVERSATION_ID
        )

    assert excinfo.value.translation_key == "image_not_generated"


async def test_nano_banana_refuses_more_references_than_the_attachment_limit(
    tmp_path: Path,
) -> None:
    client = FakeClient(candidate(inline_part(png(1, 1), "image/png")))

    with pytest.raises(HomeAssistantError) as excinfo:
        await async_generate_image(
            client,
            NANO,
            task(attachments=references(tmp_path, 5)),
            conversation_id=CONVERSATION_ID,
        )

    assert excinfo.value.translation_key == "too_many_attachments"
    assert client.calls == []
