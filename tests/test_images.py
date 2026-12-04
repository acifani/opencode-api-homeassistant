"""Behavior tests for the Console image generation adapter."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from struct import pack
from typing import Any

import pytest
from homeassistant.components import ai_task
from homeassistant.exceptions import HomeAssistantError

from custom_components.opencode_api.images import async_generate_image

MODEL = "gpt-image-2.5-sunburst"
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

    assert client.calls == [("images", {"model": MODEL, "prompt": PROMPT}, None)]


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
    assert result.model == MODEL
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
