"""Image generation through the documented Console PAYG Images endpoint.

OpenCode serves image models on ``/inference/openai/v1/images/generations``
with an OpenAI Images body. Only inline base64 image data is accepted; a URL
returned by the provider is never fetched. Provider output is parsed into
Home Assistant's ``GenImageTaskResult`` at the boundary.
"""

from __future__ import annotations

import base64
import binascii
from collections.abc import Mapping
from typing import Any, Protocol

from homeassistant.components import ai_task
from homeassistant.exceptions import HomeAssistantError

from .const import DOMAIN
from .media import MAX_IMAGE_BYTES

# Bare path alias resolved by the client to openai/v1/images/generations.
IMAGES_PATH = "images"

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class ImagesClient(Protocol):
    """The slice of the transport client this adapter needs."""

    async def async_request(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        session_id: str | None = None,
    ) -> Any:
        """POST a JSON payload to a bare API path."""


def _build_payload(model_id: str, task: ai_task.GenImageTask) -> dict[str, Any]:
    """Build the documented OpenAI Images generation body."""
    if task.attachments:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="image_references_unsupported"
        )
    return {"model": model_id, "prompt": task.instructions}


def _first_image(response: Any) -> Mapping[str, Any]:
    """Return the first generated image from a provider response."""
    if not isinstance(response, Mapping):
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_response"
        )
    images = response.get("data")
    if not isinstance(images, list) or not images or not isinstance(images[0], Mapping):
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_image"
        )
    return images[0]


def _decode_image(image: Mapping[str, Any]) -> bytes:
    """Decode inline base64 image data without fetching any URL."""
    encoded = image.get("b64_json")
    if not isinstance(encoded, str) or not encoded:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_image"
        )
    if len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_image"
        )
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as err:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_image"
        ) from err
    if not raw:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_image"
        )
    if len(raw) > MAX_IMAGE_BYTES:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_image"
        )
    return raw


def _mime_type(raw: bytes) -> str:
    """Identify the image format from its signature."""
    if raw.startswith(_PNG_SIGNATURE):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    raise HomeAssistantError(translation_domain=DOMAIN, translation_key="invalid_image")


def _png_dimensions(raw: bytes) -> tuple[int | None, int | None]:
    """Read width and height from a PNG header, when present."""
    if not raw.startswith(_PNG_SIGNATURE) or len(raw) < 24:
        return None, None
    return (
        int.from_bytes(raw[16:20], "big"),
        int.from_bytes(raw[20:24], "big"),
    )


async def async_generate_image(
    client: ImagesClient,
    model_id: str,
    task: ai_task.GenImageTask,
    *,
    conversation_id: str,
) -> ai_task.GenImageTaskResult:
    """Generate one image and return it as a Home Assistant AI task result.

    Transport errors from ``client`` propagate unchanged so the entity can map
    them to Home Assistant errors. Provider output is validated here.
    """
    payload = _build_payload(model_id, task)
    response = await client.async_request(IMAGES_PATH, payload)

    image = _first_image(response)
    raw = _decode_image(image)
    width, height = _png_dimensions(raw)
    revised_prompt = image.get("revised_prompt")
    return ai_task.GenImageTaskResult(
        image_data=raw,
        conversation_id=conversation_id,
        mime_type=_mime_type(raw),
        width=width,
        height=height,
        model=model_id,
        revised_prompt=revised_prompt if isinstance(revised_prompt, str) else None,
    )
