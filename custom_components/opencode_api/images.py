"""Image generation through the documented Console PAYG image routes.

OpenCode serves GPT Image on ``/inference/openai/v1/images/generations``,
Grok Imagine on xAI's native Images API under ``/inference/xai/v1``, and
Nano Banana on Google's native generateContent API under
``/inference/google/v1beta`` (https://opencode.ai/docs/console/models). The
first two answer with an OpenAI Images style ``data`` list; Google's format
lives in ``images_google``. Only inline base64 image data is accepted; a URL
returned by the provider is never fetched. Provider output is parsed into
Home Assistant's ``GenImageTaskResult`` at the boundary.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from homeassistant.components import ai_task
from homeassistant.components.conversation import Attachment
from homeassistant.exceptions import HomeAssistantError

from . import images_google
from .catalog import ModelRecord
from .const import DOMAIN
from .media import (
    IMAGE_MIME_TYPES,
    AttachmentReader,
    InlineAttachment,
    image_types,
    normalize_mime_type,
)

MAX_IMAGE_BYTES = 20 * 1024 * 1024

# Bare path alias resolved by the client to openai/v1/images/generations.
IMAGES_PATH = "images"
XAI_GENERATIONS_PATH = "xai/v1/images/generations"
XAI_EDITS_PATH = "xai/v1/images/edits"

_XAI_BASE_URL = "https://opencode.ai/inference/xai/v1"
_GOOGLE_BASE_URL = "https://opencode.ai/inference/google/v1beta"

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


def accepts_references(record: ModelRecord) -> bool:
    return record.base_url in (_XAI_BASE_URL, _GOOGLE_BASE_URL)


def _read_references(
    attachments: Sequence[Attachment], accepted: frozenset[str]
) -> list[InlineAttachment]:
    reader = AttachmentReader(image_types(accepted))
    reader.check_count(len(attachments))
    return [reader.read(Path(item.path), item.mime_type) for item in attachments]


async def _build_request(
    record: ModelRecord, task: ai_task.GenImageTask
) -> tuple[str, dict[str, Any]]:
    """Return the path and documented body for the model's Images API."""
    if not accepts_references(record):
        if task.attachments:
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="image_references_unsupported",
            )
        return IMAGES_PATH, {"model": record.id, "prompt": task.instructions}
    references = (
        await asyncio.to_thread(
            _read_references, task.attachments, record.attachment_mime_types
        )
        if task.attachments
        else []
    )
    if record.base_url == _GOOGLE_BASE_URL:
        path = images_google.generate_content_path(record.id)
        return path, images_google.build_payload(task.instructions, references)
    # xAI returns a temporary URL unless asked for inline data
    # (https://docs.grok.com/developers/rest-api-reference/inference/images).
    payload: dict[str, Any] = {
        "model": record.id,
        "prompt": task.instructions,
        "response_format": "b64_json",
    }
    if not references:
        return XAI_GENERATIONS_PATH, payload
    payload["images"] = [{"url": item.data_url} for item in references]
    return XAI_EDITS_PATH, payload


def _first_image(response: Any) -> Mapping[str, Any]:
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


def _decode_image(encoded: Any) -> bytes:
    """Decode inline base64 image data without fetching any URL."""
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


def _mime_type(raw: bytes, declared: Any) -> str:
    if isinstance(declared, str):
        mime_type = normalize_mime_type(declared)
        if mime_type in IMAGE_MIME_TYPES:
            return mime_type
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
    if not raw.startswith(_PNG_SIGNATURE) or len(raw) < 24:
        return None, None
    return (
        int.from_bytes(raw[16:20], "big"),
        int.from_bytes(raw[20:24], "big"),
    )


async def async_generate_image(
    client: ImagesClient,
    record: ModelRecord,
    task: ai_task.GenImageTask,
    *,
    conversation_id: str,
) -> ai_task.GenImageTaskResult:
    """Generate one image and return it as a Home Assistant AI task result.

    Transport errors from ``client`` propagate unchanged so the entity can map
    them to Home Assistant errors. Provider output is validated here.
    """
    path, payload = await _build_request(record, task)
    response = await client.async_request(path, payload)

    if record.base_url == _GOOGLE_BASE_URL:
        inline = images_google.first_inline_image(response)
        raw = _decode_image(inline.get("data"))
        declared_type = inline.get("mimeType")
        revised_prompt = None
    else:
        image = _first_image(response)
        raw = _decode_image(image.get("b64_json"))
        declared_type = image.get("mime_type")
        revised_prompt = image.get("revised_prompt")
    width, height = _png_dimensions(raw)
    return ai_task.GenImageTaskResult(
        image_data=raw,
        conversation_id=conversation_id,
        mime_type=_mime_type(raw, declared_type),
        width=width,
        height=height,
        model=record.id,
        revised_prompt=revised_prompt if isinstance(revised_prompt, str) else None,
    )
