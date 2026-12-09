"""Request and response format of Google's native generateContent API.

OpenCode serves Gemini image models such as Nano Banana at
``/inference/google/v1beta/models/<model>:generateContent`` and passes
Google's native ``contents`` and ``generationConfig`` through
(https://opencode.ai/docs/console/models). The shapes follow Google's
reference (https://aistudio.google.com/api-reference/generate-content).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from homeassistant.exceptions import HomeAssistantError

from .const import DOMAIN
from .media import InlineAttachment

_NO_IMAGE_FINISH_REASONS = frozenset(
    {"NO_IMAGE", "IMAGE_SAFETY", "IMAGE_PROHIBITED_CONTENT"}
)


def generate_content_path(model_id: str) -> str:
    return f"google/v1beta/models/{model_id}:generateContent"


def build_payload(
    prompt: str, references: Sequence[InlineAttachment]
) -> dict[str, Any]:
    """Return a request with reference images sent inline.

    Google's Files API, which Home Assistant's own Gemini integration uses for
    references, is not offered by OpenCode.
    """
    parts: list[dict[str, Any]] = [{"text": prompt}]
    parts.extend(
        {"inlineData": {"mimeType": item.mime_type, "data": item.base64}}
        for item in references
    )
    return {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }


def first_inline_image(response: Any) -> Mapping[str, Any]:
    """Return the ``inlineData`` of the first final image part.

    Text parts are ignored. Google reports a blocked prompt through
    ``promptFeedback.blockReason`` or an empty candidate list, and a refused
    or failed image through the candidate's ``finishReason``.
    """
    if not isinstance(response, Mapping):
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="invalid_response"
        )
    feedback = response.get("promptFeedback")
    candidates = response.get("candidates")
    if (
        isinstance(feedback, Mapping) and feedback.get("blockReason")
    ) or not candidates:
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="image_prompt_blocked"
        )
    candidate = candidates[0] if isinstance(candidates, list) else None
    if (
        isinstance(candidate, Mapping)
        and candidate.get("finishReason") in _NO_IMAGE_FINISH_REASONS
    ):
        raise HomeAssistantError(
            translation_domain=DOMAIN, translation_key="image_not_generated"
        )
    content = candidate.get("content") if isinstance(candidate, Mapping) else None
    parts = content.get("parts") if isinstance(content, Mapping) else None
    for part in parts if isinstance(parts, list) else ():
        # While thinking, the model may render up to two interim images before
        # the final one (https://aistudio.google.com/docs/image-generation);
        # Part.thought marks thinking output.
        if not isinstance(part, Mapping) or part.get("thought") is True:
            continue
        inline = part.get("inlineData")
        if not isinstance(inline, Mapping):
            continue
        mime_type = inline.get("mimeType")
        if isinstance(mime_type, str) and mime_type.startswith("image/"):
            return inline
    raise HomeAssistantError(
        translation_domain=DOMAIN, translation_key="image_not_generated"
    )
