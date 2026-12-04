"""Read inline image inputs within a fixed byte budget."""

import base64
from pathlib import Path

from homeassistant.exceptions import HomeAssistantError

from .const import DOMAIN

SUPPORTED_IMAGE_MIME_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp"}
)
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PARTS = 4


class ImageInputError(HomeAssistantError):
    """An attachment cannot be forwarded as an inline image."""

    def __init__(
        self,
        *,
        translation_key: str,
        translation_placeholders: dict[str, str] | None = None,
    ) -> None:
        """Create the error with a translated, user-facing message."""
        super().__init__(
            translation_domain=DOMAIN,
            translation_key=translation_key,
            translation_placeholders=translation_placeholders,
        )


def normalize_image_mime_type(value: str) -> str:
    """Normalize Home Assistant's MIME declaration."""
    mime_type = value.partition(";")[0].strip().lower()
    return "image/jpeg" if mime_type == "image/jpg" else mime_type


def read_inline_image(
    path: Path, mime_type: str, *, byte_limit: int
) -> tuple[str, int]:
    """Encode an image file without reading beyond the byte limit."""
    try:
        with path.open("rb") as file:
            data = file.read(byte_limit + 1)
    except OSError as err:
        raise ImageInputError(translation_key="image_unreadable") from err
    if not data:
        raise ImageInputError(translation_key="image_unreadable")
    if len(data) > byte_limit:
        raise ImageInputError(translation_key="image_too_large")
    return f"data:{mime_type};base64,{base64.b64encode(data).decode('ascii')}", len(
        data
    )
