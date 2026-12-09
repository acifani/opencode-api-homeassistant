"""Read attachments inline within a fixed count and byte budget."""

import base64
from collections.abc import Iterable
from dataclasses import dataclass
from mimetypes import guess_file_type
from pathlib import Path

from homeassistant.components.conversation import Attachment
from homeassistant.exceptions import HomeAssistantError

from .const import DOMAIN

# Image types both the Chat Completions and OpenAI Decisions formats take inline.
IMAGE_MIME_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
MAX_ATTACHMENT_BYTES = 20 * 1024 * 1024
MAX_TOTAL_ATTACHMENT_BYTES = 20 * 1024 * 1024
MAX_ATTACHMENTS = 4

# Home Assistant takes attachment types from Python's mimetypes table, while
# OpenCode's model list uses other spellings for some of the same formats, and
# not consistently across models. Both sides map to one form before comparing.
_MIME_ALIASES = {
    "image/jpg": "image/jpeg",
    "audio/mp3": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/vnd.wave": "audio/wav",
    "audio/x-aiff": "audio/aiff",
    "audio/x-flac": "audio/flac",
    "audio/x-m4a": "audio/mp4",
    "audio/m4a": "audio/mp4",
    "video/mov": "video/quicktime",
    "video/avi": "video/x-msvideo",
    "video/msvideo": "video/x-msvideo",
    "video/wmv": "video/x-ms-wmv",
    "video/matroska": "video/x-matroska",
    "video/mpg": "video/mpeg",
}


class AttachmentError(HomeAssistantError):
    """An attachment cannot be forwarded to the selected model."""

    def __init__(
        self,
        *,
        translation_key: str,
        translation_placeholders: dict[str, str] | None = None,
    ) -> None:
        super().__init__(
            translation_domain=DOMAIN,
            translation_key=translation_key,
            translation_placeholders=translation_placeholders,
        )


def normalize_mime_type(value: str) -> str:
    """Return the comparable form of a MIME type, without parameters."""
    mime_type = value.partition(";")[0].strip().lower()
    return _MIME_ALIASES.get(mime_type, mime_type)


def attachment_mime_type(path: Path, mime_type: str | None) -> str:
    """Return an attachment's comparable MIME type, or "" when it has none."""
    return normalize_mime_type(mime_type or guess_file_type(path)[0] or "")


def mime_types_of(attachments: Iterable[Attachment]) -> frozenset[str]:
    """Return the comparable MIME types of a request's attachments."""
    return frozenset(
        attachment_mime_type(Path(item.path), item.mime_type) for item in attachments
    )


def declared_attachment_types(inputs: Iterable[str]) -> frozenset[str]:
    """Return the declared input types that can arrive as an attachment.

    The model list also carries "text" and bare family names such as "audio",
    which name no file format.
    """
    return frozenset(item for item in inputs if "/" in item)


def image_types(mime_types: Iterable[str]) -> frozenset[str]:
    """Return the types an image-only request format can carry."""
    return frozenset(
        item for item in mime_types if normalize_mime_type(item) in IMAGE_MIME_TYPES
    )


@dataclass(frozen=True, slots=True)
class InlineAttachment:
    """One attachment's bytes, labelled with the type the model declared."""

    mime_type: str
    data: bytes

    @property
    def base64(self) -> str:
        return base64.b64encode(self.data).decode("ascii")

    @property
    def data_url(self) -> str:
        return f"data:{self.mime_type};base64,{self.base64}"


class AttachmentReader:
    """Read the attachments of one request within the shared budget.

    ``accepted`` holds the types the model declares. An attachment is sent
    under a declared spelling of its type, since that is a spelling the model
    is known to accept: its own when declared, otherwise the first in sort
    order, so the choice does not depend on set iteration order.
    """

    def __init__(self, accepted: Iterable[str]) -> None:
        self._declared = frozenset(item.lower() for item in accepted)
        self._accepted: dict[str, str] = {}
        for item in sorted(self._declared, reverse=True):
            self._accepted[normalize_mime_type(item)] = item
        self._count = 0
        self._remaining = MAX_TOTAL_ATTACHMENT_BYTES

    def check_count(self, count: int) -> None:
        """Refuse a request with too many attachments before reading any."""
        if self._count + count > MAX_ATTACHMENTS:
            raise AttachmentError(
                translation_key="too_many_attachments",
                translation_placeholders={"limit": str(MAX_ATTACHMENTS)},
            )

    def read(self, path: Path, mime_type: str | None) -> InlineAttachment:
        """Read one attachment without reading beyond the remaining budget."""
        self.check_count(1)
        normalized = attachment_mime_type(path, mime_type)
        own = (mime_type or "").partition(";")[0].strip().lower()
        declared = own if own in self._declared else self._accepted.get(normalized)
        if declared is None:
            raise AttachmentError(
                translation_key="unsupported_attachment_type",
                translation_placeholders={"mime_type": normalized or "unknown"},
            )
        byte_limit = min(MAX_ATTACHMENT_BYTES, self._remaining)
        try:
            with path.open("rb") as file:
                data = file.read(byte_limit + 1)
        except OSError as err:
            raise AttachmentError(translation_key="attachment_unreadable") from err
        if not data:
            raise AttachmentError(translation_key="attachment_unreadable")
        if len(data) > byte_limit:
            raise AttachmentError(translation_key="attachments_too_large")
        self._count += 1
        self._remaining -= len(data)
        return InlineAttachment(declared, data)
