from pathlib import Path

import pytest

from custom_components.opencode_api import media
from custom_components.opencode_api.media import (
    AttachmentError,
    AttachmentReader,
    declared_attachment_types,
    normalize_mime_type,
)


@pytest.mark.parametrize(
    ("home_assistant", "opencode"),
    [
        ("image/jpg", "image/jpeg"),
        ("audio/mpeg", "audio/mp3"),
        ("audio/x-wav", "audio/wav"),
        ("audio/x-aiff", "audio/aiff"),
        ("audio/mp4", "audio/m4a"),
        ("video/quicktime", "video/mov"),
        ("video/x-msvideo", "video/avi"),
        ("video/x-ms-wmv", "video/wmv"),
        ("video/matroska", "video/x-matroska"),
        ("Image/PNG; charset=binary", "image/png"),
    ],
)
def test_aliases_compare_equal(home_assistant: str, opencode: str) -> None:
    assert normalize_mime_type(home_assistant) == normalize_mime_type(opencode)


def test_declared_attachment_types_skip_text_and_bare_families() -> None:
    assert declared_attachment_types(["text", "audio", "audio/wav", "image/png"]) == {
        "audio/wav",
        "image/png",
    }


def _file(tmp_path: Path, name: str, size: int = 4) -> Path:
    path = tmp_path / name
    path.write_bytes(b"x" * size)
    return path


def test_reader_labels_data_with_the_declared_spelling(tmp_path: Path) -> None:
    reader = AttachmentReader({"video/mov", "audio/mp3"})

    video = reader.read(_file(tmp_path, "clip.mov"), "video/quicktime")
    audio = reader.read(_file(tmp_path, "note.mp3"), "audio/mpeg")

    assert video.mime_type == "video/mov"
    assert video.data_url == "data:video/mov;base64,eHh4eA=="
    assert audio.mime_type == "audio/mp3"


@pytest.mark.parametrize(
    ("sent", "expected"),
    [("audio/mpeg", "audio/mpeg"), ("audio/mp3", "audio/mp3"), ("audio/x-mp3", None)],
)
def test_reader_prefers_the_attachments_own_declared_spelling(
    tmp_path: Path, sent: str, expected: str | None
) -> None:
    reader = AttachmentReader({"audio/mp3", "audio/mpeg"})
    path = _file(tmp_path, "note.mp3")

    if expected is None:
        with pytest.raises(AttachmentError):
            reader.read(path, sent)
    else:
        assert reader.read(path, sent).mime_type == expected


def test_reader_picks_an_alias_spelling_deterministically(tmp_path: Path) -> None:
    reader = AttachmentReader({"audio/m4a", "audio/x-m4a"})

    attachment = reader.read(_file(tmp_path, "note.m4a"), "audio/mp4")

    assert attachment.mime_type == "audio/m4a"


def test_reader_guesses_a_missing_type_from_the_file_name(tmp_path: Path) -> None:
    reader = AttachmentReader({"application/pdf"})

    attachment = reader.read(_file(tmp_path, "bill.pdf"), None)

    assert attachment.mime_type == "application/pdf"
    assert attachment.data == b"xxxx"


@pytest.mark.parametrize(
    ("name", "mime_type", "placeholder"),
    [("clip.mp4", "video/mp4", "video/mp4"), ("blob", None, "unknown")],
)
def test_reader_refuses_undeclared_types(
    tmp_path: Path, name: str, mime_type: str | None, placeholder: str
) -> None:
    reader = AttachmentReader({"image/png"})

    with pytest.raises(AttachmentError) as err:
        reader.read(_file(tmp_path, name), mime_type)

    assert err.value.translation_key == "unsupported_attachment_type"
    assert err.value.translation_placeholders == {"mime_type": placeholder}


def test_reader_refuses_a_fifth_attachment(tmp_path: Path) -> None:
    reader = AttachmentReader({"image/png"})
    for index in range(media.MAX_ATTACHMENTS):
        reader.read(_file(tmp_path, f"{index}.png"), "image/png")

    with pytest.raises(AttachmentError) as err:
        reader.read(_file(tmp_path, "extra.png"), "image/png")

    assert err.value.translation_key == "too_many_attachments"
    assert err.value.translation_placeholders == {"limit": "4"}


@pytest.mark.parametrize(
    "sizes", [[9], [6, 6]], ids=["single-attachment", "total-bytes"]
)
def test_reader_enforces_the_byte_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sizes: list[int]
) -> None:
    monkeypatch.setattr(media, "MAX_ATTACHMENT_BYTES", 8)
    monkeypatch.setattr(media, "MAX_TOTAL_ATTACHMENT_BYTES", 10)
    reader = AttachmentReader({"image/png"})

    with pytest.raises(AttachmentError) as err:
        for index, size in enumerate(sizes):
            reader.read(_file(tmp_path, f"{index}.png", size), "image/png")

    assert err.value.translation_key == "attachments_too_large"


@pytest.mark.parametrize("exists", [True, False], ids=["empty", "missing"])
def test_reader_refuses_unreadable_files(tmp_path: Path, exists: bool) -> None:
    path = tmp_path / "frame.png"
    if exists:
        path.write_bytes(b"")
    reader = AttachmentReader({"image/png"})

    with pytest.raises(AttachmentError) as err:
        reader.read(path, "image/png")

    assert err.value.translation_key == "attachment_unreadable"
