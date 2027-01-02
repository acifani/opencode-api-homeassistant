"""Every runtime exception uses a defined, correctly parameterised translation."""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.translation import (
    async_get_exception_message,
    async_get_translations,
)

from custom_components.opencode_api.chat import _PROVIDER_ERROR_KEYS
from custom_components.opencode_api.const import DOMAIN
from custom_components.opencode_api.media import AttachmentError

COMPONENT = Path(__file__).parent.parent / "custom_components" / DOMAIN
TRANSLATIONS: dict[str, dict[str, dict[str, str]]] = json.loads(
    (COMPONENT / "translations" / "en.json").read_text(encoding="utf-8")
)
EXCEPTIONS = TRANSLATIONS["exceptions"]
ISSUES = TRANSLATIONS["issues"]
LOCALES = sorted(
    path for path in (COMPONENT / "translations").glob("*.json") if path.stem != "en"
)
LINK = re.compile(r"\]\((\{\w+\})\)")


def _placeholders(message: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(message) if name}


def _is_issue(call: ast.Call) -> bool:
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr == "async_create_issue"
    return isinstance(func, ast.Name) and func.id == "async_create_issue"


def _used_keys(*, issues: bool = False) -> list[tuple[str, int, str, set[str]]]:
    """Return (file, line, key, placeholder names) for each literal translation_key.

    Repair issue keys are returned only when issues is true; exception keys only
    when it is false.
    """
    used: list[tuple[str, int, str, set[str]]] = []
    for path in sorted(COMPONENT.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call) or _is_issue(node) is not issues:
                continue
            keywords = {kw.arg: kw.value for kw in node.keywords}
            key = keywords.get("translation_key")
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                continue
            given = keywords.get("translation_placeholders")
            if given is None:
                names: set[str] = set()
            else:
                assert isinstance(given, ast.Dict), f"{path.name}: literal dict needed"
                names = {
                    k.value
                    for k in given.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)
                }
            used.append((path.name, node.lineno, key.value, names))
    return used


def test_scan_finds_the_runtime_keys() -> None:
    files = {name for name, _, _, _ in _used_keys()}
    assert {"chat.py", "conversation.py", "ai_task.py", "decisions.py"} <= files


@pytest.mark.parametrize(
    ("name", "key", "names"),
    [
        pytest.param(name, key, names, id=f"{name}:{line}-{key}")
        for name, line, key, names in _used_keys()
    ],
)
def test_translation_key_is_defined_with_matching_placeholders(
    name: str, key: str, names: set[str]
) -> None:
    if name == "__init__.py" and key not in EXCEPTIONS:
        pytest.skip("setup keys are resolved dynamically")
    assert key in EXCEPTIONS, f"{name} uses undefined translation key {key!r}"
    assert _placeholders(EXCEPTIONS[key]["message"]) == names


@pytest.mark.parametrize(
    ("key", "names"),
    [
        pytest.param(key, names, id=f"{name}:{line}-{key}")
        for name, line, key, names in _used_keys(issues=True)
    ],
)
def test_issue_key_is_defined_with_matching_placeholders(
    key: str, names: set[str]
) -> None:
    assert key in ISSUES, f"undefined issue translation key {key!r}"
    used = _placeholders(ISSUES[key]["title"]) | _placeholders(
        ISSUES[key]["description"]
    )
    assert used == names


@pytest.mark.parametrize("key", sorted(set(_PROVIDER_ERROR_KEYS.values())))
def test_provider_error_keys_are_defined_without_placeholders(key: str) -> None:
    assert _placeholders(EXCEPTIONS[key]["message"]) == set()


def _flatten(node: object, path: str = "") -> dict[str, str]:
    if isinstance(node, str):
        return {path: node}
    assert isinstance(node, dict)
    return {
        leaf: text
        for key, child in node.items()
        for leaf, text in _flatten(child, f"{path}.{key}" if path else key).items()
    }


EN_STRINGS = _flatten(TRANSLATIONS)


def test_locales_are_present() -> None:
    assert LOCALES


@pytest.mark.parametrize("path", LOCALES, ids=lambda path: path.stem)
def test_locale_mirrors_english(path: Path) -> None:
    strings = _flatten(json.loads(path.read_text(encoding="utf-8")))
    assert strings.keys() == EN_STRINGS.keys()
    for key, english in EN_STRINGS.items():
        assert _placeholders(strings[key]) == _placeholders(english), key
        assert LINK.findall(strings[key]) == LINK.findall(english), key
        assert strings[key].strip(), key


def test_exception_messages_end_with_a_period() -> None:
    assert all(item["message"].endswith(".") for item in EXCEPTIONS.values())


async def test_translated_message_is_rendered(
    hass: HomeAssistant, enable_custom_integrations: None
) -> None:
    """HA renders the English text with placeholders from the loaded catalog."""
    hass.config.components.add(DOMAIN)
    await async_get_translations(hass, "en", "exceptions", [DOMAIN])
    error = AttachmentError(
        translation_key="unsupported_attachment_type",
        translation_placeholders={"mime_type": "image/bmp"},
    )

    message = async_get_exception_message(
        DOMAIN, error.translation_key or "", error.translation_placeholders
    )

    assert "image/bmp" in message
    assert "{" not in message
    assert str(error) == message
    assert isinstance(error, HomeAssistantError)
