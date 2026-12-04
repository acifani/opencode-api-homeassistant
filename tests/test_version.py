"""The integration version is declared in three places and must agree."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

from custom_components.opencode_api.client import INTEGRATION_VERSION

ROOT = Path(__file__).parent.parent


def test_version_is_consistent_across_manifest_client_and_pyproject() -> None:
    manifest = json.loads(
        (ROOT / "custom_components/opencode_api/manifest.json").read_text()
    )
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert manifest["version"] == INTEGRATION_VERSION == pyproject["project"]["version"]
