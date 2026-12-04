# Maintenance

## Local checks

Run `uv sync --locked --all-groups` before running the CI commands with `uv run --no-sync`. The Home Assistant test harness is in the `test` group, which uv does not install by default. If temporary storage is too small to unpack Home Assistant, set `TMPDIR` to a directory on a filesystem with more free space.

## Go routing

OpenCode Go [requires a stable session ID](https://opencode.ai/docs/console/go/#where-can-i-use-it) to route chat requests. The integration uses Home Assistant's chat log ID, not an OpenCode client or server session. Assist follow-ups and tool calls use the same ID while they share a chat log. Each `ai_task.generate_data` call starts a separate Home Assistant chat log. Home Assistant manages the transcript and its lifetime.

The Go chat request sends the Home Assistant ID unchanged when it fits the header's ASCII format and 128-character limit. For other caller-defined IDs, including those starting with the reserved `ha-sha256:` prefix, it sends `ha-sha256:` followed by the SHA-256 digest of the ID. This is a deterministic encoding, not a way to make secrets safe to use as conversation IDs. Pay-as-you-go requests, Go decisions, and model-list requests do not send the session header.

## Model lifecycle

Each conversation agent or AI Task subentry stores its own model ID. Automations target the resulting entity, never a model directly. A profile reload fetches the catalog once for runtime checks, and opening an add or reconfigure form fetches the keyed catalog again for that form.

AI Task entities stay registered when their saved model is absent, incompatible, or missing capability metadata. On invocation, the entity verifies the model against the setup catalog and, when needed, one fresh catalog read. It never substitutes a model. Errors distinguish an absent model, a known capability mismatch, and incomplete metadata. A healthy request makes no extra catalog call.

The picker filters models per task type and plan. It aborts when the catalog fetch fails or is unreadable, and distinguishes a healthy empty result from rows that omit capability details. Saved configuration is not changed by opening a form, and reconfiguring an affected task keeps its entity identity.

## Marketplace

Use the [Marketplace validation guide](https://contributors.home-assistant.io/marketplace/reference/validation/) and [catalog checklist](https://contributors.home-assistant.io/marketplace/guides/catalog/) for release preparation. The catalog also requires a description, topics, issues enabled, an unignored HACS validation run, a passing hassfest run, and a full GitHub release.

The Home Assistant icons use the official [light square](https://opencode.ai/brand/files/opencode-logo-light-square.png) and [dark square](https://opencode.ai/brand/files/opencode-logo-dark-square.png) PNGs. Resize the 600×600 sources to 256×256 and 512×512 with nearest-neighbor sampling to preserve their hard edges and colors. Review OpenCode's [brand rules](https://opencode.ai/brand) before distributing releases.
