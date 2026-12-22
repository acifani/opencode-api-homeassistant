from datetime import timedelta
from typing import Final, Literal

DOMAIN: Final = "opencode_api"

CONF_PLAN: Final = "plan"
CONF_GO_CHAT_ACK: Final = "go_chat_ack"
CONF_PROMPT: Final = "prompt"
CONF_REASONING_EFFORT: Final = "reasoning_effort"
CONF_TEMPERATURE: Final = "temperature"

PLAN_GO: Final = "go"
PLAN_PAYG: Final = "payg"
type Plan = Literal["go", "payg"]

# Usage windows change slowly and the endpoint is auxiliary, so poll gently.
GO_USAGE_UPDATE_INTERVAL: Final = timedelta(minutes=5)
# The model list changes rarely; refreshing it lets repairs notice a model that
# OpenCode stopped listing without waiting for a reload.
CATALOG_UPDATE_INTERVAL: Final = timedelta(hours=6)

MODELS_PAGE_URLS: Final[dict[str, str]] = {
    PLAN_PAYG: "https://opencode.ai/console/models",
    PLAN_GO: "https://opencode.ai/console/go#models",
}

SUBENTRY_CONVERSATION: Final = "conversation"
SUBENTRY_TEXT_TASK: Final = "text_task"
SUBENTRY_DECISION: Final = "decision"
SUBENTRY_IMAGE_TASK: Final = "image_task"
SUBENTRY_STT: Final = "stt"


def enabled_subentry_types(plan: Plan, *, go_chat_ack: bool) -> tuple[str, ...]:
    if plan == PLAN_PAYG:
        return (
            SUBENTRY_CONVERSATION,
            SUBENTRY_TEXT_TASK,
            SUBENTRY_DECISION,
            SUBENTRY_IMAGE_TASK,
            SUBENTRY_STT,
        )
    if go_chat_ack:
        return (SUBENTRY_CONVERSATION, SUBENTRY_TEXT_TASK, SUBENTRY_DECISION)
    return (SUBENTRY_DECISION,)
