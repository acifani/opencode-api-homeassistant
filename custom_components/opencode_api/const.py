"""Shared configuration for OpenCode API."""

from typing import Final, Literal

DOMAIN: Final = "opencode_api"

CONF_PLAN: Final = "plan"
CONF_GO_CHAT_ACK: Final = "go_chat_ack"
CONF_PROMPT: Final = "prompt"

PLAN_GO: Final = "go"
PLAN_PAYG: Final = "payg"
type Plan = Literal["go", "payg"]

SUBENTRY_CONVERSATION: Final = "conversation"
SUBENTRY_TEXT_TASK: Final = "text_task"
SUBENTRY_DECISION: Final = "decision"
SUBENTRY_IMAGE_TASK: Final = "image_task"


def enabled_subentry_types(plan: Plan, *, go_chat_ack: bool) -> tuple[str, ...]:
    """Return the subentry types allowed by the profile's plan and settings."""
    if plan == PLAN_PAYG:
        return (
            SUBENTRY_CONVERSATION,
            SUBENTRY_TEXT_TASK,
            SUBENTRY_DECISION,
            SUBENTRY_IMAGE_TASK,
        )
    if go_chat_ack:
        return (SUBENTRY_CONVERSATION, SUBENTRY_TEXT_TASK, SUBENTRY_DECISION)
    return (SUBENTRY_DECISION,)
