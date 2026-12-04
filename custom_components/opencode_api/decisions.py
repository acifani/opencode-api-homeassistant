"""Native typed evaluation with the OpenAI Decisions protocol.

OpenCode serves the OpenAI Decisions format for its decision models at
``/inference/openai/v1/decisions`` and ``/inference/go/openai/v1/decisions``.
Home Assistant's ``ai_task.evaluate`` action uses typed ``noul``, ``choice``
and ``score`` answers, so this adapter maps one to the other without parsing
model-written text.

Only media documented for the Decisions API is forwarded: JPEG, PNG, WebP and
GIF images, inline as base64 data URLs. Audio, video, PDFs and remote URLs are
rejected before any request is made.
"""

import asyncio
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

from homeassistant.components import ai_task
from homeassistant.components.conversation import Attachment
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers.json import json_dumps

from .const import DOMAIN
from .media import (
    MAX_IMAGE_BYTES,
    MAX_IMAGE_PARTS,
    MAX_TOTAL_IMAGE_BYTES,
    SUPPORTED_IMAGE_MIME_TYPES,
    ImageInputError,
    normalize_image_mime_type,
    read_inline_image,
)

DECISIONS_PATH = "decisions"


class _DecisionsClient(Protocol):
    """The slice of the transport client this adapter needs."""

    async def async_request(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        session_id: str | None = None,
    ) -> Any:
        """POST a JSON payload to a bare API path."""


def _format_question(
    question_id: str, question: ai_task.EvaluationQuestion
) -> dict[str, Any]:
    """Convert one typed evaluation question to the Decisions format."""
    if question["type"] == "noul":
        return {
            "type": "predicate",
            "name": question_id,
            "instructions": question["instructions"],
        }
    if question["type"] == "choice":
        criteria = question["criteria"]
        return {
            "type": "choice",
            "name": question_id,
            "instructions": question["instructions"],
            "choices": [
                {"value": option, "description": description}
                for option, description in criteria.items()
            ],
        }
    criteria_order = question["criteria"]
    return {
        "type": "score",
        "name": question_id,
        "instructions": question["instructions"],
        "levels": [
            {"label": str(index), "description": description}
            for index, description in enumerate(criteria_order)
        ],
    }


def _read_images(
    attachments: list[Attachment], allowed_image_mime_types: frozenset[str]
) -> list[dict[str, Any]]:
    """Read supported attachments as documented inline image parts."""
    if len(attachments) > MAX_IMAGE_PARTS:
        raise ImageInputError(
            translation_key="too_many_images",
            translation_placeholders={"limit": str(MAX_IMAGE_PARTS)},
        )

    parts: list[dict[str, Any]] = []
    remaining = MAX_TOTAL_IMAGE_BYTES
    for attachment in attachments:
        mime_type = normalize_image_mime_type(attachment.mime_type)
        if (
            mime_type not in SUPPORTED_IMAGE_MIME_TYPES
            or mime_type not in allowed_image_mime_types
        ):
            raise ImageInputError(
                translation_key="unsupported_image_type",
                translation_placeholders={"mime_type": mime_type or "unknown"},
            )
        encoded, size = read_inline_image(
            Path(attachment.path),
            mime_type,
            byte_limit=min(MAX_IMAGE_BYTES, remaining),
        )
        remaining -= size
        parts.append({"type": "input_image", "image_url": encoded})
    return parts


async def _build_input(
    task: ai_task.EvaluationTask,
    allowed_image_mime_types: frozenset[str],
) -> str | list[dict[str, Any]]:
    """Build the shared evidence for every question."""
    state = task.state
    state_text = state if isinstance(state, str) else json_dumps(state)
    if not task.attachments:
        return state_text
    content: list[dict[str, Any]] = []
    if state is not None:
        content.append({"type": "input_text", "text": state_text})
    content.extend(
        await asyncio.to_thread(
            _read_images, task.attachments, allowed_image_mime_types
        )
    )
    return [{"role": "user", "content": content}]


def _number(value: Any, *, question_id: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise _invalid_answer(question_id)
    try:
        number = float(value)
    except OverflowError as err:
        raise _invalid_answer(question_id) from err
    if not math.isfinite(number):
        raise _invalid_answer(question_id)
    return number


def _probability(value: Any, *, question_id: str) -> float:
    probability = _number(value, question_id=question_id)
    if not 0.0 <= probability <= 1.0:
        raise _invalid_answer(question_id)
    return probability


def _probability_entries(
    value: Any, *, question_id: str
) -> list[tuple[str | int, float]]:
    if not isinstance(value, list):
        raise _invalid_answer(question_id)
    entries: list[tuple[str | int, float]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise _invalid_answer(question_id)
        option = item.get("value")
        if isinstance(option, bool) or not isinstance(option, str | int):
            raise _invalid_answer(question_id)
        entries.append(
            (option, _probability(item.get("probability"), question_id=question_id))
        )
    return entries


def _validate_distribution(probabilities: Iterable[float], question_id: str) -> None:
    """Reject distributions that do not sum to one, allowing for rounding."""
    if not math.isclose(math.fsum(probabilities), 1.0, abs_tol=0.01):
        raise _invalid_answer(question_id)


def _parse_noul(answer: Mapping[str, Any], question_id: str) -> ai_task.NoulAnswer:
    if answer.get("type") != "predicate":
        raise _invalid_answer(question_id)
    return ai_task.NoulAnswer(
        noul=_probability(answer.get("probability"), question_id=question_id)
    )


def _parse_choice(
    answer: Mapping[str, Any],
    question: ai_task.ChoiceQuestion,
    question_id: str,
) -> ai_task.ChoiceAnswer:
    if answer.get("type") != "choice":
        raise _invalid_answer(question_id)
    criteria = question["criteria"]
    choice = answer.get("choice")
    entries = _probability_entries(answer.get("probabilities"), question_id=question_id)
    probabilities: dict[str, float] = {}
    for option, probability in entries:
        if not isinstance(option, str):
            raise _invalid_answer(question_id)
        probabilities[option] = probability
    if (
        not isinstance(choice, str)
        or choice not in criteria
        or len(probabilities) != len(entries)
        or probabilities.keys() != criteria.keys()
    ):
        raise _invalid_answer(question_id)
    _validate_distribution(probabilities.values(), question_id)
    return ai_task.ChoiceAnswer(choice=choice, probabilities=probabilities)


def _parse_score(
    answer: Mapping[str, Any],
    question: ai_task.ScoreQuestion,
    question_id: str,
) -> ai_task.ScoreAnswer:
    if answer.get("type") != "score":
        raise _invalid_answer(question_id)
    entries = _probability_entries(answer.get("probabilities"), question_id=question_id)
    levels: list[tuple[int, float]] = []
    for level, probability in entries:
        if not isinstance(level, int):
            raise _invalid_answer(question_id)
        levels.append((level, probability))
    levels.sort(key=lambda item: item[0])
    criteria = question["criteria"]
    if [level for level, _ in levels] != list(range(len(criteria))):
        raise _invalid_answer(question_id)
    score = _number(answer.get("score"), question_id=question_id)
    if not 0 <= score <= len(criteria) - 1:
        raise _invalid_answer(question_id)
    probabilities = [probability for _, probability in levels]
    _validate_distribution(probabilities, question_id)
    return ai_task.ScoreAnswer(score=score, probabilities=probabilities)


def _invalid_answer(question_id: str) -> HomeAssistantError:
    return HomeAssistantError(
        translation_domain=DOMAIN,
        translation_key="invalid_answer",
        translation_placeholders={"question": question_id},
    )


def _invalid_response() -> HomeAssistantError:
    return HomeAssistantError(
        translation_domain=DOMAIN, translation_key="invalid_response"
    )


def _parse_answers(
    response: Any, task: ai_task.EvaluationTask
) -> dict[str, ai_task.EvaluationAnswer]:
    if not isinstance(response, Mapping):
        raise _invalid_response()
    raw_answers = response.get("answers")
    if not isinstance(raw_answers, list):
        raise _invalid_response()

    answers: dict[str, ai_task.EvaluationAnswer] = {}
    for raw_answer in raw_answers:
        if not isinstance(raw_answer, Mapping):
            raise _invalid_response()
        question_id = raw_answer.get("name")
        if not isinstance(question_id, str) or question_id not in task.questions:
            raise _invalid_response()
        if question_id in answers:
            raise _invalid_answer(question_id)
        if raw_answer.get("type") == "refusal":
            raise HomeAssistantError(
                translation_domain=DOMAIN,
                translation_key="question_refused",
                translation_placeholders={"question": question_id},
            )
        question = task.questions[question_id]
        if question["type"] == "noul":
            answers[question_id] = _parse_noul(raw_answer, question_id)
        elif question["type"] == "choice":
            answers[question_id] = _parse_choice(raw_answer, question, question_id)
        else:
            answers[question_id] = _parse_score(raw_answer, question, question_id)

    if missing := task.questions.keys() - answers.keys():
        raise HomeAssistantError(
            translation_domain=DOMAIN,
            translation_key="missing_answer",
            translation_placeholders={"question": ", ".join(sorted(missing))},
        )
    return answers


async def async_evaluate(
    client: _DecisionsClient,
    model_id: str,
    task: ai_task.EvaluationTask,
    *,
    allowed_image_mime_types: frozenset[str] = frozenset(),
) -> ai_task.EvaluationTaskResult:
    """Evaluate a typed AI Task through the OpenAI Decisions protocol.

    Transport failures from ``client`` propagate unchanged so the entity can
    map them to Home Assistant errors. Provider output is validated here and
    rejected with ``HomeAssistantError`` when it breaks the typed contract.
    """
    payload = {
        "model": model_id,
        "input": await _build_input(task, allowed_image_mime_types),
        "questions": [
            _format_question(question_id, question)
            for question_id, question in task.questions.items()
        ],
    }
    response = await client.async_request(DECISIONS_PATH, payload)
    return ai_task.EvaluationTaskResult(answers=_parse_answers(response, task))
