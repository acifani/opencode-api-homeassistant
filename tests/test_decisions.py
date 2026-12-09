import base64
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from homeassistant.components import ai_task
from homeassistant.components.conversation import Attachment
from homeassistant.exceptions import HomeAssistantError

from custom_components.opencode_api import media
from custom_components.opencode_api.decisions import async_evaluate


class TransportError(Exception):
    pass


class FakeClient:
    """Record requests and return one prepared response."""

    def __init__(self, response: Any = None, *, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[tuple[str, Mapping[str, Any], str | None]] = []

    async def async_request(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        session_id: str | None = None,
    ) -> Any:
        self.calls.append((path, payload, session_id))
        if self.error is not None:
            raise self.error
        return self.response


def _noul_question() -> ai_task.NoulQuestion:
    return {
        "type": "noul",
        "instructions": "Has the package arrived?",
    }


def _choice_question() -> ai_task.ChoiceQuestion:
    return {
        "type": "choice",
        "instructions": "Where was the package left?",
        "criteria": {
            "door": "At the front door",
            "other": "Somewhere else",
        },
    }


def _score_question() -> ai_task.ScoreQuestion:
    return {
        "type": "score",
        "instructions": "How urgently does this need attention?",
        "criteria": ["Calm", "Urgent"],
    }


def _all_questions() -> dict[str, ai_task.EvaluationQuestion]:
    return {
        "delivered": _noul_question(),
        "location": _choice_question(),
        "urgency": _score_question(),
    }


def _task(
    questions: dict[str, ai_task.EvaluationQuestion],
    *,
    state: Any = "Your package was left at the front door.",
    attachments: list[Attachment] | None = None,
) -> ai_task.EvaluationTask:
    return ai_task.EvaluationTask(
        name="Check delivery",
        questions=questions,
        state=state,
        attachments=attachments,
    )


def _attachment(
    tmp_path: Path, name: str, mime_type: str, data: bytes = b"image-bytes"
) -> Attachment:
    path = tmp_path / name
    path.write_bytes(data)
    return Attachment(
        media_content_id=f"media-source://image/{name}",
        mime_type=mime_type,
        path=path,
    )


async def test_posts_documented_request_and_maps_typed_answers() -> None:
    client = FakeClient(
        {
            "model": "gpt-6-luna-decision",
            "answers": [
                {"type": "predicate", "name": "delivered", "probability": 0.97},
                {
                    "type": "choice",
                    "name": "location",
                    "choice": "door",
                    "confidence": 0.9,
                    "probabilities": [
                        {"value": "other", "probability": 0.1},
                        {"value": "door", "probability": 0.9},
                    ],
                },
                {
                    "type": "score",
                    "name": "urgency",
                    "score": 0.2,
                    "confidence": 0.8,
                    "probabilities": [
                        {"value": 1, "label": "1", "probability": 0.2},
                        {"value": 0, "label": "0", "probability": 0.8},
                    ],
                },
            ],
            "usage": {"input_tokens": 42, "output_tokens": 0, "total_tokens": 42},
        }
    )

    result = await async_evaluate(
        client, "gpt-6-luna-decision", _task(_all_questions())
    )

    assert client.calls == [
        (
            "decisions",
            {
                "model": "gpt-6-luna-decision",
                "input": "Your package was left at the front door.",
                "questions": [
                    {
                        "type": "predicate",
                        "name": "delivered",
                        "instructions": "Has the package arrived?",
                    },
                    {
                        "type": "choice",
                        "name": "location",
                        "instructions": "Where was the package left?",
                        "choices": [
                            {"value": "door", "description": "At the front door"},
                            {"value": "other", "description": "Somewhere else"},
                        ],
                    },
                    {
                        "type": "score",
                        "name": "urgency",
                        "instructions": "How urgently does this need attention?",
                        "levels": [
                            {"label": "0", "description": "Calm"},
                            {"label": "1", "description": "Urgent"},
                        ],
                    },
                ],
            },
            None,
        )
    ]
    assert result.answers == {
        "delivered": ai_task.NoulAnswer(noul=0.97),
        "location": ai_task.ChoiceAnswer(
            choice="door", probabilities={"door": 0.9, "other": 0.1}
        ),
        "urgency": ai_task.ScoreAnswer(score=0.2, probabilities=[0.8, 0.2]),
    }


async def test_serializes_structured_state_as_json() -> None:
    client = FakeClient(
        {"answers": [{"type": "predicate", "name": "delivered", "probability": 1}]}
    )

    await async_evaluate(
        client,
        "gpt-6-luna-decision",
        _task({"delivered": _noul_question()}, state={"door": "front"}),
    )

    assert client.calls[0][1]["input"] == '{"door":"front"}'


async def test_sends_supported_images_as_inline_data_urls(tmp_path: Path) -> None:
    client = FakeClient(
        {"answers": [{"type": "predicate", "name": "delivered", "probability": 1}]}
    )
    jpeg = _attachment(tmp_path, "door.jpg", "image/jpeg", b"jpeg-bytes")
    webp = _attachment(tmp_path, "door.webp", "image/webp", b"webp-bytes")

    await async_evaluate(
        client,
        "gpt-6-luna-decision",
        _task({"delivered": _noul_question()}, attachments=[jpeg, webp]),
        attachment_mime_types=frozenset({"image/jpeg", "image/webp"}),
    )

    assert client.calls[0][1]["input"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "Your package was left at the front door.",
                },
                {
                    "type": "input_image",
                    "image_url": "data:image/jpeg;base64,"
                    + base64.b64encode(b"jpeg-bytes").decode("ascii"),
                },
                {
                    "type": "input_image",
                    "image_url": "data:image/webp;base64,"
                    + base64.b64encode(b"webp-bytes").decode("ascii"),
                },
            ],
        }
    ]


async def test_omits_text_when_only_images_are_given(tmp_path: Path) -> None:
    client = FakeClient(
        {"answers": [{"type": "predicate", "name": "delivered", "probability": 1}]}
    )
    image = _attachment(tmp_path, "door.png", "image/png", b"png-bytes")

    await async_evaluate(
        client,
        "gpt-6-luna-decision",
        _task({"delivered": _noul_question()}, state=None, attachments=[image]),
        attachment_mime_types=frozenset({"image/png"}),
    )

    assert client.calls[0][1]["input"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,"
                    + base64.b64encode(b"png-bytes").decode("ascii"),
                }
            ],
        }
    ]


@pytest.mark.parametrize(
    "mime_type", ["application/pdf", "audio/wav", "video/mp4", "text/plain"]
)
@pytest.mark.parametrize(
    "declared",
    [frozenset(), frozenset({"application/pdf", "audio/wav", "video/mp4"})],
    ids=["undeclared", "declared"],
)
async def test_rejects_undocumented_media_before_request(
    tmp_path: Path, mime_type: str, declared: frozenset[str]
) -> None:
    client = FakeClient({})
    attachment = _attachment(tmp_path, "attachment", mime_type)

    with pytest.raises(HomeAssistantError) as err:
        await async_evaluate(
            client,
            "gemini-decision-1",
            _task({"delivered": _noul_question()}, attachments=[attachment]),
            attachment_mime_types=declared,
        )

    assert err.value.translation_key == "unsupported_attachment_type"
    assert client.calls == []


async def test_rejects_unreadable_attachment(tmp_path: Path) -> None:
    client = FakeClient({})
    missing = Attachment(
        media_content_id="media-source://image/missing",
        mime_type="image/png",
        path=tmp_path / "missing.png",
    )

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client,
            "gpt-6-luna-decision",
            _task({"delivered": _noul_question()}, attachments=[missing]),
            attachment_mime_types=frozenset({"image/png"}),
        )

    assert client.calls == []


async def test_rejects_image_type_not_advertised_by_selected_model(
    tmp_path: Path,
) -> None:
    client = FakeClient({})
    gif = _attachment(tmp_path, "door.gif", "image/gif")

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client,
            "jev-1.14",
            _task({"delivered": _noul_question()}, attachments=[gif]),
            attachment_mime_types=frozenset({"image/png", "image/jpeg"}),
        )

    assert client.calls == []


@pytest.mark.parametrize(
    "sizes",
    [[9], [6, 6], [1, 1, 1, 1, 1]],
    ids=["individual", "combined", "count"],
)
async def test_rejects_attachments_over_upload_limits_without_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sizes: list[int]
) -> None:
    client = FakeClient({})
    monkeypatch.setattr(media, "MAX_ATTACHMENT_BYTES", 8)
    monkeypatch.setattr(media, "MAX_TOTAL_ATTACHMENT_BYTES", 10)
    images = [
        _attachment(tmp_path, f"{index}.png", "image/png", b"x" * size)
        for index, size in enumerate(sizes)
    ]

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client,
            "gpt-6-luna-decision",
            _task({"delivered": _noul_question()}, attachments=images),
            attachment_mime_types=frozenset({"image/png"}),
        )

    assert client.calls == []


async def test_refusal_raises() -> None:
    client = FakeClient({"answers": [{"type": "refusal", "name": "delivered"}]})

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )


async def test_missing_answer_raises() -> None:
    client = FakeClient({"answers": []})

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )


@pytest.mark.parametrize(
    "answers",
    [
        [{"type": "predicate", "name": "unknown", "probability": 0.5}],
        [
            {"type": "predicate", "name": "delivered", "probability": 0.5},
            {"type": "predicate", "name": "delivered", "probability": 0.6},
        ],
        [{"type": "predicate", "name": None, "probability": 0.5}],
    ],
)
async def test_unexpected_duplicate_or_unnamed_answers_raise(
    answers: list[dict[str, Any]],
) -> None:
    client = FakeClient({"answers": answers})

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )


async def test_answer_type_must_match_question_type() -> None:
    client = FakeClient(
        {"answers": [{"type": "choice", "name": "delivered", "choice": "door"}]}
    )

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )


@pytest.mark.parametrize(
    "answer",
    [
        {
            "type": "choice",
            "name": "location",
            "choice": "garage",
            "probabilities": [
                {"value": "door", "probability": 0.5},
                {"value": "other", "probability": 0.5},
            ],
        },
        {
            "type": "choice",
            "name": "location",
            "choice": "door",
            "probabilities": [{"value": "door", "probability": 1.0}],
        },
        {
            "type": "choice",
            "name": "location",
            "choice": "door",
            "probabilities": [
                {"value": "door", "probability": 0.5},
                {"value": True, "probability": 0.5},
            ],
        },
    ],
)
async def test_invalid_choice_raises(answer: dict[str, Any]) -> None:
    client = FakeClient({"answers": [answer]})

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"location": _choice_question()})
        )


@pytest.mark.parametrize(
    "probabilities",
    [
        [
            {"value": 0, "label": "0", "probability": 0.5},
            {"value": 2, "label": "2", "probability": 0.5},
        ],
        [
            {"value": 0, "label": "0", "probability": 0.5},
            {"value": 1, "label": "1", "probability": 0.5},
            {"value": 2, "label": "2", "probability": 0.0},
        ],
    ],
)
async def test_invalid_score_levels_raise(
    probabilities: list[dict[str, Any]],
) -> None:
    client = FakeClient(
        {
            "answers": [
                {
                    "type": "score",
                    "name": "urgency",
                    "score": 0.5,
                    "probabilities": probabilities,
                }
            ]
        }
    )

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"urgency": _score_question()})
        )


@pytest.mark.parametrize("score", [-0.01, 1.01, 99.0])
async def test_score_outside_the_criteria_axis_is_rejected(score: float) -> None:
    client = FakeClient(
        {
            "answers": [
                {
                    "type": "score",
                    "name": "urgency",
                    "score": score,
                    "probabilities": [
                        {"value": 0, "probability": 0.4},
                        {"value": 1, "probability": 0.6},
                    ],
                }
            ]
        }
    )

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"urgency": _score_question()})
        )


@pytest.mark.parametrize("p", [0.02, 0.9])
async def test_score_and_choice_require_a_probability_distribution(p: float) -> None:
    score = {
        "type": "score",
        "name": "urgency",
        "score": 0.4,
        "probabilities": [
            {"value": 0, "probability": p},
            {"value": 1, "probability": p},
        ],
    }
    choice = {
        "type": "choice",
        "name": "location",
        "choice": "door",
        "probabilities": [
            {"value": "door", "probability": p},
            {"value": "other", "probability": p},
        ],
    }
    for name, question, answer in (
        ("urgency", _score_question(), score),
        ("location", _choice_question(), choice),
    ):
        with pytest.raises(HomeAssistantError):
            await async_evaluate(
                FakeClient({"answers": [answer]}),
                "gpt-6-luna-decision",
                _task({name: question}),
            )


@pytest.mark.parametrize("probability", [-0.1, 1.5, True, "high", None, 10**400])
async def test_invalid_probability_raises(probability: Any) -> None:
    client = FakeClient(
        {
            "answers": [
                {
                    "type": "predicate",
                    "name": "delivered",
                    "probability": probability,
                }
            ]
        }
    )

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )


@pytest.mark.parametrize("response", [None, [], {}, {"answers": None}])
async def test_malformed_response_raises(response: Any) -> None:
    client = FakeClient(response)

    with pytest.raises(HomeAssistantError):
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )


async def test_transport_error_propagates() -> None:
    error = TransportError("provider unavailable")
    client = FakeClient(error=error)

    with pytest.raises(TransportError) as raised:
        await async_evaluate(
            client, "gpt-6-luna-decision", _task({"delivered": _noul_question()})
        )

    assert raised.value is error
