"""Speech-to-text entity tests; transcription HTTP is mocked."""

from __future__ import annotations

import io
import wave
from collections.abc import AsyncIterator
from dataclasses import replace

import pytest
from homeassistant.components import stt
from homeassistant.config_entries import SOURCE_REAUTH, ConfigSubentryData
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker

from custom_components.opencode_api.const import (
    CONF_GO_CHAT_ACK,
    CONF_PLAN,
    CONF_PROMPT,
    DOMAIN,
    PLAN_PAYG,
    SUBENTRY_STT,
)

from .conftest import (
    API_KEY,
    AUDIO_ONLY_STT_MODEL_ID,
    PAYG_MODELS_URL,
    models_payload,
    multipart_parts,
    post_calls,
)

pytestmark = pytest.mark.usefixtures("enable_custom_integrations")

TRANSCRIPTIONS_URL = "https://opencode.ai/inference/openai/v1/audio/transcriptions"
PCM = b"\x01\x00\x02\x00" * 160
METADATA = stt.SpeechMetadata(
    language="en-US",
    format=stt.AudioFormats.WAV,
    codec=stt.AudioCodecs.PCM,
    bit_rate=stt.AudioBitRates.BITRATE_16,
    sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
    channel=stt.AudioChannels.CHANNEL_MONO,
)


async def _transcribe(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    metadata: stt.SpeechMetadata = METADATA,
) -> stt.SpeechResult:
    entry = MockConfigEntry(
        domain=DOMAIN,
        title="Profile",
        data={CONF_API_KEY: API_KEY, CONF_PLAN: PLAN_PAYG, CONF_GO_CHAT_ACK: False},
        subentries_data=(
            ConfigSubentryData(
                data={CONF_MODEL: AUDIO_ONLY_STT_MODEL_ID, CONF_PROMPT: "Aoife"},
                subentry_type=SUBENTRY_STT,
                title="Voice",
                unique_id=None,
            ),
        ),
    )
    aioclient_mock.get(PAYG_MODELS_URL, json=models_payload())
    assert await async_setup_component(hass, "homeassistant", {})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    (subentry_id,) = entry.subentries
    entity_id = er.async_get(hass).async_get_entity_id("stt", DOMAIN, subentry_id)
    assert entity_id is not None
    entity = stt.async_get_speech_to_text_entity(hass, entity_id)
    assert entity is not None
    assert entity.check_metadata(metadata)

    async def stream() -> AsyncIterator[bytes]:
        yield PCM[:100]
        yield PCM[100:]

    result = await entity.async_process_audio_stream(metadata, stream())
    await hass.async_block_till_done()
    return result


async def test_transcribes_wav_with_the_model_and_prompt(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(TRANSCRIPTIONS_URL, json={"text": " Hi Aoife. "})

    result = await _transcribe(hass, aioclient_mock)

    assert result == stt.SpeechResult("Hi Aoife.", stt.SpeechResultState.SUCCESS)
    (call,) = post_calls(aioclient_mock)
    parts = await multipart_parts(call[2])
    assert parts["model"] == (None, "text/plain", AUDIO_ONLY_STT_MODEL_ID.encode())
    assert parts["prompt"] == (None, "text/plain", b"Aoife")
    filename, content_type, audio = parts["file"]
    assert (filename, content_type) == ("audio.wav", "audio/wav")
    with wave.open(io.BytesIO(audio)) as wav_file:
        assert (
            wav_file.getnchannels(),
            wav_file.getsampwidth(),
            wav_file.getframerate(),
        ) == (1, 2, 16000)
        assert wav_file.readframes(wav_file.getnframes()) == PCM


@pytest.mark.parametrize(
    ("language", "sent"), [("en-US", b"en"), ("zh-CN", b"zh"), ("fil-PH", None)]
)
async def test_sends_the_pipeline_language_as_a_two_letter_code(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    language: str,
    sent: bytes | None,
) -> None:
    aioclient_mock.post(TRANSCRIPTIONS_URL, json={"text": "Hi"})

    await _transcribe(hass, aioclient_mock, replace(METADATA, language=language))

    (call,) = post_calls(aioclient_mock)
    parts = await multipart_parts(call[2])
    assert "language" not in parts
    if sent is None:
        assert "languages[]" not in parts
    else:
        assert parts["languages[]"] == (None, "text/plain", sent)
    assert list(parts)[-1] == "file"


async def test_rejected_key_is_an_error_and_starts_reauth(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(TRANSCRIPTIONS_URL, status=401)

    result = await _transcribe(hass, aioclient_mock)

    assert result == stt.SpeechResult(None, stt.SpeechResultState.ERROR)
    assert [
        flow
        for flow in hass.config_entries.flow.async_progress_by_handler(DOMAIN)
        if flow["context"]["source"] == SOURCE_REAUTH
    ]
