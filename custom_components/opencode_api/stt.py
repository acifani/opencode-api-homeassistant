"""Speech-to-text through OpenCode's OpenAI-compatible transcription endpoint.

OpenCode lists its transcription models with an OpenAI ``transcriptions`` route,
so a request is OpenAI's multipart ``audio/transcriptions`` form.
"""

from __future__ import annotations

import io
import logging
import wave
from collections.abc import AsyncIterable
from typing import TYPE_CHECKING, override

import aiohttp
from homeassistant.components import stt
from homeassistant.const import CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .client import OpenCodeAuthError, OpenCodeError
from .const import CONF_PROMPT, DOMAIN, PLAN_PAYG, SUBENTRY_STT

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigSubentry

    from . import OpenCodeConfigEntry

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0

# The models support different languages, and OpenAI publishes no list for
# gpt-transcribe, so this is the list Home Assistant's own OpenAI integration
# offers. It decides which pipelines may pick the entity.
# fmt: off
_LANGUAGES = [
    "af-ZA", "ar-SA", "hy-AM", "az-AZ", "be-BY", "bs-BA", "bg-BG", "ca-ES",
    "zh-CN", "hr-HR", "cs-CZ", "da-DK", "nl-NL", "en-US", "et-EE", "fi-FI",
    "fr-FR", "gl-ES", "de-DE", "el-GR", "he-IL", "hi-IN", "hu-HU", "is-IS",
    "id-ID", "it-IT", "ja-JP", "kn-IN", "kk-KZ", "ko-KR", "lv-LV", "lt-LT",
    "mk-MK", "ms-MY", "mr-IN", "mi-NZ", "ne-NP", "no-NO", "fa-IR", "pl-PL",
    "pt-PT", "ro-RO", "ru-RU", "sr-RS", "sk-SK", "sl-SI", "es-ES", "sw-KE",
    "sv-SE", "fil-PH", "ta-IN", "th-TH", "tr-TR", "uk-UA", "ur-PK", "vi-VN",
    "cy-GB",
]
# fmt: on


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: OpenCodeConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up one speech-to-text entity per pay-as-you-go stt subentry."""
    if config_entry.runtime_data.plan != PLAN_PAYG:
        return
    for subentry in config_entry.subentries.values():
        model_id = subentry.data.get(CONF_MODEL)
        if subentry.subentry_type == SUBENTRY_STT and isinstance(model_id, str):
            async_add_entities(
                [OpenCodeSTTEntity(config_entry, subentry, model_id)],
                config_subentry_id=subentry.subentry_id,
            )


class OpenCodeSTTEntity(stt.SpeechToTextEntity):
    """Transcribe speech with the subentry's transcription model."""

    _attr_has_entity_name = True
    _attr_name = None

    def __init__(
        self, entry: OpenCodeConfigEntry, subentry: ConfigSubentry, model_id: str
    ) -> None:
        self.entry = entry
        self.subentry = subentry
        self.model_id = model_id
        self._attr_unique_id = subentry.subentry_id
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, subentry.subentry_id)},
            name=subentry.title,
            manufacturer="OpenCode",
            model=model_id,
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    @override
    def supported_languages(self) -> list[str]:
        return _LANGUAGES

    # Voice satellites send 16 kHz, 16-bit mono PCM, and every transcription
    # model the catalog accepts declares WAV.
    @property
    @override
    def supported_formats(self) -> list[stt.AudioFormats]:
        return [stt.AudioFormats.WAV]

    @property
    @override
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        return [stt.AudioCodecs.PCM]

    @property
    @override
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        return [stt.AudioBitRates.BITRATE_16]

    @property
    @override
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        return [stt.AudioSampleRates.SAMPLERATE_16000]

    @property
    @override
    def supported_channels(self) -> list[stt.AudioChannels]:
        return [stt.AudioChannels.CHANNEL_MONO]

    @override
    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        """Buffer the stream and transcribe it in one request."""
        runtime = self.entry.runtime_data
        if runtime.catalog.model_for(self.model_id, SUBENTRY_STT) is None:
            _LOGGER.warning(
                "OpenCode does not offer %s for speech-to-text", self.model_id
            )
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        # Home Assistant streams headerless PCM under the WAV format.
        wav_buffer = io.BytesIO()
        with wave.open(wav_buffer, "wb") as wav_file:
            wav_file.setnchannels(metadata.channel.value)
            wav_file.setsampwidth(metadata.bit_rate.value // 8)
            wav_file.setframerate(metadata.sample_rate.value)
            async for chunk in stream:
                wav_file.writeframes(chunk)

        form = aiohttp.FormData()
        form.add_field("model", self.model_id)
        prompt = self.subentry.data.get(CONF_PROMPT)
        if isinstance(prompt, str) and prompt.strip():
            form.add_field("prompt", prompt)
        # OpenAI rejects a request with a code it does not support, and documents
        # few three-letter codes, so only two-letter ones are sent.
        language = metadata.language.split("-")[0]
        if len(language) == 2:
            # gpt-transcribe takes only this array form. OpenCode passes its first
            # value on as ``language`` to models from other providers.
            form.add_field("languages[]", language)
        form.add_field(
            "file",
            wav_buffer.getvalue(),
            filename="audio.wav",
            content_type="audio/wav",
        )
        try:
            response = await runtime.client.async_request("audio/transcriptions", form)
        except OpenCodeError as err:
            if isinstance(err, OpenCodeAuthError):
                self.entry.async_start_reauth_if_available(self.hass)
            # The client keeps provider text out of its messages.
            _LOGGER.warning("Speech-to-text with %s failed: %s", self.model_id, err)
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)

        text = response.get("text") if isinstance(response, dict) else None
        if not isinstance(text, str) or not text.strip():
            return stt.SpeechResult(None, stt.SpeechResultState.ERROR)
        return stt.SpeechResult(text.strip(), stt.SpeechResultState.SUCCESS)
