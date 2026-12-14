"""Tests for forwarding audio to the backend, including the fallback."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import patch
import wave

import pytest
from pytest_homeassistant_custom_component.common import mock_restore_cache
from pytest_homeassistant_custom_component.typing import ClientSessionGenerator

from custom_components.adaptive_stt.audio_processor import (
    AudioProcessingError,
    AudioProcessor,
    analyze_f0,
    pcm16_to_float,
    split_wav,
)
from custom_components.adaptive_stt.const import DOMAIN
from homeassistant.components import stt
from homeassistant.components.stt.const import DATA_PROVIDERS
from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import EVENT_HOMEASSISTANT_STARTED, STATE_UNAVAILABLE
from homeassistant.core import CoreState, HomeAssistant, State
from homeassistant.helpers import entity_registry as er
from homeassistant.setup import async_setup_component

from .conftest import (
    BACKEND_ENTITY_ID,
    ENTITY_ID,
    LEGACY_DOMAIN,
    RECOGNIZED,
    BackendBehavior,
    MockBackendEntity,
    MockLegacyProvider,
    backend_reference,
    setup_adaptive,
    setup_backend,
)
from .signals import SAMPLE_RATE, padded, pcm, voice, wav

METADATA = stt.SpeechMetadata(
    language="de",
    format=stt.AudioFormats.WAV,
    codec=stt.AudioCodecs.PCM,
    bit_rate=stt.AudioBitRates.BITRATE_16,
    sample_rate=stt.AudioSampleRates.SAMPLERATE_16000,
    channel=stt.AudioChannels.CHANNEL_MONO,
)
HIGH_VOICE = pcm(padded(voice(330.0)))
LOW_VOICE = pcm(padded(voice(190.0)))
EMPTY = stt.SpeechResult("", stt.SpeechResultState.SUCCESS)
FAILED = stt.SpeechResult(None, stt.SpeechResultState.ERROR)
EXPERT: dict[str, Any] = {
    "preset": "expert",
    "processing_mode": "adaptive",
    "f0_threshold": 260.0,
    "pitch_shift": -4.0,
    "formant_ratio": 0.85,
}


async def stream_of(audio: bytes, chunk_size: int = 3200) -> AsyncGenerator[bytes]:
    """Deliver audio the way the voice pipeline does."""
    for start in range(0, len(audio), chunk_size):
        yield audio[start : start + chunk_size]


async def transcribe(
    hass: HomeAssistant, audio: bytes, entity_id: str = ENTITY_ID
) -> stt.SpeechResult:
    """Send audio to an Adaptive STT entity."""
    entity = stt.async_get_speech_to_text_entity(hass, entity_id)
    assert entity is not None
    assert entity.check_metadata(METADATA)
    result = await entity.async_process_audio_stream(METADATA, stream_of(audio))
    await hass.async_block_till_done(wait_background_tasks=True)
    return result


def attributes(hass: HomeAssistant, entity_id: str = ENTITY_ID) -> dict[str, Any]:
    """Return the state attributes of an Adaptive STT entity."""
    state = hass.states.get(entity_id)
    assert state is not None
    return dict(state.attributes)


def median_f0(audio: bytes) -> float:
    """Measure the pitch of PCM audio."""
    value = analyze_f0(pcm16_to_float(audio), SAMPLE_RATE, engine="numpy").median_f0
    assert value is not None
    return value


@pytest.mark.usefixtures("backend")
async def test_entity_mirrors_backend(hass: HomeAssistant) -> None:
    await setup_adaptive(hass)
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)

    assert entity is not None
    assert entity.supported_languages == ["de", "en"]
    # Only what can actually be analyzed and modified is offered.
    assert entity.supported_formats == [stt.AudioFormats.WAV]
    assert entity.supported_codecs == [stt.AudioCodecs.PCM]
    assert entity.supported_bit_rates == [stt.AudioBitRates.BITRATE_16]
    assert entity.supported_channels == [stt.AudioChannels.CHANNEL_MONO]
    assert entity.supported_sample_rates == [
        stt.AudioSampleRates.SAMPLERATE_8000,
        stt.AudioSampleRates.SAMPLERATE_16000,
    ]
    assert entity.check_metadata(METADATA)
    assert not entity.check_metadata(replace(METADATA, language="fr"))
    assert not entity.check_metadata(
        replace(METADATA, channel=stt.AudioChannels.CHANNEL_STEREO)
    )

    state = hass.states.get(ENTITY_ID)
    assert state is not None
    assert state.name == "Adaptive STT"
    assert state.attributes["backend"] == BACKEND_ENTITY_ID
    assert state.attributes["preset"] == "balanced"


@pytest.mark.usefixtures("backend")
async def test_disabled_mode_mirrors_everything(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass, **{**EXPERT, "processing_mode": "disabled"})
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)

    assert entity is not None
    assert entity.supported_formats == behavior.formats
    assert entity.supported_codecs == behavior.codecs
    assert entity.supported_bit_rates == behavior.bit_rates
    assert entity.supported_sample_rates == behavior.sample_rates
    assert entity.supported_channels == behavior.channels


@pytest.mark.usefixtures("backend")
async def test_sample_rates_are_limited_by_the_settings(hass: HomeAssistant) -> None:
    await setup_adaptive(hass, **EXPERT, low_pass=7500.0)
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)

    assert entity is not None
    assert entity.supported_sample_rates == [stt.AudioSampleRates.SAMPLERATE_16000]
    assert entity.check_metadata(METADATA)
    assert not entity.check_metadata(
        replace(METADATA, sample_rate=stt.AudioSampleRates.SAMPLERATE_8000)
    )


@pytest.mark.usefixtures("backend")
async def test_high_voice_is_processed(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    result = await transcribe(hass, HIGH_VOICE)

    assert result == stt.SpeechResult(RECOGNIZED, stt.SpeechResultState.SUCCESS)
    assert len(behavior.received) == 1
    assert behavior.received[0] != HIGH_VOICE
    assert len(behavior.received[0]) == len(HIGH_VOICE)
    assert behavior.metadata[0] == METADATA
    assert max(len(chunk) for chunk in behavior.received_chunks[0]) == 4096
    assert median_f0(behavior.received[0]) == pytest.approx(
        330.0 * 2 ** (-4 / 12), rel=0.02
    )

    state = attributes(hass)
    assert state["median_f0"] == pytest.approx(330.0, rel=0.02)
    assert state["adapted_f0"] == pytest.approx(330.0 * 2 ** (-4 / 12), rel=0.02)
    assert state["decision"] == "processed"
    assert state["audio_used"] == "processed"
    assert state["pitch_shift"] == -4.0
    assert state["formant_ratio"] == 0.85
    assert state["engine"] in ("numpy", "parselmouth")
    assert state["fallback_triggered"] is False
    assert state["processing_ms"] >= 0
    assert state["stt_ms"] >= 0


@pytest.mark.usefixtures("backend")
async def test_low_voice_is_forwarded_unchanged(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    result = await transcribe(hass, LOW_VOICE)

    assert result.text == RECOGNIZED
    assert behavior.received == [LOW_VOICE]
    state = attributes(hass)
    assert state["median_f0"] == pytest.approx(190.0, rel=0.02)
    assert state["adapted_f0"] is None
    assert state["decision"] == "below_threshold"
    assert state["audio_used"] == "original"
    assert state["pitch_shift"] == 0.0
    assert state["formant_ratio"] == 1.0


@pytest.mark.usefixtures("backend")
async def test_request_is_logged(
    hass: HomeAssistant, caplog: pytest.LogCaptureFixture
) -> None:
    await setup_adaptive(hass)
    with caplog.at_level("DEBUG", logger="custom_components.adaptive_stt"):
        await transcribe(hass, HIGH_VOICE)

    (message,) = [
        record.getMessage() for record in caplog.records if "median F0" in record.msg
    ]
    assert "preset balanced" in message
    assert "decision processed" in message
    assert "pitch shift -4.0 semitones" in message
    assert "formant ratio 0.85" in message
    assert "processed audio used" in message
    assert "processing " in message
    assert "speech-to-text " in message
    assert "fallback triggered: False" in message


@pytest.mark.usefixtures("backend")
async def test_disabled_mode_passes_the_stream_through(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass, **{**EXPERT, "processing_mode": "disabled"})
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)
    assert entity is not None

    stream = stream_of(HIGH_VOICE)
    result = await entity.async_process_audio_stream(METADATA, stream)

    assert result.text == RECOGNIZED
    # The backend reads the very same stream: nothing is buffered in between.
    assert behavior.streams == [stream]
    assert behavior.received == [HIGH_VOICE]
    assert [len(chunk) for chunk in behavior.received_chunks[0]][:2] == [3200, 3200]
    assert attributes(hass)["decision"] == "disabled"
    assert attributes(hass)["audio_used"] == "original"


@pytest.mark.parametrize("outcome", [EMPTY, FAILED, RuntimeError("backend down")])
@pytest.mark.usefixtures("backend")
async def test_fallback_retries_once_with_the_original(
    hass: HomeAssistant,
    behavior: BackendBehavior,
    outcome: stt.SpeechResult | Exception,
) -> None:
    await setup_adaptive(hass)
    behavior.outcomes = [outcome]
    result = await transcribe(hass, HIGH_VOICE)

    assert result.text == RECOGNIZED
    assert len(behavior.received) == 2
    assert behavior.received[0] != HIGH_VOICE
    assert behavior.received[1] == HIGH_VOICE
    state = attributes(hass)
    assert state["fallback_triggered"] is True
    assert state["audio_used"] == "original"
    assert state["decision"] == "processed"


@pytest.mark.usefixtures("backend")
async def test_fallback_happens_only_once(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    behavior.outcomes = [EMPTY, FAILED, EMPTY]
    result = await transcribe(hass, HIGH_VOICE)

    assert result == FAILED
    assert len(behavior.received) == 2


@pytest.mark.usefixtures("backend")
async def test_failed_retry_raises(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    behavior.outcomes = [RuntimeError("first"), RuntimeError("second")]
    with pytest.raises(RuntimeError, match="second"):
        await transcribe(hass, HIGH_VOICE)
    assert len(behavior.received) == 2


@pytest.mark.usefixtures("backend")
async def test_no_fallback_when_turned_off(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass, **EXPERT, fallback_to_original=False)

    behavior.outcomes = [EMPTY]
    assert await transcribe(hass, HIGH_VOICE) == EMPTY
    assert len(behavior.received) == 1
    assert attributes(hass)["fallback_triggered"] is False
    assert attributes(hass)["audio_used"] == "processed"

    behavior.outcomes = [RuntimeError("backend down")]
    with pytest.raises(RuntimeError, match="backend down"):
        await transcribe(hass, HIGH_VOICE)
    assert len(behavior.received) == 2


@pytest.mark.parametrize("outcome", [EMPTY, FAILED])
@pytest.mark.usefixtures("backend")
async def test_no_retry_if_the_original_was_sent_already(
    hass: HomeAssistant, behavior: BackendBehavior, outcome: stt.SpeechResult
) -> None:
    await setup_adaptive(hass)
    behavior.outcomes = [outcome]

    assert await transcribe(hass, LOW_VOICE) == outcome
    assert behavior.received == [LOW_VOICE]
    assert attributes(hass)["fallback_triggered"] is False


@pytest.mark.usefixtures("backend")
async def test_timeout_is_not_retried(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    behavior.outcomes = [TimeoutError()]
    with pytest.raises(TimeoutError):
        await transcribe(hass, HIGH_VOICE)
    assert len(behavior.received) == 1


@pytest.mark.parametrize(
    "error", [AudioProcessingError("broken"), RuntimeError("unexpected")]
)
@pytest.mark.usefixtures("backend")
async def test_failing_processing_does_not_break_transcription(
    hass: HomeAssistant,
    behavior: BackendBehavior,
    caplog: pytest.LogCaptureFixture,
    error: Exception,
) -> None:
    await setup_adaptive(hass)
    with patch.object(AudioProcessor, "process", side_effect=error):
        result = await transcribe(hass, HIGH_VOICE)

    assert result.text == RECOGNIZED
    assert behavior.received == [HIGH_VOICE]
    state = attributes(hass)
    assert state["decision"] == "error"
    assert state["audio_used"] == "original"
    assert state["median_f0"] is None
    assert "using the original audio" in caplog.text


@pytest.mark.usefixtures("backend")
async def test_long_recording_is_forwarded_unprocessed(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    audio = pcm(voice(330.0, 2.5))
    with patch("custom_components.adaptive_stt.stt.MAX_AUDIO_SECONDS", 1):
        result = await transcribe(hass, audio)

    assert result.text == RECOGNIZED
    # Nothing is lost, and the audio arrives in its original chunks.
    assert behavior.received == [audio]
    assert {len(chunk) for chunk in behavior.received_chunks[0][:-1]} == {3200}
    assert attributes(hass)["decision"] == "too_long"
    assert attributes(hass)["audio_used"] == "original"


@pytest.mark.usefixtures("backend")
async def test_wav_container_is_kept(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    audio = wav(padded(voice(330.0)))
    await transcribe(hass, audio)

    sent = split_wav(behavior.received[0])
    original = split_wav(audio)
    assert sent is not None
    assert original is not None
    assert sent.header == original.header
    assert sent.trailer == original.trailer
    assert sent.sample_rate == SAMPLE_RATE
    assert sent.pcm != original.pcm
    assert median_f0(sent.pcm) == pytest.approx(330.0 * 2 ** (-4 / 12), rel=0.02)

    behavior.received.clear()
    low = wav(padded(voice(190.0)))
    await transcribe(hass, low)
    assert behavior.received == [low]


@pytest.mark.usefixtures("backend")
async def test_wav_header_decides_how_audio_is_read(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    # The header says 8 kHz although the request metadata says 16 kHz.
    audio = wav(padded(voice(330.0, sample_rate=8000), 0.4), sample_rate=8000)
    await transcribe(hass, audio)
    assert attributes(hass)["median_f0"] == pytest.approx(330.0, rel=0.02)
    assert attributes(hass)["decision"] == "processed"

    behavior.received.clear()
    stereo = wav(padded(voice(330.0)), channels=2)
    assert (await transcribe(hass, stereo)).text == RECOGNIZED
    assert behavior.received == [stereo]
    assert attributes(hass)["decision"] == "error"


@pytest.mark.usefixtures("backend")
async def test_other_formats_are_passed_through(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)
    assert entity is not None

    metadata = replace(METADATA, format=stt.AudioFormats.OGG)
    assert not entity.check_metadata(metadata)
    stream = stream_of(b"OggS" + bytes(1000))
    await entity.async_process_audio_stream(metadata, stream)

    assert behavior.streams == [stream]
    assert attributes(hass)["decision"] == "unsupported_format"


@pytest.mark.usefixtures("legacy_backend")
async def test_legacy_provider_as_backend(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass, LEGACY_DOMAIN)
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)

    assert entity is not None
    assert entity.supported_languages == ["de", "en"]
    assert attributes(hass)["backend"] == LEGACY_DOMAIN
    assert (await transcribe(hass, HIGH_VOICE)).text == RECOGNIZED
    assert len(behavior.received) == 1
    assert behavior.received[0] != HIGH_VOICE


async def test_legacy_provider_that_loads_late(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    hass.set_state(CoreState.starting)
    assert await async_setup_component(hass, stt.DOMAIN, {})
    await setup_adaptive(hass, LEGACY_DOMAIN)
    assert hass.states.get(ENTITY_ID).state == STATE_UNAVAILABLE

    hass.data[DATA_PROVIDERS][LEGACY_DOMAIN] = MockLegacyProvider(behavior)
    hass.bus.async_fire(EVENT_HOMEASSISTANT_STARTED)
    await hass.async_block_till_done()

    assert hass.states.get(ENTITY_ID).state != STATE_UNAVAILABLE
    assert (await transcribe(hass, LOW_VOICE)).text == RECOGNIZED


async def test_missing_backend(hass: HomeAssistant) -> None:
    assert await async_setup_component(hass, stt.DOMAIN, {})
    await setup_adaptive(hass, "stt.does_not_exist")
    entity = stt.async_get_speech_to_text_entity(hass, ENTITY_ID)

    assert entity is not None
    assert hass.states.get(ENTITY_ID).state == STATE_UNAVAILABLE
    assert entity.supported_languages == []
    assert entity.supported_formats == []
    assert entity.supported_codecs == []
    assert entity.supported_bit_rates == []
    assert entity.supported_sample_rates == []
    assert entity.supported_channels == []
    assert not entity.check_metadata(METADATA)

    result = await entity.async_process_audio_stream(METADATA, stream_of(HIGH_VOICE))
    assert result == FAILED


async def test_availability_follows_the_backend(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    assert await async_setup_component(hass, stt.DOMAIN, {})
    await setup_adaptive(hass, BACKEND_ENTITY_ID)
    assert hass.states.get(ENTITY_ID).state == STATE_UNAVAILABLE

    backend_entry = await setup_backend(hass, behavior)
    assert hass.states.get(ENTITY_ID).state != STATE_UNAVAILABLE
    assert (await transcribe(hass, HIGH_VOICE)).text == RECOGNIZED

    assert await hass.config_entries.async_unload(backend_entry.entry_id)
    await hass.async_block_till_done()
    assert hass.states.get(ENTITY_ID).state == STATE_UNAVAILABLE


@pytest.mark.usefixtures("backend")
async def test_backend_can_be_renamed(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass)
    er.async_get(hass).async_update_entity(
        BACKEND_ENTITY_ID, new_entity_id="stt.renamed_backend"
    )
    await hass.async_block_till_done()

    assert attributes(hass)["backend"] == "stt.renamed_backend"
    assert (await transcribe(hass, LOW_VOICE)).text == RECOGNIZED
    assert behavior.received == [LOW_VOICE]


@pytest.mark.parametrize("by_registry_id", [True, False])
@pytest.mark.usefixtures("backend")
async def test_proxy_can_not_forward_to_a_proxy(
    hass: HomeAssistant, behavior: BackendBehavior, by_registry_id: bool
) -> None:
    await setup_adaptive(hass, title="First")
    reference = backend_reference(hass, "stt.first") if by_registry_id else "stt.first"
    await setup_adaptive(hass, reference, title="Second")

    second = stt.async_get_speech_to_text_entity(hass, "stt.second")
    assert second is not None
    assert hass.states.get("stt.second").state == STATE_UNAVAILABLE
    assert second.supported_languages == []
    result = await second.async_process_audio_stream(METADATA, stream_of(HIGH_VOICE))
    assert result == FAILED
    assert behavior.received == []


@pytest.mark.usefixtures("backend")
async def test_multiple_instances_with_different_settings(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    await setup_adaptive(hass, title="Gentle", preset="gentle")
    await setup_adaptive(hass, title="Strong", preset="strong")

    await transcribe(hass, HIGH_VOICE, "stt.gentle")
    await transcribe(hass, HIGH_VOICE, "stt.strong")

    gentle, strong = behavior.received
    assert median_f0(gentle) == pytest.approx(330.0 * 2 ** (-2 / 12), rel=0.02)
    assert median_f0(strong) == pytest.approx(330.0 * 2 ** (-6 / 12), rel=0.02)
    assert attributes(hass, "stt.gentle")["preset"] == "gentle"
    assert attributes(hass, "stt.strong")["preset"] == "strong"


@pytest.mark.usefixtures("backend")
async def test_no_debug_recording_by_default(
    hass: HomeAssistant, tmp_path: Path
) -> None:
    hass.config.config_dir = str(tmp_path)
    await setup_adaptive(hass)
    await transcribe(hass, HIGH_VOICE)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.usefixtures("backend")
async def test_debug_recording(
    hass: HomeAssistant, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    hass.config.config_dir = str(tmp_path)
    await setup_adaptive(hass, **EXPERT, debug_recording=True)
    assert "Debug audio recording is enabled" in caplog.text

    await transcribe(hass, HIGH_VOICE)
    directory = tmp_path / "adaptive_stt_debug" / "adaptive_stt"
    original, processed = sorted(directory.iterdir())
    assert original.name.endswith("_original.wav")
    assert processed.name.endswith("_processed.wav")
    with wave.open(str(original)) as wav_file:
        assert wav_file.getframerate() == SAMPLE_RATE
        assert wav_file.getnchannels() == 1
        assert wav_file.readframes(wav_file.getnframes()) == HIGH_VOICE
    with wave.open(str(processed)) as wav_file:
        frames = wav_file.readframes(wav_file.getnframes())
        assert len(frames) == len(HIGH_VOICE)
        assert frames != HIGH_VOICE

    # Audio that was not changed is stored once.
    await transcribe(hass, LOW_VOICE)
    names = sorted(path.name for path in directory.iterdir())
    assert len(names) == 3
    assert sum(name.endswith("_original.wav") for name in names) == 2

    # A recording that came with a header is stored as it was received.
    with_header = wav(padded(voice(190.0)))
    await transcribe(hass, with_header)
    newest = sorted(directory.iterdir())[-1]
    assert newest.read_bytes() == with_header


@pytest.mark.usefixtures("backend")
async def test_debug_recordings_are_limited(
    hass: HomeAssistant, tmp_path: Path
) -> None:
    hass.config.config_dir = str(tmp_path)
    await setup_adaptive(hass, **EXPERT, debug_recording=True)
    with patch("custom_components.adaptive_stt.stt.MAX_DEBUG_FILES", 4):
        for _ in range(4):
            await transcribe(hass, HIGH_VOICE)

    files = sorted((tmp_path / "adaptive_stt_debug" / "adaptive_stt").iterdir())
    assert len(files) == 4
    assert files[-1].name.endswith("_processed.wav")


@pytest.mark.skipif(
    not hasattr(stt.SpeechToTextEntity, "audio_processing"),
    reason="This Home Assistant version has no audio processing settings",
)
@pytest.mark.usefixtures("backend")
async def test_audio_processing_requirements(hass: HomeAssistant) -> None:
    requirements = stt.models.SpeechAudioProcessing(
        requires_external_vad=False,
        prefers_auto_gain_enabled=False,
        prefers_noise_reduction_enabled=True,
    )
    with patch.object(MockBackendEntity, "audio_processing", requirements):
        await setup_adaptive(hass, title="Buffered")
        await setup_adaptive(
            hass, title="Passthrough", **{**EXPERT, "processing_mode": "disabled"}
        )
        buffered = stt.async_get_speech_to_text_entity(hass, "stt.buffered")
        passthrough = stt.async_get_speech_to_text_entity(hass, "stt.passthrough")

        # The whole recording is needed, so the end of speech has to be found
        # before the audio arrives.
        assert buffered.audio_processing == replace(
            requirements, requires_external_vad=True
        )
        assert passthrough.audio_processing == requirements


@pytest.mark.usefixtures("backend")
async def test_http_api(
    hass: HomeAssistant,
    behavior: BackendBehavior,
    hass_client: ClientSessionGenerator,
) -> None:
    await setup_adaptive(hass)
    client = await hass_client()

    response = await client.get(f"/api/stt/{ENTITY_ID}")
    assert response.status == 200
    assert await response.json() == {
        "languages": ["de", "en"],
        "formats": ["wav"],
        "codecs": ["pcm"],
        "sample_rates": [8000, 16000],
        "bit_rates": [16],
        "channels": [1],
    }

    headers = {
        "X-Speech-Content": (
            "format=wav; codec=pcm; sample_rate=16000; bit_rate=16; channel=1; "
            "language=de"
        )
    }
    audio = wav(padded(voice(330.0)))
    response = await client.post(f"/api/stt/{ENTITY_ID}", headers=headers, data=audio)
    assert response.status == 200
    assert await response.json() == {"text": RECOGNIZED, "result": "success"}
    assert len(behavior.received) == 1
    assert behavior.received[0][:4] == b"RIFF"
    assert behavior.received[0] != audio

    headers["X-Speech-Content"] = headers["X-Speech-Content"].replace(
        "channel=1", "channel=2"
    )
    response = await client.post(f"/api/stt/{ENTITY_ID}", headers=headers, data=audio)
    assert response.status == 415


@pytest.mark.usefixtures("backend")
async def test_last_request_is_restored(hass: HomeAssistant) -> None:
    mock_restore_cache(
        hass,
        [
            State(
                ENTITY_ID,
                "2026-12-14T20:00:00+00:00",
                {"median_f0": 312.4, "decision": "processed", "preset": "strong"},
            )
        ],
    )
    await setup_adaptive(hass)

    state = attributes(hass)
    assert state["median_f0"] == 312.4
    assert state["decision"] == "processed"
    # Configuration is never taken from the past.
    assert state["preset"] == "balanced"


@pytest.mark.usefixtures("backend")
async def test_changed_options_are_applied(
    hass: HomeAssistant, behavior: BackendBehavior
) -> None:
    entry = await setup_adaptive(hass)
    hass.config_entries.async_update_entry(
        entry, options={**entry.options, "preset": "strong"}
    )
    await hass.async_block_till_done()

    assert attributes(hass)["preset"] == "strong"
    await transcribe(hass, HIGH_VOICE)
    assert median_f0(behavior.received[0]) == pytest.approx(
        330.0 * 2 ** (-6 / 12), rel=0.02
    )


@pytest.mark.usefixtures("backend")
async def test_unload(hass: HomeAssistant) -> None:
    entry = await setup_adaptive(hass)
    assert entry.state is ConfigEntryState.LOADED
    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()
    assert entry.state is ConfigEntryState.NOT_LOADED
    assert stt.async_get_speech_to_text_entity(hass, ENTITY_ID) is None


@pytest.mark.parametrize(
    "options",
    [
        {"preset": "unknown"},
        {**EXPERT, "formant_ratio": 5.0},
        {**EXPERT, "processing_mode": "sometimes"},
        {**EXPERT, "f0_threshold": 700.0, "f0_ceiling": 600.0},
    ],
)
@pytest.mark.usefixtures("backend")
async def test_invalid_options_fail_setup(
    hass: HomeAssistant, options: dict[str, Any]
) -> None:
    entry = await setup_adaptive(hass, expect_loaded=False, **options)
    assert entry.state is ConfigEntryState.SETUP_ERROR
    assert hass.states.async_entity_ids(DOMAIN) == []
