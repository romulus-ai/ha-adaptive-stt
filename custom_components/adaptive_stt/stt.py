"""Speech-to-text entity that preprocesses audio for another engine."""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import time
from typing import Any
import wave

from homeassistant.components.stt import (
    AudioBitRates,
    AudioChannels,
    AudioCodecs,
    AudioFormats,
    AudioSampleRates,
    SpeechMetadata,
    SpeechResult,
    SpeechResultState,
    SpeechToTextEntity,
)
from homeassistant.core import Event, EventStateChangedData, HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.event import async_track_state_change_event
from homeassistant.helpers.start import async_at_started
from homeassistant.util import dt as dt_util

from . import AdaptiveSTTConfigEntry
from .audio_processor import (
    SAMPLE_WIDTH,
    AudioProcessingError,
    AudioProcessor,
    ProcessingMode,
    ProcessingResult,
    join_wav,
    split_wav,
)
from .backend import Backend, async_backend_entity_id, async_resolve_backend
from .const import (
    ATTR_ADAPTED_F0,
    ATTR_AUDIO_USED,
    ATTR_BACKEND,
    ATTR_DECISION,
    ATTR_ENGINE,
    ATTR_FALLBACK_TRIGGERED,
    ATTR_FORMANT_RATIO,
    ATTR_MEDIAN_F0,
    ATTR_PITCH_SHIFT,
    ATTR_PRESET,
    ATTR_PROCESSING_MS,
    ATTR_STT_MS,
    AUDIO_ORIGINAL,
    AUDIO_PROCESSED,
    CONF_BACKEND,
    DEBUG_DIRECTORY,
    DECISION_ERROR,
    DECISION_TOO_LONG,
    DECISION_UNSUPPORTED_FORMAT,
    FORWARD_CHUNK_BYTES,
    MAX_AUDIO_SECONDS,
    MAX_DEBUG_FILES,
)

_LOGGER = logging.getLogger(__name__)

# Describe the last request only, so they are of no use in the history.
_REQUEST_ATTRIBUTES = (
    ATTR_ENGINE,
    ATTR_MEDIAN_F0,
    ATTR_ADAPTED_F0,
    ATTR_DECISION,
    ATTR_AUDIO_USED,
    ATTR_PITCH_SHIFT,
    ATTR_FORMANT_RATIO,
    ATTR_PROCESSING_MS,
    ATTR_STT_MS,
    ATTR_FALLBACK_TRIGGERED,
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: AdaptiveSTTConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the speech-to-text entity of a config entry."""
    async_add_entities([AdaptiveSTTEntity(entry)])


@dataclass(slots=True)
class _Prepared:
    """Audio that is ready to be sent to the backend."""

    audio: bytes
    result: ProcessingResult | None
    failed: bool = False

    @property
    def processed(self) -> bool:
        """Return if the audio differs from the recording."""
        return self.result is not None and self.result.processed


async def _async_buffer(
    stream: AsyncIterator[bytes], limit: int
) -> tuple[list[bytes], bool]:
    """Read a stream. Return its chunks and if it ended within the limit."""
    chunks: list[bytes] = []
    size = 0
    async for chunk in stream:
        chunks.append(chunk)
        size += len(chunk)
        if size > limit:
            return chunks, False
    return chunks, True


async def _async_replay(
    chunks: list[bytes], rest: AsyncIterator[bytes]
) -> AsyncGenerator[bytes]:
    """Yield buffered chunks, then the remainder of the stream they came from."""
    try:
        for index, chunk in enumerate(chunks):
            # Drop the reference so the buffer is freed while it is forwarded.
            chunks[index] = b""
            yield chunk
        async for chunk in rest:
            yield chunk
    finally:
        if (aclose := getattr(rest, "aclose", None)) is not None:
            await aclose()


async def _async_chunks(audio: bytes) -> AsyncGenerator[bytes]:
    """Yield audio the way a live stream would deliver it."""
    for start in range(0, len(audio), FORWARD_CHUNK_BYTES):
        yield audio[start : start + FORWARD_CHUNK_BYTES]


def _has_text(result: SpeechResult) -> bool:
    """Return if a transcription succeeded and is not empty."""
    return (
        result.result == SpeechResultState.SUCCESS
        and result.text is not None
        and bool(result.text.strip())
    )


def _write_wav(path: Path, audio: bytes, metadata: SpeechMetadata) -> None:
    """Write audio to a WAV file, adding a header if it has none."""
    if audio[:4] == b"RIFF":
        path.write_bytes(audio)
        return
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(int(metadata.channel))
        wav_file.setsampwidth(int(metadata.bit_rate) // 8)
        wav_file.setframerate(int(metadata.sample_rate))
        wav_file.writeframes(audio)


def _write_debug_recordings(
    directory: Path,
    name: str,
    metadata: SpeechMetadata,
    original: bytes,
    processed: bytes | None,
) -> None:
    """Store a recording and keep the directory from growing without bounds."""
    directory.mkdir(parents=True, exist_ok=True)
    _write_wav(directory / f"{name}_original.wav", original, metadata)
    if processed is not None:
        _write_wav(directory / f"{name}_processed.wav", processed, metadata)
    for outdated in sorted(directory.glob("*.wav"))[:-MAX_DEBUG_FILES]:
        outdated.unlink(missing_ok=True)


class AdaptiveSTTEntity(SpeechToTextEntity):
    """Speech-to-text entity that forwards preprocessed audio to a backend."""

    _attr_translation_key = "adaptive_stt"
    _unrecorded_attributes = frozenset(_REQUEST_ATTRIBUTES)

    def __init__(self, entry: AdaptiveSTTConfigEntry) -> None:
        """Initialize the entity."""
        self._entry = entry
        self._profile = entry.runtime_data
        self._backend_reference: str = entry.options[CONF_BACKEND]
        self._processor = AudioProcessor(self._profile.processing)
        self._buffers = self._profile.processing.mode is not ProcessingMode.DISABLED
        self._last_request: dict[str, Any] = {}
        self._attr_name = entry.title
        self._attr_unique_id = entry.entry_id

    async def async_added_to_hass(self) -> None:
        """Restore the last request and follow the availability of the backend."""
        await super().async_added_to_hass()

        if (last_state := await self.async_get_last_state()) is not None:
            self._last_request = {
                key: last_state.attributes[key]
                for key in _REQUEST_ATTRIBUTES
                if key in last_state.attributes
            }

        if entity_id := async_backend_entity_id(self.hass, self._backend_reference):
            self.async_on_remove(
                async_track_state_change_event(
                    self.hass, [entity_id], self._async_backend_changed
                )
            )
        else:
            # Legacy providers have no state to follow. They are loaded in the
            # background and can turn up after this entity.
            self.async_on_remove(
                async_at_started(self.hass, self._async_startup_finished)
            )

        if self._profile.debug_recording:
            _LOGGER.warning(
                "Debug audio recording is enabled for %s. Every recording is "
                "stored in %s until you turn the option off",
                self.entity_id,
                self._debug_directory,
            )

    @callback
    def _async_backend_changed(self, event: Event[EventStateChangedData]) -> None:
        """Update the availability when the backend appears or disappears."""
        self.async_write_ha_state()

    @callback
    def _async_startup_finished(self, hass: HomeAssistant) -> None:
        """Update the availability once every engine had the chance to load."""
        self.async_write_ha_state()

    @property
    def _backend(self) -> Backend | None:
        """Return the engine audio is forwarded to."""
        return async_resolve_backend(self.hass, self._backend_reference)

    @property
    def _debug_directory(self) -> Path:
        """Return where debug recordings of this entity are stored."""
        return Path(
            self.hass.config.path(DEBUG_DIRECTORY, self.entity_id.partition(".")[2])
        )

    @property
    def available(self) -> bool:
        """Return if the backend can be reached."""
        return self._backend is not None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Return the configuration and what happened to the last request."""
        backend = self._backend
        return {
            ATTR_BACKEND: (
                getattr(backend, "entity_id", None) or getattr(backend, "name", None)
            ),
            ATTR_PRESET: self._profile.preset,
            **self._last_request,
        }

    @property
    def supported_languages(self) -> list[str]:
        """Return the languages of the backend."""
        backend = self._backend
        return list(backend.supported_languages) if backend else []

    @property
    def supported_formats(self) -> list[AudioFormats]:
        """Return the formats of the backend that can be processed."""
        backend = self._backend
        return [
            item
            for item in (backend.supported_formats if backend else [])
            if not self._buffers or item == AudioFormats.WAV
        ]

    @property
    def supported_codecs(self) -> list[AudioCodecs]:
        """Return the codecs of the backend that can be processed."""
        backend = self._backend
        return [
            item
            for item in (backend.supported_codecs if backend else [])
            if not self._buffers or item == AudioCodecs.PCM
        ]

    @property
    def supported_bit_rates(self) -> list[AudioBitRates]:
        """Return the bit rates of the backend that can be processed."""
        backend = self._backend
        return [
            item
            for item in (backend.supported_bit_rates if backend else [])
            if not self._buffers or item == AudioBitRates.BITRATE_16
        ]

    @property
    def supported_sample_rates(self) -> list[AudioSampleRates]:
        """Return the sample rates of the backend the settings are valid for."""
        backend = self._backend
        processing = self._profile.processing
        return [
            item
            for item in (backend.supported_sample_rates if backend else [])
            if not self._buffers or processing.supports_sample_rate(int(item))
        ]

    @property
    def supported_channels(self) -> list[AudioChannels]:
        """Return the channel layouts of the backend that can be processed."""
        backend = self._backend
        return [
            item
            for item in (backend.supported_channels if backend else [])
            if not self._buffers or item == AudioChannels.CHANNEL_MONO
        ]

    @property
    def audio_processing(self) -> Any:
        """Return the input audio processing the backend asks for.

        The recording has to be complete before it can be analyzed, so the end
        of speech must be detected before the audio gets here.
        """
        if (backend := self._backend) is None:
            return super().audio_processing
        if not self._buffers:
            return backend.audio_processing
        return replace(backend.audio_processing, requires_external_vad=True)

    def _can_process(self, metadata: SpeechMetadata) -> bool:
        """Return if audio with this metadata can be analyzed and modified."""
        return (
            metadata.format == AudioFormats.WAV
            and metadata.codec == AudioCodecs.PCM
            and metadata.bit_rate == AudioBitRates.BITRATE_16
            and metadata.channel == AudioChannels.CHANNEL_MONO
        )

    def _prepare(self, original: bytes, sample_rate: int) -> _Prepared:
        """Analyze and process a recording. Runs in the executor."""
        try:
            container = split_wav(original)
            if container is None:
                result = self._processor.process(original, sample_rate)
                return _Prepared(result.audio, result)

            if not container.is_pcm16_mono:
                raise AudioProcessingError("Only 16-bit mono PCM can be processed")
            result = self._processor.process(container.pcm, container.sample_rate)
            if not result.processed:
                return _Prepared(original, result)
            return _Prepared(join_wav(container, result.audio), result)
        except AudioProcessingError as err:
            _LOGGER.warning(
                "%s: audio could not be processed, using the original audio: %s",
                self.entity_id,
                err,
            )
        except Exception:
            # Whatever goes wrong here must not take the voice assistant down.
            _LOGGER.exception(
                "%s: unexpected error while processing audio, using the original audio",
                self.entity_id,
            )
        return _Prepared(original, None, failed=True)

    async def async_process_audio_stream(
        self, metadata: SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> SpeechResult:
        """Preprocess an audio stream and let the backend transcribe it."""
        if (backend := self._backend) is None:
            _LOGGER.error(
                "%s: speech-to-text backend %s is not available",
                self.entity_id,
                self._backend_reference,
            )
            return SpeechResult(None, SpeechResultState.ERROR)

        if not self._buffers or not self._can_process(metadata):
            started = time.perf_counter()
            result = await backend.async_process_audio_stream(metadata, stream)
            decision = (
                DECISION_UNSUPPORTED_FORMAT
                if self._buffers
                else ProcessingMode.DISABLED.value
            )
            self._async_report(None, decision, started, False)
            return result

        iterator = aiter(stream)
        frame_bytes = SAMPLE_WIDTH * int(metadata.channel)
        chunks, complete = await _async_buffer(
            iterator, MAX_AUDIO_SECONDS * int(metadata.sample_rate) * frame_bytes
        )
        if not complete:
            _LOGGER.debug(
                "%s: recording is longer than %s s, forwarding it unprocessed",
                self.entity_id,
                MAX_AUDIO_SECONDS,
            )
            started = time.perf_counter()
            result = await backend.async_process_audio_stream(
                metadata, _async_replay(chunks, iterator)
            )
            self._async_report(None, DECISION_TOO_LONG, started, False)
            return result

        original = b"".join(chunks)
        del chunks
        prepared = await self.hass.async_add_executor_job(
            self._prepare, original, int(metadata.sample_rate)
        )

        started = time.perf_counter()
        result, fallback = await self._async_transcribe(
            backend, metadata, prepared, original
        )
        decision = (
            DECISION_ERROR
            if prepared.result is None
            else prepared.result.decision.value
        )
        self._async_report(prepared.result, decision, started, fallback)

        if self._profile.debug_recording:
            self._entry.async_create_background_task(
                self.hass,
                self._async_store_debug_recordings(
                    metadata, original, prepared.audio if prepared.processed else None
                ),
                "adaptive_stt_debug_recording",
            )
        return result

    async def _async_store_debug_recordings(
        self, metadata: SpeechMetadata, original: bytes, processed: bytes | None
    ) -> None:
        """Write the audio of a request to disk."""
        try:
            await self.hass.async_add_executor_job(
                _write_debug_recordings,
                self._debug_directory,
                dt_util.now().strftime("%Y%m%d-%H%M%S-%f"),
                metadata,
                original,
                processed,
            )
        except OSError as err:
            _LOGGER.warning(
                "%s: debug recording could not be stored: %s", self.entity_id, err
            )

    async def _async_transcribe(
        self,
        backend: Backend,
        metadata: SpeechMetadata,
        prepared: _Prepared,
        original: bytes,
    ) -> tuple[SpeechResult, bool]:
        """Let the backend transcribe. Return the result and if a retry was needed."""
        can_retry = prepared.processed and self._profile.fallback_to_original
        try:
            result = await backend.async_process_audio_stream(
                metadata, _async_chunks(prepared.audio)
            )
        except TimeoutError:
            raise
        except Exception:
            if not can_retry:
                raise
            _LOGGER.warning(
                "%s: backend failed on the processed audio, retrying with the "
                "original audio",
                self.entity_id,
                exc_info=True,
            )
        else:
            if not can_retry or _has_text(result):
                return result, False
            _LOGGER.debug(
                "%s: no text recognized in the processed audio, retrying with "
                "the original audio",
                self.entity_id,
            )

        return (
            await backend.async_process_audio_stream(metadata, _async_chunks(original)),
            True,
        )

    @callback
    def _async_report(
        self,
        result: ProcessingResult | None,
        decision: str,
        stt_started: float,
        fallback: bool,
    ) -> None:
        """Log what happened to a request and expose it as state attributes."""
        stt_ms = round((time.perf_counter() - stt_started) * 1000)
        analysis = result.analysis if result else None
        median_f0 = analysis.median_f0 if analysis else None
        processed = result is not None and result.processed
        audio_used = AUDIO_PROCESSED if processed and not fallback else AUDIO_ORIGINAL
        pitch_shift = result.pitch_shift if result else 0.0
        formant_ratio = result.formant_ratio if result else 1.0
        processing_ms = round(result.processing_seconds * 1000) if result else 0

        self._last_request = {
            ATTR_ENGINE: result.engine if result else None,
            ATTR_MEDIAN_F0: None if median_f0 is None else round(median_f0, 1),
            ATTR_ADAPTED_F0: (
                round(median_f0 * 2.0 ** (pitch_shift / 12.0), 1)
                if median_f0 is not None and audio_used == AUDIO_PROCESSED
                else None
            ),
            ATTR_DECISION: decision,
            ATTR_AUDIO_USED: audio_used,
            ATTR_PITCH_SHIFT: pitch_shift,
            ATTR_FORMANT_RATIO: formant_ratio,
            ATTR_PROCESSING_MS: processing_ms,
            ATTR_STT_MS: stt_ms,
            ATTR_FALLBACK_TRIGGERED: fallback,
        }
        self.async_write_ha_state()

        _LOGGER.debug(
            "%s: median F0 %s Hz, preset %s, decision %s, pitch shift %+.1f "
            "semitones, formant ratio %.2f, %s audio used, processing %s ms, "
            "speech-to-text %s ms, fallback triggered: %s",
            self.entity_id,
            "unknown" if median_f0 is None else f"{median_f0:.1f}",
            self._profile.preset,
            decision,
            pitch_shift,
            formant_ratio,
            audio_used,
            processing_ms,
            stt_ms,
            fallback,
        )
