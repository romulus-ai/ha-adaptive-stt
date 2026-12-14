"""Fixtures for the Adaptive STT tests."""

from __future__ import annotations

from collections.abc import AsyncIterable, Generator
from typing import Any

import pytest
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    MockModule,
    MockPlatform,
    mock_config_flow,
    mock_integration,
    mock_platform,
)

from custom_components.adaptive_stt.const import CONF_BACKEND, CONF_PRESET, DOMAIN
from homeassistant.components import stt
from homeassistant.config_entries import ConfigEntry, ConfigFlow
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.setup import async_setup_component

BACKEND_DOMAIN = "mock_backend"
BACKEND_ENTITY_ID = "stt.mock_backend"
LEGACY_DOMAIN = "mock_legacy"
ENTITY_ID = "stt.adaptive_stt"
RECOGNIZED = "turn on the kitchen light"


class BackendBehavior:
    """What a mocked speech-to-text engine supports, receives and answers."""

    def __init__(self) -> None:
        """Initialize the behavior."""
        self.languages = ["de", "en"]
        self.formats = [stt.AudioFormats.WAV, stt.AudioFormats.OGG]
        self.codecs = [stt.AudioCodecs.PCM, stt.AudioCodecs.OPUS]
        self.bit_rates = [stt.AudioBitRates.BITRATE_8, stt.AudioBitRates.BITRATE_16]
        self.sample_rates = [
            stt.AudioSampleRates.SAMPLERATE_8000,
            stt.AudioSampleRates.SAMPLERATE_16000,
        ]
        self.channels = [
            stt.AudioChannels.CHANNEL_MONO,
            stt.AudioChannels.CHANNEL_STEREO,
        ]
        self.received: list[bytes] = []
        self.received_chunks: list[list[bytes]] = []
        self.metadata: list[stt.SpeechMetadata] = []
        self.streams: list[AsyncIterable[bytes]] = []
        # Outcomes of the next calls. Once used up, calls succeed.
        self.outcomes: list[stt.SpeechResult | Exception] = []

    async def process(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        """Consume a stream and answer."""
        chunks = [chunk async for chunk in stream]
        self.streams.append(stream)
        self.metadata.append(metadata)
        self.received_chunks.append(chunks)
        self.received.append(b"".join(chunks))
        if not self.outcomes:
            return stt.SpeechResult(RECOGNIZED, stt.SpeechResultState.SUCCESS)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _SupportedMixin:
    """Supported audio of a mocked engine."""

    behavior: BackendBehavior

    @property
    def supported_languages(self) -> list[str]:
        """Return the supported languages."""
        return self.behavior.languages

    @property
    def supported_formats(self) -> list[stt.AudioFormats]:
        """Return the supported formats."""
        return self.behavior.formats

    @property
    def supported_codecs(self) -> list[stt.AudioCodecs]:
        """Return the supported codecs."""
        return self.behavior.codecs

    @property
    def supported_bit_rates(self) -> list[stt.AudioBitRates]:
        """Return the supported bit rates."""
        return self.behavior.bit_rates

    @property
    def supported_sample_rates(self) -> list[stt.AudioSampleRates]:
        """Return the supported sample rates."""
        return self.behavior.sample_rates

    @property
    def supported_channels(self) -> list[stt.AudioChannels]:
        """Return the supported channels."""
        return self.behavior.channels

    async def async_process_audio_stream(
        self, metadata: stt.SpeechMetadata, stream: AsyncIterable[bytes]
    ) -> stt.SpeechResult:
        """Process an audio stream."""
        return await self.behavior.process(metadata, stream)


class MockBackendEntity(_SupportedMixin, stt.SpeechToTextEntity):
    """A speech-to-text entity of another integration."""

    _attr_name = "Mock backend"

    def __init__(self, behavior: BackendBehavior, unique_id: str | None) -> None:
        """Initialize the entity."""
        self.behavior = behavior
        self._attr_unique_id = unique_id


class MockLegacyProvider(_SupportedMixin, stt.Provider):
    """A speech-to-text engine set up the way it was done before entities."""

    def __init__(self, behavior: BackendBehavior) -> None:
        """Initialize the provider."""
        self.behavior = behavior


class _BackendFlow(ConfigFlow):
    """Config flow of the mocked backend integration."""


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations: None) -> None:
    """Let Home Assistant load the integration under test."""


@pytest.fixture(autouse=True)
def backend_flow(hass: HomeAssistant) -> Generator[None]:
    """Register the config flow of the mocked backend integration."""
    mock_platform(hass, f"{BACKEND_DOMAIN}.config_flow")
    with mock_config_flow(BACKEND_DOMAIN, _BackendFlow):
        yield


@pytest.fixture
def behavior() -> BackendBehavior:
    """Return the behavior of the mocked backend."""
    return BackendBehavior()


async def setup_backend(
    hass: HomeAssistant, behavior: BackendBehavior, unique_id: str | None = "backend"
) -> MockConfigEntry:
    """Set up an integration that provides a speech-to-text entity."""

    async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
        await hass.config_entries.async_forward_entry_setups(entry, [Platform.STT])
        return True

    async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
        return await hass.config_entries.async_unload_platforms(entry, [Platform.STT])

    async def async_setup_platform_entry(
        hass: HomeAssistant,
        entry: ConfigEntry,
        async_add_entities: AddConfigEntryEntitiesCallback,
    ) -> None:
        async_add_entities([MockBackendEntity(behavior, unique_id)])

    mock_integration(
        hass,
        MockModule(
            BACKEND_DOMAIN,
            async_setup_entry=async_setup_entry,
            async_unload_entry=async_unload_entry,
        ),
    )
    mock_platform(
        hass,
        f"{BACKEND_DOMAIN}.stt",
        MockPlatform(async_setup_entry=async_setup_platform_entry),
    )
    entry = MockConfigEntry(domain=BACKEND_DOMAIN)
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


@pytest.fixture
async def backend(hass: HomeAssistant, behavior: BackendBehavior) -> MockConfigEntry:
    """Set up the mocked backend entity."""
    return await setup_backend(hass, behavior)


@pytest.fixture
async def legacy_backend(hass: HomeAssistant, behavior: BackendBehavior) -> None:
    """Set up a mocked legacy speech-to-text provider."""

    async def async_get_engine(
        hass: HomeAssistant, config: Any, discovery_info: Any = None
    ) -> MockLegacyProvider:
        return MockLegacyProvider(behavior)

    platform = MockPlatform()
    platform.async_get_engine = async_get_engine
    mock_integration(hass, MockModule(LEGACY_DOMAIN))
    mock_platform(hass, f"{LEGACY_DOMAIN}.stt", platform)
    assert await async_setup_component(
        hass, stt.DOMAIN, {stt.DOMAIN: {"platform": LEGACY_DOMAIN}}
    )
    await hass.async_block_till_done()


def backend_reference(hass: HomeAssistant, entity_id: str = BACKEND_ENTITY_ID) -> str:
    """Return how the config flow refers to a backend entity."""
    entry = er.async_get(hass).async_get(entity_id)
    return entry.id if entry is not None else entity_id


async def setup_adaptive(
    hass: HomeAssistant,
    backend: str | None = None,
    *,
    title: str = "Adaptive STT",
    expect_loaded: bool = True,
    **options: Any,
) -> MockConfigEntry:
    """Set up an Adaptive STT entry that forwards to the mocked backend."""
    options.setdefault(CONF_PRESET, "balanced")
    entry = MockConfigEntry(
        domain=DOMAIN,
        title=title,
        data={},
        options={CONF_BACKEND: backend or backend_reference(hass), **options},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id) is expect_loaded
    await hass.async_block_till_done()
    return entry
