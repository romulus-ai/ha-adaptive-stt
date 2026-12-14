"""The Adaptive STT integration."""

from __future__ import annotations

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryError

from .presets import Profile, profile_from_options

PLATFORMS = [Platform.STT]

type AdaptiveSTTConfigEntry = ConfigEntry[Profile]


async def async_setup_entry(hass: HomeAssistant, entry: AdaptiveSTTConfigEntry) -> bool:
    """Set up Adaptive STT from a config entry."""
    try:
        entry.runtime_data = profile_from_options(entry.options)
    except ValueError as err:
        raise ConfigEntryError(f"Invalid settings: {err}") from err

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload_entry))
    return True


async def async_unload_entry(
    hass: HomeAssistant, entry: AdaptiveSTTConfigEntry
) -> bool:
    """Unload a config entry."""
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def _async_reload_entry(
    hass: HomeAssistant, entry: AdaptiveSTTConfigEntry
) -> None:
    """Apply changed settings."""
    await hass.config_entries.async_reload(entry.entry_id)
