"""Find and resolve the speech-to-text engines Adaptive STT can forward to."""

from __future__ import annotations

from homeassistant.components import stt
from homeassistant.components.stt.const import DATA_PROVIDERS
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import entity_registry as er

from .const import DOMAIN

type Backend = stt.SpeechToTextEntity | stt.Provider


@callback
def async_backend_entity_id(hass: HomeAssistant, reference: str) -> str | None:
    """Return the entity ID a stored backend reference points to.

    None if the reference names a legacy provider or an unknown entity.
    """
    return er.async_resolve_entity_id(er.async_get(hass), reference)


@callback
def async_is_own_entity(hass: HomeAssistant, entity_id: str) -> bool:
    """Return if an entity belongs to this integration."""
    entry = er.async_get(hass).async_get(entity_id)
    return entry is not None and entry.platform == DOMAIN


@callback
def async_resolve_backend(hass: HomeAssistant, reference: str) -> Backend | None:
    """Return the engine for a stored backend reference.

    Entities of this integration are never returned, so a proxy can not end up
    forwarding to itself or to another proxy.
    """
    if entity_id := async_backend_entity_id(hass, reference):
        if async_is_own_entity(hass, entity_id):
            return None
        return stt.async_get_speech_to_text_entity(hass, entity_id)
    return stt.async_get_provider(hass, reference) if reference else None


@callback
def async_backend_name(hass: HomeAssistant, reference: str) -> str:
    """Return a name for a backend that can be shown to the user."""
    if entity_id := async_backend_entity_id(hass, reference):
        state = hass.states.get(entity_id)
        return f"{state.name} ({entity_id})" if state else entity_id
    return reference


@callback
def async_list_backends(hass: HomeAssistant) -> dict[str, str]:
    """Return references and names of all engines that can be used as backend.

    Entities are referenced by their registry ID where they have one, so
    renaming an entity does not break the link.
    """
    registry = er.async_get(hass)
    backends: dict[str, str] = {}

    for entity_id in sorted(hass.states.async_entity_ids(stt.DOMAIN)):
        if stt.async_get_speech_to_text_entity(hass, entity_id) is None:
            continue
        entry = registry.async_get(entity_id)
        if entry is not None and entry.platform == DOMAIN:
            continue
        reference = entry.id if entry is not None else entity_id
        backends[reference] = async_backend_name(hass, entity_id)

    for name in sorted(hass.data.get(DATA_PROVIDERS, {})):
        backends.setdefault(name, name)

    return backends
