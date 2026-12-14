"""Config flow for Adaptive STT."""

from __future__ import annotations

from typing import Any

import voluptuous as vol

from homeassistant.components.stt import DOMAIN as STT_DOMAIN
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigEntryBaseFlow,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.const import CONF_NAME
from homeassistant.core import callback
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers.selector import (
    BooleanSelector,
    NumberSelector,
    NumberSelectorConfig,
    NumberSelectorMode,
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TextSelector,
)

from .audio_processor import (
    DURATION_FACTOR_RANGE,
    F0_CEILING_RANGE,
    F0_FLOOR_RANGE,
    F0_THRESHOLD_RANGE,
    FORMANT_RATIO_RANGE,
    HIGH_PASS_RANGE,
    LOW_PASS_RANGE,
    PITCH_SHIFT_RANGE,
    TARGET_RMS_RANGE,
    InvalidSettingsError,
    ProcessingMode,
)
from .backend import async_backend_name, async_list_backends, async_resolve_backend
from .const import (
    ATTR_MEDIAN_F0,
    CONF_BACKEND,
    CONF_DEBUG_RECORDING,
    CONF_DURATION_FACTOR,
    CONF_EXPERT_BASE,
    CONF_F0_CEILING,
    CONF_F0_FLOOR,
    CONF_F0_THRESHOLD,
    CONF_FALLBACK_TO_ORIGINAL,
    CONF_FORMANT_RATIO,
    CONF_HIGH_PASS,
    CONF_LOW_PASS,
    CONF_NORMALIZE_VOLUME,
    CONF_PITCH_SHIFT,
    CONF_PRESET,
    CONF_PROCESSING_MODE,
    CONF_TARGET_RMS,
    DEFAULT_NAME,
    DOMAIN,
    EXPERT_BASE_CURRENT,
)
from .presets import (
    DEFAULT_PRESET,
    PRESET_EXPERT,
    PRESETS,
    profile_from_options,
    profile_to_options,
)
from .voice_chart import (
    ADULT_F0_RANGE,
    EXAMPLE_F0,
    adapted_f0,
    adult_range_limit,
    render_svg,
    svg_data_uri,
)

# The sample rate Assist uses. Settings are checked against it if the backend
# is not loaded and can not be asked.
_DEFAULT_SAMPLE_RATE = 16000


def _number(
    limits: tuple[float, float],
    step: float,
    unit: str | None = None,
    *,
    slider: bool = False,
) -> NumberSelector:
    """Return a selector for a number within limits."""
    config = NumberSelectorConfig(
        min=limits[0],
        max=limits[1],
        step=step,
        mode=NumberSelectorMode.SLIDER if slider else NumberSelectorMode.BOX,
    )
    if unit is not None:
        config["unit_of_measurement"] = unit
    return NumberSelector(config)


def _select(options: list[str], translation_key: str) -> SelectSelector:
    """Return a selector for one of a few translated choices."""
    return SelectSelector(
        SelectSelectorConfig(
            options=options,
            translation_key=translation_key,
            mode=SelectSelectorMode.LIST,
        )
    )


EXPERT_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_PROCESSING_MODE): _select(
            [
                ProcessingMode.ADAPTIVE.value,
                ProcessingMode.ALWAYS.value,
                ProcessingMode.DISABLED.value,
            ],
            CONF_PROCESSING_MODE,
        ),
        vol.Required(CONF_F0_THRESHOLD): _number(F0_THRESHOLD_RANGE, 1, "Hz"),
        vol.Required(CONF_F0_FLOOR): _number(F0_FLOOR_RANGE, 1, "Hz"),
        vol.Required(CONF_F0_CEILING): _number(F0_CEILING_RANGE, 1, "Hz"),
        vol.Required(CONF_PITCH_SHIFT): _number(PITCH_SHIFT_RANGE, 0.5, slider=True),
        vol.Required(CONF_FORMANT_RATIO): _number(
            FORMANT_RATIO_RANGE, 0.01, slider=True
        ),
        vol.Required(CONF_DURATION_FACTOR): _number(
            DURATION_FACTOR_RANGE, 0.01, slider=True
        ),
        vol.Required(CONF_NORMALIZE_VOLUME, default=False): BooleanSelector(),
        vol.Required(CONF_TARGET_RMS): _number(
            TARGET_RMS_RANGE, 1, "dBFS", slider=True
        ),
        vol.Optional(CONF_HIGH_PASS): _number(HIGH_PASS_RANGE, 1, "Hz"),
        vol.Optional(CONF_LOW_PASS): _number(LOW_PASS_RANGE, 1, "Hz"),
        vol.Required(CONF_FALLBACK_TO_ORIGINAL, default=True): BooleanSelector(),
        vol.Required(CONF_DEBUG_RECORDING, default=False): BooleanSelector(),
    }
)

_EXPERT_KEYS = tuple(str(key) for key in EXPERT_SCHEMA.schema)


class _ProfileFlow(ConfigEntryBaseFlow):
    """Steps shared by the config flow and the options flow."""

    _first_step: str
    _with_name: bool

    def __init__(self) -> None:
        """Initialize the flow."""
        super().__init__()
        self._name: str = DEFAULT_NAME
        self._options: dict[str, Any] = {}
        self._expert_values: dict[str, Any] | None = None
        self._replaced_preset: str | None = None

    def _measured_f0(self) -> float | None:
        """Return the median pitch of the last recording, if there was one."""
        return None

    def _stored_expert_values(self) -> dict[str, Any]:
        """Return the expert settings entered or saved so far."""
        return {key: self._options[key] for key in _EXPERT_KEYS if key in self._options}

    async def _async_step_basics(
        self, user_input: dict[str, Any] | None
    ) -> ConfigFlowResult:
        """Choose the backend and a preset."""
        backends = async_list_backends(self.hass)
        current = self._options.get(CONF_BACKEND)
        if current is not None and current not in backends:
            # Keep a backend that is not loaded right now selectable, so saving
            # other settings does not replace it.
            backends = {current: async_backend_name(self.hass, current), **backends}
        if not backends:
            return self.async_abort(reason="no_backends")

        if user_input is not None:
            if self._with_name:
                self._name = user_input[CONF_NAME]
            self._replaced_preset = self._options.get(CONF_PRESET)
            self._options[CONF_BACKEND] = user_input[CONF_BACKEND]
            self._options[CONF_PRESET] = user_input[CONF_PRESET]
            if user_input[CONF_PRESET] == PRESET_EXPERT:
                return await self.async_step_expert_base()
            return await self.async_step_preview()

        schema: dict[vol.Marker, Any] = {}
        if self._with_name:
            schema[vol.Required(CONF_NAME, default=self._name)] = TextSelector()
        schema[vol.Required(CONF_BACKEND, default=current or next(iter(backends)))] = (
            SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(value=reference, label=name)
                        for reference, name in backends.items()
                    ],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            )
        )
        schema[
            vol.Required(
                CONF_PRESET, default=self._options.get(CONF_PRESET, DEFAULT_PRESET)
            )
        ] = _select([*PRESETS, PRESET_EXPERT], CONF_PRESET)
        return self.async_show_form(
            step_id=self._first_step, data_schema=vol.Schema(schema)
        )

    async def async_step_expert_base(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Choose the values the expert settings start from."""
        stored = self._stored_expert_values()
        if user_input is not None:
            base = user_input[CONF_EXPERT_BASE]
            self._expert_values = (
                stored
                if base == EXPERT_BASE_CURRENT
                else profile_to_options(PRESETS[base])
            )
            return await self.async_step_expert()

        choices = [*PRESETS]
        if stored:
            choices.insert(0, EXPERT_BASE_CURRENT)
        # Suggest what was in use until now: the preset that is being left, or
        # the expert settings if they were active.
        default = choices[0]
        if self._replaced_preset in PRESETS:
            default = self._replaced_preset
        return self.async_show_form(
            step_id="expert_base",
            data_schema=vol.Schema(
                {
                    vol.Required(CONF_EXPERT_BASE, default=default): _select(
                        choices, CONF_EXPERT_BASE
                    )
                }
            ),
        )

    async def async_step_customize(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Continue in expert mode with the values of the chosen preset."""
        self._expert_values = profile_to_options(profile_from_options(self._options))
        return await self.async_step_expert()

    async def async_step_expert(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Set every parameter individually."""
        errors: dict[str, str] = {}
        if user_input is not None:
            # Sliders can deliver values like 0.8500000238418579.
            user_input = {
                key: round(value, 2) if isinstance(value, float) else value
                for key, value in user_input.items()
            }
            options = {
                CONF_BACKEND: self._options[CONF_BACKEND],
                CONF_PRESET: PRESET_EXPERT,
                **user_input,
            }
            errors = self._expert_errors(options)
            if not errors:
                self._options = options
                self._expert_values = None
                return await self.async_step_preview()
            values = user_input
        else:
            values = (
                self._expert_values
                or self._stored_expert_values()
                or profile_to_options(PRESETS[DEFAULT_PRESET])
            )

        return self.async_show_form(
            step_id="expert",
            data_schema=self.add_suggested_values_to_schema(EXPERT_SCHEMA, values),
            errors=errors,
        )

    def _expert_errors(self, options: dict[str, Any]) -> dict[str, str]:
        """Check expert settings, also against what the backend accepts."""
        try:
            processing = profile_from_options(options).processing
        except InvalidSettingsError as err:
            return {err.issue.field: err.issue.code}

        if processing.mode is ProcessingMode.DISABLED:
            return {}

        sample_rates = [_DEFAULT_SAMPLE_RATE]
        if backend := async_resolve_backend(self.hass, options[CONF_BACKEND]):
            sample_rates = [int(rate) for rate in backend.supported_sample_rates]
        if not sample_rates or any(
            processing.supports_sample_rate(rate) for rate in sample_rates
        ):
            return {}
        issue = processing.issues(max(sample_rates))[0]
        return {issue.field: issue.code}

    async def async_step_preview(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Show what the settings do to voices before they are saved."""
        profile = profile_from_options(self._options)
        processing = profile.processing
        measured = self._measured_f0()
        voice = measured if measured is not None else EXAMPLE_F0
        limit = adult_range_limit(processing)
        chart = render_svg(
            processing, language=self.hass.config.language, measured_f0=measured
        )
        return self.async_show_menu(
            step_id="preview",
            menu_options=[
                "finish",
                "expert" if profile.preset == PRESET_EXPERT else "customize",
                self._first_step,
            ],
            description_placeholders={
                "chart": f"![Voice ranges]({svg_data_uri(chart)})",
                "voice_f0": f"{voice:.0f}",
                "adapted_f0": f"{adapted_f0(voice, processing):.0f}",
                "adult_limit": "-" if limit is None else f"{limit:.0f} Hz",
                "adult_max": f"{ADULT_F0_RANGE[1]:.0f}",
            },
        )

    async def async_step_finish(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Save the settings."""
        raise NotImplementedError


class AdaptiveSTTConfigFlow(_ProfileFlow, ConfigFlow, domain=DOMAIN):
    """Set up a new Adaptive STT entity."""

    VERSION = 1

    _first_step = "user"
    _with_name = True

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> AdaptiveSTTOptionsFlow:
        """Return the flow that changes the settings afterwards."""
        return AdaptiveSTTOptionsFlow()

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Choose name, backend and preset."""
        return await self._async_step_basics(user_input)

    async def async_step_finish(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Create the config entry."""
        return self.async_create_entry(title=self._name, data={}, options=self._options)


class AdaptiveSTTOptionsFlow(_ProfileFlow, OptionsFlow):
    """Change the settings of an Adaptive STT entity."""

    _first_step = "init"
    _with_name = False

    def _measured_f0(self) -> float | None:
        """Return the median pitch of the last recording, if there was one."""
        entity_id = er.async_get(self.hass).async_get_entity_id(
            STT_DOMAIN, DOMAIN, self.config_entry.entry_id
        )
        if entity_id is None or (state := self.hass.states.get(entity_id)) is None:
            return None
        value = state.attributes.get(ATTR_MEDIAN_F0)
        return float(value) if isinstance(value, (int, float)) else None

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Choose backend and preset."""
        if not self._options:
            self._options = dict(self.config_entry.options)
        return await self._async_step_basics(user_input)

    async def async_step_finish(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Store the options."""
        return self.async_create_entry(data=self._options)
