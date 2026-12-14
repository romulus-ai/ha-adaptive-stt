"""Constants for the Adaptive STT integration."""

from __future__ import annotations

from typing import Final

DOMAIN: Final = "adaptive_stt"
DEFAULT_NAME: Final = "Adaptive STT"

CONF_BACKEND: Final = "backend"
CONF_PRESET: Final = "preset"
CONF_EXPERT_BASE: Final = "expert_base"

CONF_PROCESSING_MODE: Final = "processing_mode"
CONF_F0_THRESHOLD: Final = "f0_threshold"
CONF_F0_FLOOR: Final = "f0_floor"
CONF_F0_CEILING: Final = "f0_ceiling"
CONF_PITCH_SHIFT: Final = "pitch_shift"
CONF_FORMANT_RATIO: Final = "formant_ratio"
CONF_DURATION_FACTOR: Final = "duration_factor"
CONF_NORMALIZE_VOLUME: Final = "normalize_volume"
CONF_TARGET_RMS: Final = "target_rms"
CONF_HIGH_PASS: Final = "high_pass"
CONF_LOW_PASS: Final = "low_pass"
CONF_FALLBACK_TO_ORIGINAL: Final = "fallback_to_original"
CONF_DEBUG_RECORDING: Final = "debug_recording"

EXPERT_BASE_CURRENT: Final = "current"

# Recordings longer than this are forwarded without processing, so memory use
# and processing time stay bounded.
MAX_AUDIO_SECONDS: Final = 30

FORWARD_CHUNK_BYTES: Final = 4096

DEBUG_DIRECTORY: Final = "adaptive_stt_debug"
MAX_DEBUG_FILES: Final = 100

ATTR_BACKEND: Final = "backend"
ATTR_PRESET: Final = "preset"
ATTR_ENGINE: Final = "engine"
ATTR_MEDIAN_F0: Final = "median_f0"
ATTR_ADAPTED_F0: Final = "adapted_f0"
ATTR_DECISION: Final = "decision"
ATTR_AUDIO_USED: Final = "audio_used"
ATTR_PITCH_SHIFT: Final = "pitch_shift"
ATTR_FORMANT_RATIO: Final = "formant_ratio"
ATTR_PROCESSING_MS: Final = "processing_ms"
ATTR_STT_MS: Final = "stt_ms"
ATTR_FALLBACK_TRIGGERED: Final = "fallback_triggered"

AUDIO_ORIGINAL: Final = "original"
AUDIO_PROCESSED: Final = "processed"

# Outcomes in addition to those of the audio processor.
DECISION_ERROR: Final = "error"
DECISION_TOO_LONG: Final = "too_long"
DECISION_UNSUPPORTED_FORMAT: Final = "unsupported_format"
