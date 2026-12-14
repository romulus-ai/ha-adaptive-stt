# Changelog

## 0.1.0

First release.

- Speech-to-text entity that forwards to any speech-to-text engine set up in
  Home Assistant, including legacy providers.
- Local pitch analysis and independent pitch, formant and duration changes,
  implemented with NumPy. Praat-Parselmouth is used if it is installed.
- Presets Gentle, Balanced and Strong, and an expert mode for every parameter.
- Adaptive processing by median pitch, with a fallback to the original audio.
- Preview chart that shows where voices sit with and without adaptation.
- Optional volume normalization, high-pass and low-pass filter.
- Debug logging, state attributes for the last request and optional debug
  recordings.
- Benchmark tool for existing WAV files.
- User interface in English and German.
