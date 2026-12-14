# Adaptive STT for Home Assistant

Adaptive STT is a custom integration that sits in front of a speech-to-text
engine you already use in Home Assistant. It measures the pitch of every voice
command and, if the voice is high-pitched, lowers pitch and formants before the
audio reaches the engine. The aim is better recognition of children's voices
and other high voices, which most speech recognition models have heard far less
of than adult voices.

- Works with any speech-to-text engine that is set up in Home Assistant, for
  example Whisper, Parakeet, Mistral or other Wyoming or cloud engines.
- The backend keeps its own configuration and credentials. Nothing in Home
  Assistant Core or in other integrations has to be changed.
- All audio processing happens locally on your Home Assistant machine.
- Set up and changed entirely in the user interface, in English and German.
- Several instances with different settings can run side by side.

The pitch is used purely as an acoustic criterion. The integration does not
try to identify a speaker, an age or a gender.

> The presets are experimental starting points. They are not scientifically
> validated optimal values. Use the [benchmark tool](#benchmark-tool) to find
> out what helps with your voices and your engine.

## How it works

```text
Assist pipeline ──► Adaptive STT entity ──► your speech-to-text engine
                    1. buffer the recording
                    2. measure the median pitch (F0)
                    3. high pitch: shift pitch and formants
                       low or unreliable pitch: keep the original
                    4. forward the audio
                    5. no text or an error: retry once with the original
```

Each Adaptive STT entry adds one `stt` entity. Select it as the speech-to-text
engine of a voice assistant under **Settings → Voice assistants**. It offers
the languages of its backend.

## Where does a voice end up?

The chart shows typical ranges of adult and children's voices, and where they
are after processing. The upper rows are the voices as they are, the lower rows
after adaptation. Only voices at or above the threshold are changed, so adult
voices stay where they are.

![Voice ranges with the Balanced preset](docs/images/voice-ranges-balanced.svg)

| Preset | A voice at 300 Hz ends up at | Highest pitch that still lands in the adult range (up to 255 Hz) | Formants |
|---|---:|---:|---:|
| Gentle | 267 Hz | 286 Hz | −5 % |
| Balanced | 238 Hz | 321 Hz | −15 % |
| Strong | 212 Hz | 361 Hz | −25 % |

<details>
<summary>Charts for Gentle and Strong</summary>

![Voice ranges with the Gentle preset](docs/images/voice-ranges-gentle.svg)

![Voice ranges with the Strong preset](docs/images/voice-ranges-strong.svg)

</details>

The same chart is shown as a preview before settings are saved, calculated for
the values you entered. When you change the settings of an existing entity, it
marks the voice that entity measured last, so you can see where a real voice
from your household lands. The text in the chart follows the language of
Home Assistant, not the language of your user profile.

The ranges are rough textbook values: about 85 to 155 Hz for men, 165 to 255 Hz
for women and 250 to 400 Hz for children, with formants of women about 10 to
25 % and of children about 25 to 50 % above those of men. Real voices vary.

## Requirements

- Home Assistant 2025.7 or newer. The test suite passes on 2025.7.2, 2026.1.2
  and 2026.10.4, and 2026.12.2 was checked by hand with a real Assist pipeline.
- At least one speech-to-text engine that is already set up.
- NumPy, which Home Assistant already ships.

### Praat-Parselmouth is optional

The processing is implemented with NumPy alone. It follows the methods Praat
uses: autocorrelation pitch detection and pitch-synchronous overlap-add
resynthesis, with the formants moved by resampling.

[Praat-Parselmouth](https://github.com/YannickJadoul/Parselmouth) is used
instead if it can be imported. It is not a requirement, because it can not be
installed on Home Assistant OS or in the Home Assistant container: version
0.4.7 has no wheels for musl-based Linux and none for 64-bit ARM, and it is not
in the Home Assistant wheel repository. NumPy has wheels for both AMD64 and
ARM64 there.

The state attribute `engine` of an entity tells you which one is in use. Both
engines are covered by the same tests. On two test recordings at 16 kHz the
NumPy engine reached the target pitch as precisely as Praat and added less
jitter, at about four times the processing time. Parselmouth is licensed under
the GPL, version 3 or later.

## Installation

### HACS

1. Open HACS, choose **⋮ → Custom repositories**.
2. Add `https://github.com/romulus-ai/ha-adaptive-stt` with the type
   **Integration**.
3. Install **Adaptive STT** and restart Home Assistant.

### Manual

Download `adaptive_stt.zip` from the
[latest release](https://github.com/romulus-ai/ha-adaptive-stt/releases/latest),
unpack it into `config/custom_components/adaptive_stt` and restart Home
Assistant.

## Setup

1. Go to **Settings → Devices & services → Add integration** and choose
   **Adaptive STT**.
2. Enter a name, choose the backend and a preset.
3. Check the preview and save.
4. Select the new entity as speech-to-text engine of your voice assistant.

To change backend, preset or expert settings later, open the integration and
choose **Configure**. Add the integration again for another instance, for
example one per backend or one with stronger settings for a child's room.

Entities of Adaptive STT are not offered as backend, so a proxy can never
forward to itself or to another proxy.

## Presets

| Parameter | Gentle | Balanced | Strong |
|---|---:|---:|---:|
| Adaptive processing | yes | yes | yes |
| F0 threshold | 260 Hz | 260 Hz | 260 Hz |
| Pitch shift | −2 semitones | −4 semitones | −6 semitones |
| Formant ratio | 0.95 | 0.85 | 0.75 |
| Duration factor | 1.0 | 1.0 | 1.0 |
| Volume normalization | off | off | off |
| Audio filters | off | off | off |
| Fallback to original | on | on | on |

Gentle is the default. An entity that uses a preset follows the preset: if a
later version changes the values, the entity changes with it.

## Expert mode

Expert mode makes every parameter available. It starts from one of the presets
or from your current expert settings. You can also open a preset in expert
mode from its preview.

| Parameter | Range | Default | Meaning |
|---|---|---|---|
| Processing mode | Disabled, Always, Adaptive | Adaptive | Adaptive processes recordings whose median pitch reaches the threshold. Always processes everything. Disabled forwards the stream untouched and unbuffered. |
| F0 activation threshold | 100 to 500 Hz | 260 Hz | Median pitch from which adaptive mode processes a recording. |
| F0 analysis floor | 60 to 250 Hz | 75 Hz | Lowest pitch the analysis looks for. |
| F0 analysis ceiling | 400 to 1000 Hz | 600 Hz | Highest pitch the analysis looks for. |
| Pitch shift | −12 to +12 semitones | preset | Changes the pitch without changing the speaking rate. |
| Formant ratio | 0.60 to 1.40 | preset | Scales the resonances of the vocal tract independently of the pitch. |
| Duration factor | 0.75 to 1.50 | 1.0 | Above 1 slows speech down, below 1 speeds it up. |
| Volume normalization | on, off | off | Scales processed audio to the target RMS. |
| Target RMS | −40 to −10 dBFS | −20 dBFS | Level for the volume normalization. |
| High-pass filter | off, or 50 to 300 Hz | off | Leave the field empty to turn the filter off. |
| Low-pass filter | off, or 3000 to 7500 Hz | off | Leave the field empty to turn the filter off. |
| Fallback to original audio | on, off | on | Retry once with the original if processed audio fails or yields no text. |
| Debug audio recording | on, off | off | Store original and processed audio as WAV files. |

The settings are validated together. The threshold has to lie between the
analysis floor and ceiling, and a low-pass cutoff must stay below 95 % of half
the sample rate. An entity only offers the sample rates of its backend that
its settings are valid for. With a 7500 Hz low-pass, for example, 8 kHz and
11 kHz are no longer offered.

## What is processed and what is not

- Processing needs 16-bit mono PCM in a WAV container or as a raw stream,
  which is what Assist sends. The entity only offers those formats of its
  backend. In disabled mode it offers everything the backend supports.
- Audio is kept as it is when the pitch is below the threshold, when too
  little of the recording is voiced to trust the measurement, or when the
  recording is shorter than about 80 ms.
- Filters and volume normalization are part of the processing. Audio that is
  forwarded as original is never filtered or normalized.
- Recordings longer than 30 seconds are forwarded unprocessed. Nothing more is
  buffered from that point on, which bounds memory use and processing time.
- If processing fails for any reason, the original audio is sent and the
  problem is logged. The voice assistant keeps working.
- The recording has to be complete before it can be analyzed. The entity
  therefore asks Assist to detect the end of speech, and a backend that
  transcribes while you speak only starts once you have finished. Processing
  itself took about 25 ms for four seconds of speech on a desktop CPU.
- Processed audio has the same sample rate and, unless you change the duration
  factor, the same length as the recording. A WAV header is kept and its size
  fields are updated.

## Debugging

**Debug logging.** Choose **Enable debug logging** on the integration page.
Every request then logs the median pitch, the preset, the pitch and formant
correction, whether original or processed audio was used, processing time,
speech-to-text time and whether the fallback was triggered.

**State attributes.** The entity shows the same information for the last
request: `median_f0`, `adapted_f0`, `decision`, `audio_used`, `pitch_shift`,
`formant_ratio`, `processing_ms`, `stt_ms`, `fallback_triggered` and `engine`.
These attributes are not written to the recorder history. In disabled mode
`stt_ms` includes the time you were speaking, because the audio is streamed.

**Debug recordings.** Off by default. When turned on in expert mode, the
original and, if it differs, the processed audio of every request are stored
in `config/adaptive_stt_debug/<entity>/`. The newest 100 files are kept. A
warning is logged at startup for as long as the option is on.

## Benchmark tool

`tools/benchmark.py` processes existing WAV files with every preset. It runs
without Home Assistant and needs only NumPy.

```sh
python tools/benchmark.py recordings/*.wav -o processed
```

It writes one WAV file per preset and prints the measured pitch before and
after and the processing time. Add `--force` to process recordings below the
threshold too, and `--engine numpy` or `--engine parselmouth` to choose the
engine.

To compare recognition quality and latency, let a speech-to-text engine of
your Home Assistant transcribe every variant:

```sh
export HA_TOKEN=<long-lived access token>
python tools/benchmark.py recordings/*.wav \
    --ha-url http://homeassistant.local:8123 \
    --stt-engine stt.faster_whisper --language de --csv results.csv
```

Use the backend here, not an Adaptive STT entity. If a text file with the
expected sentence lies next to a recording, `kitchen.txt` for `kitchen.wav`,
the word error rate is reported as well.

## Development

The pinned test requirements need Python 3.14.

```sh
python3.14 -m venv .venv
.venv/bin/pip install -r requirements_test.txt
.venv/bin/pytest
.venv/bin/ruff check . && .venv/bin/ruff format --check .
python tools/render_charts.py   # after changing a preset or the chart
```

A release is published by pushing a tag `v<version>` that matches the version
in `manifest.json`.

## License

[MIT](LICENSE)
