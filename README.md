# Live Captions: Mandarin and English, fully local

Real-time captions for whatever your Windows PC is playing: a browser call, a video, a webinar. Every sentence is labeled **中** (Mandarin) or **EN** (English). It runs on the CPU, needs no GPU and no account, and **no audio leaves your computer**.

Built for interpreters and translators who need to read what was just said while working in a browser-based call portal.

<!-- Add a demo video or GIF here -->

## What it does

- Captures system audio (the sound your speakers play), so it works with any browser tab or app
- Shows live gray text while someone talks, then a final white sentence with punctuation when they pause
- Labels each sentence by language, which separates an English speaker from a Mandarin speaker
- Always-on-top window with adjustable font size, pause, clear, and save to `.txt`
- Light on resources: about 500 MB of memory, and it runs at low priority so the call stays smooth

## Use cases

- **Consecutive interpreting:** read the sentence the speaker just finished, then interpret it
- **Remote calls and meetings** in a browser where you have no built-in captions
- **Language learners:** follow Mandarin videos and lectures with punctuated text
- **Accessibility:** captions for hard-of-hearing users on any audio your PC plays
- **Note-taking:** save a rough transcript of a talk or webinar

## Requirements

- Windows 10 or 11, 64-bit
- **Python 3.11** (3.13 and 3.14 are untested; use 3.11.9 from [python.org](https://www.python.org/downloads/windows/))
- A CPU with at least 2 cores; about 500 MB of free memory
- Internet for the first setup only (packages and about 230 MB of models)

## Setup

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it anywhere.
2. Double-click **`src\setup.bat`** once. It creates the environment, installs the packages, and downloads the models into `models\`.
3. Double-click **`src\run.bat`** to start.

**If Windows shows a warning** ("Windows protected your PC") when you run a `.bat` file, that's Windows being cautious about any script downloaded from the internet. To avoid it, right-click the downloaded ZIP, choose **Properties**, tick **Unblock**, click OK, and only then unzip. Or click **More info**, then **Run anyway**. You can read both scripts first; they're short.

<details>
<summary>Prefer not to run the scripts? Do it manually</summary>

Open Command Prompt in the `src` folder and run:

```
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python download_models.py
python app.py
```

Next time, skip the first, third and fourth commands.
</details>

If the model download is slow or fails, you can download the archive in your browser
(`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2` from the
[sherpa-onnx asr-models release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models)),
put it in the `models` folder, and run `setup.bat` again. It unpacks the file instead of downloading it.

To use it on another PC, copy the folder **without** `src\venv` and run `setup.bat` there. If `models\` is already filled, the model download is skipped.

## Using it

1. Set the output device you listen on (speakers or headphones) as the **Windows default** before starting. The app captures that device.
2. Start the app, then start your call or video. Captions appear within a second or two.
3. Buttons: **Pause**, **End sentence** (closes the current sentence now), **Clear**, **Save .txt**, **A- / A+** for text size, and **Always on top**.

The app captures all sound the default device plays, not just one tab, so mute other apps while you use it.

## Tuning

Settings are at the top of `src\engine.py`:

| Setting | What it does |
|---|---|
| `PAUSE_SECONDS` | Pause that ends a sentence. Longer means fewer mid-sentence splits. |
| `VAD_THRESHOLD` | Lower hears quieter voices. |
| `PREVIEW` | `False` turns off the gray live text and uses much less CPU. |
| `PREVIEW_MIN_INTERVAL`, `PREVIEW_CPU_SHARE` | How often and how heavily the live text updates. |
| `MAX_SENTENCE_SECONDS` | Splits very long speech so each decode stays short. |
| `NUM_THREADS` | CPU threads used. Raise it on PCs with spare cores. |

## How it works

System audio is captured through WASAPI loopback, cut into sentences by a voice-activity detector (Silero VAD), and transcribed by SenseVoice-Small, which also reports the spoken language. Inference runs through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) on the CPU.

## Limitations

- Windows only
- Labels come from the **language**, not the voice: two people speaking the same language get the same label, and overlapping speech is not separated
- Sentences that mix both languages get one label
- Accuracy has not been benchmarked. Test it on your own audio before relying on it, and expect mistakes with accents, noise, and rare terms
- Very noisy audio can be misread as another language

## Credits

- [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) speech model
- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) runtime and model packaging
- [Silero VAD](https://github.com/snakers4/silero-vad) voice-activity detection
- [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) for Windows loopback capture
- [PySide6](https://doc.qt.io/qtforpython-6/) for the window

Models are downloaded from their original sources and are not part of this repository. Check each project's license for its terms of use.

## License

MIT, see [LICENSE](LICENSE). This covers this repository's code only, not the downloaded models.
