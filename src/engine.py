"""Local speech engine: Silero VAD + SenseVoice-Small (sherpa-onnx). No window code in here."""
import re
import time
from pathlib import Path

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16000
ASR_DIR = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
VAD_FILE = "silero_vad.onnx"

# ---- tuning knobs -----------------------------------------------------------
PAUSE_SECONDS = 0.7          # silence that ends a sentence (longer = fewer splits)
MAX_SENTENCE_SECONDS = 20    # force-close very long speech
VAD_THRESHOLD = 0.45         # lower = more sensitive to quiet voices
PREVIEW = True               # show live gray text while someone is talking
PREVIEW_MIN_INTERVAL = 1.2   # seconds between live updates (never faster than this)
PREVIEW_CPU_SHARE = 0.35     # live updates may use at most ~this share of one core
PRE_ROLL_SECONDS = 0.4       # audio kept from just before speech starts
NUM_THREADS = 2              # keep low so the browser stays smooth

_TAG = re.compile(r"<\|[^|]*\|>")


def _lang(tag):
    """'<|zh|>' -> 'zh'. Cantonese counts as Chinese for labelling."""
    m = re.search(r"<\|([a-z]+)\|>", tag or "")
    code = m.group(1) if m else ""
    return "zh" if code in ("zh", "yue") else code or "?"


class Engine:
    def __init__(self, models_dir, num_threads=NUM_THREADS, pause_seconds=PAUSE_SECONDS):
        models_dir = Path(models_dir)
        a = models_dir / ASR_DIR
        needed = [a / "model.int8.onnx", a / "tokens.txt", models_dir / VAD_FILE]
        missing = [str(f) for f in needed if not f.exists()]
        if missing:
            raise FileNotFoundError(
                "Model files missing. Run download_models.py first.\n" + "\n".join(missing))

        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(a / "model.int8.onnx"), tokens=str(a / "tokens.txt"),
            num_threads=num_threads, use_itn=True, language="auto")

        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(models_dir / VAD_FILE)
        vad_cfg.silero_vad.threshold = VAD_THRESHOLD
        vad_cfg.silero_vad.min_silence_duration = pause_seconds
        vad_cfg.silero_vad.min_speech_duration = 0.25
        vad_cfg.silero_vad.max_speech_duration = MAX_SENTENCE_SECONDS
        vad_cfg.sample_rate = SAMPLE_RATE
        self.vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)

        self.pre = []            # recent blocks while idle
        self.cur = []            # blocks of the sentence in progress
        self.speaking = False
        self.next_preview = 0.0
        self.last_text = ""

    # ---- decoding
    def _decode(self, samples):
        t0 = time.time()
        st = self.rec.create_stream()
        st.accept_waveform(SAMPLE_RATE, samples.astype(np.float32))
        self.rec.decode_stream(st)
        r = st.result
        text = _TAG.sub("", r.text).strip()
        return text, _lang(r.lang), time.time() - t0

    def _reset_sentence(self):
        self.cur = []
        self.speaking = False
        self.next_preview = 0.0
        self.last_text = ""

    # ---- main entry
    def feed(self, samples):
        """samples: float32 mono 16 kHz (~0.1 s).
        Returns (live, finals): live = (text, lang) or None; finals = [(text, lang), ...]"""
        samples = samples.astype(np.float32)
        self.vad.accept_waveform(samples)

        if self.vad.is_speech_detected():
            if not self.speaking:
                self.speaking = True
                self.cur = list(self.pre)
            self.cur.append(samples)
        else:
            keep = int(PRE_ROLL_SECONDS * 10)
            self.pre = (self.pre + [samples])[-keep:]

        finals = []
        while not self.vad.empty():
            seg = np.array(self.vad.front.samples, dtype=np.float32)
            self.vad.pop()
            text, lang, _ = self._decode(seg)
            if text:
                finals.append((text, lang))
            self._reset_sentence()
        if finals:
            return None, finals

        live = None
        if PREVIEW and self.speaking and time.time() >= self.next_preview:
            audio = np.concatenate(self.cur)
            if len(audio) >= int(0.8 * SAMPLE_RATE):
                text, lang, took = self._decode(audio)
                # wait long enough that previews use only a fraction of the CPU
                self.next_preview = time.time() + max(PREVIEW_MIN_INTERVAL,
                                                      took / PREVIEW_CPU_SHARE)
                if text and text != self.last_text:
                    self.last_text = text
                    live = (text, lang)
        return live, []

    def force_end(self):
        """Close the sentence in progress now (the 'End sentence' button). Returns (text, lang) or None."""
        self.vad.flush()
        out = None
        while not self.vad.empty():
            seg = np.array(self.vad.front.samples, dtype=np.float32)
            self.vad.pop()
            text, lang, _ = self._decode(seg)
            if text:
                out = (text, lang)
        if out is None and self.cur:
            text, lang, _ = self._decode(np.concatenate(self.cur))
            out = (text, lang) if text else None
        self._reset_sentence()
        return out
