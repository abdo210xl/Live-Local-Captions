"""
Local Mandarin/English live captions (Windows, CPU only).

Captures whatever your PC plays (browser audio included) through WASAPI loopback.
Each sentence is labelled by language: 中 (Mandarin) or EN (English), which tells
the two speakers apart when they speak different languages.
Live text is gray; when the speaker pauses, the sentence is finalized in white.
"""
import math
import os
import queue
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QVBoxLayout, QWidget,
)

from engine import Engine, SAMPLE_RATE

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BLOCK = SAMPLE_RATE // 10  # feed the engine 0.1 s at a time
DEFAULT_FONT = 12
MIN_FONT, MAX_FONT = 8, 80
LABELS = {"zh": ("中", "#f0b429"), "en": ("EN", "#4fc3f7")}


def lower_priority():
    """Run below normal priority so the browser/call stays smooth (Windows only)."""
    if os.name == "nt":
        try:
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
        except Exception:  # noqa: BLE001
            pass


# ----------------------------- audio capture --------------------------------
class LoopbackCapture:
    """Records system audio (what the speakers play) with PyAudioWPatch."""

    def __init__(self, out_queue):
        import pyaudiowpatch as pyaudio
        self.pa = pyaudio.PyAudio()
        self.pyaudio = pyaudio
        self.q = out_queue
        self.stream = None

        wasapi = self.pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        dev = self.pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
        if not dev.get("isLoopbackDevice"):
            for lb in self.pa.get_loopback_device_info_generator():
                if dev["name"] in lb["name"]:
                    dev = lb
                    break
            else:
                raise RuntimeError("No loopback device found for the default speakers.")
        self.dev = dev
        self.rate = int(dev["defaultSampleRate"])
        self.channels = int(dev["maxInputChannels"])

    def start(self):
        pa = self.pyaudio

        def callback(in_data, frame_count, time_info, status):
            data = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
            if self.channels > 1:
                data = data.reshape(-1, self.channels).mean(axis=1)
            self.q.put(data)
            return (None, pa.paContinue)

        self.stream = self.pa.open(
            format=pa.paInt16, channels=self.channels, rate=self.rate, input=True,
            input_device_index=self.dev["index"],
            frames_per_buffer=int(self.rate * 0.1), stream_callback=callback)
        self.stream.start_stream()

    def stop(self):
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None

    def close(self):
        self.stop()
        self.pa.terminate()


# ----------------------------- speech worker --------------------------------
class ASRWorker(QThread):
    partial = Signal(str, str)     # (language, live text)
    committed = Signal(str, str)   # (language, finished sentence)
    status = Signal(str)

    def __init__(self, capture_factory=LoopbackCapture):
        super().__init__()
        self.capture_factory = capture_factory
        self.audio_q = queue.Queue()
        self.running = True
        self.paused = False
        self.force_close = False
        self.capture = None

    def run(self):
        try:
            self.status.emit("Loading models...")
            engine = Engine(MODELS_DIR)
            self.capture = self.capture_factory(self.audio_q)
            self.capture.start()
            rate = self.capture.rate
            g = math.gcd(rate, SAMPLE_RATE)
            up, down = SAMPLE_RATE // g, rate // g
            self.status.emit("Listening to system audio...")
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            first = (str(e).splitlines() or [type(e).__name__])[0][:150]
            self.status.emit(f"Startup error: {first} (details in the Command Prompt window)")
            return

        buf = np.zeros(0, dtype=np.float32)
        while self.running:
            try:
                block = self.audio_q.get(timeout=0.2)
            except queue.Empty:
                block = None

            if self.force_close:
                self.force_close = False
                done = engine.force_end()
                self.partial.emit("", "")
                if done:
                    self.committed.emit(done[1], done[0])

            if block is None:
                continue
            if self.paused:
                buf = np.zeros(0, dtype=np.float32)
                continue

            if rate != SAMPLE_RATE:
                block = resample_poly(block, up, down).astype(np.float32)
            buf = np.concatenate([buf, block])
            while len(buf) >= BLOCK:
                chunk, buf = buf[:BLOCK], buf[BLOCK:]
                live, finals = engine.feed(chunk)
                for text, lang in finals:
                    self.committed.emit(lang, text)
                    self.partial.emit("", "")
                if live:
                    self.partial.emit(live[1], live[0])

        if self.capture:
            self.capture.close()

    def stop(self):
        self.running = False


# ----------------------------- caption window -------------------------------
class CaptionWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Live Captions")
        self.resize(900, 360)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)

        self.history = []       # (lang, text) finished sentences
        self.live = ("", "")    # (lang, text) in progress
        self.font_size = DEFAULT_FONT

        self.view = QTextEdit()
        self.view.setReadOnly(True)
        self.view.setStyleSheet("background:#111; color:#fff; border:0;")
        self._apply_font()

        self.status = QLabel("Starting...")
        self.status.setStyleSheet("color:#888;")
        self.status.setMaximumWidth(420)
        self.status.setWordWrap(True)

        self.btn_pause = QPushButton("Pause")
        self.btn_end = QPushButton("End sentence")
        self.btn_clear = QPushButton("Clear")
        self.btn_save = QPushButton("Save .txt")
        self.btn_minus = QPushButton("A-")
        self.btn_plus = QPushButton("A+")
        self.chk_top = QCheckBox("Always on top")
        self.chk_top.setChecked(True)

        bar = QHBoxLayout()
        for w in (self.btn_pause, self.btn_end, self.btn_clear, self.btn_save,
                  self.btn_minus, self.btn_plus, self.chk_top):
            bar.addWidget(w)
        bar.addStretch()
        bar.addWidget(self.status)

        layout = QVBoxLayout(self)
        layout.addWidget(self.view)
        layout.addLayout(bar)
        self.setStyleSheet("QWidget{background:#111;color:#ddd;}"
                           "QPushButton{background:#2a2a2a;padding:4px 10px;border:1px solid #444;}")

        self.worker = ASRWorker()
        self.worker.partial.connect(self.on_partial)
        self.worker.committed.connect(self.on_committed)
        self.worker.status.connect(self.set_status)
        self.worker.start()

        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_end.clicked.connect(self.end_sentence)
        self.btn_clear.clicked.connect(self.clear)
        self.btn_save.clicked.connect(self.save)
        self.btn_minus.clicked.connect(lambda: self.change_font(-2))
        self.btn_plus.clicked.connect(lambda: self.change_font(2))
        self.chk_top.toggled.connect(self.set_on_top)

    # --- actions
    def set_status(self, text):
        self.status.setText(text if len(text) <= 200 else text[:197] + "...")

    def toggle_pause(self):
        self.worker.paused = not self.worker.paused
        self.btn_pause.setText("Resume" if self.worker.paused else "Pause")
        self.status.setText("Paused" if self.worker.paused else "Listening to system audio...")

    def end_sentence(self):
        self.worker.force_close = True

    def clear(self):
        self.history.clear()
        self.live = ("", "")
        self.render()

    def save(self):
        name = datetime.now().strftime("captions_%Y%m%d_%H%M%S.txt")
        path, _ = QFileDialog.getSaveFileName(self, "Save transcript", name, "Text (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(f"[{LABELS.get(l, ('?',))[0]}] {t}" for l, t in self.history))

    def change_font(self, delta):
        self.font_size = max(MIN_FONT, min(MAX_FONT, self.font_size + delta))
        self._apply_font()

    def set_on_top(self, on):
        self.setWindowFlag(Qt.WindowStaysOnTopHint, on)
        self.show()

    def _apply_font(self):
        self.view.setFont(QFont("Microsoft YaHei", self.font_size))

    # --- worker signals
    def on_partial(self, lang, text):
        self.live = (lang, text)
        self.render()

    def on_committed(self, lang, text):
        self.history.append((lang, text))
        self.live = ("", "")
        self.render()

    @staticmethod
    def _tag(lang):
        name, color = LABELS.get(lang, ("?", "#888"))
        return f"<b style='color:{color}'>{name}</b>&nbsp;&nbsp;"

    def render(self):
        html = "".join(f"<p style='margin:0 0 10px 0'>{self._tag(l)}{self._esc(t)}</p>"
                       for l, t in self.history)
        lang, text = self.live
        if text:
            html += f"<p style='color:#888;margin:0'>{self._tag(lang)}{self._esc(text)}</p>"
        self.view.setHtml(html)
        self.view.moveCursor(QTextCursor.End)

    @staticmethod
    def _esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def closeEvent(self, event):
        self.worker.stop()
        self.worker.wait(3000)
        event.accept()


def main():
    lower_priority()
    app = QApplication(sys.argv)
    win = CaptionWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
