"""Downloads the speech models into ..\\models (next to the src folder). Safe to re-run:
it resumes a broken download and skips what is already there."""
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
ASR = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
ITEMS = [
    # (kind, name, url, file that proves it is installed)
    ("archive", ASR, BASE + ASR + ".tar.bz2", MODELS_DIR / ASR / "model.int8.onnx"),
    ("file", "silero_vad.onnx", BASE + "silero_vad.onnx", MODELS_DIR / "silero_vad.onnx"),
]
UNNEEDED = ["model.onnx", "test_wavs", "export-onnx.py"]  # big float copy etc., not used


def download(url, dest):
    """Download with resume. Only returns when the whole file has arrived."""
    dest = Path(dest)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 61):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:      # server ignored resume: start over
                    have = 0
                length = int(r.headers.get("Content-Length", 0))
                total = have + length if length else 0
                with open(part, "ab" if have else "wb") as f:
                    done = have
                    while True:
                        block = r.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        if total:
                            print(f"\r  {done/1e6:7.0f} / {total/1e6:.0f} MB ({done*100//total}%)",
                                  end="", flush=True)
            if total and done < total:
                raise IOError(f"connection closed early at {done/1e6:.0f} of {total/1e6:.0f} MB")
            print()
            os.replace(part, dest)
            return
        except Exception as e:  # noqa: BLE001
            print(f"\n  connection problem ({e}); resuming, try {attempt}/60 ...")
    sys.exit("Download failed. Check your internet connection and run this script again.")


def unpack(archive, target):
    """Unpack a .tar.bz2; returns False if the archive is damaged."""
    try:
        with tarfile.open(archive, "r:bz2") as t:
            try:
                t.extractall(target, filter="data")
            except TypeError:  # older Python without the filter option
                t.extractall(target)
        return True
    except (EOFError, tarfile.TarError, OSError) as e:
        print(f"  archive is damaged ({e}); downloading it again ...")
        return False


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for kind, name, url, marker in ITEMS:
        if marker.exists():
            print(f"[ok] {name} already installed")
            continue
        print(f"Downloading {name} ...")
        if kind == "file":
            download(url, marker)
        else:
            archive = MODELS_DIR / (name + ".tar.bz2")
            for tries in range(3):
                if not archive.exists():
                    download(url, archive)
                print("  unpacking (can take a minute or two) ...")
                if unpack(archive, MODELS_DIR):
                    break
                archive.unlink(missing_ok=True)
                shutil.rmtree(MODELS_DIR / name, ignore_errors=True)
            else:
                sys.exit("Could not get a good copy of the model. Try again later.")
            archive.unlink(missing_ok=True)
            for junk in UNNEEDED:
                p = MODELS_DIR / name / junk
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                elif p.exists():
                    p.unlink()
        print(f"[ok] {name}")
    print("\nAll models ready in:", MODELS_DIR)


if __name__ == "__main__":
    main()
