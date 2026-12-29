import argparse
import wave
from collections import defaultdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

try:
    import soundfile as sf
except ImportError:
    sf = None

DEFAULT_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\audio")


def wav_duration(path: Path) -> float:
    if sf is not None:
        return float(sf.info(str(path)).duration)
    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def fmt_duration(sec: float) -> str:
    total = int(round(sec))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def pick_folder() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    chosen = filedialog.askdirectory(
        parent=root,
        title="Select Folder Containing .wav Clips",
        initialdir=str(DEFAULT_ROOT if DEFAULT_ROOT.exists() else Path.home()),
    )
    root.destroy()
    return Path(chosen) if chosen else None


def main():
    parser = argparse.ArgumentParser(description="Check total duration of .wav clips in a folder.")
    parser.add_argument("folder", nargs="?", type=Path, help="Folder to scan (GUI picker if omitted).")
    args = parser.parse_args()

    folder = args.folder or pick_folder()
    if folder is None or not folder.exists():
        return
    folder = folder.resolve()

    wavs = sorted(folder.rglob("*.wav"))
    if not wavs:
        print(f"No .wav files found in {folder}")
        return

    by_group: dict[str, list[float]] = defaultdict(list)
    all_durs: list[float] = []

    for w in wavs:
        d = wav_duration(w)
        all_durs.append(d)
        rel = w.relative_to(folder)
        group = rel.parts[0] if len(rel.parts) > 1 else "."
        by_group[group].append(d)

    if len(by_group) > 1:
        print(f"\nBreakdown in {folder}:")
        for group in sorted(by_group):
            durs = by_group[group]
            print(f"  {group:30s} {len(durs):5d} clips | {fmt_duration(sum(durs))} ({sum(durs)/60:.1f} min)")

    total = sum(all_durs)
    print(f"\nFolder: {folder}")
    print(f"Clips:  {len(all_durs)}")
    print(f"Total:  {fmt_duration(total)} ({total/60:.1f} min / {total/3600:.2f} h)")
    print(f"Min / Avg / Max: {min(all_durs):.2f}s / {total/len(all_durs):.2f}s / {max(all_durs):.2f}s")


if __name__ == "__main__":
    main()