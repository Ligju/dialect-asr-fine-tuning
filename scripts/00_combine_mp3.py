import argparse
import re
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

DEFAULT_AUDIO_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\audio")


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name.lower())]


def pick_files_and_output() -> tuple[list[Path], Path | None]:
    root = tk.Tk()
    root.withdraw()
    start_dir = str(DEFAULT_AUDIO_ROOT if DEFAULT_AUDIO_ROOT.exists() else Path.home())

    picked = filedialog.askopenfilenames(
        parent=root,
        title="Select MP3 Files to Combine",
        initialdir=start_dir,
        filetypes=[("MP3 Files", "*.mp3"), ("All Files", "*.*")],
    )
    if not picked:
        root.destroy()
        return [], None

    files = sorted((Path(p).resolve() for p in picked), key=natural_key)
    default_out = files[0].parent / f"{files[0].parent.name}_combined.mp3"

    out_str = filedialog.asksaveasfilename(
        parent=root,
        title="Save Combined MP3 As",
        initialdir=str(files[0].parent),
        initialfile=default_out.name,
        defaultextension=".mp3",
        filetypes=[("MP3 File", "*.mp3")],
    )
    root.destroy()
    return (files, Path(out_str).resolve()) if out_str else ([], None)


def combine_mp3s(files: list[Path], out_path: Path):
    files = [f.resolve() for f in files if f.resolve() != out_path.resolve()]
    if not files:
        raise RuntimeError("No input MP3 files to combine.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Combining {len(files)} MP3s -> {out_path.name}...")

    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "s16le", "-ar", "44100", "-ac", "2", "-i", "pipe:0",
            "-c:a", "libmp3lame", "-q:a", "2",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
    )

    try:
        for i, f in enumerate(files, start=1):
            print(f"[{i}/{len(files)}] {f.name}")
            dec = subprocess.run(
                [
                    "ffmpeg", "-v", "error",
                    "-i", str(f),
                    "-vn", "-sn", "-dn",
                    "-ac", "2", "-ar", "44100",
                    "-f", "s16le", "pipe:1",
                ],
                stdout=subprocess.PIPE,
                check=True,
            )
            enc.stdin.write(dec.stdout)
    finally:
        if enc.stdin:
            enc.stdin.close()
        ret = enc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg encoder failed with exit code {ret}")

    print(f"Done: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Combine multiple MP3s into one MP3.")
    parser.add_argument("inputs", nargs="*", type=Path, help="Folder of MP3s or list of MP3 files.")
    parser.add_argument("--out", type=Path, default=None, help="Output MP3 path.")
    args = parser.parse_args()

    if not args.inputs:
        files, out_path = pick_files_and_output()
        if not files or out_path is None:
            return
    elif len(args.inputs) == 1 and args.inputs[0].is_dir():
        folder = args.inputs[0].resolve()
        files = sorted(folder.glob("*.mp3"), key=natural_key)
        out_path = args.out or (folder / f"{folder.name}_combined.mp3")
    else:
        files = [p.resolve() for p in args.inputs]
        out_path = args.out or (files[0].parent / f"{files[0].parent.name}_combined.mp3")

    combine_mp3s(files, out_path)


if __name__ == "__main__":
    main()