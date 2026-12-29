import argparse
import json
import re
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import librosa
import soundfile as sf

DEFAULT_AUDIO_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\audio")
CONFIG_PATH = Path.home() / ".whisper_clip_reviewer.json"
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
NOISE_ONLY_RE = re.compile(r"^[\s\[\(（【*♪\-–—.,!?;:…\"'„“”‚‘’]+$")


def load_last_dir() -> Path:
    if CONFIG_PATH.exists():
        try:
            p = Path(json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("last_dir", ""))
            if p.exists():
                return p
        except Exception:
            pass
    return DEFAULT_AUDIO_ROOT if DEFAULT_AUDIO_ROOT.exists() else Path.home()


def save_last_dir(folder: Path):
    try:
        CONFIG_PATH.write_text(json.dumps({"last_dir": str(folder)}, indent=2), encoding="utf-8")
    except Exception:
        pass


def pick_folder() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    chosen = filedialog.askdirectory(
        parent=root,
        title="Select Audio Source Folder (with audio + WhisperX .json)",
        initialdir=str(load_last_dir()),
    )
    root.destroy()
    if not chosen:
        return None
    folder = Path(chosen)
    save_last_dir(folder)
    return folder


def find_inputs(folder: Path) -> tuple[Path, Path]:
    jsons = sorted(p for p in folder.glob("*.json") if p.is_file())
    if not jsons:
        raise FileNotFoundError(f"No WhisperX .json file found in {folder}")
    audios = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not audios:
        raise FileNotFoundError(f"No source audio file found in {folder}")

    for j in jsons:
        for a in audios:
            if j.stem == a.stem:
                return a, j
    return audios[0], jsons[0]


def seg_bounds(seg: dict) -> tuple[float, float] | None:
    words = [
        w for w in (seg.get("words") or [])
        if isinstance(w, dict) and w.get("start") is not None and w.get("end") is not None
    ]
    if words:
        s, e = float(words[0]["start"]), float(words[-1]["end"])
        if e > s:
            return s, e
    if seg.get("start") is not None and seg.get("end") is not None:
        s, e = float(seg["start"]), float(seg["end"])
        if e > s:
            return s, e
    return None


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def build_merged_chunks(segments: list[dict], min_dur: float, target_dur: float, max_dur: float, max_gap: float) -> list[dict]:
    chunks, cur = [], None
    for seg in segments:
        text = clean_text(seg.get("text", ""))
        bounds = seg_bounds(seg)
        if not text or NOISE_ONLY_RE.match(text) or bounds is None:
            continue

        s, e = bounds
        speaker = seg.get("speaker")
        if cur is None:
            cur = {"start": s, "end": e, "texts": [text], "speaker": speaker, "seg_count": 1}
            continue

        gap = s - cur["end"]
        proj_dur = e - cur["start"]
        same_spk = cur["speaker"] is None or speaker is None or cur["speaker"] == speaker
        can_merge = (
            same_spk
            and gap <= max_gap
            and proj_dur <= max_dur
            and (proj_dur <= target_dur or (cur["end"] - cur["start"]) < min_dur)
        )
        if can_merge:
            cur["end"] = max(cur["end"], e)
            cur["texts"].append(text)
            cur["seg_count"] += 1
        else:
            chunks.append(cur)
            cur = {"start": s, "end": e, "texts": [text], "speaker": speaker, "seg_count": 1}

    if cur is not None:
        chunks.append(cur)
    return chunks


def main():
    parser = argparse.ArgumentParser(description="Slice WhisperX JSON + audio into clips_v2 and manifest_v2.jsonl.")
    parser.add_argument("folder", nargs="?", type=Path, help="Source folder (opens GUI picker if omitted).")
    parser.add_argument("--prefix", type=str, default=None, help="Clip filename prefix (defaults to folder name).")
    parser.add_argument("--min-dur", type=float, default=3.0)
    parser.add_argument("--target-dur", type=float, default=14.0)
    parser.add_argument("--max-dur", type=float, default=26.0)
    parser.add_argument("--max-gap", type=float, default=1.2)
    parser.add_argument("--pad-before", type=float, default=0.35)
    parser.add_argument("--pad-after", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing manifest_v2.jsonl.")
    args = parser.parse_args()

    used_gui = args.folder is None
    folder = args.folder or pick_folder()
    if folder is None:
        return
    folder = folder.resolve()

    manifest_path = folder / "manifest_v2.jsonl"
    if manifest_path.exists() and not args.overwrite:
        if used_gui:
            root = tk.Tk()
            root.withdraw()
            ok = messagebox.askyesno(
                "Overwrite?",
                f"{manifest_path.name} already exists in {folder.name}.\nOverwrite it?",
            )
            root.destroy()
            if not ok:
                return
        else:
            raise FileExistsError(f"{manifest_path} already exists. Pass --overwrite to replace it.")

    audio_path, whisperx_json = find_inputs(folder)
    out_dir = folder / "clips_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = args.prefix or re.sub(r"[^a-zA-Z0-9_-]+", "_", folder.name).strip("_") or "clip"
    print(f"Loading {audio_path.name} + {whisperx_json.name}...")

    y, sr = librosa.load(audio_path, sr=16000, mono=True)
    total_sec = len(y) / sr
    data = json.loads(whisperx_json.read_text(encoding="utf-8"))
    merged_chunks = build_merged_chunks(
        data.get("segments", []), args.min_dur, args.target_dur, args.max_dur, args.max_gap
    )

    kept = 0
    with manifest_path.open("w", encoding="utf-8") as out_f:
        for ch in merged_chunks:
            start = max(0.0, ch["start"] - args.pad_before)
            end = min(total_sec, ch["end"] + args.pad_after)
            dur = end - start
            if dur < args.min_dur or dur > args.max_dur:
                continue

            sentence = " ".join(ch["texts"]).strip()
            if not sentence or NOISE_ONLY_RE.match(sentence):
                continue

            clip_file = (out_dir / f"{prefix}_{kept:04d}.wav").resolve()
            sf.write(clip_file, y[int(start * sr) : int(end * sr)], sr, subtype="PCM_16")
            record = {
                "audio": str(clip_file),
                "sentence": sentence,
                "duration": round(dur, 2),
                "speaker": ch["speaker"],
                "merged_segments": ch["seg_count"],
                "keep": True,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Done. Wrote {kept} clips to {out_dir} and manifest to {manifest_path}")


if __name__ == "__main__":
    main()