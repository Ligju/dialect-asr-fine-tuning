import argparse
import json
import os
import random
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import librosa
import numpy as np
import soundfile as sf
from tqdm import tqdm
from audiomentations import (
    AddBackgroundNoise,
    AddGaussianSNR,
    BandPassFilter,
    Compose,
    Gain,
    PitchShift,
    TimeStretch,
)

AUDIO_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\audio")
NOISE_DIR = Path(r"C:\Users\julia\jufo_speech_recognition\background_noise_16k-wav")
TRAINING_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\training_set")
CONFIG_PATH = Path.home() / ".whisper_clip_reviewer.json"

TARGET_SR = 16000
NUM_AUG_COPIES = 2
MAX_DURATION_SEC = 29.5
MIN_DURATION_SEC = 0.25
SEED = 42
NOISY_SOURCE_KEYWORDS = ["kabarett", "stage", "auftritt", "live"]


def load_last_dir() -> Path:
    if CONFIG_PATH.exists():
        try:
            p = Path(json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("last_dir", ""))
            if p.exists():
                return p
        except Exception:
            pass
    return AUDIO_ROOT if AUDIO_ROOT.exists() else Path.home()


def pick_source_folder() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    chosen = filedialog.askdirectory(
        parent=root,
        title="Select Cleaned Audio Folder to Augment (e.g. mm_podcast_8)",
        initialdir=str(load_last_dir()),
    )
    root.destroy()
    return Path(chosen) if chosen else None


def resolve_wav_path(raw_path: str, source_dir: Path) -> Path | None:
    p = Path(raw_path)
    if p.exists():
        return p.resolve()
    for base in (source_dir, source_dir / "clips_v2", source_dir / "clips"):
        for cand in (base / p, base / p.name):
            if cand.exists():
                return cand.resolve()
    return None


def build_augmenters(noise_dir: Path | None, pitch_semitones: float):
    has_noise = noise_dir is not None and noise_dir.exists() and any(noise_dir.rglob("*.wav"))
    if has_noise:
        noise_files = list(noise_dir.rglob("*.wav"))
        print(f"[Info] Using {len(noise_files)} noise WAV(s) from {noise_dir}")
        noise_steps = [
            AddBackgroundNoise(sounds_path=str(noise_dir), min_snr_db=12.0, max_snr_db=25.0, p=0.65),
            AddGaussianSNR(min_snr_db=18.0, max_snr_db=32.0, p=0.20),
        ]
    else:
        print("[Warning] No WAVs found in NOISE_DIR; using AddGaussianSNR only.")
        noise_steps = [AddGaussianSNR(min_snr_db=15.0, max_snr_db=30.0, p=0.6)]

    pitch_noisy = min(1.5, pitch_semitones)
    aug_clean = Compose([
        TimeStretch(min_rate=0.90, max_rate=1.10, leave_length_unchanged=False, p=0.5),
        PitchShift(min_semitones=-pitch_semitones, max_semitones=pitch_semitones, p=0.5),
        *noise_steps,
        Gain(min_gain_db=-6.0, max_gain_db=6.0, p=0.5),
        BandPassFilter(min_center_freq=1000.0, max_center_freq=2500.0, p=0.2),
    ])
    aug_noisy = Compose([
        TimeStretch(min_rate=0.92, max_rate=1.08, leave_length_unchanged=False, p=0.5),
        PitchShift(min_semitones=-pitch_noisy, max_semitones=pitch_noisy, p=0.5),
        Gain(min_gain_db=-4.0, max_gain_db=4.0, p=0.5),
    ])
    return aug_clean, aug_noisy


def process_folder(source_dir: Path, aug_clean, aug_noisy, overwrite: bool = True):
    name = source_dir.name
    if "test" in name.lower():
        raise ValueError(f"Safety stop: '{name}' looks like a test set! Never augment test data.")

    input_manifest = source_dir / "manifest_v2.jsonl"
    if not input_manifest.exists():
        input_manifest = source_dir / "manifest.jsonl"
    if not input_manifest.exists():
        raise FileNotFoundError(f"No manifest_v2.jsonl or manifest.jsonl in {source_dir}")

    out_dir = TRAINING_ROOT / name
    output_manifest = out_dir / "manifest_augmented.jsonl"
    if output_manifest.exists() and not overwrite:
        print(f"[{name}] Already augmented, skipping (pass --overwrite to redo).")
        return

    aug_wav_dir = out_dir / "wavs_augmented"
    aug_wav_dir.mkdir(parents=True, exist_ok=True)

    entries = [json.loads(line) for line in input_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_entries = [e for e in entries if e.get("keep", True) is True]
    print(f"\n[{name}] Loaded {len(valid_entries)} keep=True clips (out of {len(entries)}).")

    out_entries, skipped_missing, skipped_dur = [], 0, 0
    for entry in tqdm(valid_entries, desc=f"Augmenting {name}"):
        wav_path = resolve_wav_path(entry.get("audio", ""), source_dir)
        if wav_path is None:
            skipped_missing += 1
            continue

        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != TARGET_SR:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
            sr = TARGET_SR

        dur = len(audio) / sr
        if dur < MIN_DURATION_SEC or dur > MAX_DURATION_SEC:
            skipped_dur += 1
            continue

        orig_entry = dict(entry)
        orig_entry["audio"] = str(wav_path)
        orig_entry["augmented"] = False
        orig_entry["episode"] = name
        out_entries.append(orig_entry)

        is_noisy = any(kw in str(wav_path).lower() for kw in NOISY_SOURCE_KEYWORDS)
        augmenter = aug_noisy if is_noisy else aug_clean

        for i in range(NUM_AUG_COPIES):
            aug_audio = augmenter(samples=audio, sample_rate=sr)
            if (len(aug_audio) / sr) > MAX_DURATION_SEC:
                aug_audio = audio
            aug_audio = np.clip(aug_audio, -0.99, 0.99).astype(np.float32)

            aug_path = (aug_wav_dir / f"{wav_path.stem}_aug{i}.wav").resolve()
            sf.write(aug_path, aug_audio, sr, subtype="PCM_16")

            new_entry = dict(entry)
            new_entry["audio"] = str(aug_path)
            new_entry["augmented"] = True
            new_entry["aug_index"] = i
            new_entry["orig_audio"] = str(wav_path)
            new_entry["episode"] = name
            new_entry["duration"] = round(len(aug_audio) / sr, 3)
            out_entries.append(new_entry)

    tmp_manifest = output_manifest.with_suffix(".jsonl.tmp")
    with tmp_manifest.open("w", encoding="utf-8") as f:
        for item in out_entries:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    os.replace(tmp_manifest, output_manifest)
    print(f"[{name}] Wrote {len(out_entries)} entries -> {output_manifest} (skipped missing: {skipped_missing}, dur: {skipped_dur})")


def main():
    parser = argparse.ArgumentParser(description="Offline audio augmentation into training_set/.")
    parser.add_argument("--sources", nargs="+", type=Path, help="One or more source folders to augment.")
    parser.add_argument("--all", action="store_true", help="Augment all non-test folders in audio/ not yet augmented.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite already-augmented folders when using --all.")
    parser.add_argument("--pitch", type=float, default=2.0, help="Max semitone pitch shift for clean audio.")
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    if args.all:
        folders = sorted(
            d for d in AUDIO_ROOT.iterdir()
            if d.is_dir() and "test" not in d.name.lower() and ((d / "manifest_v2.jsonl").exists() or (d / "manifest.jsonl").exists())
        )
        overwrite = args.overwrite
    elif args.sources:
        folders = [p.resolve() for p in args.sources]
        overwrite = True
    else:
        picked = pick_source_folder()
        if not picked:
            return
        folders = [picked.resolve()]
        overwrite = True

    aug_clean, aug_noisy = build_augmenters(NOISE_DIR, args.pitch)
    for folder in folders:
        process_folder(folder, aug_clean, aug_noisy, overwrite=overwrite)


if __name__ == "__main__":
    main()