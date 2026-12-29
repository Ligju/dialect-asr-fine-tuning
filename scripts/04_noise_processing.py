import argparse
import random
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

DEFAULT_RAW_DIR = Path(r"C:\Users\julia\jufo_speech_recognition\raw_background_noise")
DEFAULT_OUT_DIR = Path(r"C:\Users\julia\jufo_speech_recognition\background_noise_16k-wav")
TARGET_SR = 16000
CHUNK_SEC = 40.0
LAYERS_PER_MIX = 4
NUM_OUTPUT_MIXES = 8
SEED = 42
SUPPORTED_EXTS = {".m4a", ".wav", ".mp3", ".ogg", ".flac", ".aac"}


def load_as_16k_mono(file_path: Path) -> np.ndarray:
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(file_path), "-ac", "1", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(tmp_path)],
            check=True,
        )
        audio, _ = sf.read(tmp_path, dtype="float32")
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return audio


def rms_normalize(y: np.ndarray, target_rms: float = 0.05) -> np.ndarray:
    return y * (target_rms / (np.sqrt(np.mean(y ** 2)) + 1e-8))


def slice_into_chunks(y: np.ndarray, chunk_samples: int) -> list[np.ndarray]:
    if len(y) < int(15 * TARGET_SR):
        return []
    if len(y) < chunk_samples:
        repeats = (chunk_samples // len(y)) + 1
        return [rms_normalize(np.tile(y, repeats)[:chunk_samples])]
    return [rms_normalize(y[s : s + chunk_samples]) for s in range(0, len(y) - chunk_samples + 1, chunk_samples)]


def main():
    parser = argparse.ArgumentParser(description="Create layered 16kHz crowd-babble noise WAVs.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.raw_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXTS)
    if not files:
        print(f"No audio files found in {args.raw_dir}")
        return

    chunk_samples = int(CHUNK_SEC * TARGET_SR)
    chunks_by_source: dict[str, list[np.ndarray]] = defaultdict(list)
    for f in files:
        chunks = slice_into_chunks(load_as_16k_mono(f), chunk_samples)
        chunks_by_source[f.stem].extend(chunks)
        print(f"Loaded {f.name} -> {len(chunks)} chunk(s)")

    all_sources = [s for s, c in chunks_by_source.items() if c]
    for mix_idx in range(1, NUM_OUTPUT_MIXES + 1):
        chosen = random.sample(all_sources, LAYERS_PER_MIX) if len(all_sources) >= LAYERS_PER_MIX else random.choices(all_sources, k=LAYERS_PER_MIX)
        mix = np.zeros(chunk_samples, dtype=np.float32)
        for src in chosen:
            chunk = random.choice(chunks_by_source[src])
            mix += random.uniform(0.75, 1.05) * np.roll(chunk, random.randint(0, chunk_samples - 1))
        mix = (mix / (np.max(np.abs(mix)) + 1e-6) * 0.7).astype(np.float32)
        out_path = args.out_dir / f"dji_babble_mix_{mix_idx:02d}_16k.wav"
        sf.write(out_path, mix, TARGET_SR, subtype="PCM_16")
        print(f"Created {out_path.name}")


if __name__ == "__main__":
    main()