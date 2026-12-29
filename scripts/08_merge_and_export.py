import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import librosa
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

RUNS_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\runs")


def pick_adapter_dir() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    chosen = filedialog.askdirectory(
        parent=root,
        title="Select lora_adapter Folder to Merge",
        initialdir=str(RUNS_ROOT if RUNS_ROOT.exists() else Path.home()),
    )
    root.destroy()
    return Path(chosen) if chosen else None


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into a standalone Whisper model.")
    parser.add_argument("--adapter", type=Path, default=None, help="Path to lora_adapter folder (GUI picker if omitted).")
    parser.add_argument("--base-model", type=str, default="openai/whisper-small")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder (defaults to <run>/merged_hf).")
    parser.add_argument("--test-audio", type=Path, default=None, help="Optional WAV to sanity-check CPU inference.")
    args = parser.parse_args()

    adapter_dir = args.adapter or pick_adapter_dir()
    if adapter_dir is None or not adapter_dir.exists():
        print("No valid adapter directory selected.")
        return

    out_dir = args.out_dir or (adapter_dir.parent / "merged_hf")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Merging {adapter_dir} into {args.base_model} (CPU float32)...")
    processor = WhisperProcessor.from_pretrained(args.base_model, language="de", task="transcribe")
    base_model = WhisperForConditionalGeneration.from_pretrained(args.base_model, dtype=torch.float32)
    merged_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()

    merged_model.generation_config.language = "de"
    merged_model.generation_config.task = "transcribe"
    merged_model.generation_config.forced_decoder_ids = None

    merged_model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    print(f"Saved standalone model to: {out_dir}")

    if args.test_audio and args.test_audio.exists():
        audio, sr = sf.read(args.test_audio, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        feats = processor(audio, sampling_rate=16000, return_tensors="pt").input_features
        forced = processor.get_decoder_prompt_ids(language="de", task="transcribe")
        with torch.no_grad():
            ids = merged_model.generate(feats, forced_decoder_ids=forced)
        print("CPU test transcript:", processor.batch_decode(ids, skip_special_tokens=True)[0].strip())


if __name__ == "__main__":
    main()