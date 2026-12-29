import argparse
import json
import re
from pathlib import Path
import tkinter as tk
from tkinter import filedialog

import jiwer
import librosa
import soundfile as sf
import torch
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

AUDIO_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition\audio")
RESULTS_DIR = Path(r"C:\Users\julia\jufo_speech_recognition\results")


def normalize_for_wer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\säöüß]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def pick_manifest() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    chosen_dir = filedialog.askdirectory(
        parent=root,
        title="Select Folder Containing Evaluation Manifest (e.g. mm_podcast_22_test-only)",
        initialdir=str(AUDIO_ROOT if AUDIO_ROOT.exists() else Path.home()),
    )
    root.destroy()
    if not chosen_dir:
        return None
    folder = Path(chosen_dir)
    for name in ("manifest_v2.jsonl", "manifest.jsonl", "manifest_augmented.jsonl"):
        if (folder / name).exists():
            return folder / name
    cands = sorted(folder.glob("*.jsonl"))
    return cands[0] if cands else None


def resolve_audio_path(raw_path: str, manifest_dir: Path) -> Path | None:
    p = Path(raw_path)
    if p.exists():
        return p
    for cand in (manifest_dir / p.name, manifest_dir / "clips_v2" / p.name, manifest_dir / "wavs_augmented" / p.name):
        if cand.exists():
            return cand
    return None


def load_eval_records(manifest_path: Path, include_augmented: bool = False) -> list[dict]:
    records = []
    manifest_dir = manifest_path.parent
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("keep", True):
            continue
        if not include_augmented and rec.get("augmented", False):
            continue
        sentence = (rec.get("sentence") or "").strip()
        audio_path = resolve_audio_path(rec.get("audio", ""), manifest_dir)
        if sentence and audio_path is not None:
            rec["audio"] = str(audio_path)
            records.append(rec)
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate base Whisper or LoRA adapter WER on a manifest.")
    parser.add_argument("--manifest", type=Path, default=None, help="Eval .jsonl manifest (GUI picker if omitted).")
    parser.add_argument("--model", type=str, default="openai/whisper-small")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional LoRA adapter directory to evaluate.")
    parser.add_argument("--language", type=str, default="de")
    parser.add_argument("--out", type=Path, default=None, help="Output JSON path (defaults to results/).")
    args = parser.parse_args()

    manifest = args.manifest or pick_manifest()
    if manifest is None or not manifest.exists():
        print("No valid manifest selected.")
        return

    records = load_eval_records(manifest, include_augmented=False)
    if not records:
        raise RuntimeError(f"No eligible (keep=true, augmented=false) records in {manifest}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    label = f"lora_{args.adapter.parent.name}" if args.adapter else args.model.replace("/", "_")
    out_path = args.out or (RESULTS_DIR / f"eval_{label}_{manifest.parent.name}.json")

    print(f"Loading {args.model} on {device} ({dtype}) across {len(records)} clips...")
    processor = WhisperProcessor.from_pretrained(args.model)
    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=dtype)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model = model.to(device)
    model.eval()

    forced_decoder_ids = processor.get_decoder_prompt_ids(language=args.language, task="transcribe")
    refs_raw, hyps_raw, refs_norm, hyps_norm, per_clip = [], [], [], [], []

    with torch.no_grad():
        for i, rec in enumerate(records, start=1):
            audio, sr = sf.read(rec["audio"], dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
            feats = inputs.input_features.to(device=device, dtype=dtype)
            pred_ids = model.generate(feats, forced_decoder_ids=forced_decoder_ids)
            pred_text = processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()
            ref_text = rec["sentence"].strip()

            refs_raw.append(ref_text)
            hyps_raw.append(pred_text)
            ref_n, hyp_n = normalize_for_wer(ref_text), normalize_for_wer(pred_text)
            if ref_n:
                refs_norm.append(ref_n)
                hyps_norm.append(hyp_n)

            clip_wer = jiwer.wer([ref_n], [hyp_n]) if ref_n else 0.0
            per_clip.append({"audio": rec["audio"], "reference": ref_text, "prediction": pred_text, "wer_norm": round(clip_wer * 100, 2)})
            if i % 25 == 0 or i == len(records):
                print(f"Processed {i}/{len(records)} clips...")

    wer_raw = jiwer.wer(refs_raw, hyps_raw) * 100
    wer_norm = jiwer.wer(refs_norm, hyps_norm) * 100

    print("\n=== Evaluation Summary ===")
    print(f"Model:           {args.model}" + (f" + {args.adapter}" if args.adapter else ""))
    print(f"Clips evaluated: {len(per_clip)}")
    print(f"Raw WER:         {wer_raw:.2f}%")
    print(f"Normalized WER:  {wer_norm:.2f}%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "adapter": str(args.adapter) if args.adapter else None,
                "manifest": str(manifest),
                "num_clips": len(per_clip),
                "wer_raw_pct": round(wer_raw, 2),
                "wer_normalized_pct": round(wer_norm, 2),
                "clips": per_clip,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved results to: {out_path}")


if __name__ == "__main__":
    main()