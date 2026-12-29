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
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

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
        title="Select Folder Containing Evaluation Manifest",
        initialdir=str(AUDIO_ROOT if AUDIO_ROOT.exists() else Path.home()),
    )
    root.destroy()
    if not chosen_dir:
        return None
    folder = Path(chosen_dir)
    for name in ("manifest_v2.jsonl", "manifest.jsonl"):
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


def load_eval_records(manifest_path: Path) -> list[dict]:
    records = []
    manifest_dir = manifest_path.parent
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("keep", True) or rec.get("augmented", False):
            continue
        sentence = (rec.get("sentence") or "").strip()
        audio_path = resolve_audio_path(rec.get("audio", ""), manifest_dir)
        if sentence and audio_path is not None:
            rec["audio"] = str(audio_path)
            records.append(rec)
    return records


def main():
    parser = argparse.ArgumentParser(description="Evaluate Cohere Transcribe 2.0 (or LoRA adapter) WER.")
    parser.add_argument("--manifest", type=Path, default=None, help="Eval .jsonl manifest (GUI picker if omitted).")
    parser.add_argument("--model", type=str, default="CohereLabs/cohere-transcribe-2.0-nano")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--language", type=str, default="de")
    parser.add_argument("--transcript-mode", type=str, default="clean", choices=["clean", "verbatim"])
    parser.add_argument("--num-beams", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    manifest = args.manifest or pick_manifest()
    if manifest is None or not manifest.exists():
        print("No valid manifest selected.")
        return

    records = load_eval_records(manifest)
    if not records:
        raise RuntimeError(f"No eligible (keep=true, augmented=false) records in {manifest}")

    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if use_cuda else torch.float32

    model_tag = args.model.split("/")[-1]
    label = f"lora_{args.adapter.parent.name}" if args.adapter else model_tag
    out_path = args.out or (RESULTS_DIR / f"eval_{label}_{args.transcript_mode}_{manifest.parent.name}.json")

    print(f"Loading {args.model} on {device} ({dtype}) across {len(records)} clips...")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=dtype)
    if args.adapter is not None:
        print(f"Merging LoRA adapter from {args.adapter}...")
        model = PeftModel.from_pretrained(model, str(args.adapter)).merge_and_unload()
    model = model.to(device).eval()

    refs_raw, hyps_raw, refs_norm, hyps_norm, per_clip = [], [], [], [], []

    with torch.inference_mode():
        for i, rec in enumerate(records, start=1):
            audio, sr = sf.read(rec["audio"], dtype="float32", always_2d=False)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != 16000:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            inputs = processor.apply_transcription_request(
                audio,
                language=args.language,
                transcript_mode=args.transcript_mode,
            ).to(device, dtype=dtype)

            pred_ids = model.generate(**inputs, num_beams=args.num_beams, do_sample=False)
            pred_text = processor.decode(
                pred_ids,
                skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )[0].strip()

            ref_text = rec["sentence"].strip()
            refs_raw.append(ref_text)
            hyps_raw.append(pred_text)

            ref_n, hyp_n = normalize_for_wer(ref_text), normalize_for_wer(pred_text)
            if ref_n:
                refs_norm.append(ref_n)
                hyps_norm.append(hyp_n)

            clip_wer = jiwer.wer([ref_n], [hyp_n]) if ref_n else 0.0
            per_clip.append({
                "audio": rec["audio"],
                "reference": ref_text,
                "prediction": pred_text,
                "wer_norm": round(clip_wer * 100, 2),
            })
            if i % 25 == 0 or i == len(records):
                print(f"Processed {i}/{len(records)} clips...")

    wer_raw = jiwer.wer(refs_raw, hyps_raw) * 100
    wer_norm = jiwer.wer(refs_norm, hyps_norm) * 100

    print("\n=== Cohere Transcribe Evaluation Summary ===")
    print(f"Model:           {args.model}" + (f" + {args.adapter}" if args.adapter else ""))
    print(f"Mode:            {args.transcript_mode} | Language: {args.language}")
    print(f"Clips evaluated: {len(per_clip)}")
    print(f"Raw WER:         {wer_raw:.2f}%")
    print(f"Normalized WER:  {wer_norm:.2f}%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "adapter": str(args.adapter) if args.adapter else None,
                "transcript_mode": args.transcript_mode,
                "language": args.language,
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