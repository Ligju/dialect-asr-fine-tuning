import argparse
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
import tkinter as tk
from tkinter import filedialog

import jiwer
import librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)

PROJECT_ROOT = Path(r"C:\Users\julia\jufo_speech_recognition")
AUDIO_ROOT = PROJECT_ROOT / "audio"
TRAINING_ROOT = PROJECT_ROOT / "training_set"
RUNS_ROOT = PROJECT_ROOT / "runs"


def normalize_for_wer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\säöüß]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def pick_eval_manifest() -> Path | None:
    root = tk.Tk()
    root.withdraw()
    chosen_dir = filedialog.askdirectory(
        parent=root,
        title="Select Held-Out Eval Folder (e.g. mm_podcast_22_test-only)",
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


def resolve_audio_path(raw_path: str, manifest_dir: Path, orig_audio: str = "") -> Path | None:
    for candidate_str in (raw_path, orig_audio):
        if not candidate_str:
            continue
        p = Path(candidate_str)
        if p.exists():
            return p
        for local_cand in (
            manifest_dir / p.name,
            manifest_dir / "wavs_augmented" / p.name,
            manifest_dir / "clips_v2" / p.name,
        ):
            if local_cand.exists():
                return local_cand
        s = (
            candidate_str.replace("WhisperX_Outputs", "jufo_speech_recognition")
            .replace("MM_Podcast", "audio")
            .replace("Training set", "training_set")
        )
        s = re.sub(r"Folge (\d+)", r"mm_podcast_\1", s)
        remapped = Path(s)
        if remapped.exists():
            return remapped
    return None


def load_manifest_rows(manifest_paths: list[Path], allow_augmented: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    skipped = 0
    for mp in manifest_paths:
        mdir = mp.parent
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("keep", True):
                continue
            if not allow_augmented and rec.get("augmented", False):
                continue
            sentence = (rec.get("sentence") or "").strip()
            audio_path = resolve_audio_path(rec.get("audio", ""), mdir)
            if not sentence or audio_path is None:
                skipped += 1
                continue
            rows.append({"audio_path": str(audio_path), "sentence": sentence})
    if skipped:
        print(f"[Warning] Skipped {skipped} row(s) with missing audio or empty text.")
    return rows


class LazyWhisperDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], processor: WhisperProcessor):
        self.rows = rows
        self.processor = processor

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        audio, sr = sf.read(row["audio_path"], dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        feats = self.processor.feature_extractor(audio, sampling_rate=16000).input_features[0].astype(np.float32)
        labels = self.processor.tokenizer(row["sentence"]).input_ids
        return {"input_features": feats, "labels": labels}


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor
    decoder_start_token_id: int

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        input_features = [{"input_features": torch.as_tensor(f["input_features"], dtype=torch.float32)} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        labels_batch = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        if (labels[:, 0] == self.decoder_start_token_id).all().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune Whisper across all training_set manifests.")
    parser.add_argument("--train-manifests", nargs="+", type=Path, default=None, help="Specific train JSONL(s); defaults to all in training_set/.")
    parser.add_argument("--train-root", type=Path, default=TRAINING_ROOT)
    parser.add_argument("--eval-manifest", type=Path, default=None, help="Held-out eval JSONL (GUI picker if omitted).")
    parser.add_argument("--model", type=str, default="openai/whisper-small")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--language", type=str, default="de")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional step cap (overrides --epochs if > 0).")
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--eval-steps", type=int, default=0, help="If > 0, eval/save every N steps; otherwise once per epoch.")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    eval_manifest = args.eval_manifest or pick_eval_manifest()
    if eval_manifest is None or not eval_manifest.exists():
        print("No valid eval manifest selected.")
        return

    if args.train_manifests:
        train_manifests = args.train_manifests
    else:
        train_manifests = sorted(
            p for p in args.train_root.glob("*/manifest_augmented.jsonl")
            if "test" not in p.parent.name.lower()
        )
    if not train_manifests:
        raise RuntimeError(f"No manifest_augmented.jsonl files found in {args.train_root}")

    run_name = args.run_name or f"whisper-small-lora_{datetime.now().strftime('%Y%m%d_%H%M')}"
    output_dir = args.output_dir or (RUNS_ROOT / run_name)

    torch.manual_seed(args.seed)
    use_cuda = torch.cuda.is_available()
    use_bf16 = use_cuda and torch.cuda.is_bf16_supported()
    use_fp16 = use_cuda and not use_bf16
    device = "cuda" if use_cuda else "cpu"

    train_rows = load_manifest_rows(train_manifests, allow_augmented=True)
    eval_rows = load_manifest_rows([eval_manifest], allow_augmented=False)
    if not train_rows or not eval_rows:
        raise RuntimeError(f"Loaded {len(train_rows)} train and {len(eval_rows)} eval rows; both must be non-empty.")

    print(f"Train manifests ({len(train_manifests)}): {[p.parent.name for p in train_manifests]}")
    print(f"Loaded {len(train_rows)} train clips and {len(eval_rows)} eval clips -> {output_dir}")
    print(f"Precision: {'bf16' if use_bf16 else ('fp16' if use_fp16 else 'fp32')}")

    processor = WhisperProcessor.from_pretrained(args.model, language=args.language, task="transcribe")
    processor.tokenizer.set_prefix_tokens(language=args.language, task="transcribe")

    train_ds = LazyWhisperDataset(train_rows, processor)
    eval_ds = LazyWhisperDataset(eval_rows, processor)

    model = WhisperForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32)
    decoder_start_token_id = model.config.decoder_start_token_id
    model.config.use_cache = False
    model.generation_config.language = args.language
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.to(device)

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(
        processor=processor,
        decoder_start_token_id=decoder_start_token_id,
    )

    def compute_metrics(pred):
        pred_ids = pred.predictions[0] if isinstance(pred.predictions, tuple) else pred.predictions
        label_ids = np.where(pred.label_ids != -100, pred.label_ids, processor.tokenizer.pad_token_id)
        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

        pred_norm = [normalize_for_wer(p) for p in pred_str]
        label_norm = [normalize_for_wer(l) for l in label_str]
        pairs_norm = [(l, p) for l, p in zip(label_norm, pred_norm) if l]
        pairs_raw = [(l.strip(), p.strip()) for l, p in zip(label_str, pred_str) if l.strip()]

        wer_norm = 100.0 * jiwer.wer([l for l, _ in pairs_norm], [p for _, p in pairs_norm]) if pairs_norm else 0.0
        wer_raw = 100.0 * jiwer.wer([l for l, _ in pairs_raw], [p for _, p in pairs_raw]) if pairs_raw else 0.0
        return {"wer_norm": round(wer_norm, 2), "wer_raw": round(wer_raw, 2)}

    eff_batch = max(1, args.batch_size * args.grad_accum)
    steps_per_epoch = max(1, (len(train_rows) + eff_batch - 1) // eff_batch)
    total_steps = args.max_steps if args.max_steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))

    strategy = "steps" if args.eval_steps > 0 else "epoch"
    ta_kwargs = dict(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=warmup_steps,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        bf16=use_bf16,
        fp16=use_fp16,
        eval_strategy=strategy,
        save_strategy=strategy,
        logging_steps=10,
        per_device_eval_batch_size=args.batch_size,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer_norm",
        greater_is_better=False,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        report_to=[],
        seed=args.seed,
    )
    if args.eval_steps > 0:
        ta_kwargs["eval_steps"] = args.eval_steps
        ta_kwargs["save_steps"] = args.eval_steps
    training_args = Seq2SeqTrainingArguments(**ta_kwargs)

    trainer = Seq2SeqTrainer(
        args=training_args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=data_collator,
        processing_class=processor,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    final_metrics = trainer.evaluate()

    print("\n=== Final Evaluation Metrics ===")
    for k, v in final_metrics.items():
        print(f"{k}: {v}")

    adapter_out = output_dir / "lora_adapter"
    model.save_pretrained(str(adapter_out))
    processor.save_pretrained(str(adapter_out))
    (output_dir / "train_summary.json").write_text(
        json.dumps(
            {
                "base_model": args.model,
                "train_manifests": [str(p) for p in train_manifests],
                "eval_manifest": str(eval_manifest),
                "train_clips": len(train_rows),
                "eval_clips": len(eval_rows),
                "lr": args.lr,
                "epochs": args.epochs,
                "final_metrics": final_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved adapter & summary to: {output_dir}")


if __name__ == "__main__":
    main()