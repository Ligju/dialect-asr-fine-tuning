# Franconian Dialect ASR Fine-Tuning (*Jugend forscht* 2026/27)

Code and workflow for adapting speech recognition models (`openai/whisper-small`, `openai/whisper-base`, and `CohereLabs/cohere-transcribe-2.0-nano`) to Franconian-accented German using LoRA, offline audio augmentation, and edge deployment (`whisper.cpp` & Hailo-8).

> **Note on Privacy:** Due to artist consent and data privacy, this repository contains **only the scripts and workflow**—no audio recordings, transcripts, or trained model weights are included.

---

## Hardware & Environments
* **Training:** NVIDIA RTX 4060 (8 GB VRAM, `bfloat16`), Python 3.11
* **Edge Demo:** Raspberry Pi 5 (8 GB) + Hailo-8 AI HAT+ (26 TOPS), DJI Mic Mini

The pipeline uses separate Conda environments to avoid dependency conflicts:
* **`whisperx_env`:** WhisperX pre-transcription, alignment, and optional PyAnnote diarization
* **`audio_prep`:** `librosa`, `soundfile`, `sounddevice`, `audiomentations`, `tqdm`, `ffmpeg`
* **`whisper_train`:** CUDA PyTorch, `transformers`, `peft`, `accelerate`, `jiwer`, `librosa`, `soundfile`
* **`cohere_train`:** CUDA PyTorch, `transformers[audio]>=5.27.0`, `peft`, `accelerate`, `jiwer`, `sentencepiece`, `protobuf`, `librosa`, `soundfile`

*(Note: Default folder paths in the scripts point to `C:\Users\julia\jufo_speech_recognition\...`—adjust the root constants at the top of a script or pass CLI arguments if using another directory.)*

---

## Pipeline & Scripts

| Step | Script | Purpose | Env |
|---|---|---|---|
| 0 | `scripts/00_combine_mp3.py` | Combine multi-track MP3s (e.g. CDs) via FFmpeg | `audio_prep` |
| 1 | `scripts/01_slice_clips.py` | Slice WhisperX JSON + audio into ~14 s 16 kHz mono WAVs + `manifest_v2.jsonl` | `audio_prep` |
| 2 | `scripts/02_editor.py` | GUI to review audio clips, correct transcripts, and mark `keep=false` | `audio_prep` |
| 3 | `scripts/03_filter.py` | Permanently delete `keep=false` WAVs and rewrite the manifest | `audio_prep` |
| 4 | `scripts/04_noise_processing.py` | Mix raw background noise into 4-layer 16 kHz crowd-babble tracks | `audio_prep` |
| 5 | `scripts/05_augment.py` | Create 2 augmented copies per clean clip (speed, pitch, gain, noise; skips `*test*`) | `audio_prep` |
| 6 | `scripts/06_eval_baseline.py` | Evaluate base Whisper or a LoRA adapter on raw & normalized WER (`jiwer`) | `whisper_train` |
| 7 | `scripts/07_train_lora.py` | LoRA fine-tune Whisper (`bfloat16`, lazy loading) across all `training_set/` manifests | `whisper_train` |
| 8 | `scripts/08_merge_and_export.py` | Merge LoRA weights into a standalone Hugging Face model for export | `whisper_train` |
| 9 | `scripts/09_eval_cohere.py` | Evaluate `CohereLabs/cohere-transcribe-2.0-nano` or a LoRA adapter | `cohere_train` |
| 10 | `scripts/10_train_cohere_lora.py` | LoRA fine-tune Cohere Transcribe 2.0 Nano (with `BatchNorm1d` eval freeze) | `cohere_train` |
| — | `scripts/check_wav_lengths.py` | Measure total `.wav` clip counts and durations in a folder | any |

---

## Typical Workflow

1. **Transcribe with WhisperX (`whisperx_env`):**
   ```powershell
   whisperx "path\to\audio.mp3" --model medium --compute_type float16 --language de --output_dir "path\to\folder"
   ```
   *(Add `--diarize --hf_token $env:HF_TOKEN` when isolating single speakers from multi-speaker podcasts.)*

2. **Slice, edit, prune, and augment (`audio_prep`):**
   ```powershell
   python .\scripts\01_slice_clips.py
   python .\scripts\02_editor.py
   python .\scripts\03_filter.py
   python .\scripts\05_augment.py --all
   ```

3. **Evaluate & train Whisper LoRA (`whisper_train`):**
   ```powershell
   python .\scripts\06_eval_baseline.py --manifest ".\audio\<test_folder>\manifest_v2.jsonl"
   python .\scripts\07_train_lora.py --eval-manifest ".\audio\<test_folder>\manifest_v2.jsonl"
   python .\scripts\08_merge_and_export.py --adapter ".\runs\<run_name>\lora_adapter"
   ```

4. **Edge Deployment:**
   * **Windows / Raspberry Pi 5 CPU:** Convert `merged_hf` to `whisper.cpp` GGML format (`convert-h5-to-ggml.py`), quantize to `q5_0` (~180 MB), and run via `whisper-cli` or `whisper-stream` (`--step 0` VAD).
   * **Raspberry Pi AI HAT+ (Hailo-8):** Train `openai/whisper-base`, convert to OpenAI `.pt` format, and compile 5 s encoder/decoder `.hef` binaries via `hailocs/hailo-whisper` and Hailo Dataflow Compiler `v3.33.x`.

---

## License
MIT License