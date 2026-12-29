import json
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

CONFIG_PATH = Path.home() / ".whisper_clip_reviewer.json"
DEFAULT_START_DIR = Path(r"C:\Users\julia\jufo_speech_recognition\audio")


def load_last_dir() -> Path:
    if CONFIG_PATH.exists():
        try:
            p = Path(json.loads(CONFIG_PATH.read_text(encoding="utf-8")).get("last_dir", ""))
            if p.exists():
                return p
        except Exception:
            pass
    return DEFAULT_START_DIR if DEFAULT_START_DIR.exists() else Path.home()


def save_last_dir(folder: Path):
    try:
        CONFIG_PATH.write_text(json.dumps({"last_dir": str(folder)}, indent=2), encoding="utf-8")
    except Exception:
        pass


def pick_manifest_in_folder(folder: Path) -> Path | None:
    candidates = sorted(folder.glob("*.jsonl"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        for preferred in ("manifest_v2.jsonl", "manifest.jsonl"):
            p = folder / preferred
            if p.exists():
                return p
        return candidates[0]
    return None


def resolve_manifest_from_selection(parent: tk.Tk) -> Path | None:
    chosen_dir = filedialog.askdirectory(
        parent=parent,
        title="Select Folder Containing manifest_v2.jsonl to Prune",
        initialdir=str(load_last_dir()),
    )
    if not chosen_dir:
        return None
    folder = Path(chosen_dir)
    save_last_dir(folder)

    found = pick_manifest_in_folder(folder)
    if found:
        return found

    picked_file = filedialog.askopenfilename(
        parent=parent,
        title="Select a .jsonl Manifest File",
        initialdir=str(folder),
        filetypes=[("JSONL Manifest", "*.jsonl"), ("All Files", "*.*")],
    )
    return Path(picked_file) if picked_file else None


def resolve_audio_path(audio_str: str, manifest_dir: Path) -> Path | None:
    if not audio_str:
        return None
    p = Path(audio_str)
    if p.exists():
        return p
    for cand in (manifest_dir / p.name, manifest_dir / "clips_v2" / p.name, manifest_dir / "clips" / p.name):
        if cand.exists():
            return cand
    return None


def prune_manifest(manifest_path: Path, interactive: bool = True):
    if "training_set" in [part.lower() for part in manifest_path.parts] or manifest_path.name == "manifest_augmented.jsonl":
        msg = f"Safety stop: Do not prune inside training_set ({manifest_path}). Prune source folders before augmenting."
        if interactive:
            messagebox.showerror("Blocked", msg)
        else:
            print(msg)
        return

    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept_records = [r for r in records if r.get("keep", True)]
    dropped_records = [r for r in records if not r.get("keep", True)]

    if not dropped_records:
        msg = f"No clips with keep=false found in:\n{manifest_path}\n\nNothing to delete."
        messagebox.showinfo("Nothing to Prune", msg) if interactive else print(msg)
        return

    manifest_dir = manifest_path.parent
    files_to_delete, missing_files = [], 0
    for rec in dropped_records:
        resolved = resolve_audio_path(rec.get("audio", ""), manifest_dir)
        if resolved is not None and resolved.is_file():
            files_to_delete.append(resolved)
        else:
            missing_files += 1

    summary = (
        f"Manifest: {manifest_path}\n\n"
        f"Total records: {len(records)}\n"
        f"Keeping (keep=true): {len(kept_records)}\n"
        f"Removing (keep=false): {len(dropped_records)}\n"
        f"WAV files to delete from disk: {len(files_to_delete)}\n"
        f"Already missing WAV files: {missing_files}\n\n"
        "This will permanently delete the dropped WAV files and rewrite the manifest.\nContinue?"
    )

    if interactive:
        if not messagebox.askyesno("Confirm Delete & Prune", summary):
            return
    else:
        print(summary)
        if input("Type 'yes' to confirm: ").strip().lower() != "yes":
            print("Aborted.")
            return

    deleted_count, errors = 0, []
    for wav_path in files_to_delete:
        try:
            wav_path.unlink()
            deleted_count += 1
        except Exception as exc:
            errors.append(f"{wav_path.name}: {exc}")

    tmp_path = manifest_path.with_name(f".{manifest_path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in kept_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(manifest_path)

    result_msg = f"Done!\nDeleted WAV files: {deleted_count}\nRemaining clips: {len(kept_records)}"
    if errors:
        result_msg += f"\n\nFailed ({len(errors)}):\n" + "\n".join(errors[:10])
    messagebox.showinfo("Prune Complete", result_msg) if interactive else print(result_msg)


def main():
    if len(sys.argv) > 1:
        target = Path(sys.argv[1])
        if target.is_dir():
            target = pick_manifest_in_folder(target)
        if target is None or not target.exists():
            print("Manifest not found.")
            sys.exit(1)
        prune_manifest(target, interactive=False)
        return

    root = tk.Tk()
    root.withdraw()
    manifest_path = resolve_manifest_from_selection(root)
    if manifest_path is not None:
        prune_manifest(manifest_path, interactive=True)
    root.destroy()


if __name__ == "__main__":
    main()