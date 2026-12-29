import json
import sys
import threading
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import soundfile as sf

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    HAS_SOUNDDEVICE = False

CONFIG_PATH = Path.home() / ".whisper_clip_reviewer.json"
DEFAULT_START_DIR = Path(r"C:\Users\julia\jufo_speech_recognition\audio")
SPEED_OPTIONS = [0.6, 0.75, 0.85, 1.0, 1.25, 1.5]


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
        title="Select Folder Containing manifest_v2.jsonl",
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


class LiveAudioPlayer:
    def __init__(self):
        self.lock = threading.Lock()
        self.sr = 16000
        self.base_audio = np.zeros(0, dtype=np.float32)
        self.stretched_cache: dict[float, np.ndarray] = {}
        self.speed = 1.0
        self.pos_sec = 0.0
        self.seg_start = 0.0
        self.seg_end = 0.0
        self.loop_segment = False
        self.playing = False
        self.stream: sd.OutputStream | None = None

    @property
    def duration(self) -> float:
        return 0.0 if (self.sr <= 0 or len(self.base_audio) == 0) else len(self.base_audio) / self.sr

    def load_audio(self, audio: np.ndarray, sr: int):
        self.stop()
        with self.lock:
            self.base_audio = audio.astype(np.float32)
            self.sr = int(sr)
            self.stretched_cache = {1.0: self.base_audio}
            self.pos_sec = 0.0
            self.seg_start = 0.0
            self.seg_end = self.duration

    def _get_buffer_for_speed(self, speed: float) -> np.ndarray:
        if speed in self.stretched_cache:
            return self.stretched_cache[speed]
        if len(self.base_audio) == 0:
            return self.base_audio
        target_len = max(1, int(len(self.base_audio) / speed))
        x_old = np.linspace(0.0, 1.0, num=len(self.base_audio), endpoint=False, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False, dtype=np.float64)
        stretched = np.interp(x_new, x_old, self.base_audio).astype(np.float32)
        self.stretched_cache[speed] = stretched
        return stretched

    def set_speed(self, new_speed: float):
        new_speed = max(0.25, min(2.5, float(new_speed)))
        if len(self.base_audio) > 0 and new_speed not in self.stretched_cache:
            buf = self._get_buffer_for_speed(new_speed)
            with self.lock:
                self.stretched_cache[new_speed] = buf
                self.speed = new_speed
        else:
            with self.lock:
                self.speed = new_speed

    def seek(self, sec: float):
        with self.lock:
            self.pos_sec = max(0.0, min(self.duration, float(sec)))

    def set_segment(self, start_sec: float, end_sec: float, loop: bool):
        with self.lock:
            dur = self.duration
            self.seg_start = max(0.0, min(dur, float(start_sec)))
            self.seg_end = max(self.seg_start + 0.05, min(dur, float(end_sec))) if dur > 0 else 0.0
            self.loop_segment = bool(loop)
            if self.loop_segment and (self.pos_sec < self.seg_start or self.pos_sec >= self.seg_end):
                self.pos_sec = self.seg_start

    def _callback(self, outdata: np.ndarray, frames: int, _time_info, _status):
        outdata.fill(0.0)
        with self.lock:
            if not self.playing or len(self.base_audio) == 0 or self.sr <= 0:
                return
            dur = self.duration
            buf = self.stretched_cache.get(self.speed, self.base_audio)
            if len(buf) == 0:
                self.playing = False
                return

            scale = len(buf) / max(1e-6, dur)
            end_limit_sec = self.seg_end if self.loop_segment else dur
            start_reset_sec = self.seg_start if self.loop_segment else 0.0
            written = 0

            while written < frames:
                if self.pos_sec >= end_limit_sec - 1e-4:
                    if self.loop_segment:
                        self.pos_sec = start_reset_sec
                    else:
                        self.pos_sec = end_limit_sec
                        self.playing = False
                        break

                cur_idx = int(self.pos_sec * scale)
                end_idx = min(len(buf), max(cur_idx + 1, int(end_limit_sec * scale)))
                avail = end_idx - cur_idx
                if avail <= 0:
                    if self.loop_segment:
                        self.pos_sec = start_reset_sec
                        continue
                    self.playing = False
                    break

                take = min(frames - written, avail)
                outdata[written : written + take, 0] = buf[cur_idx : cur_idx + take]
                written += take
                self.pos_sec = min(dur, (cur_idx + take) / scale)

    def play(self):
        if not HAS_SOUNDDEVICE or self.duration <= 0:
            return
        with self.lock:
            dur = self.duration
            if self.loop_segment:
                if self.pos_sec < self.seg_start or self.pos_sec >= self.seg_end - 0.05:
                    self.pos_sec = self.seg_start
            elif self.pos_sec >= dur - 0.05:
                self.pos_sec = self.seg_start if self.seg_start < dur - 0.1 else 0.0
            self.playing = True

        if self.stream is None or not self.stream.active:
            try:
                if self.stream is not None:
                    self.stream.close()
            except Exception:
                pass
            self.stream = sd.OutputStream(
                samplerate=self.sr, channels=1, dtype="float32", blocksize=512, callback=self._callback
            )
            self.stream.start()

    def pause(self):
        with self.lock:
            self.playing = False

    def stop(self):
        with self.lock:
            self.playing = False
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None


class ClipReviewerApp:
    def __init__(self, root: tk.Tk, manifest_path: Path):
        self.root = root
        self.manifest_path = manifest_path
        self.records: list[dict] = []
        self.idx = 0
        self.player = LiveAudioPlayer()
        self.updating_slider = False
        self.user_dragging_slider = False

        if not HAS_SOUNDDEVICE:
            messagebox.showerror("Missing 'sounddevice'", "Run: pip install sounddevice")
            root.destroy()
            return
        if not self.load_records():
            messagebox.showwarning("Empty Manifest", f"No records found in:\n{manifest_path}")
            root.destroy()
            return

        self.root.title(f"Clip Reviewer — {manifest_path.parent.name}/{manifest_path.name}")
        self.root.geometry("860x540")
        self.root.minsize(740, 480)
        self.build_ui()
        self.load_index(0)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.poll_playback_ui()

    def resolve_clip_path(self, raw_audio_str: str) -> Path:
        p = Path(raw_audio_str)
        if p.exists():
            return p
        base_dir = self.manifest_path.parent
        filename = p.name
        for cand in (
            base_dir / filename,
            base_dir / "clips_v2" / filename,
            base_dir / "wavs_augmented" / filename,
            base_dir / "clips" / filename,
        ):
            if cand.exists():
                return cand
        for sub in base_dir.iterdir():
            if sub.is_dir() and (sub / filename).exists():
                return sub / filename
        return p

    def load_records(self) -> bool:
        items = []
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    rec.setdefault("keep", True)
                    items.append(rec)
        self.records = items
        return len(self.records) > 0

    def save_records(self) -> bool:
        try:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.manifest_path.with_name(f".{self.manifest_path.name}.tmp")
            with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
                for rec in self.records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            tmp_path.replace(self.manifest_path)
            return True
        except Exception as exc:
            messagebox.showerror("Save Failed", f"Could not save manifest:\n{exc}")
            return False

    def build_ui(self):
        pad_x = 14
        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill="x", padx=pad_x, pady=(10, 4))

        self.info_var = tk.StringVar()
        ttk.Label(top_frame, textvariable=self.info_var, font=("Segoe UI", 10, "bold")).pack(side="left")
        ttk.Button(top_frame, text="Change Folder / Manifest…", command=self.switch_manifest).pack(side="right")

        self.path_var = tk.StringVar()
        ttk.Label(self.root, textvariable=self.path_var, foreground="#555555", font=("Segoe UI", 8)).pack(anchor="w", padx=pad_x)

        tl_box = ttk.LabelFrame(self.root, text="Live Timeline & Segment Focus", padding=10)
        tl_box.pack(fill="x", padx=pad_x, pady=8)

        time_row = ttk.Frame(tl_box)
        time_row.pack(fill="x")
        self.time_var = tk.StringVar(value="00:00.0 / 00:00.0")
        ttk.Label(time_row, textvariable=self.time_var, font=("Consolas", 10, "bold")).pack(side="left")
        self.seg_var = tk.StringVar(value="Segment: full clip")
        ttk.Label(time_row, textvariable=self.seg_var, foreground="#225588", font=("Consolas", 9)).pack(side="right")

        self.timeline_scale = ttk.Scale(tl_box, from_=0.0, to=1.0, orient="horizontal", command=self.on_timeline_scrub)
        self.timeline_scale.pack(fill="x", pady=(6, 8))
        self.timeline_scale.bind("<ButtonPress-1>", self.on_slider_press)
        self.timeline_scale.bind("<ButtonRelease-1>", self.on_slider_release)

        seg_btn_row = ttk.Frame(tl_box)
        seg_btn_row.pack(fill="x")
        ttk.Button(seg_btn_row, text="Set Seg Start [", command=self.set_seg_start).pack(side="left", padx=(0, 6))
        ttk.Button(seg_btn_row, text="Set Seg End ]", command=self.set_seg_end).pack(side="left", padx=(0, 6))
        ttk.Button(seg_btn_row, text="Reset Seg", command=self.reset_segment).pack(side="left", padx=(0, 12))

        self.loop_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(seg_btn_row, text="Loop Segment", variable=self.loop_var, command=self.on_loop_toggle).pack(side="left", padx=(0, 14))

        ttk.Label(seg_btn_row, text="Speed:").pack(side="left", padx=(0, 4))
        self.speed_var = tk.StringVar(value="1.0x")
        speed_combo = ttk.Combobox(seg_btn_row, textvariable=self.speed_var, values=[f"{s}x" for s in SPEED_OPTIONS], width=6, state="readonly")
        speed_combo.pack(side="left")
        speed_combo.bind("<<ComboboxSelected>>", self.on_speed_change)

        self.keep_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.root, text="Keep clip in manifest (uncheck to mark keep=false)", variable=self.keep_var).pack(anchor="w", padx=pad_x, pady=(2, 4))

        ttk.Label(self.root, text="Transcript (sentence):").pack(anchor="w", padx=pad_x)
        self.text_box = tk.Text(self.root, height=5, wrap="word", font=("Segoe UI", 11))
        self.text_box.pack(fill="both", expand=True, padx=pad_x, pady=(2, 8))

        btn_frame = ttk.Frame(self.root)
        btn_frame.pack(fill="x", padx=pad_x, pady=(0, 12))
        ttk.Button(btn_frame, text="◀ Previous", command=self.prev_clip).pack(side="left", padx=(0, 6))
        self.play_btn = ttk.Button(btn_frame, text="▶ Play (F5)", command=self.toggle_play)
        self.play_btn.pack(side="left", padx=(0, 6))
        ttk.Button(btn_frame, text="■ Restart / Stop", command=self.restart_stop).pack(side="left", padx=(0, 6))
        ttk.Button(btn_frame, text="Save & Next ▶", command=self.save_and_next).pack(side="left", padx=(0, 6))
        ttk.Button(btn_frame, text="Save Now (Ctrl+S)", command=self.commit_current_and_save).pack(side="right")

        self.root.bind("<Control-s>", lambda _e: self.commit_current_and_save())
        self.root.bind("<F5>", lambda _e: self.toggle_play())

    @staticmethod
    def fmt_time(sec: float) -> str:
        sec = max(0.0, sec)
        return f"{int(sec // 60):02d}:{sec - int(sec // 60) * 60:04.1f}"

    def get_speed(self) -> float:
        try:
            return float(self.speed_var.get().rstrip("x"))
        except Exception:
            return 1.0

    def load_audio_for_current(self):
        rec = self.records[self.idx]
        resolved = self.resolve_clip_path(rec.get("audio", ""))
        if resolved.exists():
            rec["audio"] = str(resolved.resolve())
        self.path_var.set(str(resolved))

        if not resolved.exists():
            self.player.load_audio(np.zeros(0, dtype=np.float32), 16000)
            self.timeline_scale.configure(from_=0.0, to=1.0)
            self.set_slider_silently(0.0)
            self.update_time_labels()
            return

        y, sr = sf.read(resolved, dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        self.player.load_audio(y, sr)
        self.player.set_speed(self.get_speed())
        self.loop_var.set(False)
        self.timeline_scale.configure(from_=0.0, to=max(0.01, self.player.duration))
        self.set_slider_silently(0.0)
        self.update_time_labels()

    def set_slider_silently(self, val: float):
        self.updating_slider = True
        try:
            self.timeline_scale.set(val)
        finally:
            self.updating_slider = False

    def update_time_labels(self):
        dur, pos = self.player.duration, self.player.pos_sec
        self.time_var.set(f"{self.fmt_time(pos)} / {self.fmt_time(dur)}")
        if self.player.seg_start > 0.01 or self.player.seg_end < max(0.0, dur - 0.01):
            self.seg_var.set(
                f"Segment: {self.fmt_time(self.player.seg_start)} → {self.fmt_time(self.player.seg_end)}"
                + (" [LOOP]" if self.loop_var.get() else "")
            )
        else:
            self.seg_var.set("Segment: full clip" + (" [LOOP]" if self.loop_var.get() else ""))

    def on_slider_press(self, _e):
        self.user_dragging_slider = True

    def on_slider_release(self, _e):
        self.user_dragging_slider = False
        self.player.seek(float(self.timeline_scale.get()))
        self.update_time_labels()

    def on_timeline_scrub(self, value: str):
        if not self.updating_slider and self.player.duration > 0:
            self.player.seek(float(value))
            self.update_time_labels()

    def set_seg_start(self):
        if self.player.duration > 0:
            self.player.set_segment(min(self.player.pos_sec, max(0.0, self.player.seg_end - 0.1)), self.player.seg_end, self.loop_var.get())
            self.update_time_labels()

    def set_seg_end(self):
        if self.player.duration > 0:
            cur = self.player.pos_sec
            self.player.set_segment(self.player.seg_start, cur if cur > self.player.seg_start + 0.1 else self.player.duration, self.loop_var.get())
            self.update_time_labels()

    def reset_segment(self):
        if self.player.duration > 0:
            self.loop_var.set(False)
            self.player.set_segment(0.0, self.player.duration, False)
            self.update_time_labels()

    def on_loop_toggle(self):
        self.player.set_segment(self.player.seg_start, self.player.seg_end, self.loop_var.get())
        self.update_time_labels()

    def on_speed_change(self, _e=None):
        self.player.set_speed(self.get_speed())

    def toggle_play(self):
        if self.player.playing:
            self.player.pause()
            self.play_btn.configure(text="▶ Play (F5)")
        else:
            if self.player.duration <= 0:
                messagebox.showerror("Missing Audio", f"Audio file not found:\n{self.path_var.get()}")
                return
            self.player.play()
            self.play_btn.configure(text="❚❚ Pause (F5)")

    def restart_stop(self):
        self.player.pause()
        self.player.seek(self.player.seg_start if self.loop_var.get() else 0.0)
        self.set_slider_silently(self.player.pos_sec)
        self.update_time_labels()
        self.play_btn.configure(text="▶ Play (F5)")

    def poll_playback_ui(self):
        if self.player.duration > 0:
            if not self.user_dragging_slider:
                self.set_slider_silently(self.player.pos_sec)
            self.update_time_labels()
            self.play_btn.configure(text="❚❚ Pause (F5)" if self.player.playing else "▶ Play (F5)")
        self.root.after(40, self.poll_playback_ui)

    def refresh_header_counts(self):
        rec = self.records[self.idx]
        kept_count = sum(1 for r in self.records if r.get("keep", True))
        self.info_var.set(
            f"Clip {self.idx + 1} / {len(self.records)}   |   Kept: {kept_count}   |   Dropped: {len(self.records) - kept_count}   |   Dur: {rec.get('duration', '?')}s"
        )

    def load_index(self, new_idx: int):
        self.idx = max(0, min(len(self.records) - 1, new_idx))
        rec = self.records[self.idx]
        self.refresh_header_counts()
        self.keep_var.set(bool(rec.get("keep", True)))
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", rec.get("sentence", ""))
        self.load_audio_for_current()

    def commit_current(self):
        if self.records:
            rec = self.records[self.idx]
            rec["sentence"] = self.text_box.get("1.0", "end").strip()
            rec["keep"] = bool(self.keep_var.get())

    def commit_current_and_save(self, show_popup: bool = True):
        self.commit_current()
        if self.save_records():
            self.refresh_header_counts()
            if show_popup:
                messagebox.showinfo("Saved", f"Saved changes to:\n{self.manifest_path}")

    def prev_clip(self):
        self.commit_current()
        self.save_records()
        self.load_index(self.idx - 1)

    def save_and_next(self):
        self.commit_current()
        self.save_records()
        if self.idx + 1 < len(self.records):
            self.load_index(self.idx + 1)
        else:
            self.refresh_header_counts()
            messagebox.showinfo("Done", f"Reached the end and saved:\n{self.manifest_path}")

    def switch_manifest(self):
        self.player.stop()
        self.commit_current()
        self.save_records()
        new_path = resolve_manifest_from_selection(self.root)
        if new_path is None:
            return
        self.manifest_path = new_path
        if not self.load_records():
            messagebox.showwarning("Empty Manifest", f"No records found in:\n{new_path}")
            return
        self.root.title(f"Clip Reviewer — {self.manifest_path.parent.name}/{self.manifest_path.name}")
        self.load_index(0)

    def on_close(self):
        self.player.stop()
        self.commit_current()
        self.save_records()
        self.root.destroy()


def main():
    root = tk.Tk()
    root.withdraw()

    manifest_path = None
    if len(sys.argv) > 1:
        p = Path(sys.argv[1])
        manifest_path = pick_manifest_in_folder(p) if p.is_dir() else p
    else:
        manifest_path = resolve_manifest_from_selection(root)

    if manifest_path is None or not manifest_path.exists():
        root.destroy()
        return

    root.deiconify()
    app = ClipReviewerApp(root, manifest_path)
    if getattr(app, "records", None):
        root.mainloop()


if __name__ == "__main__":
    main()