"""
Local speech-to-text with Whisper.

Select a microphone, pick CPU/GPU compute, and watch live interim text
appear inline while you speak; it is replaced by a final transcript on Stop.
"""

from __future__ import annotations

import threading
import time
import tkinter as tk
from contextlib import contextmanager
from tkinter import messagebox, scrolledtext, ttk

import numpy as np
import sounddevice as sd
import torch


DEFAULT_MODEL = "base"
SAMPLE_RATE = 16000  # Whisper expects 16 kHz
LIVE_MIN_SAMPLES = SAMPLE_RATE  # need >= ~1s before first live pass
LIVE_MIN_INTERVAL = 1.0  # seconds; live worker also auto-throttles to inference time

# Whisper-supported languages (mirrors whisper.tokenizer.LANGUAGES).
# Inlined to keep startup snappy; importing whisper pulls torch.
_WHISPER_LANGUAGES: dict[str, str] = {
    "en": "english", "zh": "chinese", "de": "german", "es": "spanish",
    "ru": "russian", "ko": "korean", "fr": "french", "ja": "japanese",
    "pt": "portuguese", "tr": "turkish", "pl": "polish", "ca": "catalan",
    "nl": "dutch", "ar": "arabic", "sv": "swedish", "it": "italian",
    "id": "indonesian", "hi": "hindi", "fi": "finnish", "vi": "vietnamese",
    "he": "hebrew", "uk": "ukrainian", "el": "greek", "ms": "malay",
    "cs": "czech", "ro": "romanian", "da": "danish", "hu": "hungarian",
    "ta": "tamil", "no": "norwegian", "th": "thai", "ur": "urdu",
    "hr": "croatian", "bg": "bulgarian", "lt": "lithuanian", "la": "latin",
    "mi": "maori", "ml": "malayalam", "cy": "welsh", "sk": "slovak",
    "te": "telugu", "fa": "persian", "lv": "latvian", "bn": "bengali",
    "sr": "serbian", "az": "azerbaijani", "sl": "slovenian", "kn": "kannada",
    "et": "estonian", "mk": "macedonian", "br": "breton", "eu": "basque",
    "is": "icelandic", "hy": "armenian", "ne": "nepali", "mn": "mongolian",
    "bs": "bosnian", "kk": "kazakh", "sq": "albanian", "sw": "swahili",
    "gl": "galician", "mr": "marathi", "pa": "punjabi", "si": "sinhala",
    "km": "khmer", "sn": "shona", "yo": "yoruba", "so": "somali",
    "af": "afrikaans", "oc": "occitan", "ka": "georgian", "be": "belarusian",
    "tg": "tajik", "sd": "sindhi", "gu": "gujarati", "am": "amharic",
    "yi": "yiddish", "lo": "lao", "uz": "uzbek", "fo": "faroese",
    "ht": "haitian creole", "ps": "pashto", "tk": "turkmen", "nn": "nynorsk",
    "mt": "maltese", "sa": "sanskrit", "lb": "luxembourgish", "my": "myanmar",
    "bo": "tibetan", "tl": "tagalog", "mg": "malagasy", "as": "assamese",
    "tt": "tatar", "haw": "hawaiian", "ln": "lingala", "ha": "hausa",
    "ba": "bashkir", "jw": "javanese", "su": "sundanese", "yue": "cantonese",
}

LANGUAGE_OPTIONS: list[tuple[str, str | None]] = (
    [("Auto", None), ("English", "en")]
    + sorted(
        ((name.title(), code) for code, name in _WHISPER_LANGUAGES.items() if code != "en"),
        key=lambda item: item[0],
    )
)


class WhisperTranscriberApp:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self.root.title("Voice Transcript — Whisper")
        self.root.minsize(720, 420)

        self._model = None
        self._model_name = DEFAULT_MODEL
        self._model_lock = threading.Lock()
        self._model_ready = threading.Event()
        self._load_error: str | None = None
        self._load_thread: threading.Thread | None = None
        self._device_str: str = "cpu"

        self._record_stop = threading.Event()
        self._record_thread: threading.Thread | None = None
        self._live_thread: threading.Thread | None = None
        self._record_error: str | None = None
        self._audio_chunks: list[np.ndarray] = []
        self._recorded_audio: np.ndarray = np.array([], dtype=np.float32)
        # After each live Whisper pass: how many samples that pass covered, and its text (for stop: transcribe tail only).
        self._last_live_covered_samples: int = 0
        self._last_live_interim_text: str = ""

        self._input_device_index: int | None = None
        self._input_display_to_index: dict[str, int] = {}

        self._input_choice = tk.StringVar()
        self._compute_choice = tk.StringVar(value="Auto")
        self._language_choice = tk.StringVar(value="Auto")
        self._language_display_to_code: dict[str, str | None] = {
            disp: code for disp, code in LANGUAGE_OPTIONS
        }
        self._status = tk.StringVar(value="Ready.")

        self._build_ui()
        self._populate_input_devices()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        settings = ttk.Frame(main)
        settings.pack(fill=tk.X)

        ttk.Label(settings, text="Microphone:").grid(row=0, column=0, sticky=tk.W, padx=(0, 4))
        self.input_combo = ttk.Combobox(
            settings, textvariable=self._input_choice, state="readonly", width=50
        )
        self.input_combo.grid(row=0, column=1, sticky=tk.EW, padx=(0, 12))
        self.input_combo.bind("<<ComboboxSelected>>", self._on_input_changed)

        ttk.Label(settings, text="Compute:").grid(row=0, column=2, sticky=tk.W, padx=(0, 4))
        compute_values = ["Auto", "CPU"]
        if torch.cuda.is_available():
            compute_values.append("GPU (CUDA)")
        self.compute_combo = ttk.Combobox(
            settings,
            textvariable=self._compute_choice,
            state="readonly",
            values=compute_values,
            width=12,
        )
        self.compute_combo.grid(row=0, column=3, sticky=tk.W)
        self.compute_combo.bind("<<ComboboxSelected>>", self._on_compute_changed)

        ttk.Label(settings, text="Language:").grid(
            row=1, column=0, sticky=tk.W, padx=(0, 4), pady=(6, 0)
        )
        self.language_combo = ttk.Combobox(
            settings,
            textvariable=self._language_choice,
            state="readonly",
            values=[disp for disp, _ in LANGUAGE_OPTIONS],
            width=22,
        )
        self.language_combo.grid(row=1, column=1, sticky=tk.W, pady=(6, 0))
        self.language_combo.bind("<<ComboboxSelected>>", self._on_language_changed)

        settings.grid_columnconfigure(1, weight=1)

        ttk.Label(main, textvariable=self._status).pack(anchor=tk.W, pady=(8, 2))

        self.text = scrolledtext.ScrolledText(main, wrap=tk.WORD, height=16, font=("Segoe UI", 11))
        self.text.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        self.text.tag_configure("interim", foreground="#888888", font=("Segoe UI", 11, "italic"))
        self.text.tag_configure("final", font=("Segoe UI", 11))
        self.text.mark_set("interim_start", "end-1c")
        self.text.mark_gravity("interim_start", tk.LEFT)

        row = ttk.Frame(main)
        row.pack(fill=tk.X)

        self.btn_start = ttk.Button(row, text="Start Listening", command=self._on_start)
        self.btn_start.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_stop = ttk.Button(row, text="Stop Listening", command=self._on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT)

        self.btn_copy = ttk.Button(row, text="Copy", command=self._on_copy)
        self.btn_copy.pack(side=tk.RIGHT)
        self.btn_clear = ttk.Button(row, text="Clear", command=self._on_clear)
        self.btn_clear.pack(side=tk.RIGHT, padx=(0, 8))

    def _populate_input_devices(self) -> None:
        try:
            devices = sd.query_devices()
            hostapis = sd.query_hostapis()
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Audio init failed", f"Could not list input devices:\n{e}")
            return

        default_input: int | None = None
        try:
            default = sd.default.device
            if isinstance(default, (list, tuple)) and default:
                if isinstance(default[0], int) and default[0] >= 0:
                    default_input = int(default[0])
        except Exception:  # noqa: BLE001
            default_input = None

        display_list: list[str] = []
        self._input_display_to_index = {}
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            ha_idx = int(dev.get("hostapi", -1))
            ha_name = hostapis[ha_idx]["name"] if 0 <= ha_idx < len(hostapis) else "?"
            disp = f"{idx}: {dev['name']}  [{ha_name}]"
            display_list.append(disp)
            self._input_display_to_index[disp] = idx

        self.input_combo.configure(values=display_list)

        default_disp: str | None = None
        if default_input is not None:
            for disp, di in self._input_display_to_index.items():
                if di == default_input:
                    default_disp = disp
                    break
        if default_disp is None and display_list:
            default_disp = display_list[0]
        if default_disp:
            self._input_choice.set(default_disp)
            self._input_device_index = self._input_display_to_index[default_disp]

    def _resolve_compute_device(self) -> str:
        choice = self._compute_choice.get()
        if choice == "CPU":
            return "cpu"
        if choice == "GPU (CUDA)":
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _on_input_changed(self, _event=None) -> None:
        disp = self._input_choice.get()
        self._input_device_index = self._input_display_to_index.get(disp)

    def _on_compute_changed(self, _event=None) -> None:
        with self._model_lock:
            self._model = None
        self._model_ready.clear()
        self._load_error = None
        self._load_thread = None
        choice = self._compute_choice.get()
        self._set_status(f"Compute set to {choice}. Model will reload on next Start.")

    def _on_language_changed(self, _event=None) -> None:
        self._set_status(f"Language: {self._language_choice.get()}.")

    def _resolve_language(self) -> str | None:
        return self._language_display_to_code.get(self._language_choice.get())

    def _set_status(self, msg: str) -> None:
        self._status.set(msg)

    def _ui_status(self, msg: str) -> None:
        self.root.after(0, lambda: self._set_status(msg))

    def _ui_error(self, title: str, msg: str, *, reset: bool = True) -> None:
        def show() -> None:
            messagebox.showerror(title, msg)
            if reset:
                self._state_idle()

        self.root.after(0, show)

    def _set_combos_state(self, enabled: bool) -> None:
        state = "readonly" if enabled else "disabled"
        self.input_combo.configure(state=state)
        self.compute_combo.configure(state=state)
        self.language_combo.configure(state=state)

    def _state_idle(self) -> None:
        self.btn_start.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.DISABLED)
        self.btn_clear.configure(state=tk.NORMAL)
        self.btn_copy.configure(state=tk.NORMAL)
        self._set_combos_state(True)
        self.text.configure(state="normal")

    def _state_recording(self) -> None:
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.NORMAL)
        self.btn_clear.configure(state=tk.DISABLED)
        self.btn_copy.configure(state=tk.NORMAL)
        self._set_combos_state(False)
        self.text.configure(state="disabled")

    def _state_finalizing(self) -> None:
        self.btn_start.configure(state=tk.DISABLED)
        self.btn_stop.configure(state=tk.DISABLED)
        self.btn_clear.configure(state=tk.DISABLED)
        self.btn_copy.configure(state=tk.NORMAL)
        self._set_combos_state(False)
        self.text.configure(state="disabled")

    def _ensure_model_load_started(self) -> None:
        with self._model_lock:
            if self._model is not None:
                return
            if self._load_error is not None:
                return
            if self._load_thread is not None and self._load_thread.is_alive():
                return
            self._model_ready.clear()
            self._load_thread = threading.Thread(target=self._load_model_worker, daemon=True)
            self._load_thread.start()

    def _load_model_worker(self) -> None:
        device = self._device_str
        self._ui_status(f"Loading Whisper '{self._model_name}' on {device}…")
        try:
            import whisper

            model = whisper.load_model(self._model_name, device=device)
        except Exception as e:  # noqa: BLE001
            self._load_error = str(e)
            self._model_ready.set()
            self._ui_error("Model load failed", self._load_error, reset=False)
            self._ui_status("Model failed to load.")
            return

        with self._model_lock:
            self._model = model
        self._model_ready.set()
        self._ui_status(f"Model ready ({device}).")

    def _record_worker(self) -> None:
        def callback(indata, _frames, _time, status) -> None:  # type: ignore[no-untyped-def]
            if self._record_stop.is_set():
                return
            self._audio_chunks.append(indata.copy())

        try:
            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype=np.float32,
                callback=callback,
                device=self._input_device_index,
                blocksize=1024,
            ):
                while not self._record_stop.is_set():
                    sd.sleep(100)
        except Exception as e:  # noqa: BLE001
            self._record_error = str(e)
            self._record_stop.set()
            self._recorded_audio = np.array([], dtype=np.float32)
            return

        if self._audio_chunks:
            audio = np.concatenate(self._audio_chunks, axis=0).reshape(-1)
        else:
            audio = np.array([], dtype=np.float32)
        self._recorded_audio = audio

    def _snapshot_audio(self) -> np.ndarray:
        # CPython list operations are GIL-atomic; slice to detach from the producer.
        n = len(self._audio_chunks)
        if not n:
            return np.array([], dtype=np.float32)
        try:
            return np.concatenate(self._audio_chunks[:n], axis=0).reshape(-1)
        except ValueError:
            return np.array([], dtype=np.float32)

    def _live_worker(self) -> None:
        while not self._record_stop.is_set():
            if self._model_ready.wait(timeout=0.25):
                break
        if self._record_stop.is_set() or self._load_error:
            return

        with self._model_lock:
            model = self._model
        if model is None:
            return

        use_fp16 = self._device_str == "cuda"
        last_pass = 0.0
        while not self._record_stop.is_set():
            elapsed = time.monotonic() - last_pass
            if elapsed < LIVE_MIN_INTERVAL:
                time.sleep(min(LIVE_MIN_INTERVAL - elapsed, 0.1))
                continue

            audio = self._snapshot_audio()
            if audio.size < LIVE_MIN_SAMPLES:
                time.sleep(0.1)
                continue

            interim = ""
            try:
                result = model.transcribe(
                    audio,
                    fp16=use_fp16,
                    verbose=False,
                    condition_on_previous_text=False,
                    language=self._resolve_language(),
                )
                interim = (result.get("text") or "").strip()
                self._last_live_covered_samples = int(audio.shape[0])
                self._last_live_interim_text = interim
            except Exception:  # noqa: BLE001
                pass
            last_pass = time.monotonic()

            if self._record_stop.is_set():
                break
            self.root.after(0, self._update_interim, interim)

    def _separator_if_needed(self) -> str:
        existing = self.text.get("1.0", "end-1c")
        if not existing or existing.endswith((" ", "\n")):
            return ""
        return " "

    @contextmanager
    def _text_writable(self):
        prev = str(self.text.cget("state"))
        if prev != "normal":
            self.text.configure(state="normal")
        try:
            yield
        finally:
            if prev != "normal":
                self.text.configure(state=prev)

    def _update_interim(self, interim: str) -> None:
        with self._text_writable():
            self.text.delete("interim_start", "end-1c")
            if interim:
                sep = self._separator_if_needed()
                self.text.insert("end-1c", sep + interim, "interim")
            self.text.see("end-1c")

    def _on_start(self) -> None:
        if self._input_device_index is None:
            messagebox.showerror("No microphone", "Select an input device first.")
            return

        self._device_str = self._resolve_compute_device()

        if self._load_error is not None:
            self._load_error = None
            self._load_thread = None
            self._model_ready.clear()
        self._ensure_model_load_started()

        self._record_stop.clear()
        self._record_error = None
        self._audio_chunks = []
        self._recorded_audio = np.array([], dtype=np.float32)
        self._last_live_covered_samples = 0
        self._last_live_interim_text = ""

        self.text.mark_set("interim_start", "end-1c")
        self.text.mark_gravity("interim_start", tk.LEFT)

        self._state_recording()
        self._set_status("Listening… (model may still be loading)")

        def run_recorder() -> None:
            self._record_worker()
            err = self._record_error
            if err:
                self._ui_error("Microphone error", err)
                self._ui_status("Ready.")

        self._record_thread = threading.Thread(target=run_recorder, daemon=True)
        self._record_thread.start()

        self._live_thread = threading.Thread(target=self._live_worker, daemon=True)
        self._live_thread.start()

    def _on_stop(self) -> None:
        self._record_stop.set()
        self._state_finalizing()
        self._set_status("Stopping…")
        threading.Thread(target=self._finalize_worker, daemon=True).start()

    def _finalize_worker(self) -> None:
        if self._record_thread is not None:
            self._record_thread.join(timeout=10.0)
        if self._live_thread is not None:
            self._live_thread.join(timeout=15.0)
        self._finalize_transcription_worker()

    def _try_get_transcribe_model(self) -> object | None:
        if not self._model_ready.wait(timeout=600):
            self._ui_error("Timeout", "Whisper model did not finish loading.")
            self._ui_status("Ready.")
            return None

        if self._load_error:
            self._ui_status("Ready.")
            self.root.after(0, self._state_idle)
            return None

        with self._model_lock:
            model = self._model
        if model is None:
            self._ui_error("Model missing", "Whisper model is not available.")
            self._ui_status("Ready.")
            return None

        return model

    @staticmethod
    def _merge_transcript_parts(prefix: str, tail: str) -> str:
        a = prefix.strip()
        b = tail.strip()
        if not a:
            return b
        if not b:
            return a
        if a.endswith((" ", "\n")) or b.startswith((" ", "\n")):
            return f"{a}{b}"
        return f"{a} {b}"

    def _finalize_transcription_worker(self) -> None:
        model = self._try_get_transcribe_model()
        if model is None:
            return

        full = self._recorded_audio
        min_samples = int(SAMPLE_RATE * 0.3)
        if full.size < min_samples:
            self.root.after(0, self._finalize_empty)
            return

        covered = min(self._last_live_covered_samples, int(full.shape[0]))
        tail = full[covered:]

        if covered == 0:
            self._transcribe_worker(full, model=model)
            return

        prefix_text = self._last_live_interim_text.strip()

        if tail.size < min_samples:
            self.root.after(0, self._finalize_text, prefix_text)
            return

        self._ui_status("Transcribing remainder…")
        use_fp16 = self._device_str == "cuda"
        try:
            result = model.transcribe(
                tail,
                fp16=use_fp16,
                verbose=False,
                language=self._resolve_language(),
            )
            tail_text = (result.get("text") or "").strip()
        except Exception as e:  # noqa: BLE001
            self._ui_error("Transcription failed", str(e))
            self._ui_status("Ready.")
            return

        combined = self._merge_transcript_parts(prefix_text, tail_text)
        self.root.after(0, self._finalize_text, combined)

    def _transcribe_worker(self, audio: np.ndarray, model: object | None = None) -> None:
        if model is None:
            model = self._try_get_transcribe_model()
            if model is None:
                return

        if audio.size < SAMPLE_RATE * 0.3:
            self.root.after(0, self._finalize_empty)
            return

        self._ui_status("Transcribing…")
        use_fp16 = self._device_str == "cuda"
        try:
            result = model.transcribe(
                audio,
                fp16=use_fp16,
                verbose=False,
                language=self._resolve_language(),
            )
            text = (result.get("text") or "").strip()
        except Exception as e:  # noqa: BLE001
            self._ui_error("Transcription failed", str(e))
            self._ui_status("Ready.")
            return

        self.root.after(0, self._finalize_text, text)

    def _finalize_text(self, text: str) -> None:
        with self._text_writable():
            self.text.delete("interim_start", "end-1c")
            if text:
                sep = self._separator_if_needed()
                self.text.insert("end-1c", sep + text + " ", "final")
            self.text.mark_set("interim_start", "end-1c")
            self.text.see("end-1c")
        self._set_status("Ready.")
        self._state_idle()

    def _finalize_empty(self) -> None:
        with self._text_writable():
            self.text.delete("interim_start", "end-1c")
            self.text.mark_set("interim_start", "end-1c")
        self._set_status("Recording too short; nothing added.")
        self._state_idle()

    def _get_selection_text(self) -> str:
        try:
            return self.text.get("sel.first", "sel.last")
        except tk.TclError:
            return ""

    def _on_copy(self) -> None:
        sel = self._get_selection_text()
        text = sel if sel else self.text.get("1.0", "end-1c")
        self.root.clipboard_clear()
        if text:
            self.root.clipboard_append(text)
            self.root.update()
            scope = "selection" if sel else "all"
            self._set_status(f"Copied {len(text)} chars ({scope}).")
        else:
            self._set_status("Nothing to copy.")

    def _on_clear(self) -> None:
        with self._text_writable():
            self.text.delete("1.0", tk.END)
            self.text.mark_set("interim_start", "end-1c")
            self.text.mark_gravity("interim_start", tk.LEFT)
        self._set_status("Cleared.")

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    WhisperTranscriberApp().run()


if __name__ == "__main__":
    main()
