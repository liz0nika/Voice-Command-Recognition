from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import Any

import customtkinter as ctk
import sounddevice as sd
import soundfile as sf
from tkinter import filedialog, messagebox

from config import RUNS_DIR
from predict_command import CommandPredictor


MODEL_PATH = RUNS_DIR / "cnn_robust_v2" / "best_model.pt"


class RobotVoiceCommandApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Voice Command Control — Robot Manipulator")
        self.geometry("1180x760")
        self.minsize(1080, 700)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.predictor = CommandPredictor(model_path=MODEL_PATH)
        self.audio_path: str | None = None
        self.temp_record_path: str | None = None

        self.colors = {
            "bg": "#080A0F",
            "panel": "#111722",
            "panel_2": "#151C29",
            "panel_3": "#0D121B",
            "orange": "#FF8C1A",
            "orange_2": "#FF5F1A",
            "text": "#F2F2F2",
            "muted": "#AAB0BB",
            "green": "#27D17F",
            "yellow": "#FFB020",
            "red": "#FF4D4D",
            "border": "#3A2A1C",
        }

        self.configure(fg_color=self.colors["bg"])

        self._build_layout()
        self._set_idle_state()

    def _build_layout(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        header = ctk.CTkFrame(
            self,
            fg_color=self.colors["panel"],
            corner_radius=24,
            border_width=1,
            border_color="#3B2B1D",
        )
        header.grid(row=0, column=0, padx=22, pady=(20, 12), sticky="ew")
        header.grid_columnconfigure(0, weight=1)
        header.grid_columnconfigure(1, weight=0)

        title_block = ctk.CTkFrame(header, fg_color="transparent")
        title_block.grid(row=0, column=0, padx=26, pady=22, sticky="w")

        kicker = ctk.CTkLabel(
            title_block,
            text="INDUSTRIAL ROBOTICS VOICE INTERFACE",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.colors["orange"],
        )
        kicker.pack(anchor="w")

        title = ctk.CTkLabel(
            title_block,
            text="Система розпізнавання голосових команд",
            font=ctk.CTkFont(size=32, weight="bold"),
            text_color=self.colors["text"],
        )
        title.pack(anchor="w", pady=(6, 5))

        subtitle = ctk.CTkLabel(
            title_block,
            text=(
                "Локальна програмна підсистема для розпізнавання коротких команд "
                "оператора та формування високорівневого результату керування роботом-маніпулятором."
            ),
            font=ctk.CTkFont(size=14),
            text_color=self.colors["muted"],
            wraplength=760,
            justify="left",
        )
        subtitle.pack(anchor="w")

        badge_row = ctk.CTkFrame(title_block, fg_color="transparent")
        badge_row.pack(anchor="w", pady=(14, 0))

        for badge in ["ROBOT MANIPULATOR", "CNN MODEL", "NOISE ROBUST", "CONFIDENCE ≥ 0.70"]:
            label = ctk.CTkLabel(
                badge_row,
                text=badge,
                font=ctk.CTkFont(size=11, weight="bold"),
                text_color="#FFD2A3",
                fg_color="#2A1A0E",
                corner_radius=20,
                padx=12,
                pady=6,
            )
            label.pack(side="left", padx=(0, 8))

        gear_box = ctk.CTkFrame(header, fg_color="transparent")
        gear_box.grid(row=0, column=1, padx=28, pady=18, sticky="e")

        gear = ctk.CTkLabel(
            gear_box,
            text="⚙",
            font=ctk.CTkFont(size=94, weight="bold"),
            text_color="#3B2614",
        )
        gear.pack()

        main = ctk.CTkFrame(self, fg_color="transparent")
        main.grid(row=1, column=0, padx=22, pady=(0, 18), sticky="nsew")
        main.grid_columnconfigure(0, weight=1)
        main.grid_columnconfigure(1, weight=1)
        main.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(
            main,
            fg_color=self.colors["panel"],
            corner_radius=22,
            border_width=1,
            border_color="#30261D",
        )
        left.grid(row=0, column=0, padx=(0, 10), sticky="nsew")
        left.grid_columnconfigure(0, weight=1)

        right = ctk.CTkFrame(
            main,
            fg_color=self.colors["panel"],
            corner_radius=22,
            border_width=1,
            border_color="#30261D",
        )
        right.grid(row=0, column=1, padx=(10, 0), sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(3, weight=1)

        self._build_left_panel(left)
        self._build_right_panel(right)

    def _build_left_panel(self, parent: ctk.CTkFrame):
        ctk.CTkLabel(
            parent,
            text="Вхідний аудіосигнал",
            font=ctk.CTkFont(size=21, weight="bold"),
            text_color=self.colors["text"],
        ).grid(row=0, column=0, padx=22, pady=(22, 6), sticky="w")

        ctk.CTkLabel(
            parent,
            text=(
                "Оберіть WAV-файл або запишіть команду через мікрофон. "
                "Після цього натисніть кнопку розпізнавання."
            ),
            font=ctk.CTkFont(size=13),
            text_color=self.colors["muted"],
            wraplength=480,
            justify="left",
        ).grid(row=1, column=0, padx=22, pady=(0, 16), sticky="w")

        file_card = ctk.CTkFrame(
            parent,
            fg_color=self.colors["panel_2"],
            corner_radius=18,
            border_width=1,
            border_color="#2A2F3A",
        )
        file_card.grid(row=2, column=0, padx=22, pady=(0, 16), sticky="ew")
        file_card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            file_card,
            text="Джерело аудіо",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.colors["orange"],
        ).grid(row=0, column=0, padx=18, pady=(16, 6), sticky="w")

        self.file_label = ctk.CTkLabel(
            file_card,
            text="Файл не обрано",
            font=ctk.CTkFont(size=13),
            text_color=self.colors["muted"],
            anchor="w",
            justify="left",
            wraplength=470,
        )
        self.file_label.grid(row=1, column=0, padx=18, pady=(0, 14), sticky="ew")

        buttons = ctk.CTkFrame(file_card, fg_color="transparent")
        buttons.grid(row=2, column=0, padx=18, pady=(0, 18), sticky="ew")
        buttons.grid_columnconfigure((0, 1), weight=1)

        self.open_button = ctk.CTkButton(
            buttons,
            text="ОБРАТИ WAV-ФАЙЛ",
            command=self.choose_file,
            height=42,
            fg_color="#222A36",
            hover_color="#303948",
            text_color=self.colors["text"],
            font=ctk.CTkFont(size=13, weight="bold"),
            corner_radius=12,
        )
        self.open_button.grid(row=0, column=0, padx=(0, 8), sticky="ew")

        self.record_button = ctk.CTkButton(
            buttons,
            text="ЗАПИСАТИ 2 СЕК",
            command=self.record_audio_threaded,
            height=42,
            fg_color="#222A36",
            hover_color="#303948",
            text_color=self.colors["text"],
            font=ctk.CTkFont(size=13, weight="bold"),
            corner_radius=12,
        )
        self.record_button.grid(row=0, column=1, padx=(8, 0), sticky="ew")

        command_card = ctk.CTkFrame(
            parent,
            fg_color=self.colors["panel_2"],
            corner_radius=18,
            border_width=1,
            border_color="#2A2F3A",
        )
        command_card.grid(row=3, column=0, padx=22, pady=(0, 16), sticky="ew")

        ctk.CTkLabel(
            command_card,
            text="Підтримувані команди",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color=self.colors["orange"],
        ).pack(anchor="w", padx=18, pady=(16, 6))

        ctk.CTkLabel(
            command_card,
            text="yes · no · up · down · left · right · on · off · stop · go · forward · backward",
            font=ctk.CTkFont(size=13),
            text_color=self.colors["muted"],
            wraplength=470,
            justify="left",
        ).pack(anchor="w", padx=18, pady=(0, 16))

        self.predict_button = ctk.CTkButton(
            parent,
            text="РОЗПІЗНАТИ КОМАНДУ",
            command=self.predict_threaded,
            height=56,
            fg_color=self.colors["orange"],
            hover_color=self.colors["orange_2"],
            text_color="#111111",
            font=ctk.CTkFont(size=16, weight="bold"),
            corner_radius=16,
        )
        self.predict_button.grid(row=4, column=0, padx=22, pady=(4, 18), sticky="ew")

        self.progress = ctk.CTkProgressBar(
            parent,
            progress_color=self.colors["orange"],
            fg_color="#252B35",
            height=10,
            corner_radius=10,
        )
        self.progress.grid(row=5, column=0, padx=22, pady=(0, 16), sticky="ew")
        self.progress.set(0)

        self.system_note = ctk.CTkLabel(
            parent,
            text="SYSTEM READY · LOCAL CNN INFERENCE MODULE",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color="#6F7785",
        )
        self.system_note.grid(row=6, column=0, padx=22, pady=(0, 18), sticky="w")

    def _build_right_panel(self, parent: ctk.CTkFrame):
        ctk.CTkLabel(
            parent,
            text="Панель результату",
            font=ctk.CTkFont(size=21, weight="bold"),
            text_color=self.colors["text"],
        ).grid(row=0, column=0, padx=22, pady=(22, 8), sticky="w")

        self.result_card = ctk.CTkFrame(
            parent,
            fg_color=self.colors["panel_2"],
            corner_radius=20,
            border_width=1,
            border_color="#2A2F3A",
        )
        self.result_card.grid(row=1, column=0, padx=22, pady=(0, 18), sticky="ew")
        self.result_card.grid_columnconfigure(0, weight=1)

        self.status_label = ctk.CTkLabel(
            self.result_card,
            text="ОЧІКУВАННЯ КОМАНДИ",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=self.colors["muted"],
            fg_color="#202633",
            corner_radius=18,
            padx=12,
            pady=8,
        )
        self.status_label.grid(row=0, column=0, padx=18, pady=(18, 12), sticky="w")

        self.command_label = ctk.CTkLabel(
            self.result_card,
            text="—",
            font=ctk.CTkFont(size=44, weight="bold"),
            text_color=self.colors["orange"],
        )
        self.command_label.grid(row=1, column=0, padx=18, pady=(0, 4), sticky="w")

        self.confidence_label = ctk.CTkLabel(
            self.result_card,
            text="Рівень упевненості: —",
            font=ctk.CTkFont(size=15, weight="bold"),
            text_color=self.colors["text"],
        )
        self.confidence_label.grid(row=2, column=0, padx=18, pady=(0, 10), sticky="w")

        self.message_box = ctk.CTkTextbox(
            self.result_card,
            height=82,
            fg_color=self.colors["panel_3"],
            text_color=self.colors["muted"],
            border_width=1,
            border_color="#242C38",
            corner_radius=14,
            font=ctk.CTkFont(size=13),
            wrap="word",
        )
        self.message_box.grid(row=3, column=0, padx=18, pady=(0, 18), sticky="ew")
        self.message_box.insert("1.0", "Завантажте аудіо або запишіть команду з мікрофона.")
        self.message_box.configure(state="disabled")

        ctk.CTkLabel(
            parent,
            text="Top-5 найімовірніших класів",
            font=ctk.CTkFont(size=17, weight="bold"),
            text_color=self.colors["text"],
        ).grid(row=2, column=0, padx=22, pady=(0, 10), sticky="w")

        self.top_frame = ctk.CTkFrame(
            parent,
            fg_color=self.colors["panel_2"],
            corner_radius=18,
            border_width=1,
            border_color="#2A2F3A",
        )
        self.top_frame.grid(row=3, column=0, padx=22, pady=(0, 20), sticky="nsew")
        self.top_frame.grid_columnconfigure(0, weight=1)

        self.top_rows: list[dict[str, Any]] = []
        for i in range(5):
            row = ctk.CTkFrame(self.top_frame, fg_color="transparent")
            row.grid(row=i, column=0, padx=16, pady=(14 if i == 0 else 6, 6), sticky="ew")
            row.grid_columnconfigure(1, weight=1)

            rank = ctk.CTkLabel(
                row,
                text=f"{i + 1}",
                width=30,
                font=ctk.CTkFont(size=13, weight="bold"),
                text_color=self.colors["orange"],
            )
            rank.grid(row=0, column=0, padx=(0, 10), sticky="w")

            name = ctk.CTkLabel(
                row,
                text="—",
                font=ctk.CTkFont(size=14, weight="bold"),
                text_color=self.colors["text"],
                anchor="w",
            )
            name.grid(row=0, column=1, sticky="ew")

            value = ctk.CTkLabel(
                row,
                text="—",
                width=72,
                font=ctk.CTkFont(size=13),
                text_color=self.colors["muted"],
            )
            value.grid(row=0, column=2, padx=(10, 0), sticky="e")

            bar = ctk.CTkProgressBar(
                row,
                progress_color=self.colors["orange"],
                fg_color="#252B35",
                height=7,
                corner_radius=8,
            )
            bar.grid(row=1, column=1, columnspan=2, pady=(6, 0), sticky="ew")
            bar.set(0)

            self.top_rows.append({"name": name, "value": value, "bar": bar})

    def _set_idle_state(self):
        self.status_label.configure(
            text="ОЧІКУВАННЯ КОМАНДИ",
            text_color=self.colors["muted"],
            fg_color="#202633",
        )
        self.command_label.configure(text="—", text_color=self.colors["orange"])
        self.confidence_label.configure(text="Рівень упевненості: —")
        self._set_message("Завантажте WAV-файл або запишіть коротку команду з мікрофона.")
        self._clear_top_predictions()

    def _set_message(self, text: str):
        self.message_box.configure(state="normal")
        self.message_box.delete("1.0", "end")
        self.message_box.insert("1.0", text)
        self.message_box.configure(state="disabled")

    def _clear_top_predictions(self):
        for row in self.top_rows:
            row["name"].configure(text="—")
            row["value"].configure(text="—")
            row["bar"].set(0)

    def choose_file(self):
        path = filedialog.askopenfilename(
            title="Оберіть WAV-файл",
            filetypes=[
                ("WAV audio", "*.wav"),
                ("Audio files", "*.wav *.mp3 *.flac *.ogg"),
                ("All files", "*.*"),
            ],
        )

        if not path:
            return

        self.audio_path = path
        self.file_label.configure(text=Path(path).name, text_color=self.colors["text"])
        self.system_note.configure(text="AUDIO FILE LOADED · READY FOR RECOGNITION")
        self._set_idle_state()

    def record_audio_threaded(self):
        thread = threading.Thread(target=self._record_audio, daemon=True)
        thread.start()

    def _record_audio(self):
        try:
            self.after(0, self._set_recording_ui)

            sample_rate = 16000
            duration_sec = 2.0

            recording = sd.rec(
                int(duration_sec * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
            )
            sd.wait()

            temp_dir = Path(tempfile.gettempdir())
            temp_path = temp_dir / "voice_command_recorded.wav"
            sf.write(temp_path, recording, sample_rate)

            self.temp_record_path = str(temp_path)
            self.audio_path = str(temp_path)

            self.after(0, lambda: self._set_recorded_ui(temp_path))

        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Помилка запису", str(exc)))
            self.after(0, self._set_ready_ui)

    def _set_recording_ui(self):
        self.progress.set(0.35)
        self.system_note.configure(text="RECORDING AUDIO · PLEASE SAY A COMMAND")
        self.record_button.configure(state="disabled")
        self.predict_button.configure(state="disabled")
        self.file_label.configure(text="Запис з мікрофона...", text_color=self.colors["yellow"])

    def _set_recorded_ui(self, path: Path):
        self.progress.set(0.0)
        self.record_button.configure(state="normal")
        self.predict_button.configure(state="normal")
        self.file_label.configure(text=f"Записано: {path.name}", text_color=self.colors["text"])
        self.system_note.configure(text="MICROPHONE RECORD SAVED · READY FOR RECOGNITION")
        self._set_idle_state()

    def _set_ready_ui(self):
        self.progress.set(0.0)
        self.record_button.configure(state="normal")
        self.predict_button.configure(state="normal")
        self.system_note.configure(text="SYSTEM READY · LOCAL CNN INFERENCE MODULE")

    def predict_threaded(self):
        if self.audio_path is None:
            messagebox.showwarning(
                "Аудіо не обрано",
                "Оберіть WAV-файл або запишіть команду з мікрофона.",
            )
            return

        thread = threading.Thread(target=self._predict, daemon=True)
        thread.start()

    def _predict(self):
        try:
            self.after(0, self._set_processing_ui)

            result = self.predictor.predict(self.audio_path, top_k=5)

            self.after(0, lambda: self._show_prediction(result))

        except Exception as exc:
            self.after(0, lambda: self._show_error(str(exc)))

    def _set_processing_ui(self):
        self.progress.set(0.65)
        self.system_note.configure(text="PROCESSING AUDIO · CNN INFERENCE RUNNING")
        self.predict_button.configure(state="disabled")
        self.open_button.configure(state="disabled")
        self.record_button.configure(state="disabled")

    def _show_prediction(self, result: dict[str, Any]):
        command = str(result["predicted_command"])
        confidence = float(result["confidence"])
        accepted = bool(result["accepted"])
        message = str(result["message"])

        if accepted:
            self.status_label.configure(
                text="● COMMAND ACCEPTED",
                text_color="#9EFFC7",
                fg_color="#123021",
            )
            self.command_label.configure(text=command.upper(), text_color=self.colors["green"])
        else:
            self.status_label.configure(
                text="▲ REPEAT REQUIRED",
                text_color="#FFD27A",
                fg_color="#36270D",
            )
            self.command_label.configure(text=command.upper(), text_color=self.colors["yellow"])

        self.confidence_label.configure(text=f"Рівень упевненості: {confidence:.4f}")
        self._set_message(message)

        top_predictions = result.get("top_predictions", [])
        for i, row in enumerate(self.top_rows):
            if i < len(top_predictions):
                item = top_predictions[i]
                name = str(item["command"])
                value = float(item["confidence"])

                row["name"].configure(text=name)
                row["value"].configure(text=f"{value:.4f}")
                row["bar"].set(max(0.0, min(1.0, value)))
            else:
                row["name"].configure(text="—")
                row["value"].configure(text="—")
                row["bar"].set(0)

        self.progress.set(1.0)
        self.system_note.configure(text="RECOGNITION COMPLETE · RESULT READY")
        self.predict_button.configure(state="normal")
        self.open_button.configure(state="normal")
        self.record_button.configure(state="normal")

        self.after(1200, lambda: self.progress.set(0.0))

    def _show_error(self, error_text: str):
        self.status_label.configure(
            text="ERROR",
            text_color="#FFB3B3",
            fg_color="#351616",
        )
        self.command_label.configure(text="—", text_color=self.colors["red"])
        self.confidence_label.configure(text="Рівень упевненості: —")
        self._set_message(f"Помилка під час розпізнавання: {error_text}")
        self._clear_top_predictions()
        self.progress.set(0.0)
        self.system_note.configure(text="ERROR · CHECK AUDIO OR MODEL FILE")
        self.predict_button.configure(state="normal")
        self.open_button.configure(state="normal")
        self.record_button.configure(state="normal")


if __name__ == "__main__":
    app = RobotVoiceCommandApp()
    app.mainloop()