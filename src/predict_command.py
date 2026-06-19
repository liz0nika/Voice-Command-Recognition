from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio

from config import COMMAND_CLASSES, RUNS_DIR
from dataset import AudioConfig
from model import CommandCNN


DEFAULT_MODEL_PATH = RUNS_DIR / "cnn_robust_v2" / "best_model.pt"
DEFAULT_CONFIDENCE_THRESHOLD = 0.70


class CommandPredictor:
    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
        device: str | None = None,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        center_speech: bool = True,
    ):
        self.model_path = Path(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold
        self.center_speech = center_speech

        if not self.model_path.exists():
            raise FileNotFoundError(f"Модель не знайдено: {self.model_path}")

        checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=False,
        )

        self.class_names = checkpoint.get("class_names", COMMAND_CLASSES)

        self.audio_cfg = AudioConfig()
        checkpoint_audio_cfg = checkpoint.get("audio_config", {})

        if isinstance(checkpoint_audio_cfg, dict):
            for key, value in checkpoint_audio_cfg.items():
                if hasattr(self.audio_cfg, key):
                    setattr(self.audio_cfg, key, value)

        self.model = CommandCNN(num_classes=len(self.class_names)).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=self.audio_cfg.sample_rate,
            n_fft=self.audio_cfg.n_fft,
            hop_length=self.audio_cfg.hop_length,
            n_mels=self.audio_cfg.n_mels,
            f_min=self.audio_cfg.f_min,
            f_max=self.audio_cfg.f_max,
            power=2.0,
        )

        self.db_transform = torchaudio.transforms.AmplitudeToDB(
            stype="power",
            top_db=80.0,
        )

    def _load_audio(self, audio_path: Union[str, Path]) -> torch.Tensor:
        audio_path = Path(audio_path)

        if not audio_path.exists():
            raise FileNotFoundError(f"Аудіофайл не знайдено: {audio_path}")

        waveform_np, sample_rate = sf.read(str(audio_path), dtype="float32")

        if waveform_np.ndim > 1:
            waveform_np = np.mean(waveform_np, axis=1)

        waveform = torch.from_numpy(waveform_np).float().unsqueeze(0)

        if sample_rate != self.audio_cfg.sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sample_rate,
                new_freq=self.audio_cfg.sample_rate,
            )
            waveform = resampler(waveform)

        if self.center_speech:
            waveform = self._center_on_speech(waveform)

        waveform = self._fix_length(waveform)

        return waveform

    def _center_on_speech(self, waveform: torch.Tensor) -> torch.Tensor:

        sample_rate = self.audio_cfg.sample_rate
        target_len = int(sample_rate * self.audio_cfg.duration_sec)

        signal = waveform.squeeze(0)
        total_len = signal.numel()

        if total_len == 0:
            return waveform

        max_abs = signal.abs().max()

        if max_abs < 1e-5:
            return waveform

        frame_len = int(0.025 * sample_rate)
        hop_len = int(0.010 * sample_rate)

        if total_len < frame_len:
            return waveform

        frames = signal.unfold(0, frame_len, hop_len)
        energy = frames.pow(2).mean(dim=1)

        if energy.numel() == 0:
            return waveform

        threshold = max(
            float(energy.max().item()) * 0.10,
            float(energy.mean().item()) * 1.50,
        )

        active_frames = torch.where(energy > threshold)[0]

        if active_frames.numel() == 0:
            return waveform

        speech_start = int(active_frames[0].item() * hop_len)
        speech_end = int(active_frames[-1].item() * hop_len + frame_len)

        margin = int(0.08 * sample_rate)
        speech_start = max(0, speech_start - margin)
        speech_end = min(total_len, speech_end + margin)

        speech_center = (speech_start + speech_end) // 2
        desired_start = speech_center - target_len // 2
        desired_end = desired_start + target_len

        pad_left = max(0, -desired_start)
        pad_right = max(0, desired_end - total_len)

        if pad_left > 0 or pad_right > 0:
            waveform = torch.nn.functional.pad(waveform, (pad_left, pad_right))
            desired_start += pad_left

        desired_start = max(0, desired_start)
        desired_end = desired_start + target_len

        if desired_end <= waveform.shape[1]:
            waveform = waveform[:, desired_start:desired_end]

        return waveform

    def _fix_length(self, waveform: torch.Tensor) -> torch.Tensor:
        target_len = int(self.audio_cfg.sample_rate * self.audio_cfg.duration_sec)
        current_len = waveform.shape[1]

        if current_len < target_len:
            pad_len = target_len - current_len
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
        elif current_len > target_len:
            waveform = waveform[:, :target_len]

        return waveform

    def _make_features(self, waveform: torch.Tensor) -> torch.Tensor:
        mel = self.mel_transform(waveform)

        if self.audio_cfg.use_log_mel:
            mel = self.db_transform(mel)

        mean = mel.mean()
        std = mel.std().clamp_min(1e-6)
        mel = (mel - mean) / std

        return mel.unsqueeze(0)

    @torch.no_grad()
    def predict(
        self,
        audio_path: Union[str, Path],
        top_k: int = 5,
    ) -> Dict:
        waveform = self._load_audio(audio_path)
        features = self._make_features(waveform).to(self.device)

        logits = self.model(features)
        probs = torch.softmax(logits, dim=1).squeeze(0)

        top_k = min(top_k, len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k=top_k)

        top_predictions = []

        for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
            top_predictions.append(
                {
                    "command": self.class_names[idx],
                    "confidence": float(prob),
                }
            )

        best = top_predictions[0]
        accepted = best["confidence"] >= self.confidence_threshold

        if accepted:
            message = (
                f"Команда прийнята: {best['command']} "
                f"(упевненість {best['confidence']:.4f})."
            )
        else:
            message = (
                f"Команда розпізнана як {best['command']}, але рівень упевненості "
                f"{best['confidence']:.4f} нижчий за поріг {self.confidence_threshold:.2f}. "
                f"Скажіть «yes» для підтвердження або повторіть команду."
            )

        return {
            "audio_path": str(audio_path),
            "predicted_command": best["command"],
            "confidence": best["confidence"],
            "confidence_threshold": self.confidence_threshold,
            "accepted": accepted,
            "message": message,
            "top_predictions": top_predictions,
        }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Розпізнавання голосової команди з WAV-файлу."
    )

    parser.add_argument(
        "--audio",
        required=True,
        type=str,
        help="Шлях до WAV-файлу з голосовою командою.",
    )

    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        type=str,
        help="Шлях до файлу навченої моделі.",
    )

    parser.add_argument(
        "--top-k",
        default=5,
        type=int,
        help="Кількість найімовірніших команд для виведення.",
    )

    parser.add_argument(
        "--threshold",
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        type=float,
        help="Поріг упевненості для прийняття команди.",
    )

    parser.add_argument(
        "--no-center-speech",
        action="store_true",
        help="Вимкнути автоматичне центрування активної ділянки мовлення.",
    )

    args = parser.parse_args()

    predictor = CommandPredictor(
        model_path=args.model,
        confidence_threshold=args.threshold,
        center_speech=not args.no_center_speech,
    )

    result = predictor.predict(args.audio, top_k=args.top_k)

    print()
    print("PREDICTION RESULT")
    print("-" * 60)
    print("audio:", result["audio_path"])
    print("command:", result["predicted_command"])
    print("confidence:", f"{result['confidence']:.4f}")
    print("threshold:", f"{result['confidence_threshold']:.2f}")
    print("accepted:", result["accepted"])
    print("message:", result["message"])
    print()
    print("Top predictions:")

    for item in result["top_predictions"]:
        print(f"  {item['command']:>10}: {item['confidence']:.4f}")


if __name__ == "__main__":
    main()