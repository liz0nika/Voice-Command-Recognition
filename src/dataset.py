from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional, Union

import torch
from torch import Tensor
from torch.utils.data import Dataset
import torchaudio
import soundfile as sf

from config import (
    PROJECT_ROOT,
    SAMPLE_RATE,
    DURATION_SEC,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
)


@dataclass
class AudioConfig:
    sample_rate: int = SAMPLE_RATE
    duration_sec: float = DURATION_SEC
    n_mels: int = N_MELS
    n_fft: int = N_FFT
    hop_length: int = HOP_LENGTH
    f_min: int = 20
    f_max: Optional[int] = None
    use_log_mel: bool = True


class SpeechCommandDataset(Dataset):
    def __init__(
        self,
        tsv_path: Union[str, Path],
        class_names: List[str],
        audio_cfg: Optional[AudioConfig] = None,
    ):
        super().__init__()

        self.tsv_path = Path(tsv_path)
        self.class_names = class_names
        self.audio_cfg = audio_cfg or AudioConfig()

        self.items: List[Tuple[str, int]] = self._read_tsv(self.tsv_path)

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

    @staticmethod
    def _read_tsv(tsv_path: Path) -> List[Tuple[str, int]]:
        if not tsv_path.exists():
            raise FileNotFoundError(f"TSV-файл не знайдено: {tsv_path}")

        items: List[Tuple[str, int]] = []

        with tsv_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                wav_path, label_idx = line.split("\t")
                items.append((wav_path, int(label_idx)))

        return items

    def __len__(self) -> int:
        return len(self.items)

    def _resolve_path(self, wav_path: str) -> Path:
        path = Path(wav_path)

        if path.is_absolute():
            return path

        return PROJECT_ROOT / path

    def _load_wav(self, wav_path: str) -> Tensor:
        full_path = self._resolve_path(wav_path)

        audio, sr = sf.read(str(full_path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(audio).transpose(0, 1)

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.audio_cfg.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sr,
                new_freq=self.audio_cfg.sample_rate,
            )

        target_len = int(self.audio_cfg.sample_rate * self.audio_cfg.duration_sec)
        cur_len = waveform.shape[1]

        if cur_len < target_len:
            waveform = torch.nn.functional.pad(
                waveform,
                (0, target_len - cur_len),
            )
        elif cur_len > target_len:
            waveform = waveform[:, :target_len]

        waveform = waveform.clamp(-1.0, 1.0)

        return waveform

    def _to_features(self, waveform: Tensor) -> Tensor:
        mel = self.mel_transform(waveform)  # [1, n_mels, time]

        if self.audio_cfg.use_log_mel:
            mel = self.db_transform(mel)

        mel = (mel - mel.mean()) / (mel.std() + 1e-6)

        return mel

    def __getitem__(self, idx: int) -> Tuple[Tensor, int]:
        wav_path, label_idx = self.items[idx]

        waveform = self._load_wav(wav_path)
        features = self._to_features(waveform)

        return features, label_idx