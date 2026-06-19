from __future__ import annotations

import math
import random
from pathlib import Path
from typing import List

import soundfile as sf
import torch
from torch import Tensor
import torchaudio


class NoiseMixer:
    def __init__(
        self,
        noise_dir: Path,
        sample_rate: int,
        target_len: int,
    ):
        self.noise_dir = Path(noise_dir)
        self.sample_rate = sample_rate
        self.target_len = target_len

        if not self.noise_dir.exists():
            raise FileNotFoundError(f"Папку з шумами не знайдено: {self.noise_dir}")

        self.noise_paths = sorted([
            p for p in self.noise_dir.glob("*.wav")
            if p.is_file()
        ])

        if not self.noise_paths:
            raise RuntimeError(f"У папці {self.noise_dir} не знайдено WAV-файлів шуму")

        self.noises: List[Tensor] = [
            self._load_noise(path)
            for path in self.noise_paths
        ]

        print("Завантажено шумові файли:")
        for path in self.noise_paths:
            print(" -", path.name)

    def _load_noise(self, path: Path) -> Tensor:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)

        waveform = torch.from_numpy(audio).transpose(0, 1)  # [channels, samples]

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sr,
                new_freq=self.sample_rate,
            )

        if waveform.shape[1] < self.target_len:
            repeats = math.ceil(self.target_len / waveform.shape[1])
            waveform = waveform.repeat(1, repeats)

        waveform = waveform.clamp(-1.0, 1.0)

        return waveform

    def _random_noise_segment(self, rng: random.Random) -> Tensor:
        noise = rng.choice(self.noises)

        max_start = noise.shape[1] - self.target_len

        if max_start <= 0:
            return noise[:, :self.target_len]

        start = rng.randint(0, max_start)
        return noise[:, start:start + self.target_len]

    def mix_with_snr(
        self,
        waveform: Tensor,
        snr_db: float,
        rng: random.Random,
    ) -> Tensor:

        noise = self._random_noise_segment(rng).to(waveform.device)

        signal_power = waveform.pow(2).mean().clamp_min(1e-8)
        noise_power = noise.pow(2).mean().clamp_min(1e-8)

        target_noise_power = signal_power / (10 ** (snr_db / 10.0))
        scale = torch.sqrt(target_noise_power / noise_power)

        mixed = waveform + noise * scale

        peak = mixed.abs().max().clamp_min(1e-8)
        if peak > 1.0:
            mixed = mixed / peak

        return mixed.clamp(-1.0, 1.0)