from __future__ import annotations

import random
from pathlib import Path
from typing import List, Optional, Tuple, Union

from torch import Tensor

from dataset import SpeechCommandDataset, AudioConfig
from noise_utils import NoiseMixer


class NoisySpeechCommandDataset(SpeechCommandDataset):
    def __init__(
        self,
        tsv_path: Union[str, Path],
        class_names: List[str],
        noise_dir: Union[str, Path],
        audio_cfg: Optional[AudioConfig] = None,
        noise_prob: float = 1.0,
        snr_db_range: Tuple[float, float] = (8.0, 12.0),
        seed: int = 42,
        deterministic: bool = True,
    ):
        super().__init__(
            tsv_path=tsv_path,
            class_names=class_names,
            audio_cfg=audio_cfg,
        )

        self.noise_prob = noise_prob
        self.snr_db_range = snr_db_range
        self.seed = seed
        self.deterministic = deterministic

        target_len = int(self.audio_cfg.sample_rate * self.audio_cfg.duration_sec)

        self.noise_mixer = NoiseMixer(
            noise_dir=Path(noise_dir),
            sample_rate=self.audio_cfg.sample_rate,
            target_len=target_len,
        )

    def _make_rng(self, idx: int) -> random.Random:
        if self.deterministic:
            return random.Random(self.seed + idx)

        return random.Random()

    def __getitem__(self, idx: int):
        wav_path, label_idx = self.items[idx]

        waveform: Tensor = self._load_wav(wav_path)

        rng = self._make_rng(idx)

        if rng.random() < self.noise_prob:
            snr_db = rng.uniform(
                self.snr_db_range[0],
                self.snr_db_range[1],
            )

            waveform = self.noise_mixer.mix_with_snr(
                waveform=waveform,
                snr_db=snr_db,
                rng=rng,
            )

        features = self._to_features(waveform)

        return features, label_idx