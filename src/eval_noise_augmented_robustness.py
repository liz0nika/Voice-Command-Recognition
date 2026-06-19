from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import (
    COMMAND_CLASSES,
    SPLITS_DIR,
    NOISE_RUN_DIR,
    RUNS_DIR,
    NOISE_DIR,
    SEED,
)
from dataset import SpeechCommandDataset, AudioConfig
from noisy_dataset import NoisySpeechCommandDataset
from model import CommandCNN


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64
NUM_WORKERS = 0
EVAL_RUN_DIR = RUNS_DIR / "noise_augmented_robustness_eval"


SNR_TESTS: Dict[str, Optional[Tuple[float, float]]] = {
    "clean": None,
    "noisy_snr_20db": (18.0, 22.0),
    "noisy_snr_10db": (8.0, 12.0),
    "noisy_snr_5db": (3.0, 7.0),
}


def safe_torch_load(path: Path):
    try:
        return torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=DEVICE)


def make_loader(snr_range: Optional[Tuple[float, float]]) -> DataLoader:
    audio_cfg = AudioConfig()
    test_tsv = SPLITS_DIR / "test.tsv"

    if snr_range is None:
        dataset = SpeechCommandDataset(
            tsv_path=test_tsv,
            class_names=COMMAND_CLASSES,
            audio_cfg=audio_cfg,
        )
    else:
        dataset = NoisySpeechCommandDataset(
            tsv_path=test_tsv,
            class_names=COMMAND_CLASSES,
            noise_dir=NOISE_DIR,
            audio_cfg=audio_cfg,
            noise_prob=1.0,
            snr_db_range=snr_range,
            seed=SEED,
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    return loader


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    desc: str,
):
    model.eval()

    total_loss = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []

    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)

        preds = torch.argmax(logits, dim=1)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)

    return avg_loss, acc, y_true, y_pred


def save_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm)
    plt.title("Confusion matrix")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.xticks(np.arange(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(np.arange(len(class_names)), class_names)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    EVAL_RUN_DIR.mkdir(parents=True, exist_ok=True)

    model_path = NOISE_RUN_DIR / "best_model.pt"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Не знайдено модель: {model_path}. "
            f"Спочатку запусти train_clean.py"
        )

    print("DEVICE:", DEVICE)
    print("Модель:", model_path)
    print("Папка результатів:", EVAL_RUN_DIR)
    print()

    checkpoint = safe_torch_load(model_path)

    model = CommandCNN(num_classes=len(COMMAND_CLASSES)).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = nn.CrossEntropyLoss()

    summary_rows = []

    for test_name, snr_range in SNR_TESTS.items():
        print("=" * 80)
        print("Тест:", test_name)

        if snr_range is None:
            print("Режим: чисті тестові дані")
        else:
            print(f"Режим: зашумлені тестові дані, SNR range = {snr_range}")

        out_dir = EVAL_RUN_DIR / test_name
        out_dir.mkdir(parents=True, exist_ok=True)

        loader = make_loader(snr_range)

        test_loss, test_acc, y_true, y_pred = evaluate(
            model=model,
            loader=loader,
            criterion=criterion,
            desc=test_name,
        )

        report = classification_report(
            y_true,
            y_pred,
            target_names=COMMAND_CLASSES,
            digits=4,
        )

        print()
        print("test_loss:", round(test_loss, 4))
        print("test_acc: ", round(test_acc, 4))
        print()
        print(report)

        with (out_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
            f.write(f"TEST: {test_name}\n")
            f.write(f"SNR range: {snr_range}\n")
            f.write(f"test_loss: {test_loss:.4f}\n")
            f.write(f"test_acc: {test_acc:.4f}\n\n")
            f.write(report)

        save_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=COMMAND_CLASSES,
            out_path=out_dir / "confusion_matrix.png",
        )

        summary_rows.append({
            "test_name": test_name,
            "snr_range": str(snr_range),
            "test_loss": test_loss,
            "test_acc": test_acc,
        })

    summary_json_path = EVAL_RUN_DIR / "summary.json"
    with summary_json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    summary_csv_path = EVAL_RUN_DIR / "summary.csv"
    with summary_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["test_name", "snr_range", "test_loss", "test_acc"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print()
    print("=" * 80)
    print("ПІДСУМОК")
    for row in summary_rows:
        print(
            f"{row['test_name']:>15} | "
            f"loss={row['test_loss']:.4f} | "
            f"acc={row['test_acc']:.4f}"
        )

    print()
    print("Готово. Результати збережено у:", EVAL_RUN_DIR)
0

if __name__ == "__main__":
    main()