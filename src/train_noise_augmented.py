from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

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
    NOISE_DIR,
    SEED,
)
from dataset import SpeechCommandDataset, AudioConfig
from noisy_dataset import NoisySpeechCommandDataset
from model import CommandCNN


BATCH_SIZE = 32
EPOCHS = 35
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 8
NUM_WORKERS = 0

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SpecAugment(nn.Module):
    def __init__(self, time_mask: int = 12, freq_mask: int = 6):
        super().__init__()
        self.time_mask = time_mask
        self.freq_mask = freq_mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        batch_size, _, freq_count, time_count = x.shape

        for i in range(batch_size):
            f = torch.randint(0, self.freq_mask + 1, (1,)).item()
            if f > 0 and freq_count - f > 0:
                f0 = torch.randint(0, freq_count - f, (1,)).item()
                x[i, :, f0:f0 + f, :] = 0

            t = torch.randint(0, self.time_mask + 1, (1,)).item()
            if t > 0 and time_count - t > 0:
                t0 = torch.randint(0, time_count - t, (1,)).item()
                x[i, :, :, t0:t0 + t] = 0

        return x


def make_loaders() -> Tuple[DataLoader, DataLoader, DataLoader]:
    audio_cfg = AudioConfig()

    train_ds = NoisySpeechCommandDataset(
        tsv_path=SPLITS_DIR / "train.tsv",
        class_names=COMMAND_CLASSES,
        noise_dir=NOISE_DIR,
        audio_cfg=audio_cfg,
        noise_prob=0.8,
        snr_db_range=(5.0, 20.0),
        seed=SEED,
        deterministic=False,
    )

    val_ds = NoisySpeechCommandDataset(
        tsv_path=SPLITS_DIR / "val.tsv",
        class_names=COMMAND_CLASSES,
        noise_dir=NOISE_DIR,
        audio_cfg=audio_cfg,
        noise_prob=1.0,
        snr_db_range=(8.0, 12.0),
        seed=SEED,
        deterministic=True,
    )

    test_ds = SpeechCommandDataset(
        tsv_path=SPLITS_DIR / "test.tsv",
        class_names=COMMAND_CLASSES,
        audio_cfg=audio_cfg,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    spec_aug: SpecAugment,
) -> Tuple[float, float]:
    model.train()

    total_loss = 0.0
    y_true: List[int] = []
    y_pred: List[int] = []

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        x = spec_aug(x)

        optimizer.zero_grad()

        logits = model(x)
        loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)

        preds = torch.argmax(logits, dim=1)

        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(y_true, y_pred)

    return avg_loss, acc


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    desc: str,
) -> Tuple[float, float, List[int], List[int]]:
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


def save_history_plot(history: Dict[str, List[float]], out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    acc_path = out_path.with_name("accuracy_curve.png")

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["train_acc"], label="Train accuracy")
    plt.plot(epochs, history["val_acc"], label="Val accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and validation accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(acc_path, dpi=200)
    plt.close()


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
    set_seed(SEED)

    NOISE_RUN_DIR.mkdir(parents=True, exist_ok=True)

    print("DEVICE:", DEVICE)
    print("Класи команд:", COMMAND_CLASSES)
    print("Кількість класів:", len(COMMAND_CLASSES))
    print("Папка результатів:", NOISE_RUN_DIR)
    print("Train noise prob: 0.8")
    print("Train SNR range: 5-20 dB")
    print("Val SNR range: 8-12 dB")
    print()

    train_loader, val_loader, test_loader = make_loaders()

    print("Train samples:", len(train_loader.dataset))
    print("Val samples:  ", len(val_loader.dataset))
    print("Test samples: ", len(test_loader.dataset))
    print()

    model = CommandCNN(num_classes=len(COMMAND_CLASSES)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    spec_aug = SpecAugment(time_mask=12, freq_mask=6)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0

    best_model_path = NOISE_RUN_DIR / "best_model.pt"

    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            spec_aug=spec_aug,
        )

        val_loss, val_acc, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            desc="val_noisy",
        )

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc_noisy={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": COMMAND_CLASSES,
                    "audio_config": AudioConfig().__dict__,
                    "best_val_acc_noisy": best_val_acc,
                    "best_epoch": best_epoch,
                    "train_noise_prob": 0.8,
                    "train_snr_range": [5.0, 20.0],
                    "val_snr_range": [8.0, 12.0],
                },
                best_model_path,
            )

            print(f"Збережено нову найкращу модель: val_acc_noisy={best_val_acc:.4f}")
        else:
            patience_counter += 1
            print(f"Без покращення: {patience_counter}/{PATIENCE}")

        print()

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

    with (NOISE_RUN_DIR / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    save_history_plot(history, NOISE_RUN_DIR / "loss_curve.png")

    print("Завантаження найкращої моделі для тестування на чистому test...")
    checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc, y_true, y_pred = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        desc="test_clean",
    )

    print()
    print("CLEAN TEST RESULTS FOR NOISE-AUGMENTED MODEL")
    print("test_loss:", round(test_loss, 4))
    print("test_acc: ", round(test_acc, 4))

    report = classification_report(
        y_true,
        y_pred,
        target_names=COMMAND_CLASSES,
        digits=4,
    )

    print()
    print(report)

    with (NOISE_RUN_DIR / "classification_report_clean_test.txt").open("w", encoding="utf-8") as f:
        f.write("CLEAN TEST RESULTS FOR NOISE-AUGMENTED MODEL\n")
        f.write(f"test_loss: {test_loss:.4f}\n")
        f.write(f"test_acc: {test_acc:.4f}\n\n")
        f.write(report)

    save_confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        class_names=COMMAND_CLASSES,
        out_path=NOISE_RUN_DIR / "confusion_matrix_clean_test.png",
    )

    summary = {
        "best_epoch": best_epoch,
        "best_val_acc_noisy": best_val_acc,
        "clean_test_loss": test_loss,
        "clean_test_acc": test_acc,
        "classes": COMMAND_CLASSES,
        "train_noise_prob": 0.8,
        "train_snr_range": [5.0, 20.0],
        "val_snr_range": [8.0, 12.0],
    }

    with (NOISE_RUN_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print()
    print("Готово. Результати збережено у:", NOISE_RUN_DIR)


if __name__ == "__main__":
    main()