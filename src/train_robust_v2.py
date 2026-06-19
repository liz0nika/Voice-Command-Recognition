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
    NOISE_DIR,
    RUNS_DIR,
    SEED,
)
from dataset import SpeechCommandDataset, AudioConfig
from noisy_dataset import NoisySpeechCommandDataset
from model import CommandCNN


ROBUST_V2_RUN_DIR = RUNS_DIR / "cnn_robust_v2"

BATCH_SIZE = 32
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 9
NUM_WORKERS = 0

TRAIN_NOISE_PROB = 0.65
TRAIN_SNR_RANGE = (3.0, 25.0)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


VAL_TESTS = {
    "clean": None,
    "noisy_20db": (18.0, 22.0),
    "noisy_10db": (8.0, 12.0),
    "noisy_5db": (3.0, 7.0),
}

SCORE_WEIGHTS = {
    "clean": 0.35,
    "noisy_20db": 0.25,
    "noisy_10db": 0.25,
    "noisy_5db": 0.15,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SpecAugment(nn.Module):
    def __init__(self, time_mask: int = 10, freq_mask: int = 5):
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


def make_train_loader() -> DataLoader:
    audio_cfg = AudioConfig()

    train_ds = NoisySpeechCommandDataset(
        tsv_path=SPLITS_DIR / "train.tsv",
        class_names=COMMAND_CLASSES,
        noise_dir=NOISE_DIR,
        audio_cfg=audio_cfg,
        noise_prob=TRAIN_NOISE_PROB,
        snr_db_range=TRAIN_SNR_RANGE,
        seed=SEED,
        deterministic=False,
    )

    return DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
    )


def make_eval_loader(split_name: str, snr_range) -> DataLoader:
    audio_cfg = AudioConfig()
    tsv_path = SPLITS_DIR / f"{split_name}.tsv"

    if snr_range is None:
        ds = SpeechCommandDataset(
            tsv_path=tsv_path,
            class_names=COMMAND_CLASSES,
            audio_cfg=audio_cfg,
        )
    else:
        ds = NoisySpeechCommandDataset(
            tsv_path=tsv_path,
            class_names=COMMAND_CLASSES,
            noise_dir=NOISE_DIR,
            audio_cfg=audio_cfg,
            noise_prob=1.0,
            snr_db_range=snr_range,
            seed=SEED,
            deterministic=True,
        )

    return DataLoader(
        ds,
        batch_size=64,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )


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
    plt.plot(epochs, history["val_clean_acc"], label="Val clean acc")
    plt.plot(epochs, history["val_noisy_10db_acc"], label="Val noisy 10 dB acc")
    plt.plot(epochs, history["combined_score"], label="Combined score")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.title("Training dynamics")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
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

    ROBUST_V2_RUN_DIR.mkdir(parents=True, exist_ok=True)

    print("DEVICE:", DEVICE)
    print("Run dir:", ROBUST_V2_RUN_DIR)
    print("Train noise prob:", TRAIN_NOISE_PROB)
    print("Train SNR range:", TRAIN_SNR_RANGE)
    print("Score weights:", SCORE_WEIGHTS)
    print()

    train_loader = make_train_loader()

    val_loaders = {
        name: make_eval_loader("val", snr_range)
        for name, snr_range in VAL_TESTS.items()
    }

    test_loaders = {
        name: make_eval_loader("test", snr_range)
        for name, snr_range in VAL_TESTS.items()
    }

    print("Train samples:", len(train_loader.dataset))
    print("Val samples:", len(next(iter(val_loaders.values())).dataset))
    print("Test samples:", len(next(iter(test_loaders.values())).dataset))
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
        mode="max",
        factor=0.5,
        patience=3,
    )

    spec_aug = SpecAugment(time_mask=10, freq_mask=5)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_clean_acc": [],
        "val_noisy_20db_acc": [],
        "val_noisy_10db_acc": [],
        "val_noisy_5db_acc": [],
        "combined_score": [],
    }

    best_score = 0.0
    best_epoch = 0
    patience_counter = 0

    best_model_path = ROBUST_V2_RUN_DIR / "best_model.pt"

    for epoch in range(1, EPOCHS + 1):
        print(f"Epoch {epoch}/{EPOCHS}")

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            spec_aug=spec_aug,
        )

        val_results = {}

        for name, loader in val_loaders.items():
            _, val_acc, _, _ = evaluate(
                model=model,
                loader=loader,
                criterion=criterion,
                desc=f"val_{name}",
            )
            val_results[name] = val_acc

        combined_score = sum(
            SCORE_WEIGHTS[name] * val_results[name]
            for name in SCORE_WEIGHTS
        )

        scheduler.step(combined_score)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_clean_acc"].append(val_results["clean"])
        history["val_noisy_20db_acc"].append(val_results["noisy_20db"])
        history["val_noisy_10db_acc"].append(val_results["noisy_10db"])
        history["val_noisy_5db_acc"].append(val_results["noisy_5db"])
        history["combined_score"].append(combined_score)

        print(
            f"train_loss={train_loss:.4f} | "
            f"train_acc={train_acc:.4f} | "
            f"val_clean={val_results['clean']:.4f} | "
            f"val_20db={val_results['noisy_20db']:.4f} | "
            f"val_10db={val_results['noisy_10db']:.4f} | "
            f"val_5db={val_results['noisy_5db']:.4f} | "
            f"score={combined_score:.4f}"
        )

        if combined_score > best_score:
            best_score = combined_score
            best_epoch = epoch
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": COMMAND_CLASSES,
                    "audio_config": AudioConfig().__dict__,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "score_weights": SCORE_WEIGHTS,
                    "train_noise_prob": TRAIN_NOISE_PROB,
                    "train_snr_range": TRAIN_SNR_RANGE,
                    "val_results": val_results,
                },
                best_model_path,
            )

            print(f"Збережено найкращу модель: score={best_score:.4f}")
        else:
            patience_counter += 1
            print(f"Без покращення: {patience_counter}/{PATIENCE}")

        print()

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

    with (ROBUST_V2_RUN_DIR / "history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    save_history_plot(history, ROBUST_V2_RUN_DIR / "training_dynamics.png")

    print("Завантаження найкращої моделі для фінального тестування...")
    checkpoint = torch.load(best_model_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    final_summary = {
        "best_epoch": best_epoch,
        "best_score": best_score,
        "test_results": {},
    }

    for name, loader in test_loaders.items():
        print("=" * 80)
        print("TEST:", name)

        test_loss, test_acc, y_true, y_pred = evaluate(
            model=model,
            loader=loader,
            criterion=criterion,
            desc=f"test_{name}",
        )

        report = classification_report(
            y_true,
            y_pred,
            target_names=COMMAND_CLASSES,
            digits=4,
        )

        print("test_loss:", round(test_loss, 4))
        print("test_acc: ", round(test_acc, 4))
        print()
        print(report)

        out_dir = ROBUST_V2_RUN_DIR / f"test_{name}"
        out_dir.mkdir(parents=True, exist_ok=True)

        with (out_dir / "classification_report.txt").open("w", encoding="utf-8") as f:
            f.write(f"TEST: {name}\n")
            f.write(f"test_loss: {test_loss:.4f}\n")
            f.write(f"test_acc: {test_acc:.4f}\n\n")
            f.write(report)

        save_confusion_matrix(
            y_true=y_true,
            y_pred=y_pred,
            class_names=COMMAND_CLASSES,
            out_path=out_dir / "confusion_matrix.png",
        )

        final_summary["test_results"][name] = {
            "test_loss": test_loss,
            "test_acc": test_acc,
        }

    with (ROBUST_V2_RUN_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(final_summary, f, indent=2)

    print()
    print("=" * 80)
    print("ПІДСУМОК ROBUST V2")
    print("best_epoch:", best_epoch)
    print("best_score:", round(best_score, 4))

    for name, result in final_summary["test_results"].items():
        print(
            f"{name:>10} | "
            f"loss={result['test_loss']:.4f} | "
            f"acc={result['test_acc']:.4f}"
        )

    print()
    print("Готово. Результати збережено у:", ROBUST_V2_RUN_DIR)


if __name__ == "__main__":
    main()