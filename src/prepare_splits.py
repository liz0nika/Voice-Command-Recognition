from __future__ import annotations

import random
from pathlib import Path
from typing import List, Tuple

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    SPLITS_DIR,
    COMMAND_CLASSES,
    N_TRAIN,
    N_VAL,
    N_TEST,
    SEED,
)


def list_wavs_for_class(class_name: str) -> List[Path]:
    class_dir = DATA_DIR / class_name

    if not class_dir.exists():
        raise FileNotFoundError(f"Папку класу не знайдено: {class_dir}")

    wav_files = sorted([
        p for p in class_dir.glob("*.wav")
        if p.is_file()
    ])

    if not wav_files:
        raise RuntimeError(f"У папці {class_dir} не знайдено WAV-файлів")

    return wav_files


def to_relative_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def write_tsv(items: List[Tuple[Path, int]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for wav_path, label_idx in items:
            f.write(f"{to_relative_path(wav_path)}\t{label_idx}\n")


def main() -> None:
    random.seed(SEED)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    train_items: List[Tuple[Path, int]] = []
    val_items: List[Tuple[Path, int]] = []
    test_items: List[Tuple[Path, int]] = []

    required_count = N_TRAIN + N_VAL + N_TEST

    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("DATA_DIR:", DATA_DIR)
    print("SPLITS_DIR:", SPLITS_DIR)
    print("Класи команд:", COMMAND_CLASSES)
    print("Потрібно файлів на клас:", required_count)
    print()

    for label_idx, class_name in enumerate(COMMAND_CLASSES):
        wav_files = list_wavs_for_class(class_name)

        if len(wav_files) < required_count:
            raise RuntimeError(
                f"Недостатньо WAV-файлів для класу '{class_name}'. "
                f"Потрібно {required_count}, доступно {len(wav_files)}. "
                f"Зменш N_TRAIN/N_VAL/N_TEST у config.py або перевір папку data/{class_name}."
            )

        random.shuffle(wav_files)

        selected = wav_files[:required_count]

        train_part = selected[:N_TRAIN]
        val_part = selected[N_TRAIN:N_TRAIN + N_VAL]
        test_part = selected[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]

        train_items.extend((p, label_idx) for p in train_part)
        val_items.extend((p, label_idx) for p in val_part)
        test_items.extend((p, label_idx) for p in test_part)

        print(
            f"{label_idx:2d} | {class_name:>10} | "
            f"усі файли: {len(wav_files):5d} | "
            f"train: {len(train_part):4d} | "
            f"val: {len(val_part):4d} | "
            f"test: {len(test_part):4d}"
        )

    random.shuffle(train_items)
    random.shuffle(val_items)
    random.shuffle(test_items)

    train_path = SPLITS_DIR / "train.tsv"
    val_path = SPLITS_DIR / "val.tsv"
    test_path = SPLITS_DIR / "test.tsv"

    write_tsv(train_items, train_path)
    write_tsv(val_items, val_path)
    write_tsv(test_items, test_path)

    print()
    print("Готово. Файли розмітки збережено:")
    print(" -", train_path, "rows:", len(train_items))
    print(" -", val_path, "rows:", len(val_items))
    print(" -", test_path, "rows:", len(test_items))

    print()
    print("Очікувано:")
    print(" train:", len(COMMAND_CLASSES) * N_TRAIN)
    print(" val  :", len(COMMAND_CLASSES) * N_VAL)
    print(" test :", len(COMMAND_CLASSES) * N_TEST)


if __name__ == "__main__":
    main()