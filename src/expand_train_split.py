from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

from config import (
    PROJECT_ROOT,
    DATA_DIR,
    SPLITS_DIR,
    COMMAND_CLASSES,
    SEED,
)


NEW_N_TRAIN = 1100


def read_tsv(path: Path) -> List[Tuple[str, int]]:
    items = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            wav_path, label_idx = line.split("\t")
            items.append((wav_path, int(label_idx)))

    return items


def write_tsv(items: List[Tuple[str, int]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for wav_path, label_idx in items:
            f.write(f"{wav_path}\t{label_idx}\n")


def to_rel_path(path: Path) -> str:
    return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")


def list_class_wavs(class_name: str) -> List[str]:
    class_dir = DATA_DIR / class_name

    wav_files = sorted([
        to_rel_path(p)
        for p in class_dir.glob("*.wav")
        if p.is_file()
    ])

    return wav_files


def group_by_label(items: List[Tuple[str, int]]) -> Dict[int, List[str]]:
    grouped: Dict[int, List[str]] = {i: [] for i in range(len(COMMAND_CLASSES))}

    for wav_path, label_idx in items:
        grouped[label_idx].append(wav_path)

    return grouped


def main() -> None:
    random.seed(SEED)

    train_path = SPLITS_DIR / "train.tsv"
    val_path = SPLITS_DIR / "val.tsv"
    test_path = SPLITS_DIR / "test.tsv"

    if not train_path.exists() or not val_path.exists() or not test_path.exists():
        raise FileNotFoundError("Спочатку потрібно створити train/val/test через prepare_splits.py")

    old_train = read_tsv(train_path)
    val_items = read_tsv(val_path)
    test_items = read_tsv(test_path)

    val_set: Set[str] = {p for p, _ in val_items}
    test_set: Set[str] = {p for p, _ in test_items}

    old_train_by_label = group_by_label(old_train)

    new_train_items: List[Tuple[str, int]] = []

    print("Розширення train.tsv")
    print("Val/test залишаються без змін")
    print("NEW_N_TRAIN:", NEW_N_TRAIN)
    print()

    for label_idx, class_name in enumerate(COMMAND_CLASSES):
        all_wavs = list_class_wavs(class_name)

        forbidden = val_set | test_set

        available = [
            p for p in all_wavs
            if p not in forbidden
        ]

        if len(available) < NEW_N_TRAIN:
            raise RuntimeError(
                f"Недостатньо файлів для класу '{class_name}'. "
                f"Потрібно {NEW_N_TRAIN} train, доступно {len(available)} "
                f"після виключення val/test."
            )

        old_train_paths = old_train_by_label[label_idx]
        old_train_paths = [
            p for p in old_train_paths
            if p in available
        ]

        old_set = set(old_train_paths)

        candidates_extra = [
            p for p in available
            if p not in old_set
        ]

        random.shuffle(candidates_extra)

        need_extra = NEW_N_TRAIN - len(old_train_paths)

        if need_extra < 0:
            selected = old_train_paths[:NEW_N_TRAIN]
        else:
            selected = old_train_paths + candidates_extra[:need_extra]

        if len(selected) != NEW_N_TRAIN:
            raise RuntimeError(
                f"Для класу '{class_name}' отримано {len(selected)} train, "
                f"очікувалось {NEW_N_TRAIN}"
            )

        new_train_items.extend((p, label_idx) for p in selected)

        print(
            f"{label_idx:2d} | {class_name:>10} | "
            f"old train: {len(old_train_paths):4d} | "
            f"new train: {len(selected):4d} | "
            f"available: {len(available):4d}"
        )

    random.shuffle(new_train_items)

    backup_path = SPLITS_DIR / "train_before_expand.tsv"
    write_tsv(old_train, backup_path)
    write_tsv(new_train_items, train_path)

    print()
    print("Готово.")
    print("Backup старого train:", backup_path)
    print("Новий train:", train_path, "rows:", len(new_train_items))
    print("Val rows:", len(val_items))
    print("Test rows:", len(test_items))


if __name__ == "__main__":
    main()