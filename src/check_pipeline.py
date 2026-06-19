from torch.utils.data import DataLoader

from config import COMMAND_CLASSES, SPLITS_DIR
from dataset import SpeechCommandDataset, AudioConfig
from model import CommandCNN


def main() -> None:
    train_tsv = SPLITS_DIR / "train.tsv"

    dataset = SpeechCommandDataset(
        tsv_path=train_tsv,
        class_names=COMMAND_CLASSES,
        audio_cfg=AudioConfig(),
    )

    print("Кількість прикладів у train:", len(dataset))

    x, y = dataset[0]
    print("Один приклад:")
    print(" x shape:", x.shape)
    print(" y:", y, "| class:", COMMAND_CLASSES[y])

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True,
        num_workers=0,
    )

    batch_x, batch_y = next(iter(loader))

    print()
    print("Batch:")
    print(" batch_x shape:", batch_x.shape)
    print(" batch_y shape:", batch_y.shape)

    model = CommandCNN(num_classes=len(COMMAND_CLASSES))
    output = model(batch_x)

    print()
    print("Model output:")
    print(" output shape:", output.shape)


if __name__ == "__main__":
    main()