from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
SPLITS_DIR = DATA_DIR / "splits_commands"
NOISE_DIR = DATA_DIR / "_background_noise_"

RUNS_DIR = PROJECT_ROOT / "runs"

CLEAN_RUN_DIR = RUNS_DIR / "cnn_clean"
NOISE_RUN_DIR = RUNS_DIR / "cnn_noise_augmented"
ROBUSTNESS_RUN_DIR = RUNS_DIR / "noise_robustness_eval"


COMMAND_CLASSES = [
    "yes",
    "no",
    "up",
    "down",
    "left",
    "right",
    "on",
    "off",
    "stop",
    "go",
    "forward",
    "backward",
]


SAMPLE_RATE = 16000
DURATION_SEC = 1.0

N_MELS = 64
N_FFT = 400
HOP_LENGTH = 160

N_TRAIN = 800
N_VAL = 200
N_TEST = 200

SEED = 42