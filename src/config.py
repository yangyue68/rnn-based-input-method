from pathlib import Path
import torch

ROOT_DIR=Path(__file__).parent.parent
MODELS_DIR=ROOT_DIR/"models"
PROCESSED_DIR=ROOT_DIR/"data"/"processed"
RAW_DIR=ROOT_DIR/"data"/"raw"
LOG_DIR=ROOT_DIR/"logs"
BATCH_SIZE=32
NUM_WORKERS=4
SEQ_LEN=5
EMBEDDING_DIM=128
HIDDEN_DIM=256
RNN_LAYERS=2
LEARNING_RATE=0.01
EPOCHS=10
DEVICE="cuda" if torch.cuda.is_available() else "cpu"

if __name__ == '__main__':
    print(MODELS_DIR)
    print(RAW_DIR)