import os
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
 
 
# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
 
SEQUENCE_LENGTH = 30        # fixed window we feed to the model
INPUT_SIZE      = 63        # 1 hand × 21 landmarks × 3 (x,y,z)
HIDDEN_SIZE     = 128       # LSTM/GRU hidden units
NUM_LAYERS      = 2         # stacked recurrent layers
DROPOUT         = 0.3       # dropout between layers
 
# Paths — must match Person 1's folder names
LANDMARKS_DIR   = "data/processed_data/"
METADATA_FILE   = "metadata.csv"
LABELS_FILE     = "labels.json"    # we generate this during dataset load
 
 
# ─────────────────────────────────────────────
# 1.  DATASET  (reads Person 1's actual format)
# ─────────────────────────────────────────────
 
class SignLanguageDataset(Dataset):
    """
    Reads .npy landmark files from a flat folder + metadata.csv.
 
    Handles variable-length sequences by:
      - TRUNCATING sequences longer  than SEQUENCE_LENGTH
      - PADDING    sequences shorter than SEQUENCE_LENGTH (with zeros)
 
    This keeps every sample at exactly (SEQUENCE_LENGTH, INPUT_SIZE)
    so the model always gets the same input shape.
    """
 
    def __init__(self, landmarks_dir: str, metadata_file: str,
                 split: str = "train", val_ratio: float = 0.15):
        """
        Args:
            landmarks_dir  : folder containing .npy files (Person 1's dataset_landmarks/)
            metadata_file  : path to metadata.csv
            split          : "train" or "val"
            val_ratio      : fraction held out for validation
        """
        self.landmarks_dir = landmarks_dir
 
        # Load metadata.csv
        df = pd.read_csv(metadata_file)
        assert "filename" in df.columns and "label" in df.columns, (
            "metadata.csv must have columns: filename, label"
        )
 
        # Build label -> index mapping  { "candy": 0, "Holiday": 1, ... }
        unique_labels     = sorted(df["label"].unique().tolist())
        self.label_map    = {lbl: idx for idx, lbl in enumerate(unique_labels)}
        self.num_classes  = len(self.label_map)
 
        # Save labels.json so Person 3 can use it in app_logic.py
        id_to_name = {str(v): k for k, v in self.label_map.items()}
        with open(LABELS_FILE, "w") as f:
            json.dump(id_to_name, f, indent=2)
 
        # Build (file_path, label_index) list
        all_samples = []
        for _, row in df.iterrows():
            fpath = os.path.join(landmarks_dir, row["filename"])
            if not os.path.exists(fpath):
                print(f"[WARNING] File not found, skipping: {fpath}")
                continue
            all_samples.append((fpath, self.label_map[row["label"]]))
 
        # Deterministic train / val split
        split_idx = int(len(all_samples) * (1 - val_ratio))
        self.samples = all_samples[:split_idx] if split == "train" else all_samples[split_idx:]
 
        print(f"[Dataset] '{split}' -> {len(self.samples)} samples | {self.num_classes} classes: {unique_labels}")
 
    def __len__(self):
        return len(self.samples)
 
    def pad_or_truncate(self, sequence: np.ndarray) -> np.ndarray:
        """
        Forces any sequence to exactly (SEQUENCE_LENGTH, INPUT_SIZE).
 
        Person 1's videos vary:  35 frames, 40 frames, 117 frames...
        We need a fixed shape for the model.
 
        Strategy:
          - If too long  -> take the MIDDLE 30 frames (captures the sign peak)
          - If too short -> pad with zeros at the END
        """
        n_frames = sequence.shape[0]
 
        if n_frames >= SEQUENCE_LENGTH:
            # Take middle N frames — the sign is usually in the middle of the video
            start = (n_frames - SEQUENCE_LENGTH) // 2
            return sequence[start : start + SEQUENCE_LENGTH]
        else:
            # Pad with zeros at the end
            pad = np.zeros((SEQUENCE_LENGTH - n_frames, INPUT_SIZE), dtype=np.float64)
            return np.vstack([sequence, pad])
 
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        raw_seq     = np.load(path)                         # shape: (N_frames, 63)
 
        # Validate feature dimension matches our INPUT_SIZE
        assert raw_seq.shape[1] == INPUT_SIZE, (
            f"Expected {INPUT_SIZE} features per frame, got {raw_seq.shape[1]} in {path}\n"
            f"Check if Person 1 changed their landmark extraction."
        )
 
        sequence = self.pad_or_truncate(raw_seq)            # shape: (30, 63)
        x = torch.tensor(sequence, dtype=torch.float32)
        y = torch.tensor(label,    dtype=torch.long)
        return x, y
 
 
# ─────────────────────────────────────────────
# 2.  LSTM MODEL
# ─────────────────────────────────────────────
 
class SignLanguageLSTM(nn.Module):
    """
    Multi-layer LSTM sequence classifier.
 
    Input  : (batch, 30, 63)
    Output : (batch, num_classes)  — raw logits, NOT softmax
    """
 
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super().__init__()
 
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)
 
    def forward(self, x):
        lstm_out, _ = self.lstm(x)          # (batch, seq, hidden)
        last_out    = lstm_out[:, -1, :]    # take last timestep
        return self.fc(self.dropout(last_out))
 
 
# ─────────────────────────────────────────────
# 3.  GRU MODEL  (lighter alternative)
# ─────────────────────────────────────────────
 
class SignLanguageGRU(nn.Module):
    """
    Multi-layer GRU sequence classifier.
 
    Fewer parameters than LSTM, similar accuracy, trains faster.
    Good default if you're on CPU-only.
 
    Input  : (batch, 30, 63)
    Output : (batch, num_classes)
    """
 
    def __init__(self, input_size, hidden_size, num_layers, num_classes, dropout=0.3):
        super().__init__()
 
        self.gru = nn.GRU(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, num_classes)
 
    def forward(self, x):
        gru_out, _ = self.gru(x)
        last_out   = gru_out[:, -1, :]
        return self.fc(self.dropout(last_out))
 
 
# ─────────────────────────────────────────────
# 4.  FACTORY FUNCTION
# ─────────────────────────────────────────────
 
def get_model(model_type: str, num_classes: int) -> nn.Module:
    """
    Returns the requested model ready to train.
 
    Args:
        model_type : "lstm" or "gru"
        num_classes: number of sign labels (read from metadata.csv)
 
    Usage:
        model = get_model("gru", num_classes=4)
    """
    kwargs = dict(
        input_size  = INPUT_SIZE,
        hidden_size = HIDDEN_SIZE,
        num_layers  = NUM_LAYERS,
        num_classes = num_classes,
        dropout     = DROPOUT,
    )
    if model_type.lower() == "lstm":
        return SignLanguageLSTM(**kwargs)
    elif model_type.lower() == "gru":
        return SignLanguageGRU(**kwargs)
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Choose 'lstm' or 'gru'.")
 
 
# ─────────────────────────────────────────────
# 5.  SANITY CHECK  (run without any data)
# ─────────────────────────────────────────────
 
if __name__ == "__main__":
    print("=" * 55)
    print("  model_architecture.py — sanity check")
    print(f"  INPUT_SIZE={INPUT_SIZE}  SEQ_LEN={SEQUENCE_LENGTH}")
    print("=" * 55)
 
    NUM_CLASSES = 4    # candy, Holiday, Smile, Up
 
    for arch in ["lstm", "gru"]:
        model       = get_model(arch, NUM_CLASSES)
        dummy_input = torch.randn(4, SEQUENCE_LENGTH, INPUT_SIZE)
        output      = model(dummy_input)
        params      = sum(p.numel() for p in model.parameters() if p.requires_grad)
 
        print(f"\n  [{arch.upper()}]")
        print(f"  Input  : {list(dummy_input.shape)}")
        print(f"  Output : {list(output.shape)}")
        print(f"  Params : {params:,}")
 
    print("\n  All good. Ready for train.py")
    print("=" * 55)