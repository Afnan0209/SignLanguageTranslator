import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
 
from model_architecture import (
    SignLanguageDataset,
    get_model,
    SEQUENCE_LENGTH,
    INPUT_SIZE,
    LANDMARKS_DIR,
    METADATA_FILE,
)
 
 
# ─────────────────────────────────────────────
# TRAINING CONFIGURATION
# ─────────────────────────────────────────────
 
USE_DUMMY_DATA  = False     # flip to False when Person 1 delivers data
MODEL_TYPE      = "gru"     # "gru" recommended for CPU — faster than lstm, similar accuracy
 
EPOCHS          = 300
BATCH_SIZE      = 16        # kept small — only 4 samples currently, will grow
LEARNING_RATE   = 1e-3
WEIGHT_DECAY    = 1e-4
VAL_RATIO       = 0.15
PATIENCE        = 50        # early stop if val loss stalls for N epochs
 
SAVE_DIR        = "models/"
MODEL_SAVE_PATH = os.path.join(SAVE_DIR, "sign_model.pth")
LOG_SAVE_PATH   = os.path.join(SAVE_DIR, "training_log.json")
 
# Dummy data config (only used when USE_DUMMY_DATA = True)
DUMMY_NUM_CLASSES = 4       # matches current labels: candy, Holiday, Smile, Up
DUMMY_NUM_SAMPLES = 200
 
 
# ─────────────────────────────────────────────
# 1.  DUMMY DATASET
# ─────────────────────────────────────────────
 
class DummyDataset(Dataset):
    """
    Generates random tensors shaped exactly like Person 1's real data.
    Shape: (SEQUENCE_LENGTH=30, INPUT_SIZE=63)
    Use this to verify the full pipeline before real data arrives.
    """
    def __init__(self, num_samples, num_classes):
        self.num_samples = num_samples
        self.num_classes = num_classes
 
    def __len__(self):
        return self.num_samples
 
    def __getitem__(self, idx):
        x = torch.randn(SEQUENCE_LENGTH, INPUT_SIZE)
        y = torch.randint(0, self.num_classes, (1,)).item()
        return x, torch.tensor(y, dtype=torch.long)
 
 
# ─────────────────────────────────────────────
# 2.  DATA LOADERS
# ─────────────────────────────────────────────
 
def build_dataloaders(use_dummy: bool):
    if use_dummy:
        print("[Data] DUMMY mode — using random tensors (shape: 30x63)")
        train_ds    = DummyDataset(DUMMY_NUM_SAMPLES, DUMMY_NUM_CLASSES)
        val_ds      = DummyDataset(int(DUMMY_NUM_SAMPLES * VAL_RATIO), DUMMY_NUM_CLASSES)
        num_classes = DUMMY_NUM_CLASSES
    else:
        print(f"[Data] Real mode — loading from {LANDMARKS_DIR} + {METADATA_FILE}")
        train_ds    = SignLanguageDataset(LANDMARKS_DIR, METADATA_FILE, split="train", val_ratio=VAL_RATIO)
        val_ds      = SignLanguageDataset(LANDMARKS_DIR, METADATA_FILE, split="val",   val_ratio=VAL_RATIO)
        num_classes = train_ds.num_classes
 
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=torch.cuda.is_available()
    )
    return train_loader, val_loader, num_classes
 
 
# ─────────────────────────────────────────────
# 3.  TRAIN ONE EPOCH
# ─────────────────────────────────────────────
 
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
 
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
 
        logits = model(x)
        loss   = criterion(logits, y)
        loss.backward()
 
        # Gradient clipping — essential for RNNs to avoid exploding gradients
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
 
        total_loss += loss.item() * x.size(0)
        correct    += (logits.argmax(dim=1) == y).sum().item()
        total      += x.size(0)
 
    return total_loss / total, 100.0 * correct / total
 
 
# ─────────────────────────────────────────────
# 4.  VALIDATE
# ─────────────────────────────────────────────
 
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
 
    with torch.no_grad():
        for x, y in loader:
            x, y   = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits, y)
 
            total_loss += loss.item() * x.size(0)
            correct    += (logits.argmax(dim=1) == y).sum().item()
            total      += x.size(0)
 
    return total_loss / total, 100.0 * correct / total
 
 
# ─────────────────────────────────────────────
# 5.  EARLY STOPPING
# ─────────────────────────────────────────────
 
class EarlyStopping:
    def __init__(self, patience, save_path):
        self.patience    = patience
        self.save_path   = save_path
        self.best_loss   = float("inf")
        self.counter     = 0
        self.should_stop = False
 
    def step(self, train_loss, model):
        if train_loss < self.best_loss:
            self.best_loss = train_loss
            self.counter   = 0
            torch.save(model.state_dict(), self.save_path)
            print(f"    Saved best model (train_loss={train_loss:.4f})")
        else:
            self.counter += 1
            print(f"    No improvement ({self.counter}/{self.patience})")
            if self.counter >= self.patience:
                self.should_stop = True
 
 
# ─────────────────────────────────────────────
# 6.  MAIN TRAINING LOOP
# ─────────────────────────────────────────────
 
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
    print(f"\n{'='*55}")
    print(f"  SL-Translation — Training")
    print(f"{'='*55}")
    print(f"  Device     : {device}")
    print(f"  Model      : {MODEL_TYPE.upper()}")
    print(f"  Input size : {INPUT_SIZE} features x {SEQUENCE_LENGTH} frames")
    print(f"  Epochs     : {EPOCHS}")
    print(f"  Dummy data : {USE_DUMMY_DATA}")
    print(f"{'='*55}\n")
 
    train_loader, val_loader, num_classes = build_dataloaders(USE_DUMMY_DATA)
    print(f"  Classes: {num_classes}\n")
 
    model        = get_model(MODEL_TYPE, num_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,}\n")
 
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
 
    os.makedirs(SAVE_DIR, exist_ok=True)
    early_stop = EarlyStopping(patience=PATIENCE, save_path=MODEL_SAVE_PATH)
    log = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
 
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss,   val_acc   = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
 
        print(
            f"  Epoch {epoch:>3}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f}  acc: {train_acc:5.1f}% | "
            f"Val loss: {val_loss:.4f}  acc: {val_acc:5.1f}% | "
            f"{time.time()-t0:.1f}s"
        )
 
        log["train_loss"].append(round(train_loss, 4))
        log["train_acc"].append(round(train_acc,   2))
        log["val_loss"].append(round(val_loss,     4))
        log["val_acc"].append(round(val_acc,       2))
 
        early_stop.step(train_loss, model)
        if early_stop.should_stop:
            print(f"\n  Early stopping at epoch {epoch}")
            break
 
    with open(LOG_SAVE_PATH, "w") as f:
        json.dump(log, f, indent=2)
 
    print(f"\n{'='*55}")
    print(f"  Done!")
    print(f"  Model  -> {MODEL_SAVE_PATH}")
    print(f"  Log    -> {LOG_SAVE_PATH}")
    print(f"  Labels -> labels.json")
    print(f"{'='*55}\n")
 
 
# ─────────────────────────────────────────────
# 7.  EVALUATE SAVED MODEL
# ─────────────────────────────────────────────
 
def evaluate_saved_model():
    """
    Loads sign_model.pth and prints validation accuracy.
    Call this after training to quickly verify your checkpoint.
 
    Usage:
        from train import evaluate_saved_model
        evaluate_saved_model()
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_loader, num_classes = build_dataloaders(USE_DUMMY_DATA)
 
    model = get_model(MODEL_TYPE, num_classes).to(device)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    print(f"[Eval] Loaded: {MODEL_SAVE_PATH}")
 
    val_loss, val_acc = validate(model, val_loader, nn.CrossEntropyLoss(), device)
    print(f"[Eval] Val loss: {val_loss:.4f}  |  Val accuracy: {val_acc:.1f}%")
    return val_loss, val_acc
 
 
# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
 
if __name__ == "__main__":
    train()