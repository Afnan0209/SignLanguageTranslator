import json
import numpy as np
import torch
import torch.nn as nn
import sys
sys.path.append('src/')
from model_architecture import get_model, SignLanguageDataset, SEQUENCE_LENGTH, INPUT_SIZE
from torch.utils.data import DataLoader

with open('labels.json') as f:
    labels = json.load(f)

dataset = SignLanguageDataset('data/processed_data/', 'metadata.csv', split='train', val_ratio=0.0)
loader  = DataLoader(dataset, batch_size=1, shuffle=False)

device = torch.device('cpu')
model  = get_model('gru', len(labels))
model.load_state_dict(torch.load('models/sign_model.pth', map_location=device))
model.eval()

correct = 0
total   = 0

print("\n--- Evaluate ---")
with torch.no_grad():
    for x, y in loader:
        logits = model(x)
        probs  = torch.softmax(logits, dim=1)
        pred   = logits.argmax(dim=1).item()
        true   = y.item()
        conf   = probs.max().item()
        print(f"True: {labels[str(true)]:10s}  Predicted: {labels[str(pred)]:10s}  Conf: {conf:.2f}")
        correct += (pred == true)
        total   += 1

print(f"\nAccuracy: {correct}/{total} = {100*correct/total:.1f}%")
