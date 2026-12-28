#!/usr/bin/env python3
"""Train the LSTM lithology classifier (same output contract as the XGBoost
pipeline: accuracy, saved model + class codes, per-class metrics)."""
import json
import os

import numpy as np
import torch
import torch.nn as nn

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FORCE_CODES = {
    30000: "Sandstone", 65030: "Sandstone/Shale", 65000: "Shale",
    80000: "Marl", 74000: "Dolomite", 70000: "Limestone", 70032: "Chalk",
    88000: "Halite", 86000: "Anhydrite", 99000: "Tuff", 90000: "Coal",
    93000: "Basement",
}


class LithoLSTM(nn.Module):
    def __init__(self, n_feat, hidden, n_classes):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


def main():
    np.random.seed(42)
    torch.manual_seed(42)
    tr = np.load(os.path.join(OUT_DIR, "seq_train.npz"))
    te = np.load(os.path.join(OUT_DIR, "seq_test.npz"))
    Xtr, Ytr, Xte, Yte = tr["X"], tr["y"], te["X"], te["y"]

    codes = np.unique(np.concatenate([Ytr, Yte]))
    enc = {int(c): i for i, c in enumerate(codes)}
    Ytr = np.array([enc[int(y)] for y in Ytr])
    Yte = np.array([enc[int(y)] for y in Yte])

    model = LithoLSTM(Xtr.shape[2], 64, len(codes))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.CrossEntropyLoss()
    batch = 512
    for epoch in range(8):
        model.train()
        for i in range(0, len(Xtr), batch):
            x = torch.from_numpy(Xtr[i:i + batch])
            y = torch.from_numpy(Ytr[i:i + batch])
            opt.zero_grad()
            lossf(model(x), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(torch.from_numpy(Xte)).argmax(1).numpy() == Yte).mean()
        print(f"epoch {epoch + 1}: test acc {acc:.4f}")

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(Xte)).argmax(1).numpy()
    print(f"final test acc: {(pred == Yte).mean():.4f}")
    for i, c in enumerate(codes):
        name = FORCE_CODES.get(int(c), str(int(c)))
        idx = Yte == i
        print(f"  {name:<16} n={idx.sum():6d} per-class acc {(pred[idx] == i).mean():.3f}")

    torch.save(model.state_dict(), os.path.join(OUT_DIR, "lstm_lithology.pt"))
    with open(os.path.join(OUT_DIR, "lithology_codes.json"), "w") as f:
        json.dump(codes.tolist(), f)
    print("saved lstm_lithology.pt + lithology_codes.json")


if __name__ == "__main__":
    main()