"""
Minimal local web UI for training the hand-sign CNN.

Run:
    python server.py

Then open http://localhost:5000 in a browser.

Deliberately simple: Flask dev server, no build step, plain JS polling
a JSON endpoint for progress. No heavy charting library -- a small
<canvas> plot draws the loss/accuracy curves.
"""
import os
import json
import threading
import time
import shutil
from datetime import datetime

from flask import Flask, jsonify, request, render_template, send_from_directory

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from model import HandSignCNN
from dataset import HandSignDataset, CLASS_NAMES

app = Flask(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
BACKUP_DIR = os.path.join(CHECKPOINT_DIR, "backups")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(BACKUP_DIR, exist_ok=True)
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "handsign_model.pt")


def make_backup(label="manual"):
    """Copy the current checkpoint into backups/ with a timestamped name.
    Returns the backup filename, or None if there's no checkpoint yet."""
    if not os.path.exists(CHECKPOINT_PATH):
        return None
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"handsign_model_{ts}_{label}.pt"
    shutil.copy2(CHECKPOINT_PATH, os.path.join(BACKUP_DIR, fname))
    return fname


def list_backups():
    if not os.path.isdir(BACKUP_DIR):
        return []
    files = [f for f in os.listdir(BACKUP_DIR) if f.endswith(".pt")]
    files.sort(reverse=True)  # newest first, since timestamp is in the name
    results = []
    for f in files:
        path = os.path.join(BACKUP_DIR, f)
        size_kb = os.path.getsize(path) / 1024
        results.append({"filename": f, "size_kb": round(size_kb, 1)})
    return results

# Shared state, read by the frontend via /status
state = {
    "status": "idle",          # idle | training | done | error
    "epoch": 0,
    "total_epochs": 0,
    "history": [],             # list of {epoch, train_loss, train_acc, val_loss, val_acc}
    "class_counts": {},
    "message": "",
    "error": None,
}
state_lock = threading.Lock()


def update_state(**kwargs):
    with state_lock:
        state.update(kwargs)


def train_loop(epochs, batch_size, lr, augment):
    try:
        update_state(status="training", epoch=0, total_epochs=epochs, history=[], error=None,
                      message="Loading dataset...")

        full_dataset = HandSignDataset(DATA_DIR, augment=augment)
        counts = full_dataset.class_counts()

        n = len(full_dataset)
        val_size = max(1, int(0.15 * n))
        train_size = n - val_size
        train_ds, val_ds = random_split(full_dataset, [train_size, val_size],
                                         generator=torch.Generator().manual_seed(42))

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = HandSignCNN(num_classes=len(CLASS_NAMES)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        update_state(class_counts=counts, message=f"Training on {device}...")

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss, correct, total = 0.0, 0, 0
            for imgs, labels in train_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

            train_loss = running_loss / total
            train_acc = correct / total

            # Validation
            model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    outputs = model(imgs)
                    loss = criterion(outputs, labels)
                    val_loss += loss.item() * imgs.size(0)
                    preds = outputs.argmax(dim=1)
                    val_correct += (preds == labels).sum().item()
                    val_total += labels.size(0)

            val_loss = val_loss / val_total
            val_acc = val_correct / val_total

            with state_lock:
                state["epoch"] = epoch
                state["history"].append({
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "train_acc": round(train_acc, 4),
                    "val_loss": round(val_loss, 4),
                    "val_acc": round(val_acc, 4),
                })
                state["message"] = f"Epoch {epoch}/{epochs}"

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
        }, CHECKPOINT_PATH)

        backup_name = make_backup(label="auto")

        update_state(status="done",
                     message=f"Training complete. Model saved. Auto-backup: {backup_name}")

    except Exception as e:
        update_state(status="error", error=str(e), message=f"Error: {e}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/start_training", methods=["POST"])
def start_training():
    with state_lock:
        if state["status"] == "training":
            return jsonify({"ok": False, "message": "Training already in progress"}), 400

    payload = request.get_json(force=True, silent=True) or {}
    epochs = int(payload.get("epochs", 20))
    batch_size = int(payload.get("batch_size", 32))
    lr = float(payload.get("lr", 0.001))
    augment = bool(payload.get("augment", True))

    thread = threading.Thread(target=train_loop, args=(epochs, batch_size, lr, augment), daemon=True)
    thread.start()

    return jsonify({"ok": True})


@app.route("/status")
def status():
    with state_lock:
        return jsonify(dict(state))


@app.route("/dataset_info")
def dataset_info():
    try:
        ds = HandSignDataset(DATA_DIR, augment=False)
        return jsonify({"ok": True, "counts": ds.class_counts(), "total": len(ds)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)})


@app.route("/backup", methods=["POST"])
def backup_now():
    fname = make_backup(label="manual")
    if fname is None:
        return jsonify({"ok": False, "message": "No trained model yet -- finish a training run first."}), 400
    return jsonify({"ok": True, "filename": fname})


@app.route("/backups")
def backups():
    return jsonify({"backups": list_backups()})


if __name__ == "__main__":
    print(f"Looking for data in: {DATA_DIR}")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=False, host="0.0.0.0", port=5000)
