"""
Live hand-sign recognition from OBS Virtual Camera (fed by Joy-Con Toolkit
IR stream, cropped to the preview box in OBS).

Each frame is:
  1. Read from the camera at native resolution/color
  2. Converted to grayscale
  3. Downscaled to 30x40 (matches training data format)
  4. Run through the trained CNN
  5. Displayed alongside a live probability bar chart for classes 0-5

Usage:
    python live_inference.py --camera 1 --model ../checkpoints/handsign_model.pt

Run list_cameras.py first if you don't know your OBS Virtual Camera's index.

Controls:
    q  - quit
"""
import argparse
import sys
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import HandSignCNN

# Must match CLASS_NAMES order in dataset.py exactly
CLASS_NAMES = ["zero_hand", "one", "two", "three", "four", "five"]
CLASS_LABELS = ["0", "1", "2", "3", "4", "5"]  # for on-screen display

MODEL_INPUT_W = 30
MODEL_INPUT_H = 40

# Display sizing
FEED_DISPLAY_SCALE = 10       # how much to upscale the 30x40 feed for viewing
BAR_CHART_HEIGHT = 220
BAR_CHART_WIDTH = MODEL_INPUT_W * FEED_DISPLAY_SCALE
PADDING = 20


def load_model(model_path, device):
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names", CLASS_NAMES)
    model = HandSignCNN(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, class_names


def preprocess_frame(frame_bgr):
    """BGR webcam frame -> normalized tensor matching training preprocessing."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (MODEL_INPUT_W, MODEL_INPUT_H), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float() / 255.0
    tensor = tensor.unsqueeze(0).unsqueeze(0)  # -> [1, 1, H, W]
    return tensor, resized


def draw_probability_bars(probs, class_labels, width, height):
    """Renders a simple horizontal bar chart of class probabilities as a BGR image."""
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 20)  # dark background, matches web UI dark theme

    n = len(class_labels)
    bar_area_h = height - 40
    bar_width = width // n
    max_bar_h = bar_area_h - 20

    best_idx = int(np.argmax(probs))

    for i, (label, p) in enumerate(zip(class_labels, probs)):
        x0 = i * bar_width + 10
        x1 = x0 + bar_width - 20
        bar_h = int(p * max_bar_h)
        y1 = bar_area_h
        y0 = y1 - bar_h

        color = (80, 200, 120) if i == best_idx else (120, 120, 120)  # green highlight for top pick
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)

        # Percentage label above bar
        pct_text = f"{p*100:.0f}%"
        text_size = cv2.getTextSize(pct_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0]
        text_x = x0 + (x1 - x0 - text_size[0]) // 2
        cv2.putText(canvas, pct_text, (text_x, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (230, 230, 230), 1, cv2.LINE_AA)

        # Class label below bar
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        label_x = x0 + (x1 - x0 - label_size[0]) // 2
        cv2.putText(canvas, label, (label_x, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)

    return canvas


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=1,
                         help="Camera index (run list_cameras.py to find OBS Virtual Camera's index)")
    parser.add_argument("--model", type=str, default="../checkpoints/handsign_model.pt",
                         help="Path to trained model checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {args.model} on {device}...")

    if not os.path.exists(args.model):
        print(f"ERROR: model file not found at {args.model}")
        print("Train a model first, or pass --model with the correct path.")
        return

    model, class_names = load_model(args.model, device)
    print(f"Model loaded. Classes: {class_names}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        print(f"ERROR: could not open camera index {args.camera}")
        print("Run list_cameras.py to find the right index for OBS Virtual Camera.")
        return

    print("Live inference running. Press 'q' in the window to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Frame grab failed, retrying...")
            continue

        tensor, resized_gray = preprocess_frame(frame)
        tensor = tensor.to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        # Build the "what the model actually sees" view -- upscaled with
        # nearest-neighbor so you can see the true 30x40 pixels, not a
        # smoothed guess.
        feed_view = cv2.resize(
            resized_gray, (MODEL_INPUT_W * FEED_DISPLAY_SCALE, MODEL_INPUT_H * FEED_DISPLAY_SCALE),
            interpolation=cv2.INTER_NEAREST
        )
        feed_view_bgr = cv2.cvtColor(feed_view, cv2.COLOR_GRAY2BGR)

        best_idx = int(np.argmax(probs))
        best_label = class_names[best_idx] if best_idx < len(class_names) else "?"
        display_label = CLASS_LABELS[best_idx] if best_idx < len(CLASS_LABELS) else "?"

        cv2.putText(feed_view_bgr, f"Prediction: {display_label}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (80, 220, 120), 2, cv2.LINE_AA)

        bar_chart = draw_probability_bars(probs, CLASS_LABELS, BAR_CHART_WIDTH, BAR_CHART_HEIGHT)

        combined = np.vstack([feed_view_bgr, bar_chart])

        cv2.imshow("Hand Sign Live Inference (q to quit)", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
