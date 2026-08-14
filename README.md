# Hand Sign CNN Trainer

Minimal local tool to train a small CNN on your 30x40 IR hand-sign frames,
with a live browser dashboard showing loss/accuracy per epoch.

## Setup

Two ways to run this: directly with Python, or in Docker (CPU-only).

### Option A: Docker (recommended, isolated environment)

```bash
cd handsign_trainer
```

Unzip your frame data into `data/` first (see "Add your data" below), then:

```bash
docker compose up --build
```

Open **http://localhost:5000**. The `data/` folder is mounted into the
container (not baked into the image), so you can swap datasets without
rebuilding. Trained checkpoints land in `checkpoints/handsign_model.pt`
on your host machine, since that folder is also mounted -- the container
can be deleted afterward and the model file stays.

To stop: `Ctrl+C`, then `docker compose down`.

If you'd rather use plain `docker` without compose:

```bash
docker build -t handsign-trainer .
docker run -p 5000:5000 -v $(pwd)/data:/app/data -v $(pwd)/checkpoints:/app/checkpoints handsign-trainer
```

### Option B: Plain Python (no Docker)

```bash
cd handsign_trainer
pip install -r requirements.txt
```

## Add your data

Unzip your `hand_sign_frames_30x40.zip` so the folders sit directly under `data/`:

```
handsign_trainer/
  data/
    zero_hand/   (fist, class 0)
    one/
    two/
    three/
    four/
    five/
  server.py
  ...
```

Folder names must match exactly: `zero_hand, one, two, three, four, five`.

## Run (Option B only -- skip if using Docker, `docker compose up` already starts it)

```bash
python server.py
```

Open **http://localhost:5000** in a browser.

- Set epochs / batch size / learning rate (defaults are fine to start: 20 epochs, batch 32, lr 0.001)
- Leave "augmentation" checked -- adds small random rotation/shift each epoch, helps generalize
- Click **Start Training**
- Chart updates live every epoch: train/val loss (left axis) and train/val accuracy (right axis, 0-1)

Training runs on CPU unless you have a CUDA GPU set up with PyTorch --
either is fine for this dataset size (a few thousand tiny 30x40 images trains
in well under a minute per epoch on CPU).

## Output

When training finishes, a checkpoint is saved to `checkpoints/handsign_model.pt`,
containing the model weights and class name mapping. This is what you'd load
later to run live inference on new frames (e.g. the webcam program).

### Backups

Every time training finishes, a timestamped copy is automatically saved to
`checkpoints/backups/` (e.g. `handsign_model_20260814_193000_auto.pt`). You
can also click **Save Backup Now** in the UI at any point to snapshot
whatever the current `handsign_model.pt` is -- useful if you want to lock in
a good run before trying a different hyperparameter combo. The backup list
in the UI shows every saved copy with its file size so you can pick the best
one later.

Backups are just copies of the same checkpoint format, so any of them can be
renamed to `handsign_model.pt` (or loaded directly by path) for use in the
webcam inference program.

## Live inference (webcam / OBS Virtual Camera)

Once you have a trained model, `inference/live_inference.py` runs live
recognition from a camera feed -- built to work with **OBS Virtual Camera**
fed by the Joy-Con Toolkit's IR stream (cropped to the preview box in OBS),
though it'll work with any camera source.

**Setup, runs on your host machine (not in Docker -- needs a display and camera access):**

```bash
cd inference
pip install -r ../requirements.txt
```

**1. Find your camera index:**

```bash
python list_cameras.py
```

This pops up a preview window per detected camera index. Note which index
shows your OBS Virtual Camera feed.

**2. Run live inference:**

```bash
python live_inference.py --camera 1 --model ../checkpoints/handsign_model.pt
```

(replace `1` with whatever index you found, and point `--model` at any
backup in `checkpoints/backups/` if you want to test a specific one)

**What you'll see:**
- Top: the actual 30x40 grayscale frame the model receives, upscaled with
  nearest-neighbor (blocky, on purpose) so you can see exactly what the
  model sees -- plus the current top prediction as text
- Bottom: a live bar chart of probabilities for all 6 classes (0-5), with
  the highest one highlighted in green

Press `q` in the window to quit.

### OBS setup (once)

1. Add a **Window Capture** source in OBS targeting the Joy-Con Toolkit window
2. Add a **Crop/Pad** filter on that source, cropped to just the IR preview box
3. Click **Start Virtual Camera** (bottom-right of OBS) -- installs the
   virtual cam driver on first use
4. Put Joy-Con Toolkit into streaming mode so it's actively rendering frames
   for OBS to capture

## Notes / things you can tweak

- **Overfitting** (train acc high, val acc lagging/flat): lower learning rate,
  or increase augmentation, or the dataset needs more pose variety.
- **Underfitting** (both accuracies low/plateaued): try more epochs first,
  it's a tiny model so it trains fast.
- **Val accuracy jumping around a lot**: normal with a small val split: 15%
  of ~5,500 frames is under 900 images, so per-epoch accuracy has some
  natural noise. Look at the overall trend rather than single epochs.
- The model architecture is in `model.py` if you want to make it bigger/smaller.
