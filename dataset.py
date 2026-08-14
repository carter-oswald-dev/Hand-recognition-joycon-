"""
Loads frames from data/<class_name>/*.png into a PyTorch Dataset.
Expects folder names: zero_hand, one, two, three, four, five
(matches the zip structure from the capture pipeline)
"""
import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

CLASS_NAMES = ["zero_hand", "one", "two", "three", "four", "five"]
CLASS_TO_IDX = {name: i for i, name in enumerate(CLASS_NAMES)}
IDX_TO_LABEL = ["0", "1", "2", "3", "4", "5"]  # for display purposes


class HandSignDataset(Dataset):
    def __init__(self, root_dir, augment=False):
        self.samples = []  # list of (filepath, class_idx)
        self.root_dir = root_dir

        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    self.samples.append((os.path.join(class_dir, fname), CLASS_TO_IDX[class_name]))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found under {root_dir}. Expected subfolders: {CLASS_NAMES}"
            )

        base_transforms = [
            T.Resize((40, 30)),  # H, W -- safety net in case images aren't exactly 30x40
            T.Grayscale(num_output_channels=1),
        ]

        if augment:
            # Light augmentation -- small rotation/translation only, matches
            # the kind of variation already captured deliberately during recording.
            aug_transforms = [
                T.RandomAffine(degrees=10, translate=(0.08, 0.08)),
            ]
            self.transform = T.Compose(base_transforms + aug_transforms + [
                T.ToTensor(),
            ])
        else:
            self.transform = T.Compose(base_transforms + [
                T.ToTensor(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path)
        img = self.transform(img)
        return img, label

    def class_counts(self):
        counts = {name: 0 for name in CLASS_NAMES}
        for _, label in self.samples:
            counts[CLASS_NAMES[label]] += 1
        return counts
