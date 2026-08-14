"""
Small CNN for 30x40 grayscale hand-sign frames, classes 0-5.
Kept deliberately simple: 2 conv layers, sized for a tiny image.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HandSignCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        # Input: 1 x 40 x 30 (H x W)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)   # -> 16 x 40 x 30
        self.pool1 = nn.MaxPool2d(2)                              # -> 16 x 20 x 15
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)  # -> 32 x 20 x 15
        self.pool2 = nn.MaxPool2d(2)                              # -> 32 x 10 x 7 (floor)

        self.flat_size = 32 * 10 * 7
        self.fc1 = nn.Linear(self.flat_size, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x
