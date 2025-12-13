# dataset.py
import cv2
import torch
from torch.utils.data import Dataset
import scipy.io as sio
import numpy as np
import random
from torchvision import datasets, transforms


# ---------- MNIST DATASET ----------
def get_mnist_datasets():
    transform = transforms.Compose([
        transforms.ToTensor(),  # автоматически grayscale (1 канал)
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_ds = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root="./data", train=False, download=False, transform=transform)

    return train_ds, test_ds


# ---------- SVHN DATASET ----------
class SVHNDatasetGray(Dataset):
    """
    SVHN grayscale + background class (label = 10)
    """

    def __init__(self, mat_path, add_background=True, bg_ratio=0.3):
        data = sio.loadmat(mat_path)

        X = data['X']              # (32, 32, 3, N)
        y = data['y'].squeeze()    # (N,)

        # SVHN: label 10 = digit 0
        y[y == 10] = 0

        # (N, 3, 32, 32)
        X = np.transpose(X, (3, 2, 0, 1))

        # grayscale
        X_gray = np.mean(X, axis=1, keepdims=True)  # (N, 1, 32, 32)
        X_gray = X_gray.astype(np.float32) / 255.0

        # ---------- BACKGROUND ----------
        if add_background:
            n_bg = int(len(X_gray) * bg_ratio)

            # background = шум
            bg_images = np.random.rand(n_bg, 1, 32, 32).astype(np.float32)
            bg_labels = np.full(n_bg, 10, dtype=np.int64)

            X_gray = np.concatenate([X_gray, bg_images], axis=0)
            y = np.concatenate([y, bg_labels], axis=0)

        self.X = torch.tensor(X_gray, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]