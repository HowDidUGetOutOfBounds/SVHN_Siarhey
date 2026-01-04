import os
import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

class HouseNumberDataset(Dataset):
    """SVHN-like для номеров домов (grayscale, 64x64) — preprocessing как в SVHN tensorflow"""

    @staticmethod
    def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
        """Чтение пути с поддержкой юникода -- всегда чб-режим!"""
        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, flags)
        if img is None:
            raise RuntimeError(f"Cannot read image: {path}")
        return img

    def __init__(self, images_dirs, labels_csvs, img_size=64, augment=True):
        # Поддержка нескольких каталогов с изображениями и нескольких .csv с лейблами
        self.images_dirs = [os.path.abspath(x) for x in (images_dirs if isinstance(images_dirs, list) else [images_dirs])]
        self.img_size = img_size
        self.augment = augment

        if isinstance(labels_csvs, str):
            labels_csvs = [labels_csvs]
        self.samples = []  # list of (img_path, df_rows)

        for img_dir, csv_path in zip(self.images_dirs, labels_csvs):
            df = pd.read_csv(csv_path)
            for filename, group in df.groupby("filename"):
                img_path = os.path.normpath(os.path.join(img_dir, filename))
                self.samples.append((img_path, group))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, rows = self.samples[idx]

        # --- read ---
        img = self.imread_unicode(img_path)

        # --- resize with padding ---
        img = self._resize_with_padding(img)

        # --- augmentation ---
        if self.augment:
            img = self._augment(img)

        # --- normalize to [-1,1] ---
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        img = torch.from_numpy(img).unsqueeze(0)  # [1,H,W]

        # --- labels ---
        rows = rows.sort_values("left")
        digits = rows["label"].tolist()
        length = len(digits)
        max_len = 5
        if length > max_len:
            digits = digits[:max_len]
            length = 6  # ">5"
        else:
            digits += [-1] * (max_len - length)
        digits = [d-1 if d != -1 else -1 for d in digits]

        return {
            "image": img,
            "length": torch.tensor(length, dtype=torch.long),
            "digits": torch.tensor(digits, dtype=torch.long)
        }

    def _resize_with_padding(self, img):
        """Resize и паддинг до img_size x img_size"""
        h, w = img.shape
        scale = self.img_size / max(h, w)
        nh, nw = int(h*scale), int(w*scale)
        img_resized = cv2.resize(img, (nw, nh))
        canvas = np.zeros((self.img_size, self.img_size), dtype=np.uint8)
        top = (self.img_size - nh)//2
        left = (self.img_size - nw)//2
        canvas[top:top+nh, left:left+nw] = img_resized
        return canvas

    def _augment(self, img):
        """Аугментации: RandomCrop, Cutout, flip, rotate, shift, scale, brightness/contrast, noise"""

        # === RandomCrop 54x54 ===
        if img.shape[0] > 54 and img.shape[1] > 54:
            top = np.random.randint(0, img.shape[0] - 54 + 1)
            left = np.random.randint(0, img.shape[1] - 54 + 1)
            img = img[top:top+54, left:left+54]
            # Потом upsample обратно в 64x64
            img = cv2.resize(img, (64, 64), interpolation=cv2.INTER_LINEAR)

        # === Cutout (random rect blackout) ===
        if np.random.rand() < 0.4:
            size = np.random.randint(8, 32)
            cx = np.random.randint(0, img.shape[1])
            cy = np.random.randint(0, img.shape[0])
            x1 = np.clip(cx - size // 2, 0, img.shape[1])
            y1 = np.clip(cy - size // 2, 0, img.shape[0])
            x2 = np.clip(cx + size // 2, 0, img.shape[1])
            y2 = np.clip(cy + size // 2, 0, img.shape[0])
            img[y1:y2, x1:x2] = 0

        # flip
        if np.random.rand() < 0.5:
            img = np.fliplr(img)

        # rotation
        if np.random.rand() < 0.5:
            angle = np.random.uniform(-10,10)
            M = cv2.getRotationMatrix2D((img.shape[1]//2,img.shape[0]//2), angle, 1)
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

        # shift
        if np.random.rand() < 0.5:
            tx = np.random.randint(-3, 4)
            ty = np.random.randint(-3, 4)
            M = np.float32([[1,0,tx],[0,1,ty]])
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)

        # scale
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.9, 1.1)
            h, w = img.shape
            nh, nw = int(h*scale), int(w*scale)
            img_scaled = cv2.resize(img, (nw, nh))
            canvas = np.zeros_like(img)
            top = max((img.shape[0]-nh)//2, 0)
            left = max((img.shape[1]-nw)//2, 0)
            canvas[top:top+nh, left:left+nw] = img_scaled[:canvas.shape[0]-top, :canvas.shape[1]-left]
            img = canvas

        # brightness / contrast
        if np.random.rand() < 0.5:
            alpha = np.random.uniform(0.8,1.2)
            beta = np.random.uniform(-10,10)
            img = np.clip(img*alpha + beta, 0,255)

        # Gaussian noise
        if np.random.rand() < 0.5:
            noise = np.random.normal(0, 5, img.shape)
            img = np.clip(img + noise, 0, 255)

        return img.astype(np.uint8)
