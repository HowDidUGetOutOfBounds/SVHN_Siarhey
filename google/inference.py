import argparse
import torch
import cv2
import numpy as np
from model import HouseNumberCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 64

# --- Resize + padding для grayscale ---
def resize_with_padding_gray(img, size=64):
    h, w = img.shape
    scale = size / max(h, w)
    nh, nw = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (nw, nh))
    canvas = np.zeros((size, size), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = img_resized
    return canvas

def load_image(path):
    # читаем как grayscale
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Cannot read image: {path}")

    img = resize_with_padding_gray(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5  # нормализация [-1,1]
    img = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float()  # [1,1,H,W]
    return img

def predict(model, img_tensor):
    model.eval()
    with torch.no_grad():
        length_logits, digit_logits = model(img_tensor)
        length = length_logits.argmax(dim=1).item()
        if length > 5:
            return ""
        digits = []
        for i in range(length):
            d_idx = digit_logits[i].argmax(dim=1).item()
            digit = (d_idx + 1) % 10
            digits.append(str(digit))
        return ''.join(digits)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--image',
        type=str,
        default='D:/Магистратура/Семестр 2/МО/Лабораторная работа №4/tst.png',
        help='Path to the input image'
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='checkpoints/model_1.pth',
        help='Path to the trained model checkpoint'
    )
    args = parser.parse_args()

    model = HouseNumberCNN().to(DEVICE)
    model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE))

    img = load_image(args.image).to(DEVICE)
    result = predict(model, img)
    print(f"Predicted house number: {result}")

if __name__ == '__main__':
    main()
