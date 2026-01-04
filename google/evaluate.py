import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import HouseNumberDataset
from model import HouseNumberCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "D:/Магистратура/Семестр 2/МО/Лабораторная работа №4/google/data"
TEST_IMAGES = os.path.join(DATA_ROOT, "test/images")
TEST_LABELS = os.path.join(DATA_ROOT, "test/labels.csv")
IMG_SIZE = 64
BATCH_SIZE = 128
CHECKPOINT = "checkpoints/model_best.pth"

def evaluate_batch(length_logits, digit_logits, length_gt, digits_gt):
    B = length_gt.size(0)
    length_pred = length_logits.argmax(dim=1)
    correct_length = (length_pred == length_gt).sum().item()
    correct_digits = 0
    total_digits = 0
    correct_full = 0

    for b in range(B):
        L = length_gt[b].item()
        if L > 5:
            continue
        full_ok = True
        for i in range(L):
            total_digits += 1
            if digit_logits[i][b].argmax().item() == digits_gt[b,i].item():
                correct_digits += 1
            else:
                full_ok = False
        if full_ok:
            correct_full += 1

    return correct_length, correct_digits, correct_full, total_digits, B

def main():
    dataset = HouseNumberDataset(TEST_IMAGES, TEST_LABELS, img_size=IMG_SIZE, augment=False)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = HouseNumberCNN().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    total_len_correct = 0
    total_digit_correct = 0
    total_full_correct = 0
    total_digits = 0
    total_samples = 0

    for batch in tqdm(loader, desc="Evaluating"):
        images = batch["image"].to(DEVICE)
        length = batch["length"].to(DEVICE)
        digits = batch["digits"].to(DEVICE)

        with torch.no_grad():
            length_logits, digit_logits = model(images)

        cl, cd, cf, td, bs = evaluate_batch(length_logits, digit_logits, length, digits)
        total_len_correct += cl
        total_digit_correct += cd
        total_full_correct += cf
        total_digits += td
        total_samples += bs

    length_acc = total_len_correct / total_samples
    digit_acc = total_digit_correct / max(1, total_digits)
    full_acc = total_full_correct / total_samples

    print("===== Evaluation Results =====")
    print(f"Length accuracy: {length_acc:.4f}")
    print(f"Digit accuracy : {digit_acc:.4f}")
    print(f"Full accuracy  : {full_acc:.4f}")

if __name__ == '__main__':
    main()
