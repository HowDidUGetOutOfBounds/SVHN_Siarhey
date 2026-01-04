import os
import torch
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torch.optim import SGD
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from dataset import HouseNumberDataset
from model import HouseNumberCNN
from loss import SequenceNLLLoss

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "D:/Магистратура/Семестр 2/МО/Лабораторная работа №4/google/data"

TRAIN_IMAGES = os.path.join(DATA_ROOT, "train/images")
TRAIN_LABELS = os.path.join(DATA_ROOT, "train/labels.csv")

EXTRA_IMAGES = os.path.join(DATA_ROOT, "extra/images")
EXTRA_LABELS = os.path.join(DATA_ROOT, "extra/labels.csv")

IMG_SIZE = 64
BATCH_SIZE = 128
EPOCHS = 60
LR = 3e-3

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------- Metrics ----------------
def compute_metrics(length_logits, digit_logits, length_gt, digits_gt):
    with torch.no_grad():
        B = length_gt.size(0)

        # Length accuracy
        length_pred = length_logits.argmax(dim=1)
        length_acc = (length_pred == length_gt).float().mean().item()

        # Digit & full accuracy
        correct_digits = 0
        total_digits = 0
        full_correct = 0

        for b in range(B):
            L = length_gt[b].item()
            if L > 5:
                continue

            full_ok = True
            for i in range(L):
                if digits_gt[b, i] == -1:
                    continue
                total_digits += 1
                if digit_logits[i][b].argmax().item() == digits_gt[b, i].item():
                    correct_digits += 1
                else:
                    full_ok = False

            if full_ok:
                full_correct += 1

        digit_acc = correct_digits / max(1, total_digits)
        full_acc = full_correct / B

        return length_acc, digit_acc, full_acc

# ---------------- Training ----------------
if __name__ == "__main__":

    # ---- Datasets ----
    train_base = HouseNumberDataset(
        TRAIN_IMAGES, TRAIN_LABELS,
        img_size=IMG_SIZE,
        augment=True
    )

    extra_dataset = HouseNumberDataset(
        EXTRA_IMAGES, EXTRA_LABELS,
        img_size=IMG_SIZE,
        augment=True
    )

    # Validation ONLY from train
    val_size = int(0.1 * len(train_base))
    train_size = len(train_base) - val_size
    train_main, val_dataset = random_split(train_base, [train_size, val_size])

    # Training uses train + extra
    train_dataset = ConcatDataset([train_main, extra_dataset])

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # ---- Model ----
    model = HouseNumberCNN().to(DEVICE)
    criterion = SequenceNLLLoss()
    optimizer = SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5
    )

    best_full_acc = 0.0

    # ---- Training loop ----
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for batch in pbar:
            images = batch["image"].to(DEVICE)
            length = batch["length"].to(DEVICE)
            digits = batch["digits"].to(DEVICE)

            optimizer.zero_grad()
            length_logits, digit_logits = model(images)
            loss = criterion(length_logits, digit_logits, length, digits)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        train_loss = total_loss / len(train_loader)

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        len_accs, digit_accs, full_accs = [], [], []

        for batch in val_loader:
            images = batch["image"].to(DEVICE)
            length = batch["length"].to(DEVICE)
            digits = batch["digits"].to(DEVICE)

            with torch.no_grad():
                length_logits, digit_logits = model(images)
                loss = criterion(length_logits, digit_logits, length, digits)

            la, da, fa = compute_metrics(
                length_logits, digit_logits, length, digits
            )

            val_loss += loss.item()
            len_accs.append(la)
            digit_accs.append(da)
            full_accs.append(fa)

        val_loss /= len(val_loader)
        mean_len_acc = sum(len_accs) / len(len_accs)
        mean_digit_acc = sum(digit_accs) / len(digit_accs)
        mean_full_acc = sum(full_accs) / len(full_accs)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"len_acc={mean_len_acc:.3f} | "
            f"digit_acc={mean_digit_acc:.3f} | "
            f"full_acc={mean_full_acc:.3f}"
        )

        scheduler.step(mean_full_acc)

        if mean_full_acc > best_full_acc:
            best_full_acc = mean_full_acc
            torch.save(
                model.state_dict(),
                os.path.join(CHECKPOINT_DIR, "model_best.pth")
            )
            print("✅ Saved best model")