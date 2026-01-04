import os
import torch
from torch.utils.data import DataLoader, random_split
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

from dataset import HouseNumberDataset
from model import HouseNumberCNN
from loss import SequenceNLLLoss

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "D:/Магистратура/Семестр 2/МО/Лабораторная работа №4/google/data"
TRAIN_IMAGES = [
    os.path.join(DATA_ROOT, "train/images"),
    os.path.join(DATA_ROOT, "extra/images")
]
TRAIN_LABELS = [
    os.path.join(DATA_ROOT, "train/labels.csv"),
    os.path.join(DATA_ROOT, "extra/labels.csv")
]

IMG_SIZE = 64
BATCH_SIZE = 128
EPOCHS = 60
LR = 1e-2
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------- Метрики ----------------
def compute_metrics(length_logits, digit_logits, length_gt, digits_gt):
    """
    Возвращает:
        length_acc — точность предсказания длины
        full_acc   — точность полной последовательности с учетом реальной длины и padding
    """
    with torch.no_grad():
        length_pred = length_logits.argmax(dim=1)
        length_acc = (length_pred == length_gt).float().mean().item()

        full_correct = []
        B = length_gt.size(0)

        for b in range(B):
            L = length_gt[b].item()
            if L > 5:  # ">5" — считаем как неправильное полное совпадение
                full_correct.append(False)
                continue

            ok = True
            for i in range(L):
                gt_digit = digits_gt[b, i].item()
                if gt_digit == -1:  # пропускаем padding
                    continue
                pred_digit = digit_logits[i][b].argmax().item()
                if pred_digit != gt_digit:
                    ok = False
                    break
            full_correct.append(ok)

        full_acc = sum(full_correct) / B
        return length_acc, full_acc

# ---------------- Training ----------------
if __name__ == "__main__":
    dataset = HouseNumberDataset(TRAIN_IMAGES, TRAIN_LABELS, img_size=IMG_SIZE, augment=True)
    val_size = int(0.1*len(dataset))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = HouseNumberCNN().to(DEVICE)
    criterion = SequenceNLLLoss()
    optimizer = SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)

    scheduler = StepLR(optimizer, step_size=20, gamma=0.5)
    best_full_acc = 0.0

    import matplotlib.pyplot as plt
    train_losses, val_losses, val_len_accs, val_full_accs = [], [], [], []

    for epoch in range(1, EPOCHS+1):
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

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        # ---------------- Validation ----------------
        model.eval()
        val_length_accs = []
        val_full_accs = []
        val_loss_sum = 0.0

        for batch in val_loader:
            images = batch["image"].to(DEVICE)
            length = batch["length"].to(DEVICE)
            digits = batch["digits"].to(DEVICE)

            with torch.no_grad():
                length_logits, digit_logits = model(images)
                loss = criterion(length_logits, digit_logits, length, digits)
                val_loss_sum += loss.item()
                la, fa = compute_metrics(length_logits, digit_logits, length, digits)
                val_length_accs.append(la)
                val_full_accs.append(fa)

        mean_len_acc = sum(val_length_accs)/len(val_length_accs)
        mean_full_acc = sum(val_full_accs)/len(val_full_accs)
        mean_val_loss = val_loss_sum / len(val_loader)

        val_losses.append(mean_val_loss)
        val_len_accs.append(mean_len_acc)
        val_full_accs.append(mean_full_acc)

        print(f"Epoch {epoch}: loss={avg_loss:.4f}, val_loss={mean_val_loss:.4f}, val_length_acc={mean_len_acc:.3f}, val_full_acc={mean_full_acc:.3f}")

        # Scheduler step
        scheduler.step()

        if mean_full_acc > best_full_acc:
            best_full_acc = mean_full_acc
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "model_best.pth"))
            print("✓ Saved best model")

        # --- plot & save graphs (каждые 10 эпох) ---
        if epoch % 10 == 0 or epoch == EPOCHS:
            plt.figure(figsize=(12,6))
            plt.subplot(1,2,1)
            plt.plot(train_losses, label='Train loss')
            plt.plot(val_losses, label='Val loss')
            plt.legend(); plt.grid(); plt.title('Loss')
            plt.subplot(1,2,2)
            plt.plot(val_len_accs, label='Val len acc')
            plt.plot(val_full_accs, label='Val full acc')
            plt.legend(); plt.grid(); plt.title('Accuracy')
            plt.tight_layout()
            plt.savefig('learning_curves.png')
            plt.close()
