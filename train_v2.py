import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from dataset import SVHNDatasetGray
from model_v2 import SVHNCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- пути к файлам ---
TRAIN_PATH = "train_32x32.mat"
TEST_PATH  = "test_32x32.mat"


def evaluate(model, loader):
    """Оценка точности модели."""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            outputs = model(X)
            preds = outputs.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def train_epoch(model, loader, criterion, optimizer):
    """Обучение одной эпохи."""
    model.train()
    correct, total = 0, 0

    for X, y in loader:
        X, y = X.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(X)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

        _, preds = torch.max(outputs, 1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return correct / total


def main():
    print("Загружаю SVHN...")
    train_ds = SVHNDatasetGray(TRAIN_PATH)
    test_ds  = SVHNDatasetGray(TEST_PATH)

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader  = DataLoader(test_ds, batch_size=256, shuffle=False)

    print("Создаю модель...")
    model = SVHNCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    print("Начинаю обучение...")
    for epoch in range(20):
        acc_train = train_epoch(model, train_loader, criterion, optimizer)
        acc_test = evaluate(model, test_loader)

        print(f"Epoch {epoch+1:02d} | Train accuracy: {acc_train:.4f} | Test accuracy: {acc_test:.4f}")

    print("Сохраняю модель...")
    torch.save(model.state_dict(), "svhn_gray.pth")
    print("Готово: svhn_gray.pth")


if __name__ == "__main__":
    main()