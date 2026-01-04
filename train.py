# train_old.py
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from model import CNNGray
from dataset import get_mnist_datasets, SVHNDatasetGray

SVHN_TRAIN_PATH = "train_32x32.mat"
SVHN_TEST_PATH = "test_32x32.mat"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train(model, loader, optimizer, criterion):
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
    # ------------------------- #
    #   ЗАДАНИЕ 1 — MNIST      #
    # ------------------------- #
    """
    print("Загружаю MNIST...")
    train_ds, test_ds = get_mnist_datasets()

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    model = CNNGray().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("Обучение MNIST...")
    for epoch in range(3):
        acc = train(model, train_loader, optimizer, criterion)
        print(f"Epoch {epoch + 1} MNIST accuracy: {acc:.4f}")

    torch.save(model.state_dict(), "mnist_gray.pth")
    print("Сохранено: mnist_gray.pth")
    """
    # --------------------------------------------- #
    #   ЗАДАНИЕ 2 — SVHN (закомментировано пока)    #
    # --------------------------------------------- #

    print("Загружаю SVHN...")

    svhn_train = SVHNDatasetGray("train_32x32.mat")
    svhn_loader = DataLoader(svhn_train, batch_size=64, shuffle=True)

    model = CNNGray().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("Обучение SVHN (grayscale)...")
    for epoch in range(5):
        acc = train(model, svhn_loader, optimizer, criterion)
        print(f"Epoch {epoch+1} SVHN accuracy: {acc:.4f}")

    torch.save(model.state_dict(), "svhn_gray.pth")
    print("Сохранено: svhn_gray.pth")


if __name__ == "__main__":
    main()