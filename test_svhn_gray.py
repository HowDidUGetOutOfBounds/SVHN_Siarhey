import torch
import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt

from model_v2 import SVHNCNN   # новая улучшенная модель

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TEST_PATH = "test_32x32.mat"


def load_svhn_gray(path):
    """Загрузка SVHN и преобразование в grayscale."""
    data = sio.loadmat(path)
    X = data['X']           # (32,32,3,N)
    y = data['y'].squeeze() # (N,)

    # В SVHN метка "10" = число 0
    y[y == 10] = 0

    # Приводим к (N, 1, 32, 32)
    X = np.transpose(X, (3, 2, 0, 1))  # → (N,3,32,32)
    X_gray = np.mean(X, axis=1, keepdims=True) / 255.0

    return X_gray.astype(np.float32), y.astype(np.int64)


def test_random_sample(model, X, y):
    """Проверка случайного изображения."""
    idx = np.random.randint(0, len(X))
    img = X[idx]
    label = y[idx]

    # Покажем картинку
    plt.imshow(img.squeeze(), cmap="gray")
    plt.title(f"Правильная цифра: {label}")
    plt.axis("off")
    plt.show()

    # Предсказание
    input_tensor = torch.tensor(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = model(input_tensor)
        pred = output.argmax(dim=1).item()

    print("===============")
    print(f"Правильно : {label}")
    print(f"Предсказано: {pred}")
    print("===============")


def test_full(model, X, y):
    """Прогон всей тестовой выборки."""
    X_tensor = torch.tensor(X).to(DEVICE)
    y_tensor = torch.tensor(y).to(DEVICE)

    correct = 0
    total = len(X)

    with torch.no_grad():
        for i in range(total):
            out = model(X_tensor[i:i+1])
            pred = out.argmax(1).item()
            if pred == y_tensor[i].item():
                correct += 1

    acc = correct / total
    print(f"Accuracy на полной тестовой выборке: {acc:.4f}")

    return acc


def main():
    import torch
    print(torch.cuda.is_available())

    print("Загружаю test_32x32.mat...")
    X, y = load_svhn_gray(TEST_PATH)
    print("Размер теста:", len(X))

    # Загружаем модель
    model = SVHNCNN().to(DEVICE)
    model.load_state_dict(torch.load("svhn_gray.pth", map_location=DEVICE))
    model.eval()

    print("\n=== СЛУЧАЙНОЕ ПРЕДСКАЗАНИЕ ===")
    test_random_sample(model, X, y)

    print("\n=== ПОЛНАЯ ПРОВЕРКА ===")
    test_full(model, X, y)


if __name__ == "__main__":
    main()
