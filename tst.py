import cv2
import numpy as np
import torch
from model_v2 import SVHNCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESH_PROB = 0.8  # порог вероятности

# Загружаем модель
model = SVHNCNN().to(DEVICE)
model.load_state_dict(torch.load("svhn_gray.pth", map_location=DEVICE))
model.eval()


def preprocess_digit(img, size=32):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (size, size))
    normalized = resized.astype(np.float32) / 255.0
    tensor = torch.tensor(normalized).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return tensor


def extract_contours(img, min_size=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # фильтруем мелкие
    contours = [c for c in contours if cv2.boundingRect(c)[2] >= min_size and cv2.boundingRect(c)[3] >= min_size]
    return sorted(contours, key=lambda c: cv2.boundingRect(c)[0])


def draw_text_vertical(img, lines, x=5, y=20, line_height=20, color=(0, 0, 255)):
    """Рисует текст вертикально (каждая строка под предыдущей)"""
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x, y + i * line_height), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def predict_image(img_path):
    img = cv2.imread(img_path)
    orig = img.copy()

    contours = extract_contours(img)

    digits = []
    positions = []
    roi_displays = []

    # Создаем копию для отображения всех контуров на изображении
    contour_display = orig.copy()
    cv2.drawContours(contour_display, contours, -1, (0, 255, 0), 2)
    cv2.imshow("All Contours", contour_display)

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        aspect = w / h

        # Фильтр по пропорции цифры (ширина/высота ~ 0.5 ± 0.3)
        if not (0.25 < aspect < 0.8):
            continue

        roi = orig[y:y+h, x:x+w]
        tensor = preprocess_digit(roi)

        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1)
            max_prob, pred = torch.max(probs, dim=1)
            max_prob, pred = max_prob.item(), pred.item()

        # Подпись в столбик
        roi_display = cv2.resize(roi, (128, 128))
        text_lines = [
            f"Digit: {pred}",
            f"Prob: {max_prob:.2f}",
            f"Size: {w}x{h}",
            f"Aspect: {aspect:.2f}"
        ]
        draw_text_vertical(roi_display, text_lines, x=5, y=20, line_height=25)
        roi_displays.append(roi_display)

        print("pred:", pred)
        print("max_prob:", max_prob)
        print("THRESHOLD:", THRESH_PROB)
        topk = torch.topk(probs, k=3)
        for i in range(3):
            print(f"class={topk.indices[0][i]} prob={topk.values[0][i]:.2f}")

        if pred != 10 and max_prob >= THRESH_PROB:
            digits.append(pred)
            positions.append(x)

    print("Распознанные цифры:", digits)

    if roi_displays:
        combined = cv2.hconcat(roi_displays)
        cv2.imshow("Detected Digits", combined)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

    return digits


if __name__ == "__main__":
    predict_image("fifty_seven.png")
