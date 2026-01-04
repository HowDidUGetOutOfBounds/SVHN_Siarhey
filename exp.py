import numpy as np
import cv2
import onnxruntime as ort

sess = ort.InferenceSession("house_number_cnn.onnx")

# Load & preprocess
img = cv2.imread("tst.png", cv2.IMREAD_GRAYSCALE)
h, w = img.shape
size = 64
scale = size / max(h, w)
nh, nw = int(h * scale), int(w * scale)
resized = cv2.resize(img, (nw, nh))
canvas = np.zeros((size, size), dtype=np.float32)
canvas[(size-nh)//2:(size-nh)//2+nh, (size-nw)//2:(size-nw)//2+nw] = resized / 255.0
canvas = (canvas - 0.5)/0.5
img_tensor = canvas[np.newaxis, np.newaxis, :, :].astype(np.float32)

# Run ONNX
outs = sess.run(None, {sess.get_inputs()[0].name: img_tensor})

length_logits = outs[0][0]
length = int(np.argmax(length_logits))
print("Length:", length, "Logits:", length_logits)

digits = []
for i in range(length):
    logits = outs[i+1][0]
    idx = int(np.argmax(logits))
    digit = (idx + 1) % 10
    digits.append(digit)
    print(f"Digit {i} logits:", logits, "Digit:", digit)

print("Predicted number:", ''.join(map(str, digits)))