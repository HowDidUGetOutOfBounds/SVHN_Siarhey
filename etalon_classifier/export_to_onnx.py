import torch
import onnx
from model import Model  # твоя SVHN Model с 3 каналами

# 🔹 Путь к чекпоинту
checkpoint_path = "logs/model-407000.pth"

# 🔹 Загружаем модель
model = Model()
model.restore(checkpoint_path)
model.eval()
model.cuda()

# 🔹 Dummy input: batch_size=1, 3 канала (RGB), 64x64
dummy_input = torch.randn(1, 3, 64, 64).cuda()

# 🔹 Экспорт в ONNX
onnx_path = "model_407000.onnx"
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=18,
    input_names=["input"],
    output_names=["length_logits", "digit1_logits", "digit2_logits", "digit3_logits", "digit4_logits", "digit5_logits"],
    dynamic_axes={
        "input": {0: "batch_size"},
        "length_logits": {0: "batch_size"},
        "digit1_logits": {0: "batch_size"},
        "digit2_logits": {0: "batch_size"},
        "digit3_logits": {0: "batch_size"},
        "digit4_logits": {0: "batch_size"},
        "digit5_logits": {0: "batch_size"},
    },
    do_constant_folding=True
)

# 🔹 Сохраняем как один файл (без external data)
onnx_model = onnx.load(onnx_path)
onnx.save_model(onnx_model, onnx_path, save_as_external_data=False)

print(f"✅ Модель экспортирована в ONNX → {onnx_path}")
