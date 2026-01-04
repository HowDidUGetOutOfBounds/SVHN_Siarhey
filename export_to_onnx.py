import torch
from model_v2 import SVHNCNN
import onnx
"""
model = SVHNCNN()
model.load_state_dict(torch.load("model_to_export.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 1, 64, 64)

torch.onnx.export(
    model,
    dummy_input,
    "model_to_export.onnx",
    export_params=True,
    opset_version=18,
    input_names=["input"],
    output_names=["output"],
    do_constant_folding=True,
)

# 🔥 ПЕРЕСОХРАНЯЕМ БЕЗ external data
onnx_model = onnx.load("model_to_export.onnx")
onnx.save_model(
    onnx_model,
    "model_to_export.onnx",
    save_as_external_data=False
)

print("Готово → model_to_export.onnx (ONE FILE)")
"""
import torch
import onnx
from google.model import HouseNumberCNN

# Load your trained model
model = HouseNumberCNN()
model.load_state_dict(torch.load("google/checkpoints/model_1.pth", map_location="cpu"))
model.eval()

# Dummy input: batch_size=1, channels=1, 64x64 (HouseNumberCNN input size)
dummy_input = torch.randn(1, 1, 64, 64)

# Export
torch.onnx.export(
    model,
    dummy_input,
    "house_number_cnn.onnx",
    export_params=True,
    opset_version=18,
    input_names=["input"],
    output_names=["length_logits"] + [f"digit_{i}" for i in range(5)],
    dynamic_axes={"input": {0: "batch_size"},
                  **{f"digit_{i}": {0: "batch_size"} for i in range(5)},
                  "length_logits": {0: "batch_size"}},
    do_constant_folding=True
)

# Optional: save as single-file ONNX (no external data)
onnx_model = onnx.load("house_number_cnn.onnx")
onnx.save_model(onnx_model, "house_number_cnn.onnx", save_as_external_data=False)

print("✅ Exported HouseNumberCNN → house_number_cnn.onnx")