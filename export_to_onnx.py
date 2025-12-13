import torch
import warnings

# Можно отключить DeprecationWarning, если хочешь
warnings.filterwarnings("ignore", category=DeprecationWarning)

from model_v2 import SVHNCNN

model = SVHNCNN()
model.load_state_dict(torch.load("svhn_gray.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 1, 32, 32)

torch.onnx.export(
    model,
    dummy_input,
    "svhn_gray.onnx",
    export_params=True,
    opset_version=18,        # новый opset
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],

    dynamo=True,             # ← вот что убирает предупреждение!
)

print("Готово → svhn_gray.onnx")