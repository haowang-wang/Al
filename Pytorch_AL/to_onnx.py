import torch
import torch.nn as nn
from torchvision import models
import torch
print("PyTorch 版本:", torch.__version__)
import onnx
import onnxruntime

print("ONNX 版本:", onnx.__version__)
print("ONNX Runtime 版本:", onnxruntime.__version__)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, 1)
model.load_state_dict(torch.load('mobilenet_regression.pth', map_location=device))
model.eval().to(device)

dummy_input = torch.randn(1, 3, 224, 224).to(device)

torch.onnx.export(
    model,
    dummy_input,
    "mobilenet_regression.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=11
)

print("✅ 导出成功：mobilenet_regression.onnx")

import onnx

model = onnx.load('mobilenet_regression.onnx')

for node in model.graph.node:
    if node.op_type == 'Conv':
        for attr in node.attribute:
            if attr.name == 'dilations':
                print('Before:', attr.ints)
                if len(attr.ints) != 2:
                    attr.ints[:] = [1, 1]  # 修正为合法值
                print('After:', attr.ints)

onnx.save(model, 'mobilenet_regression_fixed.onnx')
