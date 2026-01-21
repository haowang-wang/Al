import torch
import torch.nn as nn
from torchvision import models
import numpy as np
import matplotlib.pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ImageNet归一化参数
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]

def preprocess(img):
    # img: numpy数组，shape=(28,28)或(1,28,28)，像素0-255
    if img.ndim == 2:
        img = img[None, :, :]  # (1,28,28)
    img = torch.tensor(img).float() / 255.
    img = img.repeat(3, 1, 1)  # (3,28,28)
    img = nn.functional.interpolate(img[None], size=(224,224), mode='bilinear')[0]
    for i in range(3):
        img[i] = (img[i] - imagenet_mean[i]) / imagenet_std[i]
    return img[None].to(device)  # (1,3,224,224)

# 加载模型
mobilenet = models.mobilenet_v2(weights="IMAGENET1K_V1")
mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, 1)
mobilenet.load_state_dict(torch.load('mobilenet_regression.pth', map_location=device))
mobilenet.eval()
mobilenet.to(device)

# 以验证集第一张图片为例
from torchvision import datasets
data_folder = './data/FMNIST'
val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
img = val_fmnist.data[0].numpy()  # (28,28)
target = val_fmnist.data[0].float().mean().item()  # 0-255

# 预处理
img_tensor = preprocess(img)

# 推理
with torch.no_grad():
    pred = mobilenet(img_tensor).item() * 255

print(f'真实均值: {target:.2f}, 预测均值: {pred:.2f}')

# 可视化
plt.imshow(img, cmap='gray')
plt.title(f'True: {target:.2f}, Pred: {pred:.2f}')
plt.show()