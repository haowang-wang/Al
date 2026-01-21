import numpy as np
import torch
from torch import nn
from matplotlib import pyplot as plt

from torchvision.models import resnet50
model = resnet50(pretrained=True)
for param in model.parameters():
    param.requires_grad = False
model = model.eval()

import requests
from PIL import Image
file = '5.png'
original_image = Image.open(file).convert('RGB')
original_image = np.array(original_image)
original_image = torch.Tensor(original_image)
image_net_classes = 'https://gist.githubusercontent.com/yrevar/942d3a0ac09ec9e5eb3a/raw/238f720ff059c1f82f368259d1ca4ffa5dd8f9f5/imagenet1000_clsidx_to_labels.txt'
image_net_classes = requests.get(image_net_classes).text
image_net_ids = eval(image_net_classes)
image_net_classes = {i:j for j,i in image_net_ids.items()}
from torchvision import transforms as T
from torch.nn import functional as F
normalize = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
denormalize = T.Normalize([-0.485/0.229, -0.456/0.224, -0.406/0.225], [1/0.229, 1/0.224, 1/0.225])

def image2tensor(input):
    x = normalize(input.clone().permute(2,0,1)/255.)[None]
    return x
def tensor2image(input):
    x = (denormalize(input[0].clone()).permute(1,2,0)*255.).type(torch.uint8)
    return x
def predict_on_image(input):
    model.eval()
    plt.imshow(input)
    # show(input)
    plt.show()
    input = image2tensor(input)
    pred = model(input)
    pred = F.softmax(pred, dim=-1)[0]
    prob, clss = torch.max(pred, 0)
    clss = image_net_ids[clss.item()]
    print(f'PREDICTION: `{clss}` @ {prob.item()}')
from tqdm import trange
losses = []
def attack(image, model, target, epsilon=1e-6):
    input = image2tensor(image)
    input.requires_grad = True
    pred = model(input)
    loss = nn.CrossEntropyLoss()(pred, target)
    loss.backward()
    losses.append(loss.mean().item())#这里是因为是批量样本
    output = input - epsilon * input.grad.sign()
    # 梯度符号法（FGSM）
    # 计算梯度：首先，input.grad 是输入图像的 梯度，表示损失函数对图像中每个像素的敏感性。
    # 符号化梯度：input.grad.sign() 返回每个梯度的 符号，告诉我们应该对哪些像素进行正向扰动（增加像素值）或者反向扰动（减少像素值）。
    # +1：表示该位置的梯度是正数，增加该像素值会增加损失；
    # -1：表示该位置的梯度是负数，增加该像素值会减少损失；
    # 0：表示该位置的梯度为零，增加该像素值对损失没有影响。
    # 生成扰动：epsilon * input.grad.sign() 计算扰动的 大小 和 方向。
    # epsilon 是一个小常数（通常是一个非常小的数值，如 1e-6），它表示 扰动的强度。
    # 在对抗攻击中，扰动的大小非常关键。epsilon 控制了扰动的 幅度，即扰动对输入图像的 影响程度。
    # epsilon 是一个非常小的值，确保生成的对抗样本与原始样本 几乎无法区分。
    # 应用扰动：input - epsilon * input.grad.sign() 就是将扰动从原始图像中减去。这意味着：
    # 如果某个像素的梯度是正的，扰动会减小该像素的值；
    # 如果某个像素的梯度是负的，扰动会增大该像素的值；
    # 结果是，输入图像的每个像素根据其梯度的符号发生了微小的调整，生成了对抗样本。
    output = tensor2image(output)
    del input
    return output.detach()
modified_images = []
desired_targets = ['lemon', 'comic book', 'sax, saxophone']
for target in desired_targets:
    target = torch.tensor([image_net_classes[target]])
    image_to_attack = original_image.clone()
    for _ in trange(10):
        image_to_attack = attack(image_to_attack, model, target)
    modified_images.append(image_to_attack)
for image in [original_image, *modified_images]:
    predict_on_image(image)
# PREDICTION: `lemon` @ 0.9999375343322754
# PREDICTION: `comic book` @ 0.9998908042907715
# PREDICTION: `sax, saxophone` @ 0.9997311234474182
