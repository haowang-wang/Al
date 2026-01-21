from torchvision import transforms as T
from torch.nn import functional as F
import torch
from PIL import Image
from torch import nn
import numpy as np
from torch import optim
from matplotlib import pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'

from torchvision.models import vgg19, VGG19_Weights

# 加载预训练模型，使用新的 weights 参数
vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()

# 图像预处理和后处理
preprocess = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    T.Lambda(lambda x: x.mul_(255))
])

postprocess = T.Compose([
    T.Lambda(lambda x: x.mul_(1. / 255)),
    T.Normalize(mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225], std=[1 / 0.229, 1 / 0.224, 1 / 0.225]),
])


# Gram矩阵计算
class GramMatrix(nn.Module):
    def forward(self, input):
        b, c, h, w = input.size()
        feat = input.view(b, c, h * w)
        G = feat @ feat.transpose(1, 2)
        G.div_(h * w)
        return G


# GramMSE损失
class GramMSELoss(nn.Module):
    def forward(self, input, target):
        out = F.mse_loss(GramMatrix()(input), target)
        return out


# 修改VGG19网络
class vgg19_modified(nn.Module):
    def __init__(self):
        super().__init__()
        features = list(vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features)  # 使用更新后的模型
        self.features = nn.ModuleList(features).eval()

    def forward(self, x, layers=[]):
        order = np.argsort(layers)
        _results, results = [], []
        for ix, model in enumerate(self.features):
            x = model(x)
            if ix in layers:
                _results.append(x)
        for o in order:
            results.append(_results[o])
        return results if layers else x


# 风格迁移主函数
def style_transfer(style_image_path, content_image_path, max_iters=500):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vgg = vgg19_modified().to(device)

    # 加载并预处理图像
    imgs = [Image.open(style_image_path).resize((1200, 675)).convert('RGB'),
            Image.open(content_image_path).resize((1200, 675)).convert('RGB')]

    style_image, content_image = [preprocess(img).to(device)[None] for img in imgs]

    opt_img = content_image.data.clone()
    opt_img.requires_grad = True

    # 定义网络的层
    style_layers = [0, 5, 10, 19, 28]
    content_layers = [21]
    loss_layers = style_layers + content_layers

    # 损失函数
    loss_fns = [GramMSELoss()] * len(style_layers) + [nn.MSELoss()] * len(content_layers)
    loss_fns = [loss_fn.to(device) for loss_fn in loss_fns]

    # 权重
    style_weights = [1000 / n ** 2 for n in [64, 128, 256, 512, 512]]
    content_weights = [1]
    weights = style_weights + content_weights

    # 计算目标
    style_targets = [GramMatrix()(A).detach() for A in vgg(style_image, style_layers)]
    content_targets = [A.detach() for A in vgg(content_image, content_layers)]
    targets = style_targets + content_targets

    # 优化器
    optimizer = optim.LBFGS([opt_img])
    trn_loss = []

    # 风格迁移过程
    iters = 0
    while iters < max_iters:
        def closure():
            nonlocal iters
            iters += 1
            optimizer.zero_grad()
            out = vgg(opt_img, loss_layers)
            layer_losses = [weights[a] * loss_fns[a](A, targets[a]) for a, A in enumerate(out)]
            loss = sum(layer_losses)
            loss.backward()
            trn_loss.append(loss.item())
            return loss

        optimizer.step(closure)

    # 绘制损失图
    epochs = np.arange(len(trn_loss)) + 1
    plt.plot(epochs, trn_loss, 'bo', label='loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid('off')
    plt.show()

    # 显示最终结果
    with torch.no_grad():
        out_img = postprocess(opt_img[0]).permute(1, 2, 0)
    plt.imshow(out_img.detach().cpu())
    plt.show()


# 调用风格迁移函数
style_image_path = '00009.jpg'  # 替换为风格图像路径
content_image_path = '4.jpeg'  # 替换为内容图像路径
style_transfer(style_image_path, content_image_path)
