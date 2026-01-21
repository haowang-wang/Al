from torchvision import transforms as T
from torch.nn import functional as F
import torch
from PIL import Image
from torch import nn
import numpy as np
from torch import optim
from matplotlib import pyplot as plt
from torchvision.models import vgg19, VGG19_Weights

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 预处理和后处理流程
preprocess = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    T.Lambda(lambda x: x.mul_(255))
])

postprocess = T.Compose([
    T.Lambda(lambda x: x.mul_(1. / 255)),
    T.Normalize(mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
                std=[1 / 0.229, 1 / 0.224, 1 / 0.225]),
])


# 定义Gram矩阵和损失
class GramMatrix(nn.Module):
    def forward(self, input):
        b, c, h, w = input.size()
        feat = input.view(b, c, h * w)
        G = feat @ feat.transpose(1, 2)
        G.div_(h * w)
        return G


class GramMSELoss(nn.Module):
    def forward(self, input, target):
        return F.mse_loss(GramMatrix()(input), target)


# 修改后的VGG模型
class vgg19_modified(nn.Module):
    def __init__(self):
        super().__init__()
        features = list(vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features)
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


# 主程序
if __name__ == "__main__":
    # 初始化模型
    vgg = vgg19_modified().to(device)

    # 加载并预处理图像
    imgs = [Image.open(path).resize((800, 1080)).convert('RGB')
            for path in ['img_1.png', 'img.png']]
    style_image, content_image = [preprocess(img).to(device)[None] for img in imgs]

    # 优化参数设置
    opt_img = content_image.data.clone()
    opt_img.requires_grad = True

    # 损失函数配置
    style_layers = [0, 5, 10, 19, 28]
    content_layers = [21]
    loss_layers = style_layers + content_layers
    loss_fns = [GramMSELoss()] * len(style_layers) + [nn.MSELoss()] * len(content_layers)
    loss_fns = [loss_fn.to(device) for loss_fn in loss_fns]

    # 权重设置
    style_weights = [1000 / n ** 2 for n in [64, 128, 256, 512, 512]]
    content_weights = [1]
    weights = style_weights + content_weights

    # 计算目标特征
    style_targets = [GramMatrix()(A).detach() for A in vgg(style_image, style_layers)]
    content_targets = [A.detach() for A in vgg(content_image, content_layers)]
    targets = style_targets + content_targets

    # 优化过程
    max_iters = 500
    optimizer = optim.LBFGS([opt_img])
    trn_loss = []
    iters = 0

    while iters < max_iters:
        def closure():
            global iters
            iters += 1
            optimizer.zero_grad()
            out = vgg(opt_img, loss_layers)
            layer_losses = [weights[a] * loss_fns[a](A, targets[a]) for a, A in enumerate(out)]
            loss = sum(layer_losses)
            loss.backward()
            trn_loss.append(loss.item())
            return loss


        optimizer.step(closure)

    # 绘制损失曲线
    plt.plot(np.arange(len(trn_loss)) + 1, trn_loss)
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.show()

    # 保存生成图像
    with torch.no_grad():
        # 后处理并转换为PIL图像
        processed_img = postprocess(opt_img[0]).clamp(0, 1)
        pil_img = T.ToPILImage()(processed_img.cpu())

        # 保存文件
        pil_img.save('van.jpg')
        print('图像已保存为 styled_result.jpg')

        # 可选：显示预览
        plt.imshow(np.array(pil_img))
        plt.axis('off')
        plt.show()