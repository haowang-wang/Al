from torchvision import transforms as T   # 导入torchvision的图像变换工具，并简写为T
from torch.nn import functional as F      # 导入PyTorch的常用函数接口
import torch                              # 导入PyTorch
from PIL import Image                     # 导入PIL用于图片读取和处理
from torch import nn                      # 导入PyTorch的神经网络模块
import numpy as np                        # 导入numpy，用于数值计算
from torch import optim                   # 导入优化器模块
from matplotlib import pyplot as plt      # 导入matplotlib用于绘图
device = 'cuda' if torch.cuda.is_available() else 'cpu'  # 如果有GPU则用GPU，否则用CPU

from torchvision.models import vgg19      # 导入预训练VGG19模型

# 定义预处理流程：转tensor、归一化、放大到[0,255]
preprocess = T.Compose([
    T.ToTensor(),  # 转换为Tensor
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    # 按VGG要求标准化，不是为了放缩，为了正态化，因为VGG是正态数据集训练的
    T.Lambda(lambda x: x.mul_(255))  # 缩放到0-255（VGG19的输入范围）
])

# 定义反预处理流程：还原到图片可视化
postprocess = T.Compose([
    T.Lambda(lambda x: x.mul_(1./255)),  # 缩放回0-1
    T.Normalize(mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
                std=[1/0.229, 1/0.224, 1/0.225]),  # 逆归一化
])

# 在图像风格迁移中，Gram矩阵用于衡量特征图之间的风格相似性。
# 它是通过计算特征图通道之间的内积得到的相关性矩阵。
class GramMatrix(nn.Module):
    def forward(self, input):
        b,c,h,w = input.size()                # 获取batch、通道、高、宽
        feat = input.view(b, c, h*w)          # 展平成 (b, c, h*w)
        G = feat @ feat.transpose(1,2)        # 计算特征的乘积 (Gram矩阵)
        #@是矩阵乘法运算符
        G.div_(h*w)                           # 归一化
        # .div_除法
        return G

# 定义Gram矩阵的MSE损失
class GramMSELoss(nn.Module):
    def forward(self, input, target):
        out = F.mse_loss(GramMatrix()(input), target)  # 比较Gram矩阵
        return(out)

# 定义改造后的VGG19（用于提取指定层特征）
class vgg19_modified(nn.Module):
    def __init__(self):
        super().__init__()
        features = list(vgg19(pretrained = True).features)
        # vgg19(...).features 是一个 Sequential 对象，不能直接按普通列表访问修改。
        # .features取VGG19的特征层
        self.features = nn.ModuleList(features).eval()
        # 普通的 Python list 中的模块不会被 PyTorch 自动识别为模型的子模块，
        # 不能参与模型的 forward()、cuda()、state_dict() 等操作。
        # ModuleList 是专门设计来存储一组 nn.Module 对象的 PyTorch 容器。
        # 转为ModuleList并eval模式
    def forward(self, x, layers=[]):
        order = np.argsort(layers)  # 获取层顺序（保证输出顺序和layers一致）
        _results, results = [], []
        for ix,model in enumerate(self.features):  # 遍历每一层
            x = model(x)                           # 前向传播
            if ix in layers: _results.append(x)    # 如果当前层在layers，保存输出
        for o in order: results.append(_results[o])# 按指定顺序输出
        return results if layers is not [] else x  # 返回指定层特征
#是这样的：我是在卷积层前几层进行风格提取，但是是这样的：[2，3，5]不是全要，
# 这里是怕你[5,3,2],说你要按这个顺序输出特征，所以重排序
vgg = vgg19_modified().to(device)  # 实例化改造VGG19，放到GPU/CPU

# 读取两张图片，缩放到(1200,675)，并转为RGB
imgs = [Image.open(path).resize((1200,675)).convert('RGB') for path in ['Vincent_van_Gogh_779.jpg', '3.jpeg']]
# 预处理图片并添加batch维度
style_image, content_image = [preprocess(img).to(device)[None] for img in imgs]
opt_img = content_image.data.clone()  # 初始化优化图像为内容图的副本
opt_img.requires_grad = True          # 允许对其求导

style_layers = [0, 5, 10, 19, 28]     # 风格特征层
content_layers = [21]                 # 内容特征层
loss_layers = style_layers + content_layers  # 组合所有损失层

# 构造损失函数列表
loss_fns = [GramMSELoss()] * len(style_layers) + [nn.MSELoss()] * len(content_layers)
loss_fns = [loss_fn.to(device) for loss_fn in loss_fns]  # 损失函数放到GPU/CPU

# 风格损失权重，低层权重要高一些
style_weights = [1000/n**2 for n in [64,128,256,512,512]]
content_weights = [1]  # 内容损失权重
weights = style_weights + content_weights  # 合并权重

# 计算风格和内容的目标特征
style_targets = [GramMatrix()(A).detach() for A in vgg(style_image, style_layers)]
content_targets = [A.detach() for A in vgg(content_image, content_layers)]
targets = style_targets + content_targets  # 合并目标

max_iters = 500                           # 最大迭代次数
optimizer = optim.LBFGS([opt_img])        # 用LBFGS优化算法
#优化器优化的是图而不是网络权重
iters = 0
trn_loss = []                             # 存储训练损失

# 开始风格迁移优化循环
while iters < max_iters:
    def closure():                        # 定义LBFGS需要的closure函数
        global iters
        iters += 1
        optimizer.zero_grad()             # 梯度清零
        out = vgg(opt_img, loss_layers)   # 提取当前图像多层特征
        layer_losses = [weights[a] * loss_fns[a](A, targets[a]) for a,A in enumerate(out)]  # 计算各层加权损失
        loss = sum(layer_losses)          # 求和得到总损失
        loss.backward()                   # 反向传播
        # loss.backward() 会计算 opt_img 的梯度
        # 然后通过 optimizer.step() 来更新 opt_img 的值
        trn_loss.append(loss.item())      # 记录损失
        # log.record(pos=iters, loss=loss, end='\r')
        return loss
    optimizer.step(closure)               # 优化参数

# 绘制损失曲线
epochs = np.arange(len(trn_loss)) + 1
plt.plot(epochs, trn_loss, 'bo', label='loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()

# 用最终的opt_img反预处理并显示
with torch.no_grad():
    out_img = postprocess(opt_img[0]).permute(1,2,0)  # 还原为图片格式
plt.imshow(out_img.detach().cpu())                    # 显示图片
plt.show()

# 加载风格图 & 内容图，按 VGG19 训练要求标准化，把内容图和风格图分别输入到模型中，
# 模型只是预训练模型VGG的卷积层，得到风格目标，内容目标：就是指定层的特征图，
# 将内容图复制副本，创建损失函数：列表形式：GramMSELoss*风格卷积层层数+MSELoss*内容卷积层层数。
# 规定并合并权重，将副本输入到模型中，得到其风格特征与内容特征计算与目标的误差，优化图