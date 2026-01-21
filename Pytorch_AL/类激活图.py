import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from glob import glob
from random import randint
import cv2
from pathlib import Path
import torch.nn as nn
from torch import optim
from matplotlib import pyplot as plt

device = 'cuda' if torch.cuda.is_available() else 'cpu'
id2int = {'Parasitized': 0, 'Uninfected': 1}
from torchvision import transforms as T

# T.Compose()主要用于把多个图像转换操作组合成一个序列。
# 在处理图像数据时，往往需要对图像进行一系列的转换操作，像调整大小、裁剪、归一化等。
# T.Compose() 可以让你把这些操作整合起来，按照顺序依次执行。
trn_tfms = T.Compose([
    T.ToPILImage(),
# 把输入的数据（像 NumPy 数组或者 PyTorch 张量）转换为 PIL.Image 对象。这是因为后续的很多转换操作都是针对 PIL.Image 对象设计的。
    T.Resize(128),
    T.CenterCrop(128),
# 从图像的中心位置裁剪出一个大小为 128x128 的图像。这样能保证所有输入图像的尺寸一致。
    T.ColorJitter(brightness=(0.95,1.05),
                  contrast=(0.95,1.05),
                  saturation=(0.95,1.05),
                  hue=0.05),
# 随机改变图像的亮度、对比度、饱和度和色调。这是一种数据增强技术，能够增加训练数据的多样性，提高模型的泛化能力。
# brightness=(0.95,1.05) 表示亮度在 0.95 到 1.05 之间随机调整。
# contrast=(0.95,1.05) 表示对比度在 0.95 到 1.05 之间随机调整。
# saturation=(0.95,1.05) 表示饱和度在 0.95 到 1.05 之间随机调整。
# hue=0.05 表示色调在 -0.05 到 0.05 之间随机调整。
    T.RandomAffine(5, translate=(0.01,0.1)),
    # 对图像进行随机仿射变换，包括旋转和位移。
    # 5 表示图像最多可以旋转 ±5 度。
    # translate=(0.01,0.1) 表示图像在水平和垂直方向上的位移比例在 0.01 到 0.1 之间随机调整。
    T.ToTensor(),
    # 把 PIL.Image 对象转换为 PyTorch 张量，并且将像素值从 [0, 255] 归一化到 [0, 1]。
    T.Normalize(mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]),
# 对张量进行归一化处理，使得每个通道的均值为 0.5，标准差为 0.5。这样可以加速模型的训练过程，让模型更快收敛。
])
val_tfms = T.Compose([
    T.ToPILImage(),
    T.Resize(128),
    T.CenterCrop(128),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5]),
])
class MalariaImages(Dataset):
    def __init__(self, files, transform=None):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, ix):
        fpath = self.files[ix]
        clss = os.path.basename(Path(fpath).parent)
        Path(fpath)
        # 会把字符串类型的文件路径fpath转换为Path对象，
        # 这样就能使用Path对象的各种方法来处理路径。
        # parent是Path对象的一个属性，它返回当前路径的父目录。
        # 对于 / data / malaria / Parasitized / image_001.png这个路径，
        # 其父目录就是 / data / malaria / Parasitized。
        # os.path.basename是os.path模块中的一个函数，它的作用是返回路径中的最后一个部分。
        # 这里将Path(fpath).parent作为参数传入，就能得到父目录的名称，也就是图像所属的类别。
        img = cv2.imread(fpath)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img, clss

    def choose(self):
        return self[randint(len(self))]
    # randint(len(self)) 会生成一个介于 0 和数据集长度（不包括数据集长度）之间的随机整数。
    # 然后，self[randint(len(self))] 会根据这个随机整数从数据集中获取对应的样本。

    def collate_fn(self, batch):
        _imgs, classes = list(zip(*batch))
        if self.transform:
            imgs = [self.transform(img)[None] for img in _imgs]
        classes = [torch.tensor([id2int[clss]]) for clss in classes]
        imgs, classes = [torch.cat(i).to(device) for i in [imgs, classes]]
        # imgs, classes = [torch.cat(i).to(device) for i in [imgs, classes]]：将所有的图像和类别分别拼接成一个张量
        return imgs, classes, _imgs
all_files = glob('cell_images/*/*.png')
np.random.shuffle(all_files)
# 对文件列表 all_files 进行原地随机打乱
from sklearn.model_selection import train_test_split
trn_files, val_files = train_test_split(all_files, random_state=1)
# random_state=1：固定随机种子，确保每次运行代码时划分的数据集完全一致（可复现性）。
# 默认划分比例：未指定 test_size 时，默认按 75% 训练集 + 25% 验证集 划分（等价于 test_size=0.25）
trn_ds = MalariaImages(trn_files, transform=trn_tfms)
#trn_ds是一个数据实例，它不能理解为样本数据，你可以调用各种方法(如：.collate_fn)来获取数据
val_ds = MalariaImages(val_files, transform=val_tfms)
trn_dl = DataLoader(trn_ds, 32, shuffle=True, collate_fn=trn_ds.collate_fn)
# shuffle=True，每次 epoch 都打乱数据顺序
val_dl = DataLoader(val_ds, 32, shuffle=False, collate_fn=val_ds.collate_fn)
print(val_dl)

def convBlock(ni, no):
    return nn.Sequential(
        nn.Dropout(0.2),
        # 随机失活正则化，防止过拟合。
        nn.Conv2d(ni, no, kernel_size=3, padding=1),
        # 二维卷积层，提取空间特征。
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(no),
        # 批量归一化，加速训练并稳定梯度
        nn.MaxPool2d(2),
        # 最大池化层
    )


class MalariaClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            convBlock(3, 64),
            convBlock(64, 64),
            convBlock(64, 128),
            convBlock(128, 256),
            convBlock(256, 512),
            convBlock(512, 64),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.Dropout(0.2),
            nn.ReLU(inplace=True),
            nn.Linear(256, len(id2int))
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.model(x)

    def compute_metrics(self, preds, targets):
        loss = self.loss_fn(preds, targets)
        acc = (torch.max(preds, 1)[1] == targets).float().mean()
        # 计算准确率
        return loss, acc
def train_batch(model, data, optimizer, criterion):
    model.train()
    ims, labels, _ = data
    _preds = model(ims)
    optimizer.zero_grad()
    loss, acc = criterion(_preds, labels)
    # 指标计算函数（即model.compute_metrics）
    loss.backward()
    optimizer.step()
    return loss.item(), acc.item()

@torch.no_grad()
def validate_batch(model, data, criterion):
    model.eval()
    ims, labels, _ = data
    _preds = model(ims)
    loss, acc = criterion(_preds, labels)
    return loss.item(), acc.item()
model = MalariaClassifier().to(device)
criterion = model.compute_metrics
optimizer = optim.Adam(model.parameters(), lr=1e-3)
n_epochs = 5

for ex in range(n_epochs):
    train_loss = []
    train_acc = []
    val_loss = []
    val_acc = []
    N = len(trn_dl)
    for bx, data in enumerate(trn_dl):
        loss, acc = train_batch(model, data, optimizer, criterion)
        train_loss.append(loss)
        train_acc.append(acc)
    N = len(val_dl)
    for bx, data in enumerate(val_dl):
        loss, acc = validate_batch(model, data, criterion)
        val_loss.append(loss)
        val_acc.append(acc)
    avg_train_loss = np.average(train_loss)
    avg_train_acc = np.average(train_acc)
    avg_val_loss = np.average(val_loss)
    avg_val_acc = np.average(val_acc)
    print(f"EPOCH: {ex}	trn_loss: {avg_train_loss}	trn_acc: {avg_train_acc}	val_loss: {avg_val_loss}	val_acc: {avg_val_acc}")

im2fmap = nn.Sequential(*(list(model.model[:5].children()) + list(model.model[5][:2].children())))
# 创建了一个新的神经网络模块 im2fmap。
# 它由原模型 model 的前 5 个 convBlock 以及第 6 个 convBlock 的前 2 层（Dropout 和 Conv2d）组成。

# 卷积层的输出特征图的反向梯度大小表示该特征图上每个像素点对分类结果的影响大小
# 类激活图：我现在已经得到了分类结果，反映图上每个像素对这个结果的贡献
# 可视化中间层输出：突出每个滤波器专注的特征
# 怎么得到类激活图：
# - 如果某个像素很重要，那么卷积神经网络（Convolutional Neural Networks，CNN）将在这些像素处得到较大的激活
# - 如果某个卷积通道对于兴趣类别很重要，则该通道的梯度将非常大
# 激活*梯度
def im2gradCAM(x):
    model.eval()
    logits = model(x)
    # logits是这样的：它会给出这张图片是所以可能类别的可能性
    # 置信度最大的就是可能性最高的
    heatmaps = []
    activations = im2fmap(x)
    # 这个是激活
    print(activations.shape)
    pred = logits.max(-1)[-1]
    #为预测类别
    model.zero_grad()
    # 计算相对于模型置信度最高的 logits 的梯度
    # 其实就是找哪些像素对识别结果影响最大
    logits[0,pred].backward(retain_graph=True)
    # 获取所需特征图位置的梯度，并对每个特征图取平均梯度
    pooled_grads = model.model[-6][1].weight.grad.data.mean((1,2,3))
    # 前面已经算好每个批次第一个样本的所有可能类别的全部层梯度这里提取前六次的权重的梯度，计算平均值，
    # 低可能类别的梯度极小，这里不用过滤
    # 将每个激活图与对应的梯度平均值相乘
    for i in range(activations.shape[1]):
        activations[:,i,:,:] *= pooled_grads[i]
    # 计算所有加权激活图的平均值
    heatmap = torch.mean(activations, dim=1)[0].cpu().detach()
    return heatmap, 'Uninfected' if pred.item() else 'Parasitized'

SZ = 120
def upsampleHeatmap(map, img):
    m,M = map.min(), map.max()
    map = 255 * ((map-m) / (M-m))
    # 对热力图进行归一化处理，将其值映射到[0, 255]的范围。
    map = np.uint8(map)
    map = cv2.resize(map, (SZ,SZ))
    map = cv2.applyColorMap(255-map, cv2.COLORMAP_JET)
    # 对调整大小后的热力图应用颜色映射，将其转换为彩色图像。
    # cv2.COLORMAP_JET 是一种常用的颜色映射方案，它将数值较小的值映射为蓝色，数值较大的值映射为红色。
    # 这里使用 255 - map 是为了反转颜色映射的方向。
    map = np.uint8(map)
    map = np.uint8(map*0.7 + img*0.3)
    # 将彩色热力图与原始图像进行融合，融合比例为 7:3，即热力图占 70%，原始图像占 30%。
    # 最后将结果的数据类型转换为 np.uint8。
    return map
N = 20
_val_dl = DataLoader(val_ds, batch_size=N, shuffle=True, collate_fn=val_ds.collate_fn)
x,y,z = next(iter(_val_dl))

for i in range(N):
    image = cv2.resize(z[i], (SZ, SZ))
    heatmap, pred = im2gradCAM(x[i:i+1])
    if(pred=='Uninfected'):
        continue
    heatmap = upsampleHeatmap(heatmap, image)
    plt.figure(figsize=(5,3))
    plt.subplot(121)
    plt.imshow(image)
    plt.subplot(122)
    plt.imshow(heatmap)
    plt.suptitle(pred)
    plt.show()
