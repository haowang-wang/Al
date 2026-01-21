# 语义分割
# 是为了便于图像分析而为图像中的每个像素分配标签的过程，
# 属于某个对象的所有像素都被突出显示，比如用值 1 覆盖车辆对象像素（假设像素值在 0 - 1 之间），
# 用值 0.5 覆盖人物对象像素，而其他像素则使用其他值显示。它的目标是对图像中的整体结构进行理解和解释，
# 并且不需要区分不同实例之间的差异。
# 实例分割
# 可以看作是目标检测和语义分割的结合，实例分割为属于同一对象类的不同对象实例分配不同的标签。
# 相比目标检测标记对象的边界框，实例分割可以精确检测对象的边缘信息；相比语义分割，
# 实例分割可以标注出图像上同一类对象的不同个体。例如，在一张道路图片中，
# 实例分割能够识别并分割出不同的汽车，并给每个汽车分配不同的标识。
# 全景分割
# 可以看作是语义分割和实例分割的结合，需要同时对图像中所有物体和背景进行检测和分割。
# 其中，对背景区域的分割属于语义分割，而对物体的分割属于实例分割。

import os
from torchvision import transforms
import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader, Dataset
from glob import glob
from matplotlib import pyplot as plt
import numpy as np
from torchvision import transforms
import cv2
import random
device = 'cuda' if torch.cuda.is_available() else 'cpu'
tfms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

normalize = transforms.Normalize(
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
)
denormalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.255],
    std=[1/0.229, 1/0.224, 1/0.225]
)

def preprocess_image(img):
    img = torch.tensor(img).permute(2,0,1)[None].float()
    img = normalize(img)
    return img.to(device)

from pathlib import Path
def stems(split):
    # 使用pathlib获取路径对象列表
    paths = list(Path(f'dataset1/images_prepped_{split}').glob('*.png'))
    # 提取文件名（不含扩展名）
    filenames = [path.stem for path in paths]
    return filenames

# 单通道灰度图像，形状为 (H, W)，每个像素值是类别 ID（整数），表示该像素所属的语义类别。
# 示例：
# 像素值 0：背景（Background）。
# 像素值 1：汽车（Car）。
# 像素值 2：行人（Pedestrian）。
# 特点：
# 仅用一个通道存储所有类别信息，节省存储空间。
# 类别 ID 需从 0 开始连续编号（如 0, 1, 2, ..., n_classes-1）。

# 将单通道标签图（如像素值 0、1、2）转换为one-hot 编码的多通道掩码（用于交叉熵损失计算）。
# 注意：代码中未直接调用此函数，实际应在数据加载时将标签转换为 one-hot 格式（当前代码使用单通道标签直接作为目标，
# 依赖CrossEntropyLoss自动处理类别索引）。
# 这是因为 PyTorch 的损失函数 CrossEntropyLoss 直接支持单通道类别标签，无需提前转换为 one-hot 格式
def get_segmentation_arr(img, n_classes):
    seg_labels = np.zeros((224, 224, n_classes))
    for c in range(n_classes):
        seg_labels[:, :, c] = (img == c).astype(int)
    return seg_labels

class SegData(Dataset):
    def __init__(self, split):
        self.items = stems(split)
        # print(self.items)
        self.split = split
    def __len__(self):
        return len(self.items)
    def __getitem__(self, ix):
        image = cv2.imread(f'dataset1/images_prepped_{self.split}/{self.items[ix]}.png', 1)
        image = cv2.resize(image, (224,224))
        mask = cv2.imread(f'dataset1/annotations_prepped_{self.split}/{self.items[ix]}.png', 0)
        mask = cv2.resize(mask, (224,224))
        return image, mask

    def choose(self):
        return self[random.randint(len(self))]
    def collate_fn(self, batch):
        ims, ce_masks = [], []
        for item in batch:
            img, mask = item
            img = preprocess_image(img)
            ims.append(img)
            ce_masks.append(torch.tensor(mask)[None].long().to(device))
        images = torch.cat(ims).to(device)
        ce_masks = torch.cat(ce_masks).to(device)
        return images, ce_masks
trn_ds = SegData('train')
val_ds = SegData('test')
trn_dl = DataLoader(trn_ds, batch_size=4, shuffle=True, collate_fn=trn_ds.collate_fn)
val_dl = DataLoader(val_ds, batch_size=1, shuffle=True, collate_fn=val_ds.collate_fn)

plt.imshow(cv2.cvtColor(trn_ds[11][0], cv2.COLOR_BGR2RGB))
plt.show()
def conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )
# 转置卷积层
def up_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
        nn.ReLU(inplace=True)
    )

import torch
import torchvision
from torchvision.models import vgg16_bn, VGG16_BN_Weights
class UNet(nn.Module):
    def __init__(self, pretrained=True, out_channels=12):
        super().__init__()
        # VGG是由牛津大学视觉几何组开发的深度卷积神经网络系列，
        # 在 2014 年的 ImageNet 大规模视觉识别挑战赛（ILSVRC）中取得了优异成绩。
        # 使用 Batch Normalization（可选）：VGG16 和 VGG19 有不带 BN（普通版）和带 BN（_bn版）两种变体，BN 层可加速训练并提升稳定性。

        self.encoder = vgg16_bn(weights=VGG16_BN_Weights.DEFAULT).features
        self.block1 = nn.Sequential(*self.encoder[:6])
        self.block2 = nn.Sequential(*self.encoder[6:13])
        self.block3 = nn.Sequential(*self.encoder[13:20])
        self.block4 = nn.Sequential(*self.encoder[20:27])
        self.block5 = nn.Sequential(*self.encoder[27:34])
#提取前34层卷积层
        self.bottleneck = nn.Sequential(*self.encoder[34:])
        self.conv_bottleneck = conv(512, 1024)

        self.up_conv6 = up_conv(1024, 512)
        self.conv6 = conv(512 + 512, 512)
        self.up_conv7 = up_conv(512, 256)
        self.conv7 = conv(256 + 512, 256)
        self.up_conv8 = up_conv(256, 128)
        self.conv8 = conv(128 + 256, 128)
        self.up_conv9 = up_conv(128, 64)
        self.conv9 = conv(64 + 128, 64)
        self.up_conv10 = up_conv(64, 32)
        self.conv10 = conv(32 + 64, 32)
        self.conv11 = nn.Conv2d(32, out_channels, kernel_size=1)
    def forward(self, x):
        block1 = self.block1(x)
        block2 = self.block2(block1)
        block3 = self.block3(block2)
        block4 = self.block4(block3)
        block5 = self.block5(block4)

        bottleneck = self.bottleneck(block5)# VGG16-BN的最后几层
        # 前34层都是VGG规定划分好的，共五个卷积块，这里可以认为没意义
        x = self.conv_bottleneck(bottleneck)# 额外的卷积层，扩展通道数
        # 在编码器和解码器之间形成 “语义瓶颈”，确保模型聚焦于最关键的分割信息。
        # 瓶颈层（Bottleneck）的存在是为了增强特征表达能力并引入额外的非线性变换

        # 这里开始上采样
        x = self.up_conv6(x)
        # 上采样：通过 up_conv 函数（转置卷积）将特征图尺寸扩大一倍。
        x = torch.cat([x, block5], dim=1)
        # 将上采样后的特征与编码器对应层的输出（如 block5, block4 等）按通道维度拼接。
        x = self.conv6(x)
        # 通过 conv 函数（卷积 + BN+ReLU）整合拼接后的特征。

        x = self.up_conv7(x)
        x = torch.cat([x, block4], dim=1)
        x = self.conv7(x)

        x = self.up_conv8(x)
        x = torch.cat([x, block3], dim=1)
        x = self.conv8(x)

        x = self.up_conv9(x)
        x = torch.cat([x, block2], dim=1)
        x = self.conv9(x)

        x = self.up_conv10(x)
        x = torch.cat([x, block1], dim=1)
        x = self.conv10(x)

        x = self.conv11(x)

        return x
ce = nn.CrossEntropyLoss()
def UnetLoss(preds, targets):
    ce_loss = ce(preds, targets)
    # 这里主要就是计算每个像素属于某个类别的概率与真实类别的交叉熵
    acc = (torch.max(preds, 1)[1] == targets).float().mean()
    #  # 计算准确率：预测类别与真实类别匹配的比例
    return ce_loss, acc

def train_batch(model, data, optimizer, criterion):
    model.train()
    ims, ce_masks = data
    _masks = model(ims)
    optimizer.zero_grad()
    loss, acc = criterion(_masks, ce_masks)
    loss.backward()
    optimizer.step()
    return loss.item(), acc.item()

@torch.no_grad()
def validate_batch(model, data, criterion):
    model.eval()
    ims, masks = data
    _masks = model(ims)
    loss, acc = criterion(_masks, masks)
    return loss.item(), acc.item()
model = UNet().to(device)
criterion = UnetLoss
optimizer = optim.Adam(model.parameters(), lr=1e-3)
n_epochs = 30
train_loss_epochs = []
val_loss_epochs = []
# log = Report(n_epochs)
for epoch in range(n_epochs):
    N = len(trn_dl)
    trn_loss = []
    val_loss = []
    for ix, data in enumerate(trn_dl):
        loss, acc = train_batch(model, data, optimizer, criterion)
        pos = (epoch + (ix+1)/N)
        trn_loss.append(loss)
    train_loss_epochs.append(np.average(trn_loss))

    N = len(val_dl)
    for bx, data in enumerate(val_dl):
        loss, acc = validate_batch(model, data, criterion)
        pos = (epoch + (ix+1)/N)
        val_loss.append(loss)
    val_loss_epochs.append(np.average(val_loss))
epochs = np.arange(n_epochs)+1
plt.plot(epochs, train_loss_epochs, 'bo', label='Training loss')
plt.plot(epochs, val_loss_epochs, 'r', label='Test loss')
plt.title('Training and Test loss over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()
im, mask = next(iter(val_dl))
_mask = model(im)
_, _mask = torch.max(_mask, dim=1)
plt.subplot(131)
plt.imshow(im[0].permute(1,2,0).detach().cpu()[:,:,0], cmap='gray')
plt.title('Original image')
plt.subplot(132)
plt.imshow(mask.permute(1,2,0).detach().cpu()[:,:,0], cmap='gray')
plt.title('Original mask')
plt.subplot(133)
plt.imshow(_mask.permute(1,2,0).detach().cpu()[:,:,0], cmap='gray')
plt.title('Predicted mask')
plt.show()
