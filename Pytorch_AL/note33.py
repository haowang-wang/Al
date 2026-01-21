# 监督学习：
# 是一种机器学习方法，其中模型在训练时需要使用已标注的训练数据。
# 每个训练样本都包含输入数据（特征）和对应的输出标签（目标）。
# 分类问题
# 回归问题
# 到现在为止都是监督学习

# 无监督学习：
# 是指在训练过程中，模型只接收到输入数据，而没有任何标签信息。模型需要从数据中发现潜在的结构或模式。
# 目标: 通过学习数据的内在结构或分布，进行聚类、降维等任务。
# 应用场景:
# 聚类（例如，市场细分，用户群体划分）
# 降维（例如，数据预处理，特征选择）
# 例子:给定一组用户购买的数据，模型可以自动将用户划分为不同的群体（例如：高消费群体、低消费群体等）。

# 半监督学习介于监督学习和无监督学习之间。它使用少量的标注数据和大量的未标注数据来训练模型。
# 通常，标注数据的获取成本高，而未标注数据较为容易获得。
# 目标: 通过利用大量的未标注数据，结合少量的标注数据，提升模型的预测能力。

# 强化学习是一种通过与环境交互来学习的机器学习方法。
# 模型（或智能体）根据当前的状态采取行动，然后从环境中获得反馈（奖励或惩罚），以便在未来做出更好的决策。
# 目标: 通过最大化累计奖励来优化决策策略。
# 应用场景:
# 游戏 AI（例如，围棋、国际象棋的AI）
# 自动驾驶（例如，自动驾驶车辆决策）
# 机器人控制（例如，机器人进行任务执行）
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import make_grid
import numpy as np
from matplotlib import pyplot as plt
device = 'cuda' if torch.cuda.is_available() else 'cpu'
img_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
    transforms.Lambda(lambda x: x.to(device))
])
trn_ds = MNIST('MNIST/', transform=img_transform, train=True, download=True)
val_ds = MNIST('MNIST/', transform=img_transform, train=False, download=True)
batch_size = 256
trn_dl = DataLoader(trn_ds, batch_size=batch_size, shuffle=True)
val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
class AutoEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latend_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 128), nn.ReLU(True),
            nn.Linear(128, 64), nn.ReLU(True),
            #nn.Linear(64, 12),  nn.ReLU(True),
            nn.Linear(64, latent_dim))#这一次就是瓶颈层
        self.decoder = nn.Sequential(
            #nn.Linear(latent_dim, 12), nn.ReLU(True),
            nn.Linear(latent_dim, 64), nn.ReLU(True),
            nn.Linear(64, 128), nn.ReLU(True),
            nn.Linear(128, 28 * 28), nn.Tanh())
# 自编码器：即编码器+解码器。将输入图像降维到瓶颈层维度再复原图像
# latent_dim就叫瓶颈层维度，维度越大，瓶颈层节点数越多，复原图像越清晰；不仅如此，它还决定了图像压缩程度
# 通过压缩过程，自动编码器学习到输入数据的最重要特征，并在瓶颈层以低维度表示这些特征。相似的特征，其瓶颈层的权重相似

    # 将高维输入数据映射到一个低维的隐含空间，指的是通过某种方法将原始数据的高维表示转换成低维度的表示，
    # 目的是从数据中提取出最重要的特征或信息，并且将冗余或不相关的部分丢弃。
    # 这个过程通常称为降维或者在一些模型中，它也可以被视为编码或映射。
    # 隐含空间（latent space）指的就是这种低维表示空间，通常在自编码器、生成模型（如VAE、GAN）等模型中使用。
    #高低维跟像素一点关系都没有，指包含特征的数量，高维多
    #特征图于潜空间的区别：潜空间定义上指的就是低维，特征图是高维，也就是说，特征图并没有抛弃一些没用 的特征
    def forward(self, x):
        x = x.view(len(x), -1)
        x = self.encoder(x)
        x = self.decoder(x)
        x = x.view(len(x), 1, 28, 28)
        return x
from torchsummary import summary
model = AutoEncoder(3).to(device)
print(summary(model, (1,28,28)))
def train_batch(input, model, criterion, optimizer):
    model.train()
    optimizer.zero_grad()
    output = model(input)
    loss = criterion(output, input)
    loss.backward()
    optimizer.step()
    return loss
@torch.no_grad()
def validate_batch(input, model, criterion):
    model.eval()
    output = model(input)
    loss = criterion(output, input)
    return loss
model = AutoEncoder(3).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
num_epochs = 20
train_loss_epochs = []
val_loss_epochs = []
for epoch in range(num_epochs):
    N = len(trn_dl)
    trn_loss = []
    val_loss = []
    for ix, (data, _) in enumerate(trn_dl):
        loss = train_batch(data, model, criterion, optimizer)
        pos = (epoch + (ix+1)/N)
        trn_loss.append(loss.item())
    train_loss_epochs.append(np.average(trn_loss))

    N = len(val_dl)
    for ix, (data, _) in enumerate(val_dl):
        loss = validate_batch(data, model, criterion)
        pos = epoch + (1+ix)/N
        val_loss.append(loss.item())
    val_loss_epochs.append(np.average(val_loss))
epochs = np.arange(num_epochs)+1
plt.plot(epochs, train_loss_epochs, 'bo', label='Training loss')
plt.plot(epochs, val_loss_epochs, 'r-', label='Test loss')
plt.title('Training and Test loss over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()
for _ in range(5):
    ix = np.random.randint(len(val_ds))
    im, _ = val_ds[ix]
    _im = model(im[None])[0]
    plt.subplot(121)
    # fig, ax = plt.subplots(1,2,figsize=(3,3))
    plt.imshow(im[0].detach().cpu(), cmap='gray')
    plt.title('input')
    plt.subplot(122)
    plt.imshow(_im[0].detach().cpu(), cmap='gray')
    plt.title('prediction')
plt.show()
def train_aec(latent_dim):
    model = AutoEncoder(latent_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)

    num_epochs = 20
    train_loss_epochs = []
    val_loss_epochs = []

    for epoch in range(num_epochs):
        N = len(trn_dl)
        trn_loss = []
        val_loss = []
        for ix, (data, _) in enumerate(trn_dl):
            loss = train_batch(data, model, criterion, optimizer)
            pos = (epoch + (ix+1)/N)
            trn_loss.append(loss.item())
        train_loss_epochs.append(np.average(trn_loss))

        N = len(val_dl)
        trn_loss = []
        val_loss = []
        for ix, (data, _) in enumerate(val_dl):
            loss = validate_batch(data, model, criterion)
            pos = epoch + (1+ix)/N
            val_loss.append(loss.item())
        val_loss_epochs.append(np.average(val_loss))
    epochs = np.arange(num_epochs)+1
    plt.plot(epochs, train_loss_epochs, 'bo', label='Training loss')
    plt.plot(epochs, val_loss_epochs, 'r-', label='Test loss')
    plt.title('Training and Test loss over increasing epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid('off')
    plt.show()
    return model

aecs = [train_aec(dim) for dim in [50, 2, 3, 5, 10]]

for _ in range(10):
    ix = np.random.randint(len(val_ds))
    im, _ = val_ds[ix]
    plt.subplot(1, len(aecs)+1, 1)
    plt.imshow(im[0].detach().cpu(), cmap='gray')
    plt.title('input')
    idx = 2
    for model in aecs:
        _im = model(im[None])[0]
        plt.subplot(1, len(aecs)+1, idx)
        plt.imshow(_im[0].detach().cpu(), cmap='gray')
        plt.title(f'prediction\nlatent-dim:{model.latend_dim}')
        idx += 1
plt.show()
