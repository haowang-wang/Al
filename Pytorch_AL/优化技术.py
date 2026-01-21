# 模型泛化是指机器学习模型对未曾见过的数据进行准确预测或判断的能力。
# 简单来说，就是模型不仅能在训练数据上表现良好，还能在新的、未接触过的数据上保持较好的性能。
# 这是衡量模型实际应用价值的关键指标：
#
# - 核心意义：若模型仅在训练数据上表现优异，但面对新数据时预测效果差（即“过拟合”），则泛化能力弱，无法在真实场景中有效应用。
# 而泛化能力强的模型能捕捉数据的内在规律，适应不同情境，例如在图像识别中，对训练时未见过的图片也能准确分类。
# - 与过拟合、欠拟合的关系：
#   - 过拟合：模型过度适应训练数据，记住了噪声或细节，导致泛化能力下降。
#   - 欠拟合：模型未能从训练数据中学习到有效规律，在训练数据和新数据上表现都差。
#   - 良好的泛化能力需要平衡两者，例如通过正则化、数据增强、交叉验证等方法优化。
# - 影响因素：包括模型复杂度（复杂模型易过拟合，简单模型可能欠拟合）、训练数据的规模与多样性（数据多样可帮助模型学习更普适的规律）、正则化技术（限制参数，防止过拟合）等。

# 批归一化是一种常用的神经网络优化技术，用于在神经网络的训练过程中对每批输入进行归一化操作。
# 它的主要目的是缓解梯度消失或梯度爆炸的问题，并且加速模型的收敛。
# - 对于每个批次的输入数据，计算其均值和方差（通过求取批次内样本的均值和方差的无偏估计来计算）。
# - 对于每个特征，将其均值归一化为 0，方差归一化为 1（通过减去均值并除以标准差来完成）。
# - 引入可学习的参数 ，用于缩放和平移归一化后的数据，使模型能自动学习适当的尺度和偏移以更好地拟合数据。
#
# 批归一化在训练和预测阶段的计算方式不同：训练阶段使用当前批次的均值和方差进行归一化；预测阶段则使用训练过程中计算得到的整体均值和方差来归一化输入数据。
#
#批归一化优势
# - **加速模型收敛**：通过减少内部协变量偏移（Internal Covariate Shift，即每层输入分布的变化），批归一化有助于加快模型的收敛速度，允许使用更大的学习率，并在更短时间内达到更好性能。
# - **提高模型稳定性**：减少网络对输入数据中小的批量统计变化的敏感性，使模型更稳定，有助于减轻梯度消失或梯度爆炸等训练问题。
# - **增强模型泛化能力**：具有正则化效果，类似 Dropout 等正则化技术，可稍微减少对其他正则化方法的依赖，提高模型泛化能力。
from torchvision import datasets
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from torch.optim import SGD, Adam

device = 'cuda' if torch.cuda.is_available() else 'cpu'

data_folder = './data/FMNIST'
#创建一个存储数据集的文件夹地址
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
# 将数据集下载至指定地址，并将数组名赋给fmnist
tr_images = fmnist.data
# 训练集图像
tr_targets = fmnist.targets
# 训练集标签
val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
# 将验证集下载至指定地址，并将数组名赋给val_fmnist
val_images = val_fmnist.data
# 验证集图像
val_targets = val_fmnist.targets
# 验证集标签
class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float()/(255.*10000)
        x = x.view(-1,28*28)
# 对输入进行归一化，形状调整
        self.x, self.y = x, y
# 实例化
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
# 提取序号
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)

def get_model():
    class neuralnet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_to_hidden_layer = nn.Linear(784,1000)
            self.batch_norm = nn.BatchNorm1d(1000)
            self.hidden_layer_activation = nn.ReLU()
            self.hidden_to_output_layer = nn.Linear(1000,10)
        def forward(self, x):
            x = self.input_to_hidden_layer(x)
            x0 = self.batch_norm(x)
            x1 = self.hidden_layer_activation(x0)
            x2= self.hidden_to_output_layer(x1)
            return x2, x1
    model = neuralnet().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

def train_batch(x, y, model, optimizer, loss_fn):
    prediction = model(x)[0]
#首先先随机推进一遍
    batch_loss = loss_fn(prediction, y)
# 和标签比对计算一遍损失
    batch_loss.backward()
# 进行反向传播，计算模型参数的梯度。
    optimizer.step()
# 根据计算得到的梯度，使用优化器optimizer更新模型的参数。
    optimizer.zero_grad()
# 将优化器中的梯度清零，以便下一个批次的计算。
    return batch_loss.item()
#返回损失，主要后面画曲线

def accuracy(x, y, model):
    with torch.no_grad():
        prediction = model(x)[0]
    max_values, argmaxes = prediction.max(-1)
    is_correct = argmaxes == y
    return is_correct.cpu().numpy().tolist()
#就是你把训练集的数据给我，我用正向推进推一遍，跟标签比对，用来测试模型准确率

def get_data():
    train = FMNISTDataset(tr_images, tr_targets)
# train是自定义数据集类FMNISTDataset的一个实例对象，可以理解为数据集
    trn_dl = DataLoader(train, batch_size=32, shuffle=True)
#将数据集样本分批
    val = FMNISTDataset(val_images, val_targets)
#验证集
    val_dl = DataLoader(val, batch_size=len(val_images), shuffle=False)
# 将验证集样本分批
    return trn_dl, val_dl

@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    prediction = model(x)[0]
    val_loss = loss_fn(prediction, y)
    return val_loss.item()
#强调model作用：model是一个函数，往里面输入数据集或验证集的数据，会进行正向推近，返回计算结果

trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()

train_losses, train_accuracies = [], []
val_losses, val_accuracies = [], []

for epoch in range(10):
    print(epoch)
    train_epoch_losses, train_epoch_accuracies = [], []

    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
        is_correct = accuracy(x, y, model)
        train_epoch_losses.append(batch_loss)
        train_epoch_accuracies.extend(is_correct)
    train_epoch_loss = np.array(train_epoch_losses).mean()
    train_epoch_accuracy = np.mean(train_epoch_accuracies)

    for ix, batch in enumerate(iter(val_dl)):
        x, y = batch
        val_is_correct = accuracy(x, y, model)
        validation_loss = val_loss(x, y, model, loss_fn)
    val_epoch_accuracy = np.mean(val_is_correct)

    train_losses.append(train_epoch_loss)
    train_accuracies.append(train_epoch_accuracy)
    val_losses.append(validation_loss)
    val_accuracies.append(val_epoch_accuracy)

epochs = np.arange(10)+1
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# plt.figure(figsize=(20, 5))
# 创建画布
# plt.subplot(121)
# 一行二列第一张图
# plt.plot(epochs, train_losses, 'bo', label='Training loss')
# 横坐标是epochs，纵坐标是train_losses，'bo' 表示蓝色圆点，'r' 表示红色实线
# plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
# x轴间隔为1
# plt.legend()
#显示图例题目
# plt.grid('off')
# 关闭网格
# plt.title('Training and validation accuracy when batch size is 32')
# plt.xlabel('Epochs')
# plt.ylabel('Accuracy')
# 添加标题、坐标轴标签
# plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
# plt.gca(),全称：get current axis，获取当前图表的坐标轴对象（针对当前子图）。
# 作用：在有多个子图（如 subplot）时，确保操作的是当前正在绘制的子图的坐标轴。
# get_yticks(),功能：获取当前 y 轴的刻度值（即坐标轴上显示的数值，如 [0.2, 0.4, 0.6, 0.8, 1.0]）。
# 返回值：一个包含刻度值的一维数组（如 numpy 数组或列表）。
# 列表推导式 [... for x in plt.gca().get_yticks()],作用：遍历 y 轴的每个刻度值 x，对其进行转换（乘以 100 并格式化为字符串）。
# set_yticklabels(labels),功能：将 y 轴的刻度标签设置为指定的字符串列表 labels。
# plt.hist(model(x)[1].ravel(), bins=30)
# hidden_values为数据，分成30个区间

plt.subplot(121)
plt.plot(epochs, train_losses, 'bo', label='Training loss')
plt.plot(epochs, val_losses, 'r', label='Validation loss')
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation loss when batch size is 32')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.subplot(122)
plt.plot(epochs, train_accuracies, 'bo', label='Training accuracy')
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation accuracy when batch size is 32')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.legend()
plt.grid('off')

plt.figure(figsize=(30, 50))
for ix, par in enumerate(model.parameters()):
    if(ix == 0):
        plt.subplot(411)
        plt.hist(par.cpu().detach().numpy().flatten(), bins=10)
        plt.title('Distribution of weights conencting input to hidden layer')
    elif(ix == 1):
        plt.subplot(412)
        plt.hist(par.cpu().detach().numpy().flatten(), bins=10)
        plt.title('Distribution of biases of hidden layer')
    elif(ix == 2):
        plt.subplot(413)
        plt.hist(par.cpu().detach().numpy().flatten(), bins=10)
        plt.title('Distribution of weights conencting hidden to output layer')
    elif(ix == 3):
        plt.subplot(414)
        plt.hist(par.cpu().detach().numpy().flatten(), bins=10)
        plt.title('Distribution of biases of output layer')

plt.show()


