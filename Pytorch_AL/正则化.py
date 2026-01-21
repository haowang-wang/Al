# 在《神经网络性能优化技术》中，我们经常看到这样的现象——训练数据集的准确率通常超过 95%，而验证数据集的准确率大约只为 89%。
# 从本质上讲，这表明该模型在未见过的数据上的泛化程度不高，也表明模型正在学习训练数据集的异常数据，这些情况并不适用于验证数据集。
# 当模型过度关注于训练数据中的细节和噪音时，会导致过拟合。过拟合通常发生在模型复杂度太高、训练数据量较少或训练数据不平衡的情况下。
# 当模型太过复杂时，它可能在训练数据中学习到了噪声和随机性，并将其视为普遍规律。
# 当训练数据量较少时，模型可能没有足够的样本全面学习数据的特征分布，从而容易出现过拟合。
# 过拟合现象使得模型对训练数据中的个别特征过于敏感，而无法正确地推广到新的数据。
# 可以使用以下策略降低模型过拟合的影响：
# - 增加训练数据的数量，确保数据集更加全面和多样化
# - 减少模型的复杂度，例如减少参数数量或使用正则化方法
# - 使用交叉验证等技术来评估模型的性能，并进行模型选择
# - 提前停止训练，即在模型开始过拟合之前停止迭代
# - 进行特征选择，删除不相关或冗余的特征
# - 数据预处理，例如归一化/标准化数据，处理异常值等
from torchvision import datasets
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from torch.optim import SGD, Adam
from torch import optim

device = 'cuda' if torch.cuda.is_available() else 'cpu'

data_folder = './data/FMNIST'
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data
tr_targets = fmnist.targets
val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
val_images = val_fmnist.data
val_targets = val_fmnist.targets

class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float()/255
        x = x.view(-1,28*28)
        self.x, self.y = x, y
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)

# Dropout 是一种用于减少神经网络过拟合的正则化技术。
# 在训练过程中，Dropout 会随机地将一部分神经元的输出置为 0（即丢弃），从而降低神经网络对特定神经元的依赖性。
# 具体来说，在每次训练迭代中，Dropout 会以一定的概率随机选择部分神经元，并将其输出置为 0，
# 这意味着每个神经元都有一定的概率被“关闭”，从而迫使网络学习到更加鲁棒和独立的特征表示。
# 通过引入 Dropout，神经网络无法过度依赖某些特定神经元，因为它们的输出可能随时被丢弃。
# 这样可以有效地减少神经网络的复杂性，降低模型对训练数据的噪音和过拟合的敏感性，提高模型的泛化能力。
# 在训练完成后，通常不再应用 Dropout，而是使用所有的神经元进行推理和预测。
# 这是因为在测试阶段，我们希望模型能够充分利用所有可用的神经元来最大限度地提取特征和进行预测。
# 正常模型训练时，每次计算 `loss.backward()` 时，都更新模型权重。
# 通常，神经网络中包含数以百万计的参数，因此可能虽然大多数参数有助于训练模型，
# 但某些参数可能会针对训练图像进行微调，从而导致它们的值仅由训练数据集中的少数图像决定，
# 这会导致模型在训练数据上具有较高精度，但在验证数据集上的泛化能力较差。
# 由于 Dropout 在训练和验证过程中具有不同操作，
# 因此必须预先指定模型的模式为 `model.train()`（处于训练阶段）或 `model.eval()`（处于验证阶段）。
def get_model():
    model = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(28 * 28, 1000),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(1000, 10)
    ).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

# 除了训练准确率远高于验证准确率外，过拟合的另一个特征是网络中的某些权重值显著高于其他权重值，
# 高权重值可能是模型为了拟合训练数据中异常值的表现。
# 正则化是一种惩罚模型中具有较高值的权重的技术，因此，需要同时最小化训练数据的损失以及权重值。
# 在本节中，我们将学习两类正则化：
# - L1 正则化
# - L2 正则化
# L1 正则化通过将权重的绝对值合并到损失值的计算中来确保它惩罚具有较高绝对值的权重，L1 正则化在训练模型的同时进行：
# 首先初始化 `l1_regularization`，并对所有层的权重和偏置进行了正则化。
# `torch.norm(param,1)` 提供了权重和偏置值的绝对值。
# 此外，使用一个非常小的权重系数（0.0001）来平衡参数绝对值之和对损失函数的影响。
# 使用 L1 正则化后，训练和验证数据集上的损失和准确率的变化如下所示：
# 其中，第一部分是指分类交叉熵损失，而第二部分是指模型权重值的平方和，Λ 是用于平衡交叉熵损失和权重平方和的权重系数。
# 与 L1 正则化类似，通过将权重的平方和纳入损失计算来惩罚较高权重值。L2 正则化同样在训练模型的同时进行：
# 正则化的权重参数（0.01）略高于 L1 正则化，因为权重通常在 -1 到 1 之间，并且执行平方后会得到更小的结果值，
# 如果权重参数较小，将导致在整体损失计算第二项的影响非常小。

# L1
def train_batch(x, y, model, opt, loss_fn):
    prediction = model(x)
    l1_regularization = 0
    for param in model.parameters():
      l1_regularization += torch.norm(param,1)
    batch_loss = loss_fn(prediction, y) + 0.0001*l1_regularization
    batch_loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return batch_loss.item()

# L2
# def train_batch(x, y, model, opt, loss_fn):
#     prediction = model(x)
#     l2_regularization = 0
#     for param in model.parameters():
#       l2_regularization += torch.norm(param,2)
#     batch_loss = loss_fn(prediction, y) + 0.01*l2_regularization
#     batch_loss.backward()
#     optimizer.step()
#     optimizer.zero_grad()
#     return batch_loss.item()

def accuracy(x, y, model):
    model.eval()
    # 使用 with torch.no_grad() 与 @torch.no_grad 效果相同
    # 在 with 作用域内的并不计算梯度
    with torch.no_grad():
        prediction = model(x)
    max_values, argmaxes = prediction.max(-1)
    is_correct = argmaxes == y
    return is_correct.cpu().numpy().tolist()

def get_data():
    train = FMNISTDataset(tr_images, tr_targets)
    trn_dl = DataLoader(train, batch_size=32, shuffle=True)
    val = FMNISTDataset(val_images, val_targets)
    val_dl = DataLoader(val, batch_size=len(val_images), shuffle=False)
    return trn_dl, val_dl

@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()

trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer,
                                                factor=0.5,
                                                patience=0,
                                                threshold = 0.001,
                                                verbose=True,
                                                min_lr = 1e-5,
                                                threshold_mode = 'abs')

train_losses, train_accuracies = [], []
val_losses, val_accuracies = [], []
for epoch in range(10):
    print(epoch)
    train_epoch_losses, train_epoch_accuracies = [], []
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
        train_epoch_losses.append(batch_loss)
    train_epoch_loss = np.array(train_epoch_losses).mean()

    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        is_correct = accuracy(x, y, model)
        train_epoch_accuracies.extend(is_correct)
    train_epoch_accuracy = np.mean(train_epoch_accuracies)
    for ix, batch in enumerate(iter(val_dl)):
        x, y = batch
        val_is_correct = accuracy(x, y, model)
        validation_loss = val_loss(x, y, model, loss_fn)
        # 在以上模型中，我们在模型训练过程中使用恒定的学习率，
        # 但是，通常可以将权重快速更新到接近最佳状态，在模型训练后期可以进行缓慢的更新，因为模型训练初期的损失较高，而在后期损失较低。
        # 这就需要模型训练初期具有较高学习率，然后随着模型接近最佳的准确率，学习率也需要逐渐降低，因此我们需要了解在何时降低学习率。
        # 一种常用的方法是持续监控验证损失，如果验证损失在一段 `epoch` 内没有减少，就降低学习率。
        # PyTorch 提供了调度方法 `lr_scheduler`，当验证损失在之前的“`x`”个 `epoch` 内没有减少时，降低学习率：
        # 指定如果某个值在接下来的 `n` 个 `epoch`（使用 `patience` 参数指定）没有提高指定阈值（使用 `threshold` 参数指定），
        # 则学习率衰减为原来的 `0.5` 倍（即变为原来的 `1/2`，使用 `factor` 参数指定），
        # 且使用参数 `min_lr` 指定学习率的最小值（不低于 `1e - 5`），
        # 并且使用参数 `threshold_mode` 指定阈值模式（此处使用 `abs`，以确保超过指定的最小阈值）。
        scheduler.step(validation_loss)
    val_epoch_accuracy = np.mean(val_is_correct)
    train_losses.append(train_epoch_loss)
    train_accuracies.append(train_epoch_accuracy)
    val_losses.append(validation_loss)
    val_accuracies.append(val_epoch_accuracy)

epochs = np.arange(10)+1
import matplotlib.ticker as mtick
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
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
plt.show()

print(model.state_dict())
save_path = 'testmodel.pth'
torch.save(model.state_dict(), save_path)











