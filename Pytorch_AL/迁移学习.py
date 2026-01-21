import torch
from torchvision import transforms,models,datasets
from torchsummary import summary
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import torch.nn as nn
import torch
from torchvision import transforms,models
import matplotlib.pyplot as plt
import numpy as np
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import cv2, glob, numpy as np
import matplotlib.pyplot as plt
from glob import glob
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
train_data_dir = 'C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/test_set/test_set'
test_data_dir = 'C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/training_set/training_set'

class CatsDogs(Dataset):
    def __init__(self, folder):
        cats = glob(folder+'/cats/*.jpg')
        dogs = glob(folder+'/dogs/*.jpg')
        self.fpaths = cats[:500] + dogs[:500]
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        # 创建一个 transforms.Normalize 对象，用于对图像数据进行归一化操作。
        # 归一化是数据预处理中常用的技术，它可以加快模型的收敛速度，提高模型的稳定性。
        # mean是均值，std是标准差
        #会根据公式对数据进行归一化，这里的均值和标准差是在 ImageNet 数据集上预计算得到的，
        # 因为 VGG16 模型是在 ImageNet 上预训练的，使用这些值可以使输入数据的分布与模型预训练时的数据分布更接近。
        from random import shuffle, seed; seed(10); shuffle(self.fpaths)
        self.targets = [fpath.split('/')[-1].startswith('dog') for fpath in self.fpaths]
        #这种反正一看就是通过文件名得到标签，到时候复习时，统一一下
    def __len__(self):
        return len(self.fpaths)
    def __getitem__(self, ix):
        if ix >= len(self.fpaths):
            print(f"Index {ix} is out of range for dataset of length {len(self.fpaths)}")  # 添加调试信息
        f = self.fpaths[ix]
        target = self.targets[ix]
        im = (cv2.imread(f)[:,:,::-1])
        im = cv2.resize(im, (224,224))
        im = torch.tensor(im/255)
        im = im.permute(2,0,1)
        # 将图像的维度从 (H, W, C) 转换为 (C, H, W)，符合 PyTorch 的输入要求。
        #这里没办法,VGG16要求这种维度
        im = self.normalize(im)
        return im.float().to(device), torch.tensor([target]).float().to(device)
data = CatsDogs(train_data_dir)

im, label = data[100]
# 获取索引为 100 的图像和对应的标签
plt.imshow(im.permute(1,2,0).cpu())
plt.show()
print(label)
# tensor([0.], device='cuda:0')
def get_model():
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT).to(device)
    for param in model.parameters():
        param.requires_grad = False
    # 将模型的所有参数的 requires_grad 属性设置为 False，冻结预训练的权重，只训练自定义的分类器部分。
    model.avgpool = nn.AdaptiveAvgPool2d(output_size=(1,1))
    # 将 avgpool 层替换为 nn.AdaptiveAvgPool2d，将特征图的大小调整为 (1, 1)。
    # 将平均池化层换为自适应平均池化层
    model.classifier = nn.Sequential(
# classifier这个是分类层,取代分类层,即非卷积层
            nn.Flatten(),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
    )
    loss_fn = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr= 1e-3)
    return model.to(device), loss_fn, optimizer
from torchsummary import summary
model, criterion, optimizer = get_model()
print(summary(model, (3,224,224)))
def train_batch(x, y, model, optimizer, loss_fn):
    prediction = model(x)
    batch_loss = loss_fn(prediction, y)
    batch_loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    return batch_loss.item()

def accuracy(x, y, model):
    with torch.no_grad():
        prediction = model(x)
    is_correct = (prediction > 0.5) == y
    return is_correct.cpu().numpy().tolist()

def get_data():
    train = CatsDogs(train_data_dir)
    trn_dl = DataLoader(train, batch_size=32, shuffle=True, drop_last = True)
    val = CatsDogs(test_data_dir)
    val_dl = DataLoader(val, batch_size=32, shuffle=True, drop_last = True)
    return trn_dl, val_dl

@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()
trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()
train_losses, train_accuracies = [], []
val_accuracies = []
for epoch in range(10):
    print(f" epoch {epoch + 1}/10")
    train_epoch_losses, train_epoch_accuracies = [], []
    val_epoch_accuracies = []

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
        val_epoch_accuracies.extend(val_is_correct)
    val_epoch_accuracy = np.mean(val_epoch_accuracies)

    train_losses.append(train_epoch_loss)
    train_accuracies.append(train_epoch_accuracy)
    val_accuracies.append(val_epoch_accuracy)

epochs = np.arange(10)+1
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
plt.plot(epochs, train_accuracies, 'bo', label='Training accuracy')
plt.plot(epochs, val_accuracies, 'r', label='Validation accuracy')
plt.gca().xaxis.set_major_locator(mticker.MultipleLocator(1))
plt.title('Training and validation accuracy with VGG16 \nand 1K training data points')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.ylim(0.95,1)
plt.gca().set_yticklabels(['{:.0f}%'.format(x*100) for x in plt.gca().get_yticks()])
plt.legend()
plt.grid('off')
plt.show()
