import torch
from torch import nn, optim
import cv2
from torch.utils.data import DataLoader, Dataset
from glob import glob
import random
import numpy as np
from matplotlib import pyplot as plt
import torch.nn.functional as F
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# 孪生网络
# 是一种包含两个（或多个）参数共享的神经网络分支的结构，它们分别接收不同输入，
# 然后输出各自的特征表示，最终通过一个距离度量函数（如欧氏距离、余弦距离）来判断这两个输入的“相似度”。
# 原型网络
# 它假设每个类别可以用一个“原型向量”（prototype）表示，即该类所有样本特征的平均值。
# 预测时，把测试样本的特征和每个类别原型求距离，距离最近的就是预测类别。
# 关系网络
# 在原型网络基础上进一步发展，它不是用简单的距离度量（如欧氏距离），
# 而是引入一个“关系模块”——用小神经网络学习“两个特征之间的关系分数”。
def parent(filename):
    return filename.split('/')[-2]

def fname(filename):
    return filename.split('/')[-1]
class SiameseNetworkDataset(Dataset):
    def __init__(self, folder, transform=None, should_invert=True):
        self.folder = folder
        self.items = glob(f'{self.folder}/*/*')
        self.transform = transform
    def __getitem__(self, ix):
        itemA = self.items[ix]
        person = fname(parent(itemA))
        same_person = random.randint(0, 1)
        if same_person:
            itemB = random.choice(glob(f'{self.folder}/{person}/*'))
        else:
            while True:
                itemB = random.choice(self.items)
                if person != fname(parent(itemB)):
                    break
        imgA = cv2.imread(itemA, 0)
        imgB = cv2.imread(itemB, 0)
        if self.transform:
            imgA = self.transform(imgA)# .permute(2,0,1)
            imgB = self.transform(imgB)
        return imgA, imgB, np.array([1-same_person])
    def __len__(self):
        return len(self.items)
from torchvision import transforms

trn_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(5, (0.01,0.2),
                            scale=(0.9,1.1)),
    transforms.Resize((100,100)),
    transforms.ToTensor(),
    transforms.Normalize((0.5), (0.5))
])

val_tfms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((100,100)),
    transforms.ToTensor(),
    transforms.Normalize((0.5), (0.5))
])

trn_ds = SiameseNetworkDataset(folder="face-detection/data/faces/training/", transform=trn_tfms)
val_ds = SiameseNetworkDataset(folder="face-detection/data/faces/testing/", transform=val_tfms)

trn_dl = DataLoader(trn_ds, shuffle=True, batch_size=64)
val_dl = DataLoader(val_ds, shuffle=False, batch_size=64)
def convBlock(ni, no):
    return nn.Sequential(
        nn.Dropout(0.2),
        nn.Conv2d(ni, no, kernel_size=3, padding=1, padding_mode='reflect'),
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(no),
    )
class SiameseNetwork(nn.Module):
    def __init__(self):
        super(SiameseNetwork, self).__init__()
        self.features = nn.Sequential(
            convBlock(1,4),
            convBlock(4,8),
            convBlock(8,8),
            nn.Flatten(),
            nn.Linear(8*100*100, 500), nn.ReLU(inplace=True),
            nn.Linear(500, 500), nn.ReLU(inplace=True),
            nn.Linear(500, 5)
        )

    def forward(self, input1, input2):
        output1 = self.features(input1)
        output2 = self.features(input2)
        return output1, output2
class ContrastiveLoss(torch.nn.Module):
    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim = True)
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) +
                                      (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))
        acc = ((euclidean_distance > 0.6) == label).float().mean()
        return loss_contrastive, acc
def train_batch(model, data, optimizer, criterion):
    imgsA, imgsB, labels = [t.to(device) for t in data]
    optimizer.zero_grad()
    codesA, codesB = model(imgsA, imgsB)
    loss, acc = criterion(codesA, codesB, labels)
    loss.backward()
    optimizer.step()
    return loss.item(), acc.item()

@torch.no_grad()
def validate_batch(model, data, criterion):
    imgsA, imgsB, labels = [t.to(device) for t in data]
    codesA, codesB = model(imgsA, imgsB)
    loss, acc = criterion(codesA, codesB, labels)
    return loss.item(), acc.item()
model = SiameseNetwork().to(device)
criterion = ContrastiveLoss()
optimizer = optim.Adam(model.parameters(),lr = 0.001)
n_epochs = 200
trn_loss_epochs = []
val_loss_epochs = []
trn_acc_epochs = []
val_acc_epochs = []
for epoch in range(n_epochs):
    N = len(trn_dl)
    trn_loss = []
    val_loss = []
    trn_acc = []
    val_acc = []
    for i, data in enumerate(trn_dl):
        loss, acc = train_batch(model, data, optimizer, criterion)
        pos = (epoch + (i+1)/N)
        trn_loss.append(loss)
        trn_acc.append(acc)
    trn_loss_epochs.append(np.average(trn_loss))
    trn_acc_epochs.append(np.average(trn_acc))

    N = len(val_dl)
    for i, data in enumerate(val_dl):
        loss, acc = validate_batch(model, data, criterion)
        pos = (epoch + (i+1)/N)
        val_loss.append(loss)
        val_acc.append(acc)
    val_loss_epochs.append(np.average(val_loss))
    val_acc_epochs.append(np.average(val_acc))
    if epoch==10:
        optimizer = optim.Adam(model.parameters(), lr=0.0005)
epochs = np.arange(n_epochs)+1
plt.subplot(121)
plt.plot(epochs, trn_loss_epochs, 'bo', label='Training loss')
plt.plot(epochs, val_loss_epochs, 'r-', label='validation loss')
plt.title('Variation in training and validation loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid('off')
plt.legend()
plt.subplot(122)
plt.plot(epochs, trn_acc_epochs, 'bo', label='Training loss')
plt.plot(epochs, val_acc_epochs, 'r-', label='validation loss')
plt.title('Variation in training and validation accuracy')
plt.xlabel('Epochs')
plt.ylabel('Acc')
plt.grid('off')
plt.legend()
plt.show()
from torchvision.utils import make_grid
model.eval()
val_dl = DataLoader(val_ds,num_workers=6,batch_size=1,shuffle=True)
dataiter = iter(val_dl)
x0, _, _ = next(dataiter)

for i in range(2):
    _, x1, label2 = next(dataiter)
    concatenated = torch.cat((x0*0.5+0.5, x1*0.5+0.5),0)# torch.unsqueeze(torch.cat((x0*0.5+0.5, x1*0.5+0.5),0), dim=0)
    output1,output2 = model(x0.cuda(),x1.cuda())
    euclidean_distance = F.pairwise_distance(output1, output2)
    output = 'Same Face' if euclidean_distance.item() < 0.6 else 'Different'
    plt.subplot(121)
    plt.imshow((x0*0.5+0.5).squeeze(0).permute(1,2,0).numpy(), cmap='gray')
    plt.subplot(122)
    plt.imshow((x1*0.5+0.5).squeeze(0).permute(1,2,0).numpy(), cmap='gray')
    plt.suptitle('Dissimilarity: {:.2f}\n{}'.format(euclidean_distance.item(), output))
    plt.show()
