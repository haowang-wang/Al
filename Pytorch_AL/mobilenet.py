import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, models
import torchvision.transforms as T
from imgaug import augmenters as iaa
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# 设备选择
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 下载 FashionMNIST 数据
data_folder = './data/FMNIST'
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data
tr_targets = tr_images.float().mean(dim=(1, 2)) / 255.0  # 归一化标签

val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
val_images = val_fmnist.data
val_targets = val_images.float().mean(dim=(1, 2)) / 255.0  # 归一化标签

# 图像增强
aug = iaa.Sequential([
    iaa.Affine(scale=(0.8, 1.2), translate_percent=(-0.2, 0.2),
               rotate=(-30, 30), shear=(-16, 16), mode='constant'),
    iaa.Fliplr(0.5),
    iaa.Multiply((0.7, 1.3)),
    iaa.LinearContrast((0.75, 1.5)),
    iaa.GaussianBlur(sigma=(0, 1.0)),
    iaa.Dropout(p=(0, 0.2)),
    iaa.SaltAndPepper(0.1)
], random_order=True)

# ImageNet 归一化参数
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std = [0.229, 0.224, 0.225]


class FMNISTRegressionDataset(Dataset):
    def __init__(self, x, y, aug=None):
        self.x = x
        self.y = y
        self.aug = aug

    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x, y

    def __len__(self):
        return len(self.x)

    def collate_fn(self, batch):
        ims, targets = list(zip(*batch))
        ims = [i.numpy() for i in ims]  # 转 numpy
        if self.aug:
            ims = self.aug.augment_images(images=ims)
        ims = np.clip(ims, 0, 255)
        ims = torch.tensor(np.array(ims))[:, None, :, :].float() / 255.  # (B,1,28,28)
        ims = ims.repeat(1, 3, 1, 1)  # (B,3,28,28)
        ims = nn.functional.interpolate(ims, size=(224, 224), mode='bilinear')

        # ImageNet 归一化
        for i in range(3):
            ims[:, i] = (ims[:, i] - imagenet_mean[i]) / imagenet_std[i]

        targets = torch.tensor(targets).float()
        return ims.to(device), targets.to(device)


def get_model():
    mobilenet = models.mobilenet_v2(weights="IMAGENET1K_V1")  # 使用预训练权重
    mobilenet.classifier[1] = nn.Linear(mobilenet.last_channel, 1)  # 修改输出
    return mobilenet.to(device), nn.MSELoss(), torch.optim.Adam(mobilenet.parameters(), lr=1e-3)


def train_batch(x, y, model, optimizer, loss_fn):
    model.train()
    optimizer.zero_grad()
    prediction = model(x).squeeze()
    loss = loss_fn(prediction, y)
    loss.backward()
    optimizer.step()
    return loss.item()


def get_data():
    train = FMNISTRegressionDataset(tr_images, tr_targets, aug=aug)
    val = FMNISTRegressionDataset(val_images, val_targets)

    trn_dl = DataLoader(train, batch_size=64, collate_fn=train.collate_fn, shuffle=True)
    val_dl = DataLoader(val, batch_size=128, collate_fn=val.collate_fn, shuffle=False)
    return trn_dl, val_dl


# 训练流程
trn_dl, val_dl = get_data()
model, loss_fn, optimizer = get_model()

for epoch in range(3):
    print(f"Epoch {epoch}")
    train_loss = []
    for batch in tqdm(trn_dl, desc='Training'):
        x, y = batch
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
        train_loss.append(batch_loss)
    print(f"Train loss: {np.mean(train_loss):.4f}")

    model.eval()
    with torch.no_grad():
        val_loss_list = []
        for x_val, y_val in val_dl:
            val_pred = model(x_val).squeeze()
            val_loss = loss_fn(val_pred, y_val)
            val_loss_list.append(val_loss.item())
        print(f"Val loss: {np.mean(val_loss_list):.4f}")

# 可视化验证预测
model.eval()
with torch.no_grad():
    for x_val, y_val in val_dl:
        preds = model(x_val).squeeze().cpu().numpy() * 255
        targets = y_val.cpu().numpy() * 255
        plt.scatter(targets, preds, alpha=0.3)
        plt.xlabel('True mean pixel value')
        plt.ylabel('Predicted mean pixel value')
        plt.title('FMNIST Regression: Mean Brightness Prediction')
        plt.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--')
        plt.show()
        break

# 保存模型
torch.save(model.state_dict(), 'mobilenet_regression.pth')
