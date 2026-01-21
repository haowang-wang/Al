import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import SGD, Adam
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import numpy as np, cv2
import matplotlib.pyplot as plt
from glob import glob
from imgaug import augmenters as iaa
tfm = iaa.Sequential(iaa.Resize(28))
# 定义图像增强序列，仅包含对图像形状重塑一种操作
class XO(Dataset):
    def __init__(self, folder):
        self.files = glob(folder)
# 获取folder文件夹下所有匹配的文件路径，并将这些路径存储在实例变量self.files中。
    def __len__(self):
        return len(self.files)
    def __getitem__(self, ix):
        f = self.files[ix]
        im = tfm.augment_image(cv2.imread(f)[:,:,0])
        im = im[None]
# 在图像的第0维添加一个维度，其目的是将单张图像转换为适合神经网络输入的批量格式
        cl = f.split('/')[-1].split('@')[0] == 'x'
# f.split('/')[-1]：从文件路径中提取文件名。
# .split('@')[0]：把文件名按 @ 进行分割，然后取第一部分。
# == 'x'：判断分割后的第一部分是否等于x，从而得到一个布尔值，这个布尔值代表该样本的类别。
        return torch.tensor(1 - im/255).to(device).float(), torch.tensor([cl]).float().to(device)

data = XO('images/*')
# 'images/*' 作为参数传入，意味着要加载 images 文件夹下的所有文件作为数据集。
R, C = 7,7
fig, ax = plt.subplots(R, C, figsize=(5,5))
for label_class, plot_row in enumerate(ax):
    for plot_cell in plot_row:
        plot_cell.grid(False); plot_cell.axis('off')
        ix = np.random.choice(1000)
        im, label = data[ix]
        plot_cell.imshow(im[0].cpu(), cmap='gray')
plt.tight_layout()
# 自动调整子图参数，使之填充整个图像区域，避免子图之间的重叠。
plt.show()


from torch.optim import SGD, Adam
def get_model():
    model = nn.Sequential(
        nn.Conv2d(1, 64, kernel_size=3),
        # 单通道输入图像，经历64个卷积核，有64个输出
        nn.MaxPool2d(2),
        # 经历2*2池化
        nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3),
        # 对64个输出进行128个卷积核
        nn.MaxPool2d(2),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(3200, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
        nn.Sigmoid()
    ).to(device)

    loss_fn = nn.BCELoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    return model, loss_fn, optimizer

from torchsummary import summary
model, loss_fn, optimizer = get_model()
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
    max_values, argmaxes = prediction.max(-1)
    is_correct = argmaxes == y
    return is_correct.cpu().numpy().tolist()

@torch.no_grad()
def val_loss(x, y, model, loss_fn):
    prediction = model(x)
    val_loss = loss_fn(prediction, y)
    return val_loss.item()
trn_dl = DataLoader(data, batch_size=32, drop_last=True)
model, loss_fn, optimizer = get_model()

for epoch in range(10):
    for ix, batch in enumerate(iter(trn_dl)):
        x, y = batch
        batch_loss = train_batch(x, y, model, optimizer, loss_fn)
im, c = trn_dl.dataset[2]
plt.imshow(im[0].cpu())
plt.show()
print(list(model.children()))

first_layer = nn.Sequential(*list(model.children())[:1])
# 取出第一层卷积层
intermediate_output = first_layer(im[None])[0].detach()
# 前向传播，得到特征图，避免梯度运算

n = 8
fig, ax = plt.subplots(n, n, figsize=(10,10))
for ix, axis in enumerate(ax.flat):
    axis.set_title('Filter: '+str(ix))
    axis.imshow(intermediate_output[ix].cpu())
plt.tight_layout()
plt.show()

x, y = next(iter(trn_dl))
x2 = x[y==0]
# 使用布尔索引从输入数据 x 中筛选出标签为 0 的样本数据，赋值给 x2。
print(len(x2))
# 15
x2 = x2.view(-1,1,28,28)
first_layer = nn.Sequential(*list(model.children())[:1])
first_layer_output = first_layer(x2).detach()
n = 4
fig, ax = plt.subplots(n, n, figsize=(10,10))
for ix, axis in enumerate(ax.flat):
    if ix < n**2-1:
        axis.imshow(first_layer_output[ix,4,:,:].cpu())
        # 单独调用第四个滤波器
        axis.set_title(str(ix))
plt.tight_layout()
plt.show()

second_layer = nn.Sequential(*list(model.children())[:4])
second_intermediate_output = second_layer(im[None])[0].detach()
print(second_intermediate_output.shape)
# torch.Size([128, 11, 11])
n = 11
fig, ax = plt.subplots(n, n, figsize=(10,10))
for ix, axis in enumerate(ax.flat):
    axis.imshow(second_intermediate_output[ix].cpu())
    axis.set_title(str(ix))
plt.tight_layout()
plt.show()

print(im.shape)
# torch.Size([1, 28, 28])
second_layer = nn.Sequential(*list(model.children())[:4])
second_intermediate_output = second_layer(x2).detach()

print(second_intermediate_output.shape)
# torch.Size([15, 128, 11, 11])
n = 4
fig, ax = plt.subplots(n, n, figsize=(10,10))
for ix, axis in enumerate(ax.flat):
    if ix < n**2-1:
        axis.imshow(second_intermediate_output[ix,34,:,:].cpu())
        # 调用第34个滤波器
        axis.set_title(str(ix))
plt.tight_layout()
plt.show()

print(len(data))
# 2498
custom_dl = DataLoader(data, batch_size=2498, drop_last=True)
x, y = next(iter(custom_dl))
x2 = x[y==0]
print(len(x2))
# 1245
x2 = x2.view(len(x2),1,28,28)
flatten_layer = nn.Sequential(*list(model.children())[:7])
flatten_layer_output = flatten_layer(x2).detach()

print(flatten_layer_output.shape)
# torch.Size([1245, 3200])
plt.figure(figsize=(100,10))
plt.imshow(flatten_layer_output.cpu())
plt.show()
