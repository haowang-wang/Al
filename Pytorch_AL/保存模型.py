#有教怎么保存模型
from torch import nn
from torch.optim import SGD
from torch.utils.data import Dataset, DataLoader
import time
import matplotlib.pyplot as plt
import torch
from torchsummary import summary

x = [[1,2],[3,4],[5,6],[7,8]]
y = [[3],[7],[11],[15]]
val_x = [[10,11]]

X = torch.tensor(x).float()
Y = torch.tensor(y).float()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
X = X.to(device)
Y = Y.to(device)
val_x = torch.tensor(val_x).float().to(device)

class MyDataset(Dataset):
    def __init__(self,x,y):
        self.x = x.clone().detach() # torch.tensor(x).float()
        # 返回一个与原张量数据相同但不参与梯度计算的新张量，其requires_grad属性为False。
        # 若保存的self.x参与过梯度计算（如来自模型输出或中间变量），detach()
        # 可避免后续对self.x的操作污染计算图，或在反向传播时误计算梯度（如在数据集类中，输入数据通常是固定的原始数据，无需梯度）。
        self.y = y.clone().detach() # torch.tensor(y).float()
    def __len__(self):
        return len(self.x)
    def __getitem__(self, ix):
        # 满足Dataset抽象类的要求，使数据集可被DataLoader高效加载。
        # 根据索引返回对应样本的特征与标签，支持单样本和批量访问。
        # 确保输出数据为张量类型，与模型输入要求一致，避免类型不匹配错误。
        return self.x[ix], self.y[ix]
ds = MyDataset(X, Y)
# 每个元素是一个长度为 2 的元组 (x_sample, y_sample)，其中：
# x_sample：形状为 (input_features,) 的特征张量，代表单个样本的输入数据（如 2 维特征向量）。
# y_sample：形状为 (output_features,) 的标签张量，代表单个样本的目标值（如分类任务的类别索引或回归任务的连续值）。
dl = DataLoader(ds, batch_size=2, shuffle=True)
# 将数据集ds包装为可迭代对象
# 每个批次包含的样本数量为batch_size
# shuffle：在每个 epoch 开始时打乱数据顺序，避免模型学习到数据输入顺序的无关特征，提升泛化能力。
# 每个元素是一个长度为 2 的元组 (x_batch, y_batch)，其中：
# x_batch：形状为 (batch_size, input_features) 的特征批量张量，包含batch_size个样本的输入数据。
# y_batch：形状为 (batch_size, output_features) 或 (batch_size,) 的标签批量张量，包含对应样本的目标值。

model = nn.Sequential(
    nn.Linear(2, 8),
    nn.ReLU(),
    nn.Linear(8, 1)
).to(device)

print(summary(model, (2,)))

loss_func = nn.MSELoss()
opt = SGD(model.parameters(), lr = 0.001)
loss_history = []
start = time.time()
for _ in range(50):
    for ix, iy in dl:
        opt.zero_grad()
        loss_value = loss_func(model(ix),iy)
        loss_value.backward()
        opt.step()
        loss_history.append(loss_value.item())
end = time.time()

print(model(val_x.to(device)))

print(model.state_dict())
# 显示模型权重，
save_path = 'mymodel.pth'
torch.save(model.state_dict(), save_path)


