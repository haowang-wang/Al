import torch
import numpy as np
import time


#初始化张量
test = torch.empty(2,2)
a = torch.zeros((3, 4))
x = torch.tensor([[1,2]])
b = torch.ones((3, 4))
c = torch.randint(low=0, high=10, size=(3,4))
d = torch.rand(3, 4)
e = torch.randn((3,4))
x = np.array([[10,20,30],[2,3,4]])
y = torch.tensor(x)
x = torch.arange(6)
# 生成x-y的一维张量
# x.shape
# y.shape
# x.dtype

# x * 10
y = x.add(10)
y = y.view(4,1)
# 不管你是几维的张量，比如有8个元素，.view(4,2)就会把它们按顺序变为4行2列的张量
# 建议每次用前先y = x.contiguous().view(2, 3)
# 因为进行一些函数处理后，表面张量维度改了，但内存没变，这就是不连续
x = torch.arange(25).reshape(5,5)
x = torch.randn(10,1,10)
# 生成服从标准正态分布（均值 0，方差 1）的随机张量。注意是标准，跟普通不一样
# 参数：size 为张量形状（如 (10,1,10) 表示 10×1×10 的三维张量）。
z1 = torch.squeeze(x, 1)
# 移除维度大小为1的维度
z2 = x.squeeze(1)
# 等价
assert torch.all(z1 == z2)
# 断言逻辑：assert 语句会判断 torch.all(...) 的结果。
# 若为 True，代码继续执行；若为 False，则抛出 AssertionError 异常，并终止程序（调试时用于快速定位问题）。
z1 = x.unsqueeze(0)
# 现有（2，3）
# x.unsqueeze(0)等价于x[None]：(1, 2, 3)
# x.unsqueeze(1)等价于x[:, None]：(2, 1, 3)
# x.unsqueeze(2)等价于x[:, :, None]：(2, 3, 1)
z2, z3, z4 = x[None], x[:,None], x[:,:,None]
torch.matmul(x, y)
# x@y
# 当 x 和 y 是 ≥3D 的张量时，matmul 和 @ 会将前 n-2 个维度视为批次维度，对最后两个维度执行矩阵乘法
z = torch.cat([x,x], dim=1) # np.concatenate()
np.concatenate([x, x], axis=1)
# 在列方向上进行拼接
x.max(dim=0)
# 沿指定维度dim=0（行方向）计算每列的最大值，并返回最大值和对应的索引。
# tensor([[ 0,  1,  2,  3,  4],
#         [ 5,  6,  7,  8,  9],
#         [10, 11, 12, 13, 14],
#         [15, 16, 17, 18, 19],
#         [20, 21, 22, 23, 24]])
# (tensor([20, 21, 22, 23, 24]), tensor([4, 4, 4, 4, 4]))
m, argm = x.max(dim=1)
z = x.permute(1,0)
# 2 维张量 x 的维度是(行, 列)，即dim=0和dim=1。
# permute(1, 0)表示将原dim=1（列）作为新的dim=0，原dim=0（行）作为新的dim=1，即转置
dir(torch.Tensor)
# 列出torch.Tensor类的所有可用方法和属性，帮助初学者探索功能。
help(torch.Tensor.view)
# 获取view()方法的详细文档，包括功能、参数、示例。

x = torch.tensor([[2., -1.], [1., 1.]], requires_grad=True)
# 同时开启梯度追踪（requires_grad=True）
# requires_grad：当设为True时，PyTorch 会记录该张量的所有操作，以便后续反向传播计算梯度。
# 张量的属性：此时x的grad属性初始化为None，因为尚未计算梯度。
out = x.pow(2).sum()
# x.pow(2)对每个元素求平方,sum()对所有元素求和，得到标量
out.backward()
# 从标量out开始，反向传播计算所有requires_grad=True的张量的梯度。
# 计算完成后，梯度会存入x.grad

# Pytorch的所有函数是专门为GPU定制的，运行很快，而且就算跑CPU也比numpy快
device = 'cuda' if torch.cuda.is_available() else 'cpu'
assert device == 'cuda', "This exercise is on a GPU machine"
x, y = x.to(device), y.to(device)
start = time.time()
end = time.time()
