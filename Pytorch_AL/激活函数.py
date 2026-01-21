#激活函数介绍
import torch
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))
#0-1,可以用于二分类问题，函数呈S型
#优点：平滑，易于求导
#缺点：反向求导涉及除法，计算量大，反向传播时容易出现梯度消失的情况，因此限制深层网络训练

def tanh(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))
# Tanh 是双曲函数的一种，其是 Sigmoid 激活函数的改进，是以零为中心的对称函数，其取值范围为([-1, 1])
# tanh 函数优点：tanh 函数是 sigmoid 函数的改进，收敛速度快，不易出现 loss 值晃动。
# tanh 函数缺点：无法解决梯度弥散的问题，函数的计算量同样是指数级的，计算相对复杂。

def relu(x):
    return np.where(x>0, x, 0)
# 是 sigmoid 和 tanh 激活函数的完美替代激活函数，是深度学习领域最重要的突破技术之一。
# 当输入值大于等于 0 时，ReLU 函数按原样输出；如果输入小于 0，则 ReLU 函数值为 0。
# 因为 ReLU 函数大于等于 0 的线性分量具有固定导数，而另一个线性分量导数为 0，因此使用 ReLU 函数训练模型更快。
# ReLU 函数优点：不存在梯度消失问题，计算成本很低，收敛速度比 sigmoid 和 tanh 函数快得多。
# ReLU 函数缺点：当梯度值过大时，其权重更新后为负数，在 ReLU 函数中导数恒为零，导致后面的梯度不再更新，也被称为 dying ReLU 问题。

def linear(x):
    return x

def softmax(x):
    return np.exp(x) / np.sum(np.exp(x))
# softmax 在神经网络输出最终结果前使用，用于确定输入在给定场景中属于n个可能输出类别之一的概率。
# softmax 函数一般作为神经网络的最后一层，将上一层输入值转化为概率。
# 如标签为([apple, banana, lemon, pear])，网络最后一层值([1.0, 2.0, 3.0, 4.0])经
# softmax 后输出为([0.0320586, 0.08714432, 0.23688282, 0.64391426])。

def mse(p, y):
    return np.mean(np.square(p - y))
# 给定房屋特征，预测房价（连续值）。
# mse：均方误差，常用于回归问题，衡量预测值与真实值的平方差的平均值。

def mae(p, y):
    return np.mean(np.abs(p - y))
# 平均绝对误差，计算预测值与真实值的绝对差的平均值。

def categorical_cross_entropy(p, y):
    return -np.sum((y*np.log2(p) + (1-y)*np.log2(1-p)))
# 交叉熵是对两种不同分布（实际分布和预测分布）之间差异的度量，广泛用于离散值输出数据。
# 当预测值远离实际值时，分类交叉熵损失值较高；当与实际值接近时，损失值较低。
# 输入一张猫的图片，模型输出属于猫的概率为(0.8)，狗的概率为(0.2)，

# nn.CrossEntropyLoss()
# 是 PyTorch 中用于多分类任务的常用损失函数。它结合了 nn.LogSoftmax() 和 nn