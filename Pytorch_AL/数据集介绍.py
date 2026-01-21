from torchvision import datasets
import torch
import matplotlib.pyplot as plt
import numpy as np

data_folder = './data/FMNIST'
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)
tr_images = fmnist.data
tr_targets = fmnist.targets
unique_values = tr_targets.unique()
print(f'tr_images & tr_targets:\n\tX - {tr_images.shape}\n\tY - {tr_targets.shape}\n\tY - Unique Values : {unique_values}')
print(f'TASK:\n\t{len(unique_values)} class Classification')
print(f'UNIQUE CLASSES:\n\t{fmnist.classes}')

R, C = len(tr_targets.unique()), 10
# unique() 函数会找出 tr_targets 中所有不重复的值。
fig, ax = plt.subplots(R, C, figsize=(10,10))
# figsize=(10, 10)：指定整个图形的大小，单位是英寸。这里表示图形的宽度和高度都是 10 英寸。
for label_class, plot_row in enumerate(ax):
# fig：代表整个图形对象，你可以对整个图形进行一些设置，比如设置标题、保存图形等。
# ax：是一个二维数组，包含了所有子图的坐标轴对象。通过 ax[i, j] 可以访问第 i 行第 j 列的子图
# enumerate() 是 Python 的内置函数，用于将一个可迭代对象（这里是 ax）组合为一个索引序列，同时返回索引和元素。
# label_class 是当前的索引，从 0 开始；plot_row 是 ax 中的一行子图坐标轴对象。
    label_x_rows = np.where(tr_targets == label_class)[0]
# tr_targets == label_class：
# 这是一个布尔运算，会返回一个和 tr_targets 形状相同的布尔数组，
# 其中每个元素表示该位置的标签是否等于 label_class。
# 例如，如果 tr_targets 是 [0, 1, 1, 2, 0]，label_class = 1，
# 那么 tr_targets == label_class 的结果就是 [False, True, True, False, False]。
# np.where()：这是 numpy 库中的函数，用于找出满足条件的元素的索引。
# np.where(tr_targets == label_class) 会返回一个包含满足条件的元素索引的元组。
# [0] 表示取这个元组中的第一个数组，也就是行索引数组。
# 所以 label_x_rows 存储的是标签等于 label_class 的所有样本的索引。
    for plot_cell in plot_row:
        # 这个循环遍历当前行的每个子图坐标轴对象plot_cell。
        plot_cell.grid(False); plot_cell.axis('off')
# 关闭当前子图的网格线。默认情况下，子图可能会显示网格线，
# 设置为False可以去掉网格线，使图形更简洁。
# 关闭当前子图的坐标轴。这样可以隐藏坐标轴的刻度和标签，只显示图像内容。
        ix = np.random.choice(label_x_rows)
# 这是numpy库中的函数，用于从给定的数组中随机选择一个元素。
# label_x_rows是标签等于label_class的所有样本的索引数组，
# 所以ix是随机选择的一个样本的索引。
        x, y = tr_images[ix], tr_targets[ix]
# tr_images[ix]：从图像数据tr_images中取出索引为ix的图像。
# tr_targets[ix]：从标签数据tr_targets中取出索引为ix的标签。
        plot_cell.imshow(x, cmap='gray')
# 这是 matplotlib 库中用于显示图像的函数。它会在当前子图中显示图像 x。
plt.show()

# MNIST手写数字图像数据集

# CIFAR - 10 / CIFAR - 100
# CIFAR - 10：6 万张彩色图像，分为 10 个类别（如飞机、汽车等），5 万训练，1 万测试。
# CIFAR - 100：6 万张彩色图像，分为 100 个类别，每个类别包含更细粒度的标签，也有超类划分。
# 两者均用于图像分类。

# ImageNet
# 包含约 1400 万张图像，1000 个类别（如 “猫”“狗” 等），广泛用于图像分类、物体检测等任务。

# COCO（MS Coco）
# 包含 32.8 万张日常物体和人类的高质量图像，用于实时物体检测、分割、关键点检测等，是算法性能比较的标准数据集。

# Fashion - MNIST
# 由 Zalando Research 创建，7 万张服装灰度图像（6 万训练，1 万测试），作为 MNIST 的替代品，用于图像分类。

# SVHN
# （街景门牌号）来自谷歌街景图像的门牌号裁剪图像，包含 73,257 张训练图像、26,032 张测试图像及额外训练数据，用于图像识别。

# STL - 10
# 约 6000 + 张图像，10 个类别（飞机、鸟、汽车等），用于图像分类任务。

# CelebA
# 大规模面部属性数据集，超 20 万张名人图像，包含 40 个面部属性（年龄、表情等），用于面部相关的计算机视觉任务。

# PASCAL VOC
# 包含 20 类物体（动物、交通工具等），训练集约 5000 张带注释图像，验证集约 5000 张无注释图像，测试集约 1 万张（注释不公开），用于物体检测、分割等。

# Places365
# 大型场景识别数据集，超 180 万张图像，涵盖 365 个场景类别，用于场景识别任务。