# 通过对原始图像进行平移、旋转、缩放等变换生成新样本，
# 且样本标签保持不变，以此扩充数据集，使样本涵盖更多数据特征与变化情况。
# 在训练神经网络时，相同图像因不同批次平移量不同而作为不同图像参与训练，
# 同时现实中还存在多种图像变换情形，
# 而图像增强有助于提升模型对各类图像变化的适应性，进而提高模型预测的准确性。
#
# 如果不考虑:
# 图像旋转
# 图像缩放
# 图片翻转
# 图像剪切
# 图像中存在噪点
# 图像亮度较低 / 高
# 训练出的神经网络并不会得到准确的预测结果。
# 图像增强根据给定图像创建更多图像，通过旋转、平移、缩放、添加噪声和亮度等修改原始图像，
# 此外，可以使用不同的参数指定图像的变化程度
# 常用的数据增强技术如下：
# 仿射变换:包括平移、旋转、缩放和剪切图像。
# 亮度修改
# 添加噪音
import imgaug
import imgaug.augmenters as iaa
print(imgaug.__version__)
# 0.4.0

from torchvision import datasets
import torch
data_folder = './data/FMNIST'
fmnist = datasets.FashionMNIST(data_folder, download=True, train=True)

tr_images = fmnist.data
tr_targets = fmnist.targets

import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def to_numpy(tensor):
    return tensor.cpu().detach().numpy()

# aug是imgaug库创建的增强器对象
# augment_image方法会对输入的图像（开展增强操作，像旋转、缩放、添加噪声等操作都可能包含在内。
plt.imshow(tr_images[0], cmap='gray')
# 它接收一个 NumPy 数组形式的图像数据，并且将其显示在图形窗口里
# 该函数的作用是将指定的图像数据加载到 matplotlib 的图形对象中，但此时图像并不会立即显示在屏幕上，只是完成了图像数据的准备和布局。
plt.title('Original image')
plt.show()
# 这个函数的作用是将之前使用 plt.imshow 等函数准备好的所有图形对象显示在屏幕上。它会打开一个图形窗口，并将之前绘制的所有图像、图表等内容呈现出来。

aug = iaa.Affine(scale=2)
# Affine 类用于执行仿射变换，包括缩放、旋转、平移等操作。这里通过 scale=2 指定将图像在水平和垂直方向上均缩放 2 倍。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])))
plt.title('Scaled image')
plt.show()

aug = iaa.Affine(translate_px=10)
# x,y轴均平移10格
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Translated image by 10 pixels (right and bottom)')
plt.show()

aug = iaa.Affine(translate_px={'x':10,'y':2})
# x轴平移10格，y轴平移2格
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Translation of 10 pixels \nacross columns and 2 pixels over rows')
plt.show()

plt.figure(figsize=(20,20))
plt.subplot(151)
plt.imshow(tr_images[0], cmap='gray')
plt.title('Original image')

plt.subplot(152)
aug = iaa.Affine(scale=2)
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Scaled image')

plt.subplot(153)
aug = iaa.Affine(translate_px={'x':10,'y':2})
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Translation of 10 pixels across \ncolumns and 2 pixels over rows')

plt.subplot(154)
aug = iaa.Affine(rotate=30)
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image \nby 30 degrees')

plt.subplot(155)
aug = iaa.Affine(shear=30)
# shear 的值为 30，表示在水平和垂直方向上的剪切角度为 30 度
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Shear of image \nby 30 degrees')
plt.show()

plt.figure(figsize=(20,20))
plt.subplot(151)
plt.imshow(tr_images[0], cmap='gray')
plt.title('Original image')

plt.subplot(152)
aug = iaa.Affine(scale=2, fit_output=True)
# 由于图像变换导致图片无法在画框中完整显示，fit_output会改变图片大小
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Scaled image')

plt.subplot(153)
aug = iaa.Affine(translate_px={'x':10,'y':2}, fit_output=True)
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Translation of 10 pixels across \ncolumns and 2 pixels over rows')

plt.subplot(154)
aug = iaa.Affine(rotate=30, fit_output=True)
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image \nby 30 degrees')

plt.subplot(155)
aug = iaa.Affine(shear=30, fit_output=True)
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Shear of image \nby 30 degrees')
plt.show()

aug = iaa.Affine(rotate=30, fit_output=True, cval=255)
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image by 30 degrees')
plt.show()

plt.figure(figsize=(20,20))
plt.subplot(151)
aug = iaa.Affine(rotate=30, fit_output=True, cval=0, mode='constant')
# 'edge'：用输入图像的边缘值填充。
# 'symmetric'：用沿输入图像边缘的反射值填充。
# 'reflect'：用反射向量填充。
# 'wrap'：用沿轴的向量填充。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image by \n30 degrees with constant mode')

plt.subplot(152)
aug = iaa.Affine(rotate=30, fit_output=True, cval=0, mode='edge')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image by 30 degrees \n with edge mode')

plt.subplot(153)
aug = iaa.Affine(rotate=30, fit_output=True, cval=0, mode='symmetric')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image by \n30 degrees with symmetric mode')

plt.subplot(154)
aug = iaa.Affine(rotate=30, fit_output=True, cval=0, mode='reflect')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image by 30 degrees \n with reflect mode')

plt.subplot(155)
aug = iaa.Affine(rotate=30, fit_output=True, cval=0, mode='wrap')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.title('Rotation of image by \n30 degrees with wrap mode')
plt.show()

plt.figure(figsize=(20,20))
plt.subplot(141)
aug = iaa.Affine(rotate=(-45,45), fit_output=True, cval=0, mode='constant')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')

plt.subplot(142)
aug = iaa.Affine(rotate=(-45,45), fit_output=True, cval=0, mode='constant')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')

plt.subplot(143)
aug = iaa.Affine(rotate=(-45,45), fit_output=True, cval=0, mode='constant')
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')

plt.subplot(144)
aug = iaa.Affine(rotate=(-45,45), fit_output=True, cval=0, mode='constant')
# 意味着在对图像进行增强时，每次会随机从 -45 度到 45 度这个范围内选择一个角度对图像进行旋转。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray')
plt.show()

aug = iaa.Multiply(0.5)
# 对图像的像素值进行乘法操作，从而改变图像的亮度。
# iaa.Multiply 类用于对图像的每个像素值乘以一个给定的因子，以此来调整图像的亮度。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray',vmin = 0, vmax = 255)
plt.title('Pixels multiplied by 0.5')
plt.show()

aug = iaa.LinearContrast(0.5)
# iaa.LinearContrast 用于调整图像的对比度。对比度反映了图像中亮部和暗部之间的差异程度
# 传入的参数 0.5 是对比度调整因子。当该因子小于 1 时，图像的对比度会降低，
# 即亮部和暗部之间的差异变小，图像整体会变得更 “平淡”；当因子大于 1 时，对比度会增加，亮部更亮，暗部更暗。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray',vmin = 0, vmax = 255)
plt.title('Pixel contrast by 0.5')
plt.show()

aug = iaa.GaussianBlur(sigma=1)
# iaa.GaussianBlur 用于对图像进行高斯模糊处理。
# 高斯模糊是一种常用的图像平滑技术，
# 它通过对图像中的每个像素及其周围像素进行加权平均来减少图像中的噪声和细节，使图像变得模糊。
# sigma 参数控制了高斯核的标准差，它决定了模糊的程度。
# sigma 值越大，模糊效果越明显；sigma 值越小，模糊效果越轻微。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray',vmin = 0, vmax = 255)
plt.title('Gaussian blurring of image\n with a sigma of 1')
plt.show()

aug = iaa.Dropout(p=0.2)
# iaa.Dropout 用于在图像中随机丢弃一定比例的像素，将这些像素的值设置为 0（在灰度图像中表示黑色）。
# 这种操作可以模拟图像中的噪声或损坏，增加模型对缺失信息的鲁棒性。
# p 参数表示像素被丢弃的概率。这里 p = 0.2 意味着图像中大约 20% 的像素会被随机设置为黑色。
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray',vmin = 0, vmax = 255)
plt.title('Random 20% pixel dropout')
plt.show()

aug = iaa.SaltAndPepper(0.2)
# iaa.SaltAndPepper 用于在图像中随机添加椒盐噪声。
# 椒盐噪声表现为图像中随机出现的白色（盐噪声）和黑色（胡椒噪声）像素点，
# 模拟图像在传输或采集过程中受到的干扰。
# 传入的参数 0.2 表示图像中大约 20% 的像素会被随机替换为白色或黑色像素
plt.imshow(aug.augment_image(to_numpy(tr_images[0])), cmap='gray',vmin = 0, vmax = 255)
plt.title('Random 20% salt and pepper noise')
plt.show()

seq = iaa.Sequential([
        iaa.Dropout(p=0.2,),
        iaa.Affine(rotate=(-30,30))], random_order= True)
# iaa.Sequential 是 imgaug 库中的一个类，用于创建一个增强器序列。
# 它接受一个列表作为参数，列表中的每个元素都是一个图像增强器。
# 这个参数指定了增强操作的应用顺序。
# 当 random_order=True 时，每次对图像进行增强时，增强器列表中的增强操作会以随机顺序应用到图像上。
# 也就是说，有时可能先进行像素丢弃操作，再进行旋转操作；而有时可能先进行旋转操作，再进行像素丢弃操作。
plt.imshow(seq.augment_image(to_numpy(tr_images[0])), cmap='gray',vmin = 0, vmax = 255)
plt.title('Image augmented using a \nrandom orderof the two augmentations')
plt.show()
