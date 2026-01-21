import numpy as np
import cv2

random_transform_args = {
    'rotation_range': 10,
    'zoom_range': 0.05,
    'shift_range': 0.05,
    'random_flip': 0.4,
}

# 组合两个方法构造训练对 (扭曲图, 原图)
def get_training_data(images, batch_size):
    # 随机采样 batch_size 张图片
    indices = np.random.randint(len(images), size=batch_size)
    for i, index in enumerate(indices):
        image = images[index]
        image = random_transform(image, **random_transform_args)
        warped_img, target_img = random_warp(image)

        # 在处理 batch 的 for 循环里，第一次循环时根据第一张图片的 shape 和 dtype，
        # 分配好批量存储的 numpy 数组，以便后续高效地存放这一批增强后的图片。
        if i == 0:
            warped_images = np.empty((batch_size,) + warped_img.shape, warped_img.dtype)
            target_images = np.empty((batch_size,) + target_img.shape, warped_img.dtype)

        warped_images[i] = warped_img
        target_images[i] = target_img

    return warped_images, target_images

# 仿射变换：旋转、缩放、平移、翻转
def random_transform(image, rotation_range, zoom_range, shift_range, random_flip):
    h, w = image.shape[0:2]
    rotation = np.random.uniform(-rotation_range, rotation_range)
    scale = np.random.uniform(1 - zoom_range, 1 + zoom_range)
    tx = np.random.uniform(-shift_range, shift_range) * w
    ty = np.random.uniform(-shift_range, shift_range) * h
    mat = cv2.getRotationMatrix2D((w // 2, h // 2), rotation, scale)
    mat[:, 2] += (tx, ty)
    result = cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
    if np.random.random() < random_flip:
        result = result[:, ::-1]
    return result

# 网格扭曲：局部细节扰动
# 这是 Deepfakes 的核心增强方法，通过扭曲像素网格点模拟面部肌肉形变。
def random_warp(image):
    assert image.shape == (256, 256, 3)
    # 生成 5 个等间隔的点，从 48 到 208（128±80），作为网格控制点的初始坐标。
    # 例如：[48, 88, 128, 168, 208]
    range_ = np.linspace(128 - 80, 128 + 80, 5)
    # 横纵方向的基准线
    mapx = np.broadcast_to(range_, (5, 5))
    # mapx 是一个 5x5 的矩阵，每一行都是 range_，代表横坐标 (x)。
    # mapy 是 mapx 的转置，每一列是 range_，代表纵坐标 (y)。
    # 这样就得到一个 5x5 的网格，点的坐标是 (mapx[i,j], mapy[i,j])。
    # 横坐标
    mapy = mapx.T
    # 纵坐标

    mapx = mapx + np.random.normal(size=(5, 5), scale=5)
    mapy = mapy + np.random.normal(size=(5, 5), scale=5)
    #  生成一个5x5的矩阵，里面每个元素是均值0、标准差5的高斯分布随机数。

    interp_mapx = cv2.resize(mapx, (80, 80))[8:72, 8:72].astype('float32')
    interp_mapy = cv2.resize(mapy, (80, 80))[8:72, 8:72].astype('float32')
    # 插值放大到 80x80，这样每个小像素点都能有自己的坐标映射。
    # [8:72, 8:72] 是裁剪出中间 64x64 区域，去掉边界，防止边界失真。
    warped_image = cv2.remap(image, interp_mapx, interp_mapy, cv2.INTER_LINEAR)
    # 点的坐标是 (mapx[i,j], mapy[i,j])=(3,4);(i,j)=(6,3)
    # 就是把6行三列的搬到3行四列
    src_points = np.stack([mapx.ravel(), mapy.ravel()], axis=-1)
    # mapx =
    # [[ 50,  90, 130, 170, 210],
    #  [ 49,  91, 129, 169, 209],
    #  [ 47,  92, 128, 172, 207],
    #  [ 48,  89, 127, 171, 208],
    #  [ 52,  88, 132, 168, 211]]
    #
    # mapy =
    # [[ 47,  46,  45,  50,  44],
    #  [ 90,  89,  91,  87,  92],
    #  [129, 128, 132, 127, 131],
    #  [170, 172, 168, 169, 171],
    #  [207, 211, 209, 210, 208]]
    # mapx.ravel() 变成长度25的1D数组
    # mapy.ravel() 变成长度25的1D数组
    # src_points =
    # [[ 50,  47],
    #  [ 90,  46],
    #  [130,  45],
    #  ...
    #  [211, 208]]
    dst_points = np.mgrid[0:65:16, 0:65:16].T.reshape(-1, 2)
    # np.mgrid[0:65:16, 0:65:16] 生成一个5x5的规则网格，x和y都从0到64（步长16），即[0, 16, 32, 48, 64]。
    # 组合后reshape成(25, 2)的二维数组：
    # dst_points =
    # [[ 0,  0],
    #  [ 0, 16],
    #  [ 0, 32],
    #  [ 0, 48],
    #  [ 0, 64],
    #  [16,  0],
    #  [16, 16],
    #  ...
    #  [64, 64]]
    mat = umeyama(src_points, dst_points, True)[0:2]
    # umeyama 计算的是将src_points（扭曲后的网格点）变换到dst_points（规则网格点）的仿射变换矩阵。
    # [0:2] 取前两行（2x3仿射矩阵）。
    target_image = cv2.warpAffine(image, mat, (64, 64))
    # 输出的新图像就是目标对齐后的标准人脸
    return warped_image, target_image
# 扭曲是噪声带来的，mapx，mapy只是对脸进行拉伸、旋转、平移、缩放，但脸是对齐的，不至于扭曲
# 训练模型将扭曲脸恢复成对齐脸
# 每次扭曲的图是随机的，但还原的目标是固定的

# 返回一个 (dim+1, dim+1) 的仿射/相似变换矩阵T，使得 dst ≈ T(src)
def umeyama(src, dst, estimate_scale):
    num = src.shape[0]
    dim = src.shape[1]

    # Compute mean of src and dst.
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)

    # Subtract mean from src and dst.
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    A = np.dot(dst_demean.T, src_demean) / num

    d = np.ones((dim,), dtype=np.double)
    if np.linalg.det(A) < 0:
        d[dim - 1] = -1

    T = np.eye(dim + 1, dtype=np.double)

    U, S, V = np.linalg.svd(A)

    rank = np.linalg.matrix_rank(A)
    if rank == 0:
        return np.nan * T
    elif rank == dim - 1:
        if np.linalg.det(U) * np.linalg.det(V) > 0:
            T[:dim, :dim] = np.dot(U, V)
        else:
            s = d[dim - 1]
            d[dim - 1] = -1
            T[:dim, :dim] = np.dot(U, np.dot(np.diag(d), V))
            d[dim - 1] = s
    else:
        T[:dim, :dim] = np.dot(U, np.dot(np.diag(d), V.T))

    if estimate_scale:
        scale = 1.0 / src_demean.var(axis=0).sum() * np.dot(S, d)
    else:
        scale = 1.0

    T[:dim, dim] = dst_mean - scale * np.dot(T[:dim, :dim], src_mean.T)
    T[:dim, :dim] *= scale

    return T
from random_warp import get_training_data
import cv2
from glob import glob
import numpy as np
from torch.utils.data import DataLoader, Dataset
import random
import torch
import os
from torch import nn
from torch import optim
from matplotlib import pyplot as plt
device = 'cuda' if torch.cuda.is_available() else 'cpu'
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
# 用 OpenCV Haar 级联检测器裁剪人脸
def crop_face(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    # face_cascade.detectMultiScale 是 OpenCV 中基于 Haar 特征的级联分类器（Cascade Classifier）的人脸检测方法。
    #  DNN
    # DNN模块可以加载主流的深度学习检测模型（如Caffe、TensorFlow、ONNX格式）。
    # 常用的是SSD（MobileNet-SSD）或ResNet为backbone的模型。
    # 优点：通用、速度快，易于调用。
    #  MTCNN
    # MTCNN分为P-Net（候选框生成）、R-Net（筛选）、O-Net（精修+关键点）。
    # 级联结构，能同时检测人脸和5点关键点（眼、鼻、嘴）。
    # 特点：精度高，能检测小人脸，速度较快。
    # RetinaFace
    # RetinaFace是单阶段anchor-based检测器，骨干可选ResNet/MobileNet。
    # 支持多尺度、人脸关键点检测、姿态估计。
    # 精度极高，能检测极小人脸。
    # 一般使用Pytorch、ONNX或MNN等实现。

    # DNN适合快速粗略检测；MTCNN适合常规检测和关键点应用；RetinaFace适合高精度高鲁棒性场景。
    # 推荐用于实际项目时，优先选择RetinaFace（尤其是insightface的实现）。
    if(len(faces)>0):
        for (x,y,w,h) in faces:
            img2 = img[y:(y+h),x:(x+w),:] # 裁剪出第一个检测到的人脸区域
        img2 = cv2.resize(img2,(256,256))
        return img2, True
    else:
        return img, False
if not os.path.exists('cropped_faces_personA'):
    os.mkdir('cropped_faces_personA')
if not os.path.exists('cropped_faces_personB'):
    os.mkdir('cropped_faces_personB')
def crop_images(folder):#读图，裁剪，保存
    images = glob(folder+'/*.jpg')
    for i in range(len(images)):
        img = cv2.imread(images[i], 1)
        img2, face_detected = crop_face(img)
        if(face_detected==False):
            continue
        else:
            cv2.imwrite('cropped_faces_'+folder+'/'+str(i)+'.jpg',img2)#cv2.cvtColor(img2, cv2.COLOR_RGB2BGR))
crop_images('personA')
crop_images('personB')
class ImageDataset(Dataset):
    def __init__(self, items_A, items_B):
        # # 读取A、B两个人的所有图片，转为RGB，归一化到0~1
        self.items_A = np.concatenate([cv2.cvtColor(cv2.imread(f,1), cv2.COLOR_BGR2RGB)[None] for f in items_A])/255.
        # np.concatenate拼接多个数组的函数
        self.items_B = np.concatenate([cv2.cvtColor(cv2.imread(f,1), cv2.COLOR_BGR2RGB)[None] for f in items_B])/255.
        # 颜色分布归一化：把A组的均值调整到和B组一致
        self.items_A += self.items_B.mean(axis=(0, 1, 2)) - self.items_A.mean(axis=(0, 1, 2))

    def __len__(self):
        return min(len(self.items_A), len(self.items_B))

    # 随机采样 A/B 的图像
    def __getitem__(self, ix):
        # 每次随机返回一对（A, B）图片，而不是按顺序。这样每个 batch 都是随机组合的，有助于数据多样性。
        a, b = random.choice(self.items_A), random.choice(self.items_B)
        return a, b

    # 每个 batch 进行图像增强，生成训练对
    def collate_fn(self, batch):
        imsA, imsB = list(zip(*batch))
        imsA, targetA = get_training_data(imsA, len(imsA))
        imsB, targetB = get_training_data(imsB, len(imsB))
        imsA, imsB, targetA, targetB = [torch.Tensor(i).permute(0,3,1,2).to(device) for i in [imsA, imsB, targetA, targetB]]
        return imsA, imsB, targetA, targetB

a = ImageDataset(glob('cropped_faces_personA/*.jpg'), glob('cropped_faces_personB/*.jpg'))
#注意：返回的A,B是独立的，但这里是拼在一起的
x = DataLoader(a, batch_size=32, collate_fn=a.collate_fn)
idx = 1
imgs = next(iter(x))[0]
#取出第一批
for i in imgs:
    plt.subplot(2,4,idx)
    plt.imshow(i.permute(1,2,0).detach().cpu())
    idx += 1
    if idx > 8:
        break
plt.show()

# 下采样卷积块
def _ConvLayer(input_features, output_features):
    return nn.Sequential(
        nn.Conv2d(input_features, output_features, kernel_size=5, stride=2, padding=2),
        nn.LeakyReLU(0.1, inplace=True)
    )

# 上采样块
def _UpScale(input_features, output_features):
    return nn.Sequential(
        nn.ConvTranspose2d(input_features, output_features, kernel_size=2, stride=2, padding=0),
        nn.LeakyReLU(0.1, inplace=True)
    )

# 用于形状变换
class Reshape(nn.Module):
    def forward(self, input):
        output = input.view(-1, 1024, 4, 4) # channel * 4 * 4
        return output


class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        # 提取通用脸部特征
        self.encoder = nn.Sequential(
            _ConvLayer(3, 128),
            _ConvLayer(128, 256),
            _ConvLayer(256, 512),
            _ConvLayer(512, 1024),
            # 瓶颈层
            nn.Flatten(),
            nn.Linear(1024 * 4 * 4, 1024),
            nn.Linear(1024, 1024 * 4 * 4),
            Reshape(),
            #上采样
            _UpScale(1024, 512),
        )

        self.decoder_A = nn.Sequential(
            _UpScale(512, 256),
            _UpScale(256, 128),
            _UpScale(128, 64),
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

        self.decoder_B = nn.Sequential(
            _UpScale(512, 256),
            _UpScale(256, 128),
            _UpScale(128, 64),
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    # 编码器被训练成能够把不同人的脸（无论A还是B）都“压缩”成同一种风格、同一个“空间”的特征向量。
    # 这个特征向量只保留了“通用人脸信息”，比如脸型、表情、姿态等，但尽量去除了A/B的独特风格。
    # 把A的图片输入编码器，得到特征向量z。
    # 用decoder_A还原，得到的就是A的脸（自编码重建）。
    # 用decoder_B还原，神奇的就出现了：你会得到一个“拥有A的表情、姿态，但外观像B”的人脸。
    # 解码器学会了还原成它专门学习还原的人
    def forward(self, x, select='A'):
        if select == 'A':
            out = self.encoder(x)
            out = self.decoder_A(out)
        else:
            out = self.encoder(x)
            out = self.decoder_B(out)
        return out


def train_batch(model, data, criterion, optimizers):
    optA, optB = optimizers
    optA.zero_grad()
    optB.zero_grad()
    imgA, imgB, targetA, targetB = data
    _imgA, _imgB = model(imgA, 'A'), model(imgB, 'B')
    # 如果你只用“标准、规整”的人脸训练，模型很容易只记住这些特定的姿态、光照、表情，泛化能力差。
    # 扭曲（比如仿射变换、平移、旋转、缩放、随机裁剪、颜色扰动等）
    # 能让模型看到更多变化，比如不同角度、不同表情、不同光线。
    # 这样模型学会的是“所有情况下”的脸部核心特征，而不是死记某一张脸。
    # 这就是**数据增强（Data Augmentation）**的本质。
    lossA = criterion(_imgA, targetA)
    lossB = criterion(_imgB, targetB)

    lossA.backward()
    lossB.backward()

    optA.step()
    optB.step()

    return lossA.item(), lossB.item()


model = Autoencoder().to(device)

dataset = ImageDataset(glob('cropped_faces_personA/*.jpg'), glob('cropped_faces_personB/*.jpg'))
dataloader = DataLoader(dataset, 32, collate_fn=dataset.collate_fn)

optimizers = optim.Adam([{'params': model.encoder.parameters()},
                         {'params': model.decoder_A.parameters()}],
                        lr=5e-5, betas=(0.5, 0.999)), \
    optim.Adam([{'params': model.encoder.parameters()},
                {'params': model.decoder_B.parameters()}],
               lr=5e-5, betas=(0.5, 0.999))

criterion = nn.L1Loss()
n_epochs = 50000
train_loss_A = []
train_loss_B = []
if not os.path.exists('checkpoint'):
    os.mkdir('checkpoint')
for ex in range(n_epochs):
    N = len(dataloader)
    trn_loss_A = []
    trn_loss_B = []
    for bx,data in enumerate(dataloader):
        lossA, lossB = train_batch(model, data, criterion, optimizers)
        pos = (ex + (bx+1)/N)
        trn_loss_A.append(lossA)
        trn_loss_B.append(lossB)
    train_loss_A.append(np.average(trn_loss_A))
    train_loss_B.append(np.average(trn_loss_B))

    if (ex+1)%1000 == 0:
        state = {
                'state': model.state_dict(),
                'epoch': ex
            }
        torch.save(state, './checkpoint/autoencoder.pth')

    if (ex+1)%1000 == 0:
        bs = 5
        a,b,A,B = data
        _a = model(a[:bs], 'A')
        _b = model(a[:bs], 'B')
        x = torch.cat([A[:bs],_a,_b])
        idx = 1
        for im in x:
            plt.subplot(3, 5, idx)
            plt.imshow(im.permute(1,2,0).detach().cpu())
            idx += 1
        plt.show()
        _a = model(b[:bs], 'A')
        _b = model(b[:bs], 'B')
        x = torch.cat([B[:bs],_a,_b])
        idx = 1
        for im in x:
            plt.subplot(3, 5, idx)
            plt.imshow(im.permute(1,2,0).detach().cpu())
            idx += 1
        plt.show()
epochs = np.arange(n_epochs)+1
plt.plot(epochs, train_loss_A, 'bo', label='Training loss A')
plt.plot(epochs, train_loss_B, 'r-', label='Training loss B')
plt.title('Training and Test loss over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()
