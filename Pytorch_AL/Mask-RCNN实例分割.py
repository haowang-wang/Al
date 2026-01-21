import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from glob import glob

from engine import train_one_epoch, evaluate
import utils
import transforms as T
import torch
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import cv2
import numpy as np
from matplotlib import pyplot as plt
import random
from PIL import Image
from torch.utils.data import DataLoader, Dataset
all_images = glob('images/training/*.jpg')
all_annots = glob('annotations_instance/training/*.png')
f = 'ADE_train_00014184'


def find(item, original_list):
    results = []
    for o_i in original_list:
        if item in o_i:
            results.append(o_i)
    if len(results) == 1:
        print(results)
        return results[0]
    else:
        return results

im = cv2.imread(find(f, all_images), 1)
an = cv2.imread(find(f, all_annots), 1).transpose(2,0,1)
r,g,b = an
# B:某个像素的R值代表它是属于第N个类别
# G:G值代表它是它类别里第X个个体
# R:不涉及
nzs = np.nonzero(b==4) #用于返回数组中非零元素（或为 True 元素）的索引
instances = np.unique(g[nzs])
masks = np.zeros((len(instances), *r.shape))#这个是掩码：[实例数, 高, 宽]
for ix,_id in enumerate(instances):
    masks[ix] = g ==_id#每张掩码除了真掩码为黑，也就是那个实例为黑，其余全为白；其实就是把每个个体分出来

length = len(masks)+1
plt.subplot(1, length, 1)
plt.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
ix = 2
for m in masks:
    plt.subplot(1, length, ix)
    plt.imshow(m, cmap='gray')
    ix += 1
plt.show()

annots = []
for ann in all_annots:
    _ann = cv2.imread(ann, 1).transpose(2,0,1)
    r,g,b = _ann
    if 4 not in np.unique(b):
        continue
    annots.append(ann)
def stems(split):
    items_new = [item.split('/')[-1] for item in split]
    items = [item.split('.')[0] for item in items_new]
    return items

from sklearn.model_selection import train_test_split
_annots = stems(annots)
# 到此为止，实现了类别4的所有文件名提取
trn_items, val_items = train_test_split(_annots, random_state=2)
#  random_state=2叫随机数种子，确保每次划分的数据集一样
def get_transform(train):
    image_transforms = []
    image_transforms.append(T.PILToTensor())#将 PIL 图像（或 NumPy 数组）转换为 PyTorch 张量
    return T.Compose(image_transforms)
# 这里T.Compose是图像变换操作序列，
class MasksDataset(Dataset):
    def __init__(self, items, transforms, N):
        self.items = items
        self.transforms = transforms
        self.N = N
    def get_mask(self, path):
        an = cv2.imread(path, 1).transpose(2,0,1)
        r,g,b = an
        nzs = np.nonzero(b==4)
        instances = np.unique(g[nzs])
        masks = np.zeros((len(instances), *r.shape))
        for ix,_id in enumerate(instances):
            masks[ix] = g == _id
        return masks
    def __getitem__(self, ix):
        _id = self.items[ix]
        img_path = f'images/training/{_id}.jpg'
        mask_path = f'annotations_instance/training/{_id}.png'
        masks = self.get_mask(mask_path)
        obj_ids = np.arange(1, len(masks)+1)
        img = Image.open(img_path).convert("RGB")
        #跟cv2.imread一样的，convert("RGB")：强制转换为RGB
        num_objs = len(obj_ids)
        boxes = []
        for i in range(num_objs):
            obj_pixels = np.where(masks[i])# 找出掩码中非零像素的坐标
            xmin = np.min(obj_pixels[1])# 最小 x 坐标（列）
            xmax = np.max(obj_pixels[1])# 最大 x 坐标
            ymin = np.min(obj_pixels[0])# 最小 y 坐标（行）
            ymax = np.max(obj_pixels[0])# 最大 y 坐标
            # 确保边界框尺寸不小于 10x10 像素（避免过小的框）
            if (((xmax-xmin)<=10) | (ymax-ymin)<=10):
                xmax = xmin+10
                ymax = ymin+10
            boxes.append([xmin, ymin, xmax, ymax])
        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.ones((num_objs,), dtype=torch.int64)
        masks = torch.as_tensor(masks, dtype=torch.uint8)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd = torch.zeros((num_objs,), dtype=torch.int64)
        image_id = torch.tensor([ix])
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd
#target叫字典，这里在制作标签
#这里是轮询读每张照片和其对应的掩码图，计算其实例数量：属于人类别的个体数量
#torch.ones创建一个全为1，尺寸为实例数量的张量，1表示其属于人这个类别
#iscrowd表示这个实例是否跟别的实例重叠了
#0：表示实例是独立的、非拥挤的（大多数自然图像中的情况）。
#1：表示实例属于拥挤区域，此时模型可能对其采用不同的损失计算方式
#这里先默认全为0，后续手动修改
#image_id它是第几张图片
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        img = img/255.
        return img, target
    def __len__(self):
        return self.N
    def choose(self):
        return self[random.randint(len(self))]
x = MasksDataset(trn_items, get_transform(train=True), N=100)
im, targ = x[3]

length = len(targ['masks'])+1
plt.subplot(1, length, 1)
print(type(im))
plt.imshow(im.permute(1,2,0).detach().cpu())
ix = 2
for m in targ['masks']:
    plt.subplot(1, length, ix)
    plt.imshow(m, cmap='gray')
    ix += 1
plt.show()

def get_model_instance_segmentation(num_classes):
    # 加载在COCO上预先训练的实例分割模型，这本身就是一个完整的实例分割模型
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    #model.roi_heads.box_predictor这个表示模型的分类器
    #model.roi_heads.box_predictor.cls_score.in_features分类器的线性层的输入接口
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
#FastRCNNPredictor这里导入了pytorch的自定义分类器，你只需要输入预训练模型的输入接口及自定义模型的类别数
#并取代了原分类器
    # 获取掩码分类器的输入特征数
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
#model.roi_heads.mask_predictor掩码分类器
#model.roi_heads.mask_predictor.conv5_mask.in_channels卷积层输入通道
    hidden_layer = 256
    # 掩码预测器
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask,
                                                       hidden_layer,num_classes)
#hidden_layer：上采样放大到什么地步
    return model
model = get_model_instance_segmentation(2).to(device)
print(model)
dataset = MasksDataset(trn_items, get_transform(train=True), N=len(trn_items))
dataset_test = MasksDataset(val_items, get_transform(train=False), N=len(val_items))
# ROI-ALign：边框找均匀分布的四个点，图上每个像素按公式权重计算新像素值
# 再取平均值

# 输入图片，经过多层卷积层，得到多尺度特征图
# 输入到FPN，得到高低层特征图：是多尺度特征图之间经过层层间的卷积运算的基础上再加关于上一层的函数得到下一层，作用是融合高低层信息
# 输入到RPN，在原图得到锚框的每一块单元格得到偏移量，然后得到边框，映射到特征图，经过ROI-ALign池化成统一固定大小
# 第一分支(分类，目标检测)：经过卷积层，两人一人一个卷积层，得到二次精修的边框和类别概率
# 第二支(掩码)：
# [输入: 256×14×14]
#        ↓
# Conv2d(256→256, 3x3) + ReLU：把特征图边缘补一圈0，保留边缘信息，且卷积后像素不变
#        ↓
# ConvTranspose2d(256→256, 2x2, stride=2) + ReLU  ↑ 上采样到 28×28
# 放大像素，达到还原原图级别，主要原因是图像分割是像素级的任务最终输出的掩码必须是细粒度的、
# 高分辨率的，这样才能覆盖目标边缘、形状等细节。
# 如果你不把特征图放大，输出就太粗糙，掩码就不精确。
#        ↓
# Conv2d(256→num_classes, 1x1)
#        ↓
# [输出: num_classes × 28 × 28]

# 定义训练、测试数据管道
data_loader = torch.utils.data.DataLoader(
    dataset, batch_size=2, shuffle=True, num_workers=0,
    collate_fn=utils.collate_fn)

data_loader_test = torch.utils.data.DataLoader(
    dataset_test, batch_size=1, shuffle=False, num_workers=0,
    collate_fn=utils.collate_fn)
num_classes = 2
model = get_model_instance_segmentation(num_classes).to(device)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.SGD(params, lr=0.005,
                            momentum=0.9, weight_decay=0.0005)
lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer,
                                                step_size=3,
                                                gamma=0.1)
model.eval()
pred = model(dataset[0][0][None].to(device))
print(pred[0]['masks'].shape)
trn_history = []
for epoch in range(num_epochs):
    # 模型训练
    res = train_one_epoch(model, optimizer, data_loader, device, epoch, print_freq=10)
    # 这是一个封装好的训练函数（你引入了 from engine import train_one_epoch），通常做的事包括：
    #
    # 模型设为 train() 模式
    #
    # 遍历 data_loader，取出一个 batch
    #
    # 前向传播，计算 loss
    #
    # 反向传播（loss.backward()）
    #
    # 参数更新（optimizer.step()）
    #
    # 清零梯度（optimizer.zero_grad()）
    trn_history.append(res)
    # 调整学习率
    lr_scheduler.step()
import matplotlib.pyplot as plt
plt.title('Training Loss')
losses = [np.mean(list(trn_history[i].meters['loss'].deque)) for i in range(len(trn_history))]
plt.plot(losses)
plt.show()
model.eval()
k=1
im = dataset_test[k][0]
plt.imshow(im.permute(1,2,0))
plt.show()
with torch.no_grad():
    prediction = model([im.to(device)])
    for i in range(len(prediction[0]['masks'])):
        plt.imshow(Image.fromarray(prediction[0]['masks'][i, 0].mul(255).byte().cpu().numpy()), cmap='gray')
        plt.title('Class: '+str(prediction[0]['labels'][i].cpu().numpy())+' Score:'+str(prediction[0]['scores'][i].cpu().numpy()))
        plt.show()
