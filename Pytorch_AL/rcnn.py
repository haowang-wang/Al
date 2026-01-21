import selectivesearch
from torchvision import transforms, models, datasets
from torchvision.ops import nms
import os
import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from glob import glob
from random import randint
import cv2
from pathlib import Path
import torch.nn as nn
from torch import optim
from matplotlib import pyplot as plt
import pandas as pd
import matplotlib.patches as mpatches

device = 'cuda' if torch.cuda.is_available() else 'cpu'

IMAGE_ROOT = 'images/images'
DF_RAW = pd.read_csv('df.csv')
# DF_RAW表格
# 专用来读csv文件，并生成特殊格式
class OpenImages(Dataset):
    def __init__(self, df, image_folder=IMAGE_ROOT):
        self.root = image_folder
        self.df = df
        self.unique_images = df['ImageID'].unique()
    # unique()函数专用来处理df，
    # 00006bdb1eb5cd74,xclick,Truck,1,0.276667,0.6975,0.141604,0.43734300000000004,1,0,0,0,0,0.299167,0.276667,0.6975,0.6591670000000001,0.141604,0.24185500000000001,0.35213,0.43734300000000004
    # 00006bdb1eb5cd74,xclick,Truck,1,0.7025,0.999167,0.204261,0.40977399999999997,1,1,0,0,0,0.849167,0.7025,0.906667,0.999167,0.204261,0.398496,0.40977399999999997,0.295739
   # csv可能会出现上面情况，这是因为一张图中可能会有两辆不同卡车，
   #  并不会对表格进行更改，unique_images包含所有独特化id
    def __len__(self):
        return len(self.unique_images)
    def __getitem__(self, ix):
        image_id = self.unique_images[ix]
        # 这个就理解为依次拷打吧
        image_path = f'{self.root}/{image_id}.jpg'
        # 把图片读出来
        image = cv2.imread(image_path, 1)[...,::-1] # conver BGR to RGB
        h, w, _ = image.shape
        df = self.df.copy()
        df = df[df['ImageID'] == image_id]
        # 筛选 ImageID 为 'img001' 的所有行
        boxes = df['XMin,YMin,XMax,YMax'.split(',')].values
        # 'XMin,YMin,XMax,YMax'.split(',')：将字符串按逗号分割，生成 ['XMin', 'YMin', 'XMax', 'YMax']。
        # df[['XMin', 'YMin', 'XMax', 'YMax']]：选择这四列的数据。
        # .values：将 DataFrame 转换为 NumPy 数组。
        boxes = (boxes * np.array([w,h,w,h])).astype(np.uint16).tolist()
        # csv里的坐标是归一化的，现在乘回来，astype变为整数，
        classes = df['LabelName'].values.tolist()
        return image, boxes, classes, image_path
ds = OpenImages(df=DF_RAW)
im, bbs, clss, _ = ds[21]
# 返回的都是数组，一张图片对应几个框，几个类别，一个地址，组成一个元素
# print(ds[21])

# 将框画出来
def show_bbs(im, bbs, clss):
    fig, ax = plt.subplots(ncols=1, nrows=1, figsize=(6, 6))
    ax.imshow(im)
    for ix, (xmin, ymin, xmax, ymax) in enumerate(bbs):
        rect = mpatches.Rectangle(
                (xmin, ymin), xmax-xmin, ymax-ymin,
                fill=False,
                edgecolor='red',
                linewidth=1)
        ax.add_patch(rect)
        centerx = xmin # + new_w/2
        centery = ymin + 20# + new_h - 10
        plt.text(centerx, centery, clss[ix],fontsize = 20,color='red')
    plt.show()

# 画20个框
for i in range(20):
    im, bbs, clss, _ = ds[i]
    show_bbs(im, bbs, clss )

# 筛选候选区
def extract_candidates(img):
    img_lbl, regions = selectivesearch.selective_search(img, scale=200, min_size=100)
    img_area = np.prod(img.shape[:2])
    candidates = []
    for r in regions:
        if r['rect'] in candidates: continue
        if r['size'] < (0.05*img_area): continue
        if r['size'] > (1*img_area): continue
        x, y, w, h = r['rect']
        candidates.append(list(r['rect']))
    return candidates

# 算交并比
def extract_iou(boxA, boxB, epsilon=1e-5):
    x1 = max(boxA[0], boxB[0])
    y1 = max(boxA[1], boxB[1])
    x2 = min(boxA[2], boxB[2])
    y2 = min(boxA[3], boxB[3])
    width = (x2 - x1)
    height = (y2 - y1)
    if (width<0) or (height <0):
        return 0.0
    area_overlap = width * height
    area_a = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    area_b = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    area_combined = area_a + area_b - area_overlap
    iou = area_overlap / (area_combined+epsilon)
    return iou

# 取2000张图片找候选区，计算交并比
# 单挑每个候选区，找到跟他交并比最大的标签，
FPATHS, GTBBS, CLSS, DELTAS, ROIS, IOUS = [], [], [], [], [], []
N = 2000
for ix, (im, bbs, labels, fpath) in enumerate(ds):
    if(ix==N):
        break
    H, W, _ = im.shape
    candidates = extract_candidates(im)
    candidates = np.array([(x,y,x+w,y+h) for x,y,w,h in candidates])
    ious, rois, clss, deltas = [], [], [], []
    ious = np.array([[extract_iou(candidate, _bb_) for candidate in candidates] for _bb_ in bbs]).T
    # 假设3个候选区域，2个真实框（公交车和卡车）
    # ious = [
    #     [0.85, 0.12],  # 候选区域1与公交车IoU=0.85，与卡车IoU=0.12
    #     [0.05, 0.78],  # 候选区域2与公交车IoU=0.05，与卡车IoU=0.78
    #     [0.10, 0.15]   # 候选区域3与两个真实框IoU都很低
    # ]
    # .T 的作用是将二维数组的行和列互换
    for jx, candidate in enumerate(candidates):
        cx,cy,cX,cY = candidate
        candidate_ious = ious[jx]
        # [0.85, 0.12]
        best_iou_at = np.argmax(candidate_ious)
        # 找到最大IoU的真实框索引
        # best_iou_at==0
        best_iou = candidate_ious[best_iou_at]
        # 获取最大IoU值
        # best_iou==0.85
        best_bb = _x,_y,_X,_Y = bbs[best_iou_at]
        # 获取对应的真实框坐标
        if best_iou > 0.3:
            clss.append(labels[best_iou_at])
        else:
            clss.append('background')
        # 这里往标签添加了背景标签
        # 因为候选区都是按强度提取的，肯定会有大片背景被提取到
        delta = np.array([_x-cx, _y-cy, _X-cX, _Y-cY]) / np.array([W,H,W,H])
        # 计算候选框与真实框之间的坐标偏移量，并归一化到图像尺寸
        deltas.append(delta)
        rois.append(candidate / np.array([W,H,W,H]))
        # 保存归一化后的候选框坐标
    FPATHS.append(fpath)
    IOUS.append(ious)
    ROIS.append(rois)
    CLSS.append(clss)
    DELTAS.append(deltas)
    GTBBS.append(bbs)
# 最后是得到：
# 图片地址；
# 图中所有候选区的交并比，作为一个元素；
# 候选区归一化坐标，作为一个元素；
# 候选区最大交并比对应标签的类别，作为一个元素；
# 最大交并比的偏移量，作为一个元素；
# 标签坐标，作为一个元素
FPATHS, GTBBS, CLSS, DELTAS, ROIS = [item for item in [FPATHS, GTBBS, CLSS, DELTAS, ROIS]]
targets = pd.DataFrame([clss for l in CLSS for clss in l], columns=['label'])
# 从外到内拆嵌套，类别标签，因为一张图片有几个标签，([[a,b],[a,b]],
# [clss for l in CLSS for clss in l])将其展平：[a,b,a,b]
# 接下来将其变为表格，列表名为label，
label2target = {l:t for t,l in enumerate(targets['label'].unique())}
# 对targets去重，
# enumerate(targets['label'].unique())：其实是给列表分配索引：[(0, 'Bus'), (1, 'background'), (2, 'Truck')]
# 后成为字典：label2target = {
#     'Bus': 0,
#     'background': 1,
#     'Truck': 2
# }
target2label = {t:l for l,t in label2target.items()}
# 反字典
background_class = label2target['background']
# 提取背景的代表数字
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

def preprocess_image(img):
    img = torch.tensor(img).permute(2,0,1)
    img = normalize(img)
    return img.to(device).float()

def decode(_y):
    _, preds = _y.max(-1)
    return preds
# _y = torch.tensor([
#     [5.2, 3.1, 8.7],  # 样本1：类别0得分5.2，类别1得分3.1，类别2得分8.7
#     [2.1, 9.4, 4.3]   # 样本2：类别0得分2.1，类别1得分9.4，类别2得分4.3
# ])
# values, indices = _y.max(-1)
# values：tensor([8.7, 9.4])
# indices：tensor([2, 1]) （对应类别2和类别1）


class RCNNDataset(Dataset):
    def __init__(self, fpaths, rois, labels, deltas, gtbbs):
        self.fpaths = fpaths
        self.gtbbs = gtbbs
        self.rois = rois
        self.labels = labels
        self.deltas = deltas
    # 输入每张图片地址，标签坐标，候选区坐标，类别，偏移量
    def __len__(self):
        return len(self.fpaths)
    def __getitem__(self, ix):
        fpath = str(self.fpaths[ix])
        image = cv2.imread(fpath, 1)[...,::-1]
        H, W, _ = image.shape
        sh = np.array([W,H,W,H])
        gtbbs = self.gtbbs[ix]
        rois = self.rois[ix]
        bbs = (np.array(rois)*sh).astype(np.uint16)
        labels = self.labels[ix]
        deltas = self.deltas[ix]
        crops = [image[y:Y,x:X] for (x,y,X,Y) in bbs]
# 裁剪候选区
        return image, crops, bbs, labels, deltas, gtbbs, fpath
    def collate_fn(self, batch):
        input, rois, rixs, labels, deltas = [], [], [], [], []
        for ix in range(len(batch)):
            image, crops, image_bbs, image_labels, image_deltas, image_gt_bbs, image_fpath = batch[ix]
            crops = [cv2.resize(crop, (224,224)) for crop in crops]
            # 把裁剪区统一展开为(224,224)
            crops = [preprocess_image(crop/255.)[None] for crop in crops]
            input.extend(crops)
            labels.extend([label2target[c] for c in image_labels])
            deltas.extend(image_deltas)
        input = torch.cat(input).to(device)
        # 维度改变
        labels = torch.Tensor(labels).long().to(device)
        deltas = torch.Tensor(deltas).float().to(device)
        return input, labels, deltas
n_train = 9*len(FPATHS)//10
# 数据集和验证集划分
train_ds = RCNNDataset(FPATHS[:n_train], ROIS[:n_train], CLSS[:n_train], DELTAS[:n_train], GTBBS[:n_train])
test_ds = RCNNDataset(FPATHS[n_train:], ROIS[n_train:], CLSS[n_train:], DELTAS[n_train:], GTBBS[n_train:])

print(len(test_ds))
from torch.utils.data import TensorDataset, DataLoader
train_loader = DataLoader(train_ds, batch_size=2, collate_fn=train_ds.collate_fn, drop_last=True)
# batch_size=2：每次加载 2 个样本。
# collate_fn=train_ds.collate_fn：使用 RCNNDataset 类中定义的 collate_fn 方法处理数据。
# 你像image这个参数没有返回就是被扔了
test_loader = DataLoader(test_ds, batch_size=2, collate_fn=test_ds.collate_fn, drop_last=True)
vgg_backbone = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
vgg_backbone.classifier = nn.Sequential()
# 移除预训练 VGG16 模型的原始分类器，仅保留卷积特征提取部分。
for param in vgg_backbone.parameters():
    param.requires_grad = False
vgg_backbone.eval().to(device)

class RCNN(nn.Module):
    def __init__(self):
        super().__init__()
        feature_dim = 25088
        self.backbone = vgg_backbone
        self.cls_score = nn.Linear(feature_dim, len(label2target))
        self.bbox = nn.Sequential(
              nn.Linear(feature_dim, 512),
              nn.ReLU(),
              nn.Linear(512, 4),
              nn.Tanh(),
            )
        self.cel = nn.CrossEntropyLoss()
        self.sl1 = nn.L1Loss()
    def forward(self, input):
        feat = self.backbone(input)
        cls_score = self.cls_score(feat)
        bbox = self.bbox(feat)
        return cls_score, bbox
    def calc_loss(self, probs, _deltas, labels, deltas):
        detection_loss = self.cel(probs, labels)
        ixs, = torch.where(labels != 0)
# 得到不是背景的类别索引
        _deltas = _deltas[ixs]
        deltas = deltas[ixs]
        self.lmb = 10.0
        if len(ixs) > 0:
            regression_loss = self.sl1(_deltas, deltas)
            return detection_loss + self.lmb * regression_loss, detection_loss.detach(), regression_loss.detach()
        else:
            regression_loss = 0
            return detection_loss + self.lmb * regression_loss, detection_loss.detach(), regression_loss
# 两个任务相互关联，但性质不同，因此需要分别设计损失函数，并通过加权组合的方式平衡它们的贡献。
def train_batch(inputs, model, optimizer, criterion):
    input, clss, deltas = inputs
    model.train()
    optimizer.zero_grad()
    _clss, _deltas = model(input)
    loss, loc_loss, regr_loss = criterion(_clss, _deltas, clss, deltas)
    accs = clss == decode(_clss)
    loss.backward()
    optimizer.step()
    return loss.detach(), loc_loss, regr_loss, accs.cpu().numpy()
# 输入候选区，让它预测偏移值，然后计算它预测的和真实的偏移值的误差，进行反馈
@torch.no_grad()
def validate_batch(inputs, model, criterion):
    input, clss, deltas = inputs
    with torch.no_grad():
        model.eval()
        _clss,_deltas = model(input)
        loss, loc_loss, regr_loss = criterion(_clss, _deltas, clss, deltas)
        _, _clss = _clss.max(-1)
        accs = clss == _clss
    return _clss, _deltas, loss.detach(), loc_loss, regr_loss, accs.cpu().numpy()
# 测试函数
rcnn = RCNN().to(device)
criterion = rcnn.calc_loss
optimizer = optim.SGD(rcnn.parameters(), lr=1e-3)
n_epochs = 10
train_loss_epochs = []
train_loc_loss_epochs = []
train_regr_loss_epochs = []
train_acc_epochs = []
val_loc_loss_epochs = []
val_regr_loss_epochs = []
val_loss_epochs = []
val_acc_epochs = []
for epoch in range(n_epochs):
    train_loss = []
    train_loc_loss = []
    train_regr_loss = []
    train_acc = []
    val_loc_loss = []
    val_regr_loss = []
    val_loss = []
    val_acc = []
    _n = len(train_loader)
    for ix, inputs in enumerate(train_loader):
        loss, loc_loss, regr_loss, accs = train_batch(inputs, rcnn,
                                                      optimizer, criterion)
        pos = (epoch + (ix + 1) / _n)
        train_loss.append(loss.item())
        train_loc_loss.append(loc_loss.item())
        train_regr_loss.append(regr_loss.item())
        train_acc.append(accs.mean())
    train_loss_epochs.append(np.average(train_loss))
    train_loc_loss_epochs.append(np.average(train_loc_loss))
    train_regr_loss_epochs.append(np.average(train_regr_loss))
    train_acc_epochs.append(np.average(train_acc))

    _n = len(test_loader)
    for ix, inputs in enumerate(test_loader):
        _clss, _deltas, loss, \
            loc_loss, regr_loss, accs = validate_batch(inputs,
                                                       rcnn, criterion)
        pos = (epoch + (ix + 1) / _n)
        val_loss.append(loss.item())
        val_loc_loss.append(loc_loss.item())
        val_regr_loss.append(regr_loss.item())
        val_acc.append(accs.mean())
    val_loss_epochs.append(np.average(val_loss))
    val_loc_loss_epochs.append(np.average(val_loc_loss))
    val_regr_loss_epochs.append(np.average(val_regr_loss))
    val_acc_epochs.append(np.average(val_acc))
epochs = np.arange(n_epochs)+1
plt.subplot(121)
plt.plot(epochs, train_acc_epochs, 'bo', label='Training accuracy')
plt.plot(epochs, val_acc_epochs, 'r', label='Test accuracy')
plt.title('Training and Test accuracy over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.grid('off')
plt.subplot(122)
plt.plot(epochs, train_loss_epochs, 'bo', label='Training loss')
plt.plot(epochs, val_loss_epochs, 'r', label='Test loss')
plt.title('Training and Test loss over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()

def test_predictions(filename, show_output=True):
    img = np.array(cv2.imread(filename, 1)[...,::-1])
    candidates = extract_candidates(img)
    candidates = [(x,y,x+w,y+h) for x,y,w,h in candidates]
    input = []
    for candidate in candidates:
        x,y,X,Y = candidate
        crop = cv2.resize(img[y:Y,x:X], (224,224))
        input.append(preprocess_image(crop/255.)[None])
    input = torch.cat(input).to(device)
    with torch.no_grad():
        rcnn.eval()
        probs, deltas = rcnn(input)
        probs = torch.nn.functional.softmax(probs, -1)
        # softmax是来源于nn.functional的函数，用来把得分换位概率
        confs, clss = torch.max(probs, -1)
    # confs概率
    candidates = np.array(candidates)
    confs, clss, probs, deltas = [tensor.detach().cpu().numpy() for tensor in [confs, clss, probs, deltas]]

    ixs = clss!=background_class
    confs, clss, probs, deltas, candidates = [tensor[ixs] for tensor in [confs, clss, probs, deltas, candidates]]
    bbs = (candidates + deltas).astype(np.uint16)
    if len(confs) == 0 and not show_output:
        return (0,0,224,224), 'background', 0
    if len(confs) > 0:
        best_pred = np.argmax(confs)
        best_conf = np.max(confs)
        best_bb = bbs[best_pred]
        x,y,X,Y = best_bb
# 这里确实有问题，只选了所有候选区最大概率的那个
    _, ax = plt.subplots(1, 2, figsize=(20,10))
    ax[0].imshow(img)
    # show(img, ax=ax[0])
    ax[0].grid(False)
    ax[0].set_title('Original image')
    print(len(confs))
    if len(confs) == 0:
        ax[1].imshow(img)
        ax[1].set_title('No objects')
        plt.show()
        return
    ax[1].set_title(target2label[clss[best_pred]])
    show_bbs(img, bbs=bbs.tolist(), clss=[target2label[c] for c in clss.tolist()], ax=ax[1])
    # ax[1].title('predicted bounding box and class')
    plt.show()
    return (x,y,X,Y),target2label[clss[best_pred]],best_conf
for i in range(30):
    image, crops, bbs, labels, deltas, gtbbs, fpath = test_ds[i]
    test_predictions(fpath)
