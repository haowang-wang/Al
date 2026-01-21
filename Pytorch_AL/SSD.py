# SSD的特点是使用骨干网络加多层卷积层来进行多特征学习，融合了yolo的实时性和cnn对小特征的精确性
# 每层卷积层像素递减，底层保留更多小特征，运用小尺寸默认框，高层聚集了信息，使用大尺寸默认框
# 一样得到类别，偏移量，进行反向传播
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision.ops import nms
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def find_jaccard_overlap(boxes_a, boxes_b):
    """计算两组框之间的IoU"""
    A = boxes_a.size(0)
    B = boxes_b.size(0)

    max_xy = torch.min(boxes_a[:, 2:].unsqueeze(1).expand(A, B, 2),
                       boxes_b[:, 2:].unsqueeze(0).expand(A, B, 2))
    min_xy = torch.max(boxes_a[:, :2].unsqueeze(1).expand(A, B, 2),
                       boxes_b[:, :2].unsqueeze(0).expand(A, B, 2))
    inter = torch.clamp((max_xy - min_xy), min=0)
    inter_area = inter[:, :, 0] * inter[:, :, 1]

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    union_area = area_a.unsqueeze(1) + area_b.unsqueeze(0) - inter_area

    return inter_area / union_area


# --------------------- 模型定义 ---------------------
class VGGBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, stride=2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, stride=2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, stride=2, ceil_mode=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, stride=2)
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(3, stride=1, padding=1)
        )
        self.load_pretrained()
#调用预训练模型骨干网络的前提：你得打印其结构，不论直接使用还是复制卷积层权重，都得确保层数量一致 层参数维度一致层(形状)，顺序一致
    def load_pretrained(self):
        vgg16 = torchvision.models.vgg16(pretrained=True)
        # 正确的层对应关系（简化示例，实际需精确匹配）
        ssd_layers = [
            *list(self.conv1), *list(self.conv2),
            *list(self.conv3), *list(self.conv4), *list(self.conv5)
        ]
        for i, layer in enumerate(vgg16.features[:23]):
            if isinstance(layer, nn.Conv2d):
                # 找到SSD中对应的卷积层
                ssd_conv_idx = next(j for j, ssd_layer in enumerate(ssd_layers)
                                    if isinstance(ssd_layer, nn.Conv2d) and j >= i)
                ssd_layers[ssd_conv_idx].weight.data.copy_(layer.weight)
                ssd_layers[ssd_conv_idx].bias.data.copy_(layer.bias)

    def forward(self, x):
        x = self.conv1(x)  # (N, 64, 150, 150)
        x = self.conv2(x)  # (N, 128, 75, 75)
        x = self.conv3(x)  # (N, 256, 38, 38)
        conv4_3 = self.conv4(x)  # (N, 512, 19, 19)
        x = self.conv5(conv4_3)  # (N, 512, 19, 19)
        return conv4_3, x

# 辅助卷积层：在骨干网络后添加多层卷积，生成更多尺度的特征图，用于检测不同大小的目标。
class AuxiliaryConvolutions(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv6 = nn.Sequential(
            nn.Conv2d(512, 256, 1), nn.ReLU(),
            nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.ReLU()
        )
        self.conv7 = nn.Sequential(
            nn.Conv2d(512, 128, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.ReLU()
        )
        self.conv8 = nn.Sequential(
            nn.Conv2d(256, 128, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3), nn.ReLU()
        )
        self.conv9 = nn.Sequential(
            nn.Conv2d(256, 128, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 3), nn.ReLU()
        )

    def forward(self, x):
        conv6 = self.conv6(x)  # (N, 512, 10, 10)
        conv7 = self.conv7(conv6)  # (N, 256, 5, 5)
        conv8 = self.conv8(conv7)  # (N, 256, 3, 3)
        conv9 = self.conv9(conv8)  # (N, 256, 1, 1)
        return conv6, conv7, conv8, conv9

# 预测卷积层：在每个特征图上预测边界框偏移量和类别概率。
class PredictionConvolutions(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.loc_conv = nn.ModuleList([
            nn.Conv2d(512, 4 * 4, 3, padding=1),  # conv4_3
            nn.Conv2d(512, 6 * 4, 3, padding=1),  # conv7
            nn.Conv2d(256, 6 * 4, 3, padding=1),  # conv8
            nn.Conv2d(256, 6 * 4, 3, padding=1),  # conv9
        ])
        self.cls_conv = nn.ModuleList([
            nn.Conv2d(512, 4 * n_classes, 3, padding=1),
            nn.Conv2d(512, 6 * n_classes, 3, padding=1),
            nn.Conv2d(256, 6 * n_classes, 3, padding=1),
            nn.Conv2d(256, 6 * n_classes, 3, padding=1),
        ])

    def forward(self, conv4_3, conv7, conv8, conv9):
        locs, classes = [], []
        for i, feat in enumerate([conv4_3, conv7, conv8, conv9]):
            locs.append(self.loc_conv[i](feat).permute(0, 2, 3, 1).contiguous())
            classes.append(self.cls_conv[i](feat).permute(0, 2, 3, 1).contiguous())

        locs = torch.cat([o.view(o.size(0), -1, 4) for o in locs], 1)
        classes = torch.cat([o.view(o.size(0), -1, self.n_classes) for o in classes], 1)
        return locs, classes


class SSD300(nn.Module):
    def __init__(self, n_classes, device):
        super().__init__()
        self.n_classes = n_classes
        self.base = VGGBase()
        self.aux_convs = AuxiliaryConvolutions()
        self.pred_convs = PredictionConvolutions(n_classes)
        self.priors_cxcy = self.create_prior_boxes().to(device)

    def create_prior_boxes(self):
        """生成默认框"""
        fmap_dims = {'conv4_3': 38, 'conv7': 19, 'conv8': 10, 'conv9': 5}
        scales = [0.1, 0.2, 0.375, 0.55]
        aspect_ratios = [[2], [2, 3], [2, 3], [2, 3]]
        priors = []
        for idx, (fmap_name, fmap_dim) in enumerate(fmap_dims.items()):
            for i in range(fmap_dim):
                for j in range(fmap_dim):
                    cx = (j + 0.5) / fmap_dim
                    cy = (i + 0.5) / fmap_dim
                    for ratio in aspect_ratios[idx]:
                        w = scales[idx] * np.sqrt(ratio)
                        h = scales[idx] / np.sqrt(ratio)
                        priors.append([cx, cy, w, h])
        return torch.tensor(priors)

    def forward(self, image):
        conv4_3, x = self.base(image)
        conv6, conv7, conv8, conv9 = self.aux_convs(x)
        locs, classes = self.pred_convs(conv4_3, conv6, conv7, conv8)
        return locs, classes


# --------------------- 训练流程 ---------------------
class MultiBoxLoss(nn.Module):
    def __init__(self, priors_cxcy, device, threshold=0.5, neg_pos_ratio=3):
        super().__init__()
        self.priors_cxcy = priors_cxcy
        self.threshold = threshold
        self.neg_pos_ratio = neg_pos_ratio
        self.device = device
        self.smooth_l1 = nn.SmoothL1Loss(reduction='sum')
        self.cross_entropy = nn.CrossEntropyLoss(reduction='none')

    def forward(self, pred_locs, pred_scores, true_boxes, true_labels):
        batch_size = pred_locs.size(0)
        n_priors = self.priors_cxcy.size(0)

        # 匹配真实框与默认框
        true_locs = torch.zeros((batch_size, n_priors, 4), dtype=torch.float).to(self.device)
        true_classes = torch.zeros((batch_size, n_priors), dtype=torch.long).to(self.device)

        for i in range(batch_size):
            boxes = true_boxes[i]  # (n_objects, 4)
            labels = true_labels[i]  # (n_objects)

            ious = find_jaccard_overlap(xy_to_cxcy(boxes), self.priors_cxcy)
            best_prior_overlap, best_prior_idx = ious.max(1)
            best_truth_overlap, best_truth_idx = ious.max(0)

            best_truth_overlap.index_fill_(0, best_prior_idx, 2)
            for j in range(best_prior_idx.size(0)):
                best_truth_idx[best_prior_idx[j]] = j

            matches = boxes[best_truth_idx]  # (n_priors, 4)
            conf = labels[best_truth_idx] + 1  # 背景类为0
            conf[best_truth_overlap < self.threshold] = 0  # 背景

            true_locs[i] = matches
            true_classes[i] = conf

        # 计算定位损失
        pos_mask = true_classes != 0
        pos_num = pos_mask.sum(dim=1)
        loc_loss = self.smooth_l1(pred_locs[pos_mask], true_locs[pos_mask])

        # 计算分类损失
        conf_loss_all = self.cross_entropy(pred_scores.view(-1, self.n_classes),
                                           true_classes.view(-1))
        conf_loss_all = conf_loss_all.view(batch_size, n_priors)

        # 困难负样本挖掘
        pos_conf_loss = conf_loss_all[pos_mask]
        neg_conf_loss = conf_loss_all.clone()
        neg_conf_loss[pos_mask] = 0
        _, neg_idx = neg_conf_loss.sort(1, descending=True)
        _, idx_rank = neg_idx.sort(1)

        neg_num = torch.clamp(self.neg_pos_ratio * pos_num, max=n_priors)
        neg_mask = idx_rank < neg_num.unsqueeze(1)

        conf_loss = (conf_loss_all[pos_mask].sum() + conf_loss_all[neg_mask].sum())
        total_loss = (loc_loss + conf_loss) / pos_num.sum().float()
        return total_loss


# --------------------- 数据加载 ---------------------
class OpenDataset(Dataset):
    def __init__(self, df, image_dir, transform=None):
        self.image_dir = image_dir
        self.df = df
        self.image_ids = df['ImageID'].unique()
        self.transform = transform
        self.label_map = {'bus': 1, 'truck': 2}

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img_path = glob.glob(f"{self.image_dir}/{image_id}.*")[0]
        image = Image.open(img_path).convert('RGB')
        boxes = self.df[self.df['ImageID'] == image_id][['XMin', 'YMin', 'XMax', 'YMax']].values
        labels = [self.label_map[l] for l in
                  self.df[self.df['ImageID'] == image_id]['LabelName'].values]

        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(boxes), torch.tensor(labels)

from sklearn.model_selection import train_test_split

# --------------------- 训练主函数 ---------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 数据准备
    transform = transforms.Compose([
        transforms.Resize((300, 300)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    df = pd.read_csv('df.csv')
    train_df, val_df = train_test_split(df, test_size=0.2)

    train_ds = OpenDataset(train_df, 'images/', transform)
    val_ds = OpenDataset(val_df, 'images/', transform)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, collate_fn=lambda x: x)
    val_loader = DataLoader(val_ds, batch_size=8, collate_fn=lambda x: x)

    # 初始化模型
    model = SSD300(n_classes=3, device=device).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = MultiBoxLoss(model.priors_cxcy, device=device)

    # 训练循环
    for epoch in range(100):
        model.train()
        train_loss = 0
        for batch in train_loader:
            images = torch.stack([item[0] for item in batch]).to(device)
            boxes = [item[1].to(device) for item in batch]
            labels = [item[2].to(device) for item in batch]

            pred_locs, pred_scores = model(images)
            loss = criterion(pred_locs, pred_scores, boxes, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                images = torch.stack([item[0] for item in batch]).to(device)
                boxes = [item[1].to(device) for item in batch]
                labels = [item[2].to(device) for item in batch]

                pred_locs, pred_scores = model(images)
                loss = criterion(pred_locs, pred_scores, boxes, labels)
                val_loss += loss.item()

        print(f"Epoch {epoch + 1} | Train Loss: {train_loss / len(train_loader):.4f} | "
              f"Val Loss: {val_loss / len(val_loader):.4f}")


if __name__ == "__main__":
    main()