import torch
import numpy as np
import cv2
import pandas as pd
import time
import matplotlib.pyplot as plt
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'
trn_df = pd.read_csv('C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/Multi_Task_Learning/fairface-labels-train.csv')
val_df = pd.read_csv('C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/Multi_Task_Learning/fairface-labels-val.csv')
print(trn_df.head())

IMAGE_SIZE = 224
# 图像文件夹的根目录
IMAGE_ROOT = 'C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/Multi_Task_Learning/'

class GenderAgeClass(Dataset):
    def __init__(self, df, tfms=None):
        self.df = df
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, ix):
        f = self.df.iloc[ix].squeeze()
        # self.df.iloc[0]==[train/1.jpg,59,Male,East Asian,True]
        # 无.squeeze():train/1.jpg==self.df.iloc[0][0]
        #              59==self.df.iloc[0][1]
        #              Male==self.df.iloc[0][2]
        # .squeeze()去掉单位维度后:
        # f.file==train/1.jpg
        # f.gender==Male
        # f.age==59
        # 拼接成绝对路径
        file = os.path.join(IMAGE_ROOT, f.file)
        # C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/Multi_Task_Learning/train/1.jpg
        gen = f.gender == 'Female'
        age = f.age
        im = cv2.imread(file)
        if im is None:
            print(f"无法读取图像: {file}")
            # 可以根据需求做进一步处理，比如返回默认图像
            im = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return im, age, gen

    def preprocess_image(self, im):
        im = cv2.resize(im, (IMAGE_SIZE, IMAGE_SIZE))
        im = torch.tensor(im).permute(2, 0, 1)
        im = self.normalize(im / 255.)
        return im[None]

    def collate_fn(self, batch):
        'preprocess images, ages and genders'
        ims, ages, genders = [], [], []
        for im, age, gender in batch:
            im = self.preprocess_image(im)
            ims.append(im)

            ages.append(float(int(age) / 80))
            genders.append(float(gender))
# 这里其实把male和female转化成0或1了
        ages, genders = [torch.tensor(x).to(device).float() for x in [ages, genders]]
        # 在 PyTorch 中，不能直接对 Python 列表（list）调用 .to(device)
        ims = torch.cat(ims).to(device)
        # 这里是因为上面是把一个批次的样本一个一个加在列表中的,这里改变形状,重新生成批次
        # 将 ims 列表中的所有张量沿着第一个维度（通常是批次维度）进行拼接，形成一个更大的张量。
        return ims, ages, genders


trn = GenderAgeClass(trn_df)
val = GenderAgeClass(val_df)
train_loader = DataLoader(trn, batch_size=32, shuffle=True, drop_last=True, collate_fn=trn.collate_fn)
# 32是指每批有32个样本
test_loader = DataLoader(val, batch_size=32, collate_fn=val.collate_fn)
a, b, c = next(iter(train_loader))
print(a.shape, b.shape, c.shape)
# torch.Size([32, 3, 224, 224]) torch.Size([32]) torch.Size([32])


def get_model():
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT).to(device)
    for param in model.parameters():
        param.requires_grad = False
    model.avgpool = nn.Sequential(
        nn.Conv2d(512, 512, kernel_size=3),
        nn.MaxPool2d(2),
        nn.ReLU(),
        nn.Flatten()
    )
#又写了一个网络
    class ageGenderClassifier(nn.Module):
        def __init__(self):
            super(ageGenderClassifier, self).__init__()
            # # 通过 共享中间层（intermediate）提取通用特征，
            # # 再通过 独立分支（age_classifier 和 gender_classifier）处理特定任务，实现多任务学习。
            # # 将上游特征提取器（如 VGG16）输出的高维特征逐步降维，提取可同时用于年龄和性别预测的通用特征，减少参数数量并提升效率。
            self.intermediate = nn.Sequential(
                nn.Linear(2048, 512),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(512, 128),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(128, 64),
                nn.ReLU(),
            )
            self.age_classifier = nn.Sequential(
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
            self.gender_classifier = nn.Sequential(
                nn.Linear(64, 1),
                nn.Sigmoid()
            )

        def forward(self, x):
            x = self.intermediate(x)
            age = self.age_classifier(x)
            gender = self.gender_classifier(x)
            return gender, age

    model.classifier = ageGenderClassifier()
    gender_criterion = nn.BCELoss()
    age_criterion = nn.L1Loss()
    loss_functions = gender_criterion, age_criterion
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    return model.to(device), loss_functions, optimizer


model, loss_functions, optimizer = get_model()


def train_batch(data, model, optimizer, criteria):
    model.train()
    ims, age, gender = data
    optimizer.zero_grad()
    pred_gender, pred_age = model(ims)
    gender_criterion, age_criterion = criteria
    gender_loss = gender_criterion(pred_gender.squeeze(), gender)
    age_loss = age_criterion(pred_age.squeeze(), age)
    total_loss = gender_loss + age_loss
    total_loss.backward()
    optimizer.step()
    return total_loss


def validate_batch(data, model, criteria):
    model.eval()
    ims, age, gender = data
    with torch.no_grad():
        pred_gender, pred_age = model(ims)
    gender_criterion, age_criterion = criteria
    gender_loss = gender_criterion(pred_gender.squeeze(), gender)
    age_loss = age_criterion(pred_age.squeeze(), age)
    total_loss = gender_loss + age_loss
    pred_gender = (pred_gender > 0.5).squeeze()
    # pred_gender里的元素是0.3,0.6这种,
    # 大于0.5为女,其余为男进行整理
    # 形式为true,false-->0，1
    gender_acc = (pred_gender == gender).float().sum()
    age_mae = torch.abs(age - pred_age).float().sum()
    return total_loss, gender_acc, age_mae


model, criteria, optimizer = get_model()
val_gender_accuracies = []
val_age_maes = []
train_losses = []
val_losses = []

n_epochs = 10
best_test_loss = 1000
start = time.time()
for epoch in range(n_epochs):
    epoch_train_loss, epoch_test_loss = 0, 0
    val_age_mae, val_gender_acc, ctr = 0, 0, 0
    _n = len(train_loader)
    for ix, data in enumerate(train_loader):
        # if ix == 100: break
        loss = train_batch(data, model, optimizer, criteria)
        epoch_train_loss += loss.item()
    for ix, data in enumerate(test_loader):
        # if ix == 10: break
        loss, gender_acc, age_mae = validate_batch(data, model, criteria)
        epoch_test_loss += loss.item()
        val_age_mae += age_mae
        val_gender_acc += gender_acc
        ctr += len(data[0])
    # 获取批次大小
    val_age_mae /= ctr
    val_gender_acc /= ctr
    epoch_train_loss /= len(train_loader)
    epoch_test_loss /= len(test_loader)
    elapsed = time.time() - start
    best_test_loss = min(best_test_loss, epoch_test_loss)
    # 深度学习训练中典型的 模型早停（Early Stopping） 和 模型保存 机制的一部分，用于跟踪验证集上的最佳性能。
    # 比较当前轮次的验证损失（epoch_test_loss）与历史最佳验证损失（best_test_loss），取最小值更新 best_test_loss。
    # 若当前轮次的验证损失 低于历史最佳值，则更新 best_test_loss，意味着模型性能提升。
    print('{}/{} ({:.2f}s - {:.2f}s remaining)'.format(epoch + 1, n_epochs, time.time() - start,
                                                       (n_epochs - epoch) * (elapsed / (epoch + 1))))
    # 显示当前训练进度（已完成的轮数 / 总轮数），以及已用时间和预计剩余时间。
    # epoch + 1：当前轮数（从 1 开始计数）
    # n_epochs：总轮数
    # time.time() - start：从训练开始到现在的总耗时（秒）
    # (n_epochs - epoch) * (elapsed / (epoch + 1))：剩余时间预测公式，其中：
    # elapsed = time.time() - start：已用时间
    # elapsed / (epoch + 1)：平均每轮耗时
    # (n_epochs - epoch)：剩余轮数
    info = f'''Epoch: {epoch + 1:03d}\tTrain Loss: {epoch_train_loss:.3f}\tTest: {epoch_test_loss:.3f}\tBest Test Loss: {best_test_loss:.4f}'''
    info += f'\nGender Accuracy: {val_gender_acc * 100:.2f}%\tAge MAE: {val_age_mae:.2f}\n'
    print(info)
    # 打印当前轮次的详细训练和验证指标，包括：
    # 轮次编号
    # 训练损失
    # 验证损失
    # 历史最佳验证损失
    # 性别分类准确率
    # 年龄预测平均绝对误差（MAE）
    val_gender_accuracies.append(val_gender_acc)
    val_age_maes.append(val_age_mae)

epochs = np.arange(1, len(val_gender_accuracies) + 1)
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax = ax.flat
# 两张子图组成二维数组，展平为一维，ax[0]是第一张图
ax[0].plot(epochs, val_gender_accuracies, 'bo')
# 横坐标为epochs
ax[1].plot(epochs, val_age_maes, 'r')
ax[0].set_xlabel('Epochs')
ax[1].set_xlabel('Epochs')
ax[0].set_ylabel('Accuracy')
ax[1].set_ylabel('MAE')
ax[0].set_title('Validation Gender Accuracy')
ax[0].set_title('Validation Age Mean-Absolute-Error')
plt.show()

im = cv2.imread('4.jpeg')
im = trn.preprocess_image(im).to(device)
gender, age = model(im)
pred_gender = gender.cpu().detach().numpy()
pred_age = age.cpu().detach().numpy()
im = cv2.imread('4.jpeg')
im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
plt.imshow(im)
plt.show()
print('predicted gender:', np.where(pred_gender[0][0] < 0.5, 'Male', 'Female'), '; Predicted age', int(pred_age[0][0] * 80))
# predicted gender: Female ; Predicted age 26