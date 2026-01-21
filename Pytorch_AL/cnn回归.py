import torch.nn as nn
import torch
from torchvision import transforms, models
import numpy as np, pandas as pd, os, glob
import cv2
import matplotlib.pyplot as plt
import glob
from torch.utils.data import DataLoader, Dataset
import copy

device = 'cuda' if torch.cuda.is_available() else 'cpu'
root_dir = 'P1_Facial_Keypoints-master/data/training/'
all_img_paths = glob.glob(os.path.join(root_dir, '*.jpg'))
# 图片路径
data = pd.read_csv('C:/Users/sdysy/Desktop/visionsee/Pytorch_AL/P1_Facial_Keypoints-master/data/training_frames_keypoints.csv')
# 标签路径
class FacesData(Dataset):
    def __init__(self, df):
        super(FacesData).__init__()
# 当父类的 __init__ 方法 包含需要执行的初始化逻辑 时，子类必须调用 super()
#  而 Dataset 父类不属于这种情况，因为它的 __init__ 方法没有实际内容。
# 父类Dataset的唯一要求是子类实现__len__和__getitem__
        self.df = df
# 将外部传入的参数df赋值给类的实例变量self.df，使得该变量可以在类的所有方法中被访问和使用
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])
        #这个归一化不是自动的，得自己方法调用
        #通过标准化处理，能够使数据的均值为 0，标准差为 1，这有助于模型更好地学习特征，减少数据分布差异对模型训练的影响
    def __len__(self):
        return len(self.df)
    def __getitem__(self, ix):
        img_path = 'P1_Facial_Keypoints-master/data/training/' + self.df.iloc[ix,0]
        # 数据框.iloc[行索引, 列索引]，按位置（从 0 开始）获取数据框中的值。
        # 从数据框 self.df 中获取第 ix 行、第 0 列的文件名（如 00001.jpg）
        img = cv2.imread(img_path)/255.
        kp = copy.deepcopy(self.df.iloc[ix,1:].tolist())
        # 获取第ix行数据中除文件名外的所有关键点坐标（从第 1 列到最后一列），并转换为列表
        kp_x = (np.array(kp[0::2])/img.shape[1]).tolist()
        # kp[0::2]：切片操作，获取列表中索引为 0、2、4... 的元素
        # img.shape[1]是图像宽度
        kp_y = (np.array(kp[1::2])/img.shape[0]).tolist()
        kp2 = kp_x + kp_y
        # 合并 x 坐标和 y 坐标列表
        kp2 = torch.tensor(kp2)
        img = self.preprocess_input(img)
        return img, kp2
    def preprocess_input(self, img):
        img = cv2.resize(img, (224,224))
        img = torch.tensor(img).permute(2,0,1)
        img = self.normalize(img).float()
        return img.to(device)
    def load_img(self, ix):
        img_path = 'P1_Facial_Keypoints-master/data/training/' + self.df.iloc[ix,0]
        img = cv2.imread(img_path)
        img =cv2.cvtColor(img, cv2.COLOR_BGR2RGB)/255.
        img = cv2.resize(img, (224,224))
        return img
# load_img的意义是因为模型只接受浮点数
#plt.show接收0-1的归一化浮点数
from sklearn.model_selection import train_test_split

train, test = train_test_split(data, test_size=0.2, random_state=101)
# 这个是把data划分为数据集和测试集,按8:1比例,固定随机种子,就是每次划分的一样,101没有意义
train_dataset = FacesData(train.reset_index(drop=True))
# 按照标签train的顺序重新排序数据集,并打破索引,使之重新连续
test_dataset = FacesData(test.reset_index(drop=True))

train_loader = DataLoader(train_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

def get_model():
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT).to(device)
    for param in model.parameters():
        param.requires_grad = False
    model.avgpool = nn.Sequential(nn.Conv2d(512,512,3),
                nn.MaxPool2d(2),
                nn.Flatten())
    model.classifier = nn.Sequential(
                nn.Linear(2048, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, 136),
                nn.Sigmoid())
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    return model.to(device), criterion, optimizer
model, criterion, optimizer = get_model()
def train_batch(img, kps, model, optimizer, criterion):
    model.train()
    optimizer.zero_grad()
    _kps = model(img.to(device))
    loss = criterion(_kps, kps.to(device))
    loss.backward()
    optimizer.step()
    return loss
@torch.no_grad()
def validate_batch(img, kps, model, criterion):
    model.eval()
    _kps = model(img.to(device))
    loss = criterion(_kps, kps.to(device))
    return _kps, loss
train_loss, test_loss = [], []
n_epochs = 50

for epoch in range(n_epochs):
    print(f" epoch {epoch+ 1}/50")
    epoch_train_loss, epoch_test_loss = 0, 0
    for ix, (img,kps) in enumerate(train_loader):
        loss = train_batch(img, kps, model, optimizer, criterion)
        epoch_train_loss += loss.item()
    epoch_train_loss /= (ix+1)

    for ix,(img,kps) in enumerate(test_loader):
        ps, loss = validate_batch(img, kps, model, criterion)
        epoch_test_loss += loss.item()
    epoch_test_loss /= (ix+1)

    train_loss.append(epoch_train_loss)
    test_loss.append(epoch_test_loss)
epochs = np.arange(50)+1
# 0-50等差数列
import matplotlib.pyplot as plt
plt.plot(epochs, train_loss, 'bo', label='Training loss')
plt.plot(epochs, test_loss, 'r', label='Test loss')
plt.title('Training and Test loss over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()
ix = 20
plt.figure(figsize=(10,10))
plt.subplot(121)
plt.title('Original image')
im = test_dataset.load_img(ix)
plt.imshow(im)
plt.grid(False)
plt.subplot(122)
plt.title('Image with facial keypoints')
x, _ = test_dataset[ix]
plt.imshow(im)
kp = model(x[None]).flatten().detach().cpu()
plt.scatter(kp[:68]*224, kp[68:]*224, c='r')
# scatter 函数绘制散点图，通常用于可视化面部关键点数据。

# c='r':color=red
plt.grid(False)
plt.show()
