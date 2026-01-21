import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

device = 'cuda' if torch.cuda.is_available() else 'cpu'
data_folder = './data/FMNIST'

val_fmnist = datasets.FashionMNIST(data_folder, download=True, train=False)
val_images = val_fmnist.data
val_targets = val_fmnist.targets

class FMNISTDataset(Dataset):
    def __init__(self, x, y):
        x = x.float()/255
        x = x.view(-1,28*28)
        self.x, self.y = x, y
    def __getitem__(self, ix):
        x, y = self.x[ix], self.y[ix]
        return x.to(device), y.to(device)
    def __len__(self):
        return len(self.x)

def get_data():
    val = FMNISTDataset(val_images, val_targets)
    val_dl = DataLoader(val, batch_size=len(val_images), shuffle=False)
    return  val_dl

# 初始化模型（与训练时结构完全一致）
model = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(28 * 28, 1000),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(1000, 10)
).to(device)

# 加载状态字典（键名匹配）
model.load_state_dict(torch.load("testmodel.pth", map_location=device))
model.eval()

val_dl = get_data()
preds = []
for px in range(-5,6):
    img = val_images[12]/255.
    img = img.view(28, 28)
    img2 = np.roll(img, px, axis=1)
    img3 = torch.Tensor(img2).view(28*28).to(device)
    np_output = model(img3).cpu().detach().numpy()
    preds.append(np.exp(np_output)/np.sum(np.exp(np_output)))

import seaborn as sns

fig, ax = plt.subplots(1,1, figsize=(12,10))
plt.title('Probability of each class for various translations')
sns.heatmap(np.array(preds), annot=True, ax=ax, fmt='.2f', xticklabels=val_fmnist.classes, yticklabels=[str(i)+str(' pixels') for i in range(-5,6)], cmap='gray')
# sns.heatmap() 是 seaborn 库中的函数，用于绘制热力图。
plt.show()

# for ix, batch in enumerate(iter(val_dl)):
#     x, y = batch
#     with torch.no_grad():
#         output = model(x)
#         probabilities = torch.softmax(output, dim=1).cpu().numpy()
#         for i in range(len(probabilities)):
#             print(f"第 {i+1} 张图片的各分类概率：")
#             for cls, prob in zip(val_fmnist.classes, probabilities[i]):
#                 print(f"{cls}: {prob:.4f}")
#             print(f"\n预测类别：{val_fmnist.classes[np.argmax(probabilities[i])]}")
#             print("-" * 30)



