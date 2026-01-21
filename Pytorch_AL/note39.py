#往生成器里输噪声，噪声是满足正态分布且在一定范围内的，不是无中生有，它是在一定范围内变化滑动，控制变量
# 但有2个关键点：
# 1.相同的噪声每次生成的图片是一样，这说明生成器已经跟噪声的维度形成了对应关系
# 2.随着生成器的进步，噪声的不同维度对应生成图片的不同图中，比如某个维度控制着数字的粗度
import torch
from torch import nn
from torch import optim
from matplotlib import pyplot as plt
import numpy as np
from torchvision.utils import make_grid
device = "cuda" if torch.cuda.is_available() else "cpu"

from torchvision.datasets import MNIST
from torchvision import transforms
transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,))
])

data_loader = torch.utils.data.DataLoader(MNIST('MNIST/', train=True, download=True, transform=transform),batch_size=128, shuffle=True, drop_last=True)
#分类器(全连接层)：干成一维就是为了只保留决定判断结果的特征
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 1024),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.model(x)
from torchsummary import summary
discriminator = Discriminator().to(device)
print(summary(discriminator, (1,784)))

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(100, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 784),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)
generator = Generator().to(device)
print(summary(generator, (1,100)))
# 生成器的噪声向量决定了生成图片的多样性和潜在空间的容量。
# 如果维度太低（比如2、5、10），生成器能“变化”的空间很小，难以生成丰富多变的图片。
# 如果维度太高（比如1000），网络会更难训练，且会出现“无效维度”，学习效率低下。
# 经验之谈和学术惯例
# 100维是经验上在MNIST、CIFAR10、CelebA等任务里能很好均衡“多样性”和“可训练性”的选择。
# 最早的GAN论文（如DCGAN）就使用了100维，后来很多教程、论文也沿用类似设定。
# 与图片复杂度匹配
# MNIST和CIFAR10等图片较简单（28x28、32x32），100维z空间已经能描述绝大多数风格、数字、粗细、旋转等信息。
# 更复杂的图片（比如高清人脸），有时会用128、256甚至更高维度。
def noise(size):
    n = torch.randn(size, 100)
    return n.to(device)
def discriminator_train_step(real_data, fake_data, loss, d_optimizer):

    d_optimizer.zero_grad()
    prediction_real = discriminator(real_data)
    error_real = loss(prediction_real, torch.ones(len(real_data), 1).to(device))
    error_real.backward()

    prediction_fake = discriminator(fake_data)
    error_fake = loss(prediction_fake, torch.zeros(len(fake_data), 1).to(device))
    error_fake.backward()
    d_optimizer.step()
    return error_real + error_fake
def generator_train_step(real_data, fake_data, loss, g_optimizer):
    g_optimizer.zero_grad()
    prediction = discriminator(fake_data)
    error = loss(prediction, torch.ones(len(real_data), 1).to(device))
    error.backward()
    g_optimizer.step()
    return error
discriminator = Discriminator().to(device)
generator = Generator().to(device)
d_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002)
g_optimizer = optim.Adam(generator.parameters(), lr=0.0002)
loss = nn.BCELoss()
num_epochs = 200

d_loss_epoch = []
g_loss_epoch = []
for epoch in range(num_epochs):
    d_loss_items = []
    g_loss_items = []
    for i, (images, _) in enumerate(data_loader):
        real_data = images.view(len(images), -1).to(device)
        # 1. 生成噪声
        z = torch.randn(len(real_data), 100).to(device)  # 假设噪声维度为100
        # 2. 生成假图片
        fake_data = generator(z)
        # 3. 训练判别器
        d_loss = discriminator_train_step(real_data, fake_data.detach(), loss, d_optimizer)
        d_loss_items.append(d_loss.item())
        # 4. 训练生成器
        # 重新生成一组噪声用于生成器训练（也可以直接用上面z）
        z = torch.randn(len(real_data), 100).to(device)
        fake_data = generator(z)
        #这里的误差是判别器对生成器的判别结果与真实值算的误差，误差减小，生成器误导能力变强，但判别器自身也在不断变强
        g_loss = generator_train_step(real_data,fake_data, loss, g_optimizer)
        g_loss_items.append(g_loss.item())
    d_loss_epoch.append(np.average(d_loss_items))
    g_loss_epoch.append(np.average(g_loss_items))
epochs = np.arange(num_epochs)+1
plt.plot(epochs, d_loss_epoch, 'bo', label='Discriminator Training loss')
plt.plot(epochs, g_loss_epoch, 'r-', label='Generator Training loss')
plt.title('Training and Test loss over increasing epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid('off')
plt.show()
z = torch.randn(64, 100).to(device)
sample_images = generator(z).data.cpu().view(64, 1, 28, 28)
grid = make_grid(sample_images, nrow=8, normalize=True)
plt.imshow(grid.cpu().detach().permute(1,2,0), cmap='gray')
plt.show()
