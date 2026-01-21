import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
import joblib

# 1. 加载数据
lines = np.loadtxt('USA_Housing.csv', delimiter=',', dtype='str')
header = lines[0]
lines = lines[1:].astype(float)
print('数据特征：', ', '.join(header[:-1]))
print('数据标签：', header[-1])
print('数据总条数：', len(lines))

# 2. 划分训练集与测试集
ratio = 0.8
split = int(len(lines) * ratio)
np.random.seed(0)
lines = np.random.permutation(lines)
train, test = lines[:split], lines[split:]

# 3. 数据归一化
scaler = StandardScaler()
scaler.fit(train)
train = scaler.transform(train)
test = scaler.transform(test)

# 4. 划分输入和标签
x_train, y_train = train[:, :-1], train[:, -1].flatten()
x_test, y_test = test[:, :-1], test[:, -1].flatten()

# 5. 最小二乘法
X = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=-1)
theta = np.linalg.inv(X.T @ X) @ X.T @ y_train
print('最小二乘回归系数：', theta)
X_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=-1)
y_pred = X_test @ theta
rmse_loss = np.sqrt(np.square(y_test - y_pred).mean())
print('最小二乘RMSE：', rmse_loss)

# 6. sklearn线性回归
linreg = LinearRegression()
linreg.fit(x_train, y_train)
print('sklearn回归系数：', linreg.coef_, linreg.intercept_)
y_pred = linreg.predict(x_test)
rmse_loss = np.sqrt(np.square(y_test - y_pred).mean())
print('sklearn RMSE：', rmse_loss)

# 7. 批量生成器
def batch_generator(x, y, batch_size, shuffle=True):
    batch_count = 0
    if shuffle:
        idx = np.random.permutation(len(x))
        x = x[idx]
        y = y[idx]
    while True:
        start = batch_count * batch_size
        end = min(start + batch_size, len(x))
        if start >= end:
            break
        batch_count += 1
        yield x[start: end], y[start: end]

# 8. 随机梯度下降SGD
def SGD(num_epoch, learning_rate, batch_size):
    X = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=-1)
    X_test = np.concatenate([x_test, np.ones((len(x_test), 1))], axis=-1)
    theta = np.random.normal(size=X.shape[1])
    train_losses = []
    test_losses = []
    for i in range(num_epoch):
        batch_g = batch_generator(X, y_train, batch_size, shuffle=True)
        train_loss = 0
        for x_batch, y_batch in batch_g:
            grad = x_batch.T @ (x_batch @ theta - y_batch)
            theta = theta - learning_rate * grad / len(x_batch)
            train_loss += np.square(x_batch @ theta - y_batch).sum()
        train_loss = np.sqrt(train_loss / len(X))
        train_losses.append(train_loss)
        test_loss = np.sqrt(np.square(X_test @ theta - y_test).mean())
        test_losses.append(test_loss)
    print('SGD回归系数：', theta)
    return theta, train_losses, test_losses

# 9. 训练与可视化
num_epoch = 20
learning_rate = 0.01
batch_size = 32
np.random.seed(0)
_, train_losses, test_losses = SGD(num_epoch, learning_rate, batch_size)

plt.plot(np.arange(num_epoch), train_losses, color='blue', label='train loss')
plt.plot(np.arange(num_epoch), test_losses, color='red', ls='--', label='test loss')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.legend()
plt.show()

# 10. 不同学习率对比
_, loss1, _ = SGD(num_epoch=num_epoch, learning_rate=0.1, batch_size=batch_size)
_, loss2, _ = SGD(num_epoch=num_epoch, learning_rate=0.001, batch_size=batch_size)
plt.plot(np.arange(num_epoch), loss1, color='blue', label='lr=0.1')
plt.plot(np.arange(num_epoch), train_losses, color='red', ls='--', label='lr=0.01')
plt.plot(np.arange(num_epoch), loss2, color='green', ls='-.', label='lr=0.001')
plt.xlabel('Epoch')
plt.ylabel('RMSE')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.legend()
plt.show()

# 11. 大学习率log曲线
_, loss3, _ = SGD(num_epoch=num_epoch, learning_rate=1.5, batch_size=batch_size)
print('最终损失：', loss3[-1])
plt.plot(np.arange(num_epoch), np.log(loss3), color='blue', label='lr=1.5')
plt.xlabel('Epoch')
plt.ylabel('log RMSE')
plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
plt.legend()
plt.show()

# 保存theta参数
np.save('theta.npy', theta)

# 保存scaler
joblib.dump(scaler, 'scaler.save')
