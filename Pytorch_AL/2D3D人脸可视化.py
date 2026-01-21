import face_alignment
import cv2

file = '4.jpeg'
im = cv2.imread(file)
input = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, flip_input=False, device='cpu')
# 创建一个 FaceAlignment 对象 fa，用于进行 2D 人脸关键点检测。flip_input=False 表示不翻转输入图像
preds = fa.get_landmarks(input)[0]
# 调用 get_landmarks 方法对输入图像进行 2D 人脸关键点检测，并获取检测结果。
# get_landmarks 方法返回一个列表，列表中的每个元素对应一张检测到的人脸的关键点坐标。
print(preds.shape)
# (68, 2)
import matplotlib.pyplot as plt
fig,ax = plt.subplots(figsize=(5,5))
plt.imshow(input)
ax.scatter(preds[:,0], preds[:,1], marker='+', c='r')
# 表示所有关键点的 x 坐标，preds[:, 1] 表示所有关键点的 y 坐标，marker='+' 表示使用加号作为散点的标记
plt.show()
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.THREE_D, flip_input=False, device='cpu')
im = cv2.imread(file)
input = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
preds = fa.get_landmarks(input)[0]
import pandas as pd
df = pd.DataFrame(preds)
df.columns = ['x','y','z']
import plotly.express as px
fig = px.scatter_3d(df, x = 'x', y = 'y', z = 'z')
fig.show()
fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.THREE_D, flip_input=False, device='cpu')
im = cv2.imread(file)
input = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
preds = fa.get_landmarks(input)[0]
import pandas as pd
df = pd.DataFrame(preds)
# 为 DataFrame 的列指定列名，分别为 x、y 和 z
df.columns = ['x','y','z']
import plotly.express as px
fig = px.scatter_3d(df, x = 'x', y = 'y', z = 'z')
# 使用 plotly.express 的 scatter_3d 函数创建一个 3D 散点图，将 DataFrame 中的 x、y 和 z 列作为坐标轴。
fig.show()
