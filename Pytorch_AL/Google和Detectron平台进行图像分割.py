import pandas as pd

from glob import glob
import os
import numpy as np
import cv2

# 1. 指定需要的类别，并全部转为小写列表
required_classes = 'person,dog,bird,car,elephant,football,jug,laptop,Mushroom,Pizza,Rocket,Shirt,Traffic sign,Watermelon,Zebra'
required_classes = [c for c in required_classes.lower().split(',')]  # 转为小写并分割为列表

# 2. 读取类别字典文件dict.csv，筛选出需要的类别
classes = pd.read_csv('dict.csv', header=None)         # 读取类别字典表，不读表头，就是每一列的名字不要了
classes.columns = ['class','class_name']               # 添加表头（class为id，class_name为名称）
classes = classes[classes['class_name'].map(lambda x: x in required_classes)]  # 只保留我们需要的类别
# .map会对列的每一个元素执行括号里的函数，即判断列里面每一个元素是不是我要的类别，返回True or Faulse
# class是pandas的，不能当数组看，保留True的行

# 3. 读取目标检测分割标注数据
df = pd.read_csv('train-annotations-object-segmentation.csv')  # 读取标注文件

# 4. 合并标注和类别表，只保留所需类别的数据
data = pd.merge(df, classes, left_on='LabelName', right_on='class')  # 按类别id合并，保留需要的类别数据

# 5. 对每个类别采样最多2000张图片
subset_data = data.groupby('class_name').agg({'ImageID': lambda x: list(x)[:2000]})  # 每类最多2000图片
subset_data = ([y for x in subset_data.ImageID.tolist() for y in x])  # 展平成一维图片id列表
subset_data = data[data['ImageID'].map(lambda x: x in subset_data)]   # 标注数据中只保留采样图片

# 6. 获取子集mask路径列表
subset_masks = subset_data['MaskPath'].tolist() # 得到采样数据对应的mask路径
if not os.path.exists('masks'):
    os.mkdir('masks')  # 若masks文件夹不存在则新建

# 7. 定义获取文件名的函数
def fname(file):
    return file.split('/')[-1]   # 获取文件名（去掉路径）

# 8. 从train-masks-0~f/目录收集需要的mask文件，并移动到masks/文件夹下
for c in '0123456789abcdef':
    tmp_mask = 'train-masks-{}/*.png'.format(c)   # 构造当前子目录下所有png mask的glob表达式
    tmp_masks = glob(tmp_mask)      # 找到所有该目录下的mask文件
    items = [(m, fname(m)) for m in tmp_masks]  # 生成（完整路径, 文件名）元组列表
    items = [(i,j) for (i,j) in items if j in subset_masks]  # 只保留属于采样子集的mask
    for i,j in items:
        os.rename(i, f'masks/{j}')   # 把需要的mask文件移动到masks/文件夹下
masks = glob('masks/*.png')          # 得到masks目录下所有mask文件的完整路径

masks = [fname(mask) for mask in masks] # 转成文件名列表

# 9. 再次筛选，只保留mask存在的标注
subset_data = subset_data[subset_data['MaskPath'].map(lambda x: x in masks)] # 标注数据只保留有实际mask文件的项
subset_imageIds = subset_data['ImageID'].tolist()   # 获得剩余图片id列表

from openimages.download import _download_images_by_id

# 10. 下载子集图片到images目录
if not os.path.exists('images'):
    os.makedirs('images')   # 创建images目录

_download_images_by_id(subset_imageIds, 'train', './images/')  # 下载图片到images目录
import zipfile
# 11. 打包图片、mask、标注和类别文件成data.zip，方便后续使用或传输
files = glob('images/*.jpg') + glob('masks/*.png') + ['train-annotations-object-segmentation.csv', 'dict.csv']  # 需打包的文件
with zipfile.ZipFile('data.zip','w') as zipme:
    for file in files:
        zipme.write(file, compress_type=zipfile.ZIP_DEFLATED)  # 压缩写入zip

# 12. 创建train目录，将images和masks目录分别重命名为myData和annotations
if not os.path.exists('train'):
    os.makedirs('train')
os.rename('images', 'train/myData')      # images目录重命名为train/myData
os.rename('masks', 'train/annotations')  # masks目录重命名为train/annotations
import datetime

# 13. 构建COCO数据集结构的信息部分
INFO = {
    "description": "MyData2023",            # 描述
    "url": "None",                          # 官方网址
    "version": "1.0",                       # 版本
    "year": 2023,                           # 年份
    "contributor": "sizhky",                # 贡献者
    "date_created": datetime.datetime.utcnow().isoformat(' ')  # COCO格式要求的数据集创建时间
}

LICENSES = [
    {
        "id": 1,
        "name": "MIT"
    }
]

# 14. 构建COCO类别信息，id从1开始
CATEGORIES = [{'id': id+1, 'name': name.replace('/',''), 'supercategory': 'none'}
              for id,(_,(name, clss_name)) in enumerate(classes.iterrows())]  # 生成类别字典列表
from pycococreatortools import pycococreatortools
from os import listdir
from os.path import isfile, join
from PIL import Image

# 15. 初始化COCO输出结构
coco_output = {
    "info": INFO,
    "licenses": LICENSES,
    "categories": CATEGORIES,
    "images": [],
    "annotations": []
}
ROOT_DIR = "train"
IMAGE_DIR, ANNOTATION_DIR = 'train/myData/', 'train/annotations/'
image_files = [f for f in listdir(IMAGE_DIR) if isfile(join(IMAGE_DIR, f))]           # 获取图片文件名列表
annotation_files = [f for f in listdir(ANNOTATION_DIR) if isfile(join(ANNOTATION_DIR, f))] # 获取mask文件名列表
image_id = 1

# 16. 遍历图片文件，生成COCO格式的image信息并添加进coco_output
for image_filename in image_files:
    image = Image.open(IMAGE_DIR + '/' + image_filename)   # 打开图片
    image_info = pycococreatortools.create_image_info(image_id, os.path.basename(image_filename), image.size) # COCO格式的图片信息
    coco_output["images"].append(image_info)  # 添加到coco_output
    image_id = image_id + 1

# 17. 定义辅助函数获取文件主名（去掉后缀）
def stem(filename):
    return filename.split('.')[0]

# 18. 遍历标注文件，生成COCO格式的annotation信息
segmentation_id = 1
for annotation_filename in annotation_files:
    # 找到与annotation文件对应的image的id
    image_id = [f for f in coco_output['images'] if stem(f['file_name']) == annotation_filename.split('_')[0]][0]['id']
    # 获取类别id
    class_id = [x['id'] for x in CATEGORIES if x['name'] in annotation_filename][0]
    category_info = {'id': class_id, 'is_crowd': 'crowd' in image_filename}
    # 读取mask为二值图像
    binary_mask = np.asarray(Image.open(f'{ANNOTATION_DIR}/{annotation_filename}').convert('1')).astype(np.uint8)

    annotation_info = pycococreatortools.create_annotation_info(
        segmentation_id,                   # 分割实例id
        image_id,                          # 图片对应id
        category_info,                     # 类别信息
        binary_mask,                       # 二值mask
        image.size,                        # 图片尺寸
        tolerance=2                        # 多边形拟合容忍度
    )

    if annotation_info is not None:
        coco_output["annotations"].append(annotation_info)  # 添加annotation
        segmentation_id = segmentation_id + 1

# 19. 更新categories，确保类别与classes一致
coco_output['categories'] = [
    {'id': id+1, 'name': clss_name, 'supercategory': 'none'}
    for id,(_,(name, clss_name)) in enumerate(classes.iterrows())
]

import json
# 20. 保存最终的COCO标注文件为images.json
with open('images.json', 'w') as output_json_file:
    json.dump(coco_output, output_json_file)

from detectron2 import model_zoo
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.engine import DefaultTrainer
required_classes = 'person,dog,bird,car,elephant,football,jug,laptop,Mushroom,Pizza,Rocket,Shirt,Traffic sign,Watermelon,Zebra'
required_classes = [c.lower() for c in required_classes.lower().split(',')]

cclasses = pd.read_csv('dict.csv', header=None)
classes.columns = ['class','class_name']
classes = classes[classes['class_name'].map(lambda x: x in required_classes)]
from detectron2.data.datasets import register_coco_instances
register_coco_instances("dataset_train", {}, "images.json", "train/myData")
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
cfg.DATASETS.TRAIN = ("dataset_train",)
cfg.DATASETS.TEST = ()
cfg.DATALOADER.NUM_WORKERS = 2
cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url("COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml") # pretrained weights
cfg.SOLVER.IMS_PER_BATCH = 2
cfg.SOLVER.BASE_LR = 0.00025 # pick a good LR
cfg.SOLVER.MAX_ITER = 8000 # instead of epochs, we train on 5000 batches
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 512
cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(classes)
os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
trainer = DefaultTrainer(cfg)
trainer.resume_or_load(resume=True)
trainer.train()
import shutil
import random
from matplotlib import pyplot as plt
shutil.copy('output/model_final.pth', 'output/trained_model.pth')
cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, "trained_model.pth")
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.25
predictor = DefaultPredictor(cfg)
from detectron2.utils.visualizer import ColorMode
files = glob('train/myData/*.jpg')
for _ in range(40):
    im = cv2.imread(random.choice(files))
    outputs = predictor(im)
    v = Visualizer(im[:, :, ::-1],
                    scale=0.5,
                    metadata=MetadataCatalog.get("dataset_train"),
                    instance_mode=ColorMode.IMAGE_BW
    )

    out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
    plt.imshow(out.get_image())
    plt.show()

