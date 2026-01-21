import cv2
import numpy as np
from pathlib import Path
import random

# 目录配置
INPUT_DIR = Path('./output_images')
OUTPUT_DIR = Path('./aug_images')

# 基础过滤
ALLOW_SUFFIX = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

# 随机复合增强数量
AUG_PER_IMAGE = 5

# 旋转 / 亮度 / 对比度 / 模糊 / 噪声 配置
RANDOM_ROTATE_DEG = (-12, 12)
BRIGHT_DELTA = (-40, 40)
CONTRAST_RANGE = (0.7, 1.4)
GAUSS_BLUR_KERNELS = [0, 3, 5]  # 0 表示不模糊
ADD_NOISE_PROB = 0.4

# 纯平移增强配置（单独输出，不叠加其它增强）
ENABLE_PURE_TRANSLATE = True
SHIFT_X_RANGE = (-40, 40)   # 水平平移像素范围
SHIFT_Y_RANGE = (-30, 30)   # 垂直平移像素范围
PURE_H_TRANS = 3            # 纯水平平移生成份数
PURE_V_TRANS = 3            # 纯竖直平移生成份数
BORDER_MODE = cv2.BORDER_REPLICATE  # 可改 cv2.BORDER_CONSTANT
BORDER_CONSTANT_VALUE = (255, 255, 255)  # 当使用 CONSTANT 时生效

SEED = 42
random.seed(SEED)

def list_images(root: Path):
    return sorted([p for p in root.rglob('*') if p.suffix.lower() in ALLOW_SUFFIX])

def rand_rotate(img):
    angle = random.uniform(*RANDOM_ROTATE_DEG)
    if abs(angle) < 1:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def rand_flip(img):
    mode = random.choice([None, 0, 1, -1])  # None=不翻；0=垂直；1=水平；-1=水平+垂直
    if mode is None:
        return img
    return cv2.flip(img, mode)

def rand_brightness_contrast(img):
    beta = random.randint(*BRIGHT_DELTA)
    alpha = random.uniform(*CONTRAST_RANGE)
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

def rand_blur(img):
    k = random.choice(GAUSS_BLUR_KERNELS)
    if k and k > 0:
        return cv2.GaussianBlur(img, (k, k), 0)
    return img

def rand_noise(img):
    if random.random() > ADD_NOISE_PROB:
        return img
    h, w, c = img.shape
    noise = np.random.normal(0, 12, (h, w, c)).astype(np.float32)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out

def augment_once(img):
    out = img
    funcs = [rand_flip, rand_rotate, rand_brightness_contrast, rand_blur, rand_noise]
    random.shuffle(funcs)
    for f in funcs:
        out = f(out)
    return out

# ========== 新增：纯平移函数 ==========
def translate(img, dx=0, dy=0):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=BORDER_MODE,
        borderValue=BORDER_CONSTANT_VALUE
    )

def random_horizontal_translate(img):
    dx = random.randint(*SHIFT_X_RANGE)
    if dx == 0:
        dx = SHIFT_X_RANGE[1] if dx == 0 and SHIFT_X_RANGE[1] != 0 else SHIFT_X_RANGE[0]
    return translate(img, dx=dx, dy=0), dx

def random_vertical_translate(img):
    dy = random.randint(*SHIFT_Y_RANGE)
    if dy == 0:
        dy = SHIFT_Y_RANGE[1] if dy == 0 and SHIFT_Y_RANGE[1] != 0 else SHIFT_Y_RANGE[0]
    return translate(img, dx=0, dy=dy), dy

def save_image(path: Path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)

def main():
    if not INPUT_DIR.exists():
        print('输入目录不存在')
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    imgs = list_images(INPUT_DIR)
    if not imgs:
        print('未找到图像')
        return

    for idx, p in enumerate(imgs, 1):
        img = cv2.imread(str(p))
        if img is None:
            print(f'跳过读取失败: {p}')
            continue

        stem = p.stem
        ext = p.suffix.lower()

        # 随机复合增强
        for i in range(1, AUG_PER_IMAGE + 1):
            aug = augment_once(img)
            out_name = f"{stem}_aug{i:02d}{ext}"
            save_image(OUTPUT_DIR / out_name, aug)

        # 纯平移增强
        if ENABLE_PURE_TRANSLATE:
            # 水平
            for i in range(1, PURE_H_TRANS + 1):
                h_img, dx = random_horizontal_translate(img)
                out_name = f"{stem}_hshift{i:02d}_dx{dx:+d}{ext}"
                save_image(OUTPUT_DIR / out_name, h_img)
            # 竖直
            for i in range(1, PURE_V_TRANS + 1):
                v_img, dy = random_vertical_translate(img)
                out_name = f"{stem}_vshift{i:02d}_dy{dy:+d}{ext}"
                save_image(OUTPUT_DIR / out_name, v_img)

        print(f"[{idx}/{len(imgs)}] {p.name} -> 随机增强 {AUG_PER_IMAGE} + 水平 {PURE_H_TRANS} + 竖直 {PURE_V_TRANS}")

    print('完成')

if __name__ == '__main__':
    main()