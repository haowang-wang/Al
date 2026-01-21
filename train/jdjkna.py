import random
from pathlib import Path
import shutil
import csv

# ================== 配置 ==================
INPUT_DIR = Path('F:/visionsee/Al/train/aug_images')      # 原始图像所在目录
OUTPUT_DIR = Path('./dataset_split')    # 输出根目录
TRAIN_SUB = 'train'
VAL_SUB = 'val'
ALLOW_SUFFIX = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
TRAIN_RATIO = 0.8          # 8:2
SHUFFLE_SEED = 42
MOVE_FILES = False         # True=移动; False=复制
RENAME_PREFIX = 'img_'     # 重命名前缀
START_INDEX = 1            # 起始编号
WRITE_MAPPING = True       # 是否写出映射表
MAPPING_CSV = 'mapping.csv'
# ==========================================

def list_images(root: Path):
    return sorted([p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ALLOW_SUFFIX])

def ensure_dirs():
    (OUTPUT_DIR / TRAIN_SUB).mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / VAL_SUB).mkdir(parents=True, exist_ok=True)

def split_indices(n, train_ratio):
    k = int(n * train_ratio)
    return k

def main():
    if not INPUT_DIR.exists():
        print('输入目录不存在')
        return
    imgs = list_images(INPUT_DIR)
    if not imgs:
        print('未找到图像')
        return

    random.seed(SHUFFLE_SEED)
    random.shuffle(imgs)

    ensure_dirs()
    train_cut = split_indices(len(imgs), TRAIN_RATIO)

    mapping_rows = []
    counter = START_INDEX

    for i, src in enumerate(imgs):
        subset = TRAIN_SUB if i < train_cut else VAL_SUB
        ext = src.suffix.lower()
        new_name = f"{RENAME_PREFIX}{counter:05d}{ext}"
        dst = OUTPUT_DIR / subset / new_name

        if MOVE_FILES:
            shutil.move(str(src), str(dst))
        else:
            shutil.copy2(str(src), str(dst))

        mapping_rows.append([str(src), f"{subset}/{new_name}"])
        counter += 1

    if WRITE_MAPPING:
        with open(OUTPUT_DIR / MAPPING_CSV, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['orig_path', 'new_relative_path'])
            writer.writerows(mapping_rows)

    print(f"总数: {len(imgs)} -> train: {train_cut}, val: {len(imgs)-train_cut}")
    print('完成')

if __name__ == '__main__':
    main()