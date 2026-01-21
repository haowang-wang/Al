import cv2
from pathlib import Path

# 配置
INPUT_DIR = Path(r'F:\visionsee\Al\train')
OUTPUT_DIR = Path(r'./output_images')
ALLOW_SUFFIX = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
FORCE_EXT = '.jpg'  # 输出统一扩展名
QUALITY = 95

# 全局状态
drawing = False
start_pt = (0, 0)
current_img = None
display_img = None
rects = []
save_counter = 0

def gather_single_image(root: Path):
    imgs = sorted([p for p in root.rglob('*') if p.suffix.lower() in ALLOW_SUFFIX])
    if not imgs:
        raise FileNotFoundError('未找到图像')
    if len(imgs) > 1:
        print(f'警告: 发现 {len(imgs)} 张图像, 仅使用第一张: {imgs[0]}')
    return imgs[0]

def next_output_path(base: Path):
    global save_counter
    save_counter += 1
    stem = base.stem
    return OUTPUT_DIR / f"{stem}_{save_counter:04d}{FORCE_EXT}"

def mouse_cb(event, x, y, flags, param):
    global drawing, start_pt, display_img, current_img, rects
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_pt = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        display_img = current_img.copy()
        cv2.rectangle(display_img, start_pt, (x, y), (0, 255, 0), 2)
        for r in rects:
            cv2.rectangle(display_img, (r[0], r[1]), (r[2], r[3]), (255, 255, 255), 2)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, y1 = start_pt
        x2, y2 = x, y
        x_min, x_max = sorted((x1, x2))
        y_min, y_max = sorted((y1, y2))
        h, w = current_img.shape[:2]
        x_min = max(0, min(w - 1, x_min))
        x_max = max(0, min(w, x_max))
        y_min = max(0, min(h - 1, y_min))
        y_max = max(0, min(h, y_max))
        if x_max - x_min > 2 and y_max - y_min > 2:
            rects.append((x_min, y_min, x_max, y_max))
        display_img = current_img.copy()
        for r in rects:
            cv2.rectangle(display_img, (r[0], r[1]), (r[2], r[3]), (255, 255, 255), 2)

def apply_white(img, rect_list):
    out = img.copy()
    for (x1, y1, x2, y2) in rect_list:
        out[y1:y2, x1:x2] = (255, 255, 255)
    return out

def main():
    global current_img, display_img, rects
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        img_path = gather_single_image(INPUT_DIR)
    except Exception as e:
        print(e)
        return

    current_img = cv2.imread(str(img_path))
    if current_img is None:
        print('读取失败')
        return
    display_img = current_img.copy()

    cv2.namedWindow('annot', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('annot', mouse_cb)

    print('操作: 拖动左键画框 | c 清空 | s/Enter 保存一份 | Space 结束 | Esc 退出')

    while True:
        cv2.imshow('annot', display_img)
        key = cv2.waitKey(20) & 0xFF

        if key == 27:  # Esc
            break
        if key == 32:  # Space 结束循环
            print('Space 结束')
            break
        if key in (ord('c'), ord('C')):
            rects = []
            display_img = current_img.copy()
            print('清空')
        elif key in (ord('s'), ord('S'), 13):  # s 或 Enter 保存
            if rects:
                processed = apply_white(current_img, rects)
            else:
                processed = current_img
            out_path = next_output_path(img_path)
            cv2.imwrite(str(out_path), processed, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
            print(f'保存: {out_path}')
            # 准备下一轮
            rects = []
            display_img = current_img.copy()

    cv2.destroyAllWindows()
    print('完成')

if __name__ == '__main__':
    main()