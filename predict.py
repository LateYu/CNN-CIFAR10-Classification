"""第五课：读入一张外部图片，复用训练时的类别顺序和标准化规则。"""
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps

from config import MODEL_PATH, ROOT, get_device
from dataset import CLASSES, transform
from model import CNN

# 无参数时优先使用本地测试图，全新克隆的项目使用随附的猫图。
IMAGE_PATH = ROOT / "images/test.jpg"
if not IMAGE_PATH.is_file():
    IMAGE_PATH = ROOT / "images/test2.png"
if not IMAGE_PATH.is_file():
    IMAGE_PATH = ROOT / "images/cat.jpg"


def load_model(path=MODEL_PATH):
    # state_dict 只保存参数，所以先搭建与训练时一致的空网络。
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少权重 {path}，请先运行 train.py 或放入原版最佳权重。")
    model = CNN()
    # 先映射到 CPU，其他电脑保存的 GPU 权重也能读。只加载可信来源的文件。
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(get_device()).eval()  # 关闭 Dropout，避免相同图片每次随机丢弃不同特征。


def predict_top3(model, image_path):
    with Image.open(image_path) as image:
        # 手机照片有时用 EXIF 记录旋转方向。灰度图或透明 PNG 也要统一为三个通道。
        image = ImageOps.exif_transpose(image).convert("RGB")
        # 三次池化后必须得到 4×4，才能连接 2048 维全连接层。
        image = image.resize((32, 32), Image.Resampling.BILINEAR)
        batch = transform(image).unsqueeze(0)  # [3,32,32] → [1,3,32,32]
    model.eval()
    with torch.no_grad():
        # 跟随传入模型的实际设备，避免输入在 CPU、权重在 GPU。
        logits = model(batch.to(next(model.parameters()).device))
        # dim=1 沿十个类别计算。排名本身不依赖 Softmax，展示相对分数时才需要它。
        values, indices = logits.softmax(dim=1)[0].topk(3)
    return [(CLASSES[i], v) for i, v in zip(indices.tolist(), values.tolist())]


def predict_image(model, image_path):
    """保留原函数的返回格式，旧调用仍得到 (类别名, 分数)。"""
    return predict_top3(model, image_path)[0]


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(IMAGE_PATH)
    if len(sys.argv) == 1 and not path.is_file():
        path = Path(input("请输入图片路径，再按回车：").strip().strip("\"'")).expanduser()
    if not path.is_file():
        raise SystemExit(f"图片不存在：{path}")
    if not Path(MODEL_PATH).is_file():
        raise SystemExit("请先运行 train.py，或把已有的 best_model.pth 放入 outputs。")
    for name, score in predict_top3(load_model(), path):
        print(f"{name}  {score:.2%}")
    print("仅在十类中比较，模型分数不代表实际正确率。")
