"""第五课：读入一张外部图片，复用训练时的类别顺序和标准化规则。"""
import argparse
from pathlib import Path

import torch
from PIL import Image, ImageOps

from config import ROOT, get_device, select_weights
from experiments import RELEASE, run_cli
from dataset import CLASSES, transform
from model import CNN

# 无参数时优先使用本地测试图，全新克隆的项目使用随附的猫图。
IMAGE_PATH = ROOT / "images/test.jpg"
if not IMAGE_PATH.is_file():
    IMAGE_PATH = ROOT / "images/test2.png"
if not IMAGE_PATH.is_file():
    IMAGE_PATH = ROOT / "images/cat.jpg"


def load_model(path=None):
    # state_dict 只保存参数，所以先搭建与训练时一致的空网络。
    path = select_weights(path)
    if not path.is_file():
        raise FileNotFoundError(f"缺少权重 {path}，请运行 python train.py 或从 {RELEASE} 下载 best_model.pth 到 weights/，也可用 --weights 指定路径。")
    model = CNN()
    # 先映射到 CPU，其他电脑保存的 GPU 权重也能读。只加载可信来源的文件。
    try:
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    except Exception as exc:
        # 不同 PyTorch 版本对截断文件和错误格式抛出的异常类型不同。
        raise ValueError(f"权重读取失败：{path}。请核对文件完整性和模型结构，或重新下载 {RELEASE}") from exc
    return model.to(get_device()).eval()  # 关闭 Dropout，避免相同图片每次随机丢弃不同特征。


def predict_topk(model, image_path, k):
    with Image.open(image_path) as image:
        return classify(model, image, k)


def classify(model, image, k=len(CLASSES)):
    """网页与命令行使用相同的 RGB 转换、缩放和标准化。"""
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
        values, indices = logits.softmax(dim=1)[0].topk(k)
    return [(CLASSES[i], v) for i, v in zip(indices.tolist(), values.tolist())]


def predict_top3(model, image_path):
    return predict_topk(model, image_path, 3)


def predict_image(model, image_path):
    """保留原函数的返回格式，旧调用仍得到 (类别名, 分数)。"""
    return predict_top3(model, image_path)[0]


def main():
    parser = argparse.ArgumentParser(description="预测一张图片的 CIFAR-10 类别")
    parser.add_argument("image", nargs="?", type=Path, default=IMAGE_PATH, help="图片路径")
    parser.add_argument("--weights", type=Path, help="权重文件，默认使用最近完成的实验")
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3, help="显示前 K 类")
    args = parser.parse_args()
    path = args.image.expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"图片不存在：{path}")
    weights = select_weights(args.weights)
    model = load_model(weights)
    print("使用权重", weights)
    try:
        results = predict_topk(model, path, args.top_k)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"无法读取图片 {path}，请检查文件是否完整，建议使用 JPG 或 PNG。") from exc
    for name, score in results:
        print(f"{name}  {score:.2%}")
    print("仅在十类中比较，模型分数不代表实际正确率。")


if __name__ == "__main__":
    run_cli(main)
