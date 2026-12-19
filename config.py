"""先在这里看实验条件。默认设置沿用原项目，方便对照结果。"""
from pathlib import Path

import torch

# PyCharm 与终端的“当前目录”可能不同。用本文件做起点，三个脚本才能找到同一份权重。
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
MODEL_PATH = OUTPUTS / "best_model.pth"  # v1.0.0
PRETRAINED = ROOT / "weights" / "best_model.pth"

# 固定种子便于复用同一组验证样本。不同硬件上的浮点运算仍可能带来细微差异。
SEED = 42
BATCH_SIZE = 64  # 每次更新前看多少张图片。内存不足先试 32 或 16。
EPOCHS = 15  # 一轮指遍历一次训练集。先跑通流程可以改为 1。
LEARNING_RATE = 0.001  # Adam 的起始步长系数。过大可能使损失剧烈波动。
AUGMENT = False  # 先跑原始基线。再只改变这一项，比较验证集表现。


def get_device():
    """先选 NVIDIA 显卡，再选 Apple 加速后端，最后回退到 CPU。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_weights(path=None):
    if path is not None:
        return Path(path).expanduser().resolve()
    # 只有完成全部轮次、写完曲线的训练才会生成 run.json。
    runs = sorted(OUTPUTS.glob("*/run.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    for metadata in runs:
        weights = metadata.parent / "best_model.pth"
        if weights.is_file():
            return weights
    if PRETRAINED.is_file() or not MODEL_PATH.is_file():
        return PRETRAINED
    return MODEL_PATH  # 兼容 v1.0.0


if __name__ == "__main__":
    print("设备", get_device(), "\n数据目录", DATA, "\n模型路径", select_weights())
