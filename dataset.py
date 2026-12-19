"""第一课：一张图片怎样变成网络的输入？运行本文件检查样本和形状。"""
from copy import copy
from http.client import HTTPException

from experiments import run_cli

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from config import AUGMENT, BATCH_SIZE, DATA, OUTPUTS, SEED

# 顺序必须和官方标签编号一致。例如数字 3 代表猫，不能随意按中文名称排序。
CLASSES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
# 沿用原项目的 RGB 三通道统计量，顺序为红、绿、蓝。不能用测试集重新估计。
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# 例如红通道像素为 255，先变为 1，再算 (1 - 0.4914) / 0.2470。
# 因此标准化后出现负数或大于 1 的数很正常。推理时也必须用这套规则。
transform = transforms.Compose([
    transforms.ToTensor(),  # 8 位 RGB 图片从 [高,宽,通道] 变为 [通道,高,宽]
    transforms.Normalize(MEAN, STD),
])


def training_transform():
    # 先补边再裁回 32×32，让物体位置有小幅变化。左右翻转通常不改变物体类别。
    # 不能给验证集随机裁剪，否则同一模型每次“考试”看到的图片可能不同。
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transform,
    ])


def load_cifar(train):
    try:
        return datasets.CIFAR10(root=str(DATA), train=train, download=True, transform=transform)
    except (OSError, RuntimeError, HTTPException) as exc:
        raise RuntimeError(
            f"CIFAR-10 下载或读取失败：{exc}。请检查网络和磁盘空间，"
            f"或将完整的 cifar-10-batches-py 目录复制到 {DATA}，详见 docs/09-常见问题.md。"
        ) from exc


def get_train_val_loaders(batch_size=BATCH_SIZE, augment=AUGMENT):
    # train=True 选官方训练部分。首次下载后，后续调用会复用已校验的数据。
    source = load_cifar(True)
    # 单独的随机数生成器只负责划分，不受其他随机操作影响。
    train, val = random_split(source, [45000, 5000],
                              generator=torch.Generator().manual_seed(SEED))
    if augment:
        # random_split 的两份子集原本共享 source。若直接改 transform，验证集也会变。
        # 浅复制只分离配置，底层图片数组仍可共享，避免再加载五万张图片。
        train.dataset = copy(source)
        train.dataset.transform = training_transform()

    # 训练时打乱次序；验证保持固定顺序，便于定位同一张错分图片。
    return (DataLoader(train, batch_size=batch_size, shuffle=True),
            DataLoader(val, batch_size=batch_size, shuffle=False))


def get_test_loader(batch_size=BATCH_SIZE):
    # 独立加载测试集。确定模型和超参数以后再用它，避免根据测试成绩反复调参。
    test = load_cifar(False)
    return DataLoader(test, batch_size=batch_size, shuffle=False)


def get_dataloaders(batch_size=BATCH_SIZE):
    """保留原来的三返回值接口，旧的教学示例仍可调用。"""
    train, val = get_train_val_loaders(batch_size)
    return train, val, get_test_loader(batch_size)


def preview(images, labels):
    """将标准化后的数据还原为肉眼熟悉的颜色，检查图片和类别是否匹配。"""
    from PIL import Image, ImageDraw

    # [3,1,1] 让每个通道的常数作用于整张图。先乘标准差，再加均值，抵消 Normalize。
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    canvas = Image.new("RGB", (4 * 144, 2 * 164), "white")
    pen = ImageDraw.Draw(canvas)
    # 图上用官方编号和英文名，终端对照中文。这样不依赖机房的中文字体。
    names = "airplane automobile bird cat deer dog frog horse ship truck".split()
    for i, (img, label) in enumerate(zip(images[:8], labels[:8])):
        pixels = (img.cpu() * std + mean).clamp(0, 1)
        tile = transforms.ToPILImage()(pixels).resize((128, 128), Image.Resampling.NEAREST)
        x, y = 8 + (i % 4) * 144, 8 + (i // 4) * 164
        canvas.paste(tile, (x, y))
        index = label.item()
        pen.text((x, y + 132), f"{index}  {names[index]}", fill="black")
        print(f"第 {i + 1} 张  {index}  {CLASSES[index]}")
    OUTPUTS.mkdir(exist_ok=True)
    canvas.save(OUTPUTS / "samples.png")
    print("样本预览", OUTPUTS / "samples.png")


def main():
    train, val, test = get_dataloaders()
    print("训练、验证、测试样本数", *(len(x.dataset) for x in (train, val, test)))
    images, labels = next(iter(train))
    print("一批图片与标签", images.shape, labels.shape)
    preview(images, labels)


if __name__ == "__main__":
    run_cli(main)
