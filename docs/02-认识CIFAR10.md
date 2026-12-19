# 02 · 认识 CIFAR-10

[官方 CIFAR-10 数据集](https://www.cs.toronto.edu/~kriz/cifar.html) 包含 60,000 张 32 × 32 的 RGB 图片。先运行 [dataset.py](../dataset.py)，再对照样本图认出类别。

```bash
python dataset.py
```

![八张 CIFAR-10 训练样本及对应的数字标签](../assets/dataset_samples.png)

上图来自一次实际运行。训练集会打乱顺序，你看到的第一张可能不同。完整标签顺序由 `CLASSES` 定义，预测时也沿用这张表。

| 编号 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 类别 | 飞机 | 汽车 | 鸟 | 猫 | 鹿 | 狗 | 青蛙 | 马 | 船 | 卡车 |

## 为什么要分成三份

| 数据 | 张数 | 用途 |
| --- | ---: | --- |
| 训练集 | 45,000 | 计算梯度并更新参数 |
| 验证集 | 5,000 | 选择权重、比较实验配置 |
| 测试集 | 10,000 | 配置确定后评估泛化能力 |

项目从官方训练集的 50,000 张图片中划出验证集。`random_split` 使用独立的随机数生成器和种子 42。改变训练时的打乱顺序，不会改变这组验证样本。

首次下载后请保留完整的 `data/cifar-10-batches-py/`，包括五个训练批次、`test_batch` 和 `batches.meta`。离线机房可复制整个 `data/` 文件夹。遇到 SSL 错误请看[下载排错](09-常见问题.md)。

## 从颜色值到张量

`ToTensor()` 把 8 位 RGB 图像变成通道在前的浮点张量，并将像素值缩放到 0 到 1。`Normalize` 再对每个通道减均值、除以标准差。红色通道若为 255，计算结果约为 `(1 − 0.4914) / 0.2470 = 2.06`。标准化后的数值可以超过 1。

在项目根目录的 Python 控制台试一下。

```python
from dataset import get_train_val_loaders

train, val = get_train_val_loaders()
images, labels = next(iter(train))
print(images.shape, labels.shape)
print(len(set(train.dataset.indices) & set(val.dataset.indices)))
```

默认批量下应得到 `[64, 3, 32, 32]`、`[64]`，重叠索引数为 0。若把 `BATCH_SIZE` 改成 16，哪些维度会变？观察两个张量的第一维。

---

[← 上一课](01-环境配置.md) · [项目首页](../README.md) · [下一课 →](03-CNN原理图解.md)
