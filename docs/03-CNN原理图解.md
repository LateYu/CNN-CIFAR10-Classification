# 03 · CNN 原理图解

把 [cat.jpg](../images/cat.jpg) 缩小到 32 × 32，仍能看见耳朵和脸部轮廓。下面三幅彩色网格展示这张图经过[当前 CNN](../model.py) 各次池化后的一个通道。

![猫图的 RGB 输入、三次池化后的特征图与分类层](../assets/cnn_structure.png)

## 逐步读图

1. **卷积**。第一层有 32 个卷积核，每个核同时读取三个颜色通道中的 3 × 3 区域。每次向前移动一格，边缘补一圈零，因此宽高仍是 32。
2. **ReLU**。将负数置零，保留正数。例如 `[-2, 0, 3]` 变为 `[0, 0, 3]`。
3. **最大池化**。在每个通道内取 2 × 2 区域的最大值，步长为 2。区域 `[[1, 4], [2, 0]]` 只留下 4。连续三次池化让边长从 32 变成 16、8、4。
4. **分类**。展平 128 × 4 × 4 个响应，经过 256 个隐藏单元，最后输出十个原始分数。每个分数的位置对应一个固定类别。

每次卷积的输出通道数由模型指定。池化仅改变空间尺寸。如果只看第三组的 4 × 4 网格，你还看不到其余 127 个通道。

## 复现特征图的取样方法

要复现图中的通道编号，请先[下载并放好 v1.1.0 权重](../README.md#使用预训练权重)，再在项目根目录的 Python 控制台中运行以下代码。也可以按[第 5 课](05-模型训练.md)自己训练，选出的通道可能不同。

```python
import torch
from PIL import Image
from dataset import transform
from predict import load_model

model = load_model("weights/best_model.pth")
with Image.open("images/cat.jpg") as image:
    rgb = image.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
x = transform(rgb).unsqueeze(0).to(next(model.parameters()).device)

with torch.no_grad():
    for layer in model.features:
        x = layer(x)
        if isinstance(layer, torch.nn.MaxPool2d):
            index = x[0].flatten(1).std(dim=1).argmax().item()
            print(list(x.shape), index)
```

对每一层，代码选取空间标准差最大的通道。图中使用本次最佳权重，通道编号从 0 开始，依次是 17、37、33。各图分别按自身最小值和最大值着色，深蓝代表较弱响应，黄色代表较强响应。跨图比较时请看位置和形状，颜色亮度不能直接对比。

**动手核对**　把输入改成 `images/airplane.jpg`。通道编号可能改变，但输出尺寸应保持一致。

---

[← 上一课](02-认识CIFAR10.md) · [项目首页](../README.md) · [下一课 →](04-模型搭建.md)
