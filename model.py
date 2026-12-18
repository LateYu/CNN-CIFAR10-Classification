"""第二课：不下载数据也可以运行，逐层观察一批图片的形状。"""
import torch
from torch import nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()  # 先让父类建立参数登记机制，优化器才能找到下面各层的权重。

        # N 表示当前批次的图片数，不写死为 64，这样也能处理最后一小批或单张图片。
        self.features = nn.Sequential(
            # 输入 [N,3,32,32]。每个卷积核跨越 RGB 三个通道，在空间上只看 3×3。
            # 32 是可调的输出通道数，与图片宽度恰好相同，两者没有绑定关系。
            # 步长 1，补边 1，所以输出宽度 = (32 + 2×1 - 3) / 1 + 1 = 32。
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),  # 负值置零，引入非线性，使多层网络可以表达更复杂的关系。
            nn.MaxPool2d(2, 2),  # 每个 2×2 区域取最大值，步长 2 → [N,32,16,16]

            # 上一层输出 32 个通道，这里必须接收 32。空间缩小后增加通道，
            # 让网络有机会组合出更多特征。通道翻倍是设计选择，并非公式要求。
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # [N,64,8,8]

            # 再组合上一层的局部信息。每个位置能利用原图中更大范围的内容。
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # [N,128,4,4]，因为 32 ÷ 2 ÷ 2 ÷ 2 = 4
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),  # 从第 1 维开始展平，保留第 0 维 N，每张图得到 2048 个数。
            nn.Linear(128 * 4 * 4, 256),  # 2048 由上游决定，256 是自己选择的隐藏层宽度。
            nn.ReLU(),
            nn.Dropout(0.5),  # 训练时随机屏蔽部分激活，减轻过拟合；eval() 时停用。
            nn.Linear(256, 10),  # 每个类别一个原始分数。交叉熵期望这些分数，不预先做 Softmax。
        )

    def forward(self, x):
        # 调用 model(images) 时 PyTorch 会执行这里。先提取特征，再对十类打分。
        x = self.features(x)
        return self.classifier(x)


if __name__ == "__main__":
    model = CNN().eval()
    x = torch.randn(8, 3, 32, 32)  # 模拟输入只检查尺寸，随机权重的预测没有分类意义。
    print("输入", list(x.shape))
    with torch.no_grad():
        for group in (model.features, model.classifier):
            for layer in group:
                x = layer(x)
                print(layer.__class__.__name__, list(x.shape))
    assert x.shape == (8, 10)
    print("总参数量", sum(p.numel() for p in model.parameters()))
