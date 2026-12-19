# CIFAR-10 图像分类实训 · PyTorch CNN

给模型一张猫的照片，它会给出十个分数。这个项目用三组卷积和池化，演示一张图片怎样变成模型输入、训练怎样更新权重，以及如何用独立测试集检查模型最容易混淆的类别。

**第一次上手**可以先用模拟图片跑通训练、评估和预测。**要测分类效果**，请下载 CIFAR-10 并训练模型。仓库不包含数据集和预训练权重。

## 快速开始

### 1. 准备环境

建议使用 Python 3.11 或 3.12。可以下载 ZIP 解压，也可以克隆仓库。

```bash
git clone https://github.com/LateYu/CNN-CIFAR10-Classification.git
cd CNN-CIFAR10-Classification
```

使用 PyCharm 时，打开包含本文件的目录，选择项目虚拟环境，在 Terminal 中安装依赖。使用命令行时，可先按系统创建并激活虚拟环境。

<details>
<summary>macOS / Linux</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
```

</details>

<details>
<summary>Windows PowerShell</summary>

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

</details>

在项目根目录安装 [requirements.txt](requirements.txt) 中的依赖。

```bash
python -m pip install -r requirements.txt
```

### 2. 离线自检

安装依赖后，以下命令无需下载 CIFAR-10，也无需已有权重。

```bash
python config.py
python model.py
python check_project.py
```

| 脚本 | 如何判断运行成功 |
| --- | --- |
| [config.py](config.py) | 打印设备、数据目录和权重路径。设备按 CUDA、MPS、CPU 的顺序选择 |
| [model.py](model.py) | 最后一层输出 `Linear [8, 10]`，总参数量为 `620362` |
| [check_project.py](check_project.py) | 最后显示“离线自检通过。模拟权重与图表已自动清理。” |

自检用模拟图片检查数据划分、数据增强、两轮小批量训练、最佳权重保存与加载、分类报告、图表和单张图片预测。所有产物都写入临时目录，已有的 `outputs/` 不受影响。

> 自检打印的准确率只用于检查程序流程。请用真实测试集上的结果报告模型性能。

## 用真实数据完成五步实训

在项目根目录依次运行下表中的命令。首次运行 [dataset.py](dataset.py) 会将 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 下载到 `data/`。生成的文件统一保存在 `outputs/`。

| 步骤 | 运行命令 | 观察内容 |
| --- | --- | --- |
| 1. 看数据 | `python dataset.py` | 打开 `samples.png`，对照终端中的类别编号和中文名称 |
| 2. 搭网络 | `python model.py` | 观察三次池化后宽、高和通道数的变化 |
| 3. 训练 | `python train.py` | 查看 `history.csv` 和 `loss_accuracy.png`，确认已生成 `best_model.pth` |
| 4. 评估 | `python evaluate.py` | 查看 `test_report.txt` 和 `confusion_matrix.png`，找出最常见的错分 |
| 5. 预测 | `python predict.py` | 按提示输入自己的图片路径，查看分数最高的三个类别 |

### 训练设置与结果解读

在 [config.py](config.py) 中调整实验参数。第一次练习可以把 `EPOCHS` 改为 `1`，确认整套流程跑通后再恢复默认值。

| 默认设置 | 取值 |
| --- | --- |
| 训练 / 验证 / 测试样本数 | 45,000 / 5,000 / 10,000 |
| 训练轮数 / 批量大小 | 15 / 64 |
| 优化器 / 学习率 | Adam / 0.001 |
| 损失函数 | 交叉熵 |
| 随机种子 / 数据增强 | `42` / `False` |

- **选权重**：[train.py](train.py) 保存验证准确率最高的一轮，若多轮并列则保留最早的一轮。`history.csv` 中的准确率用小数表示，例如 `0.8` 对应 80%。
- **看错分**：[evaluate.py](evaluate.py) 加载最佳权重，在独立测试集上统计准确率和各类的精确率、召回率、F1。混淆矩阵按行读真实类别，按列读预测类别。“猫”行与“狗”列的交点就是猫被错认成狗的次数。
- **做对照**：先保存默认配置下的 `outputs/`，再只把 `AUGMENT` 改为 `True`，比较随机裁剪和水平翻转对验证曲线的影响。确定配置后再评估测试集。

> **重新训练会覆盖同名权重和曲线。** 请先备份整个 `outputs/`，包括与权重对应的评估报告。

### 用自己的图片预测

训练完成后，可以把图片放在 `images/test2.png`，也可以直接传入文件路径。请将下面的示例路径换成实际图片路径。

```bash
python predict.py "images/my cat.jpg"
```

[predict.py](predict.py) 将图片转为 RGB，缩放到 32 × 32，沿用训练时的标准化规则。尽量选择主体居中的照片。模型只能在飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车中选择。即使输入一张披萨照片，它也会给出前三名。

## 跟着一张图片读代码

从 [dataset.py](dataset.py) 的 `transform` 开始，再读 [model.py](model.py) 的 `forward`。下表省略批量维度，按“通道 × 高 × 宽”展示单张图片的变化。

| 位置 | 形状 | 发生了什么 |
| --- | --- | --- |
| 输入 | 3 × 32 × 32 | RGB 三个颜色通道 |
| 第一组卷积和池化后 | 32 × 16 × 16 | 32 个卷积核提取特征，池化让宽高减半 |
| 第二组之后 | 64 × 8 × 8 | 用更多通道组合局部特征 |
| 第三组之后 | 128 × 4 × 4 | 再次缩小宽高，保留 128 个通道 |
| 展平和分类 | 2048 → 256 → 10 | 将 128 × 4 × 4 个数展平，最后为十类分别打分 |

在 `train.py` 的批次循环里找到清梯度、前向计算、计算损失、反向传播和更新权重这五步。设置断点，观察 `labels.shape`、`outputs.shape` 和 `predicted.shape`。再进入同一文件的 `evaluate()`，看看验证时省略了哪三步。

## 常见问题

| 遇到的情况 | 处理方法 |
| --- | --- |
| PyCharm 提示缺少模块 | 检查项目解释器与终端的 `python` 是否指向同一个环境，再安装依赖 |
| 机房离线，无法下载数据 | 先在联网电脑上运行 `python dataset.py`，复制完整的 `data/` 到项目根目录，检查 `data/cifar-10-batches-py/data_batch_1` 是否存在 |
| 评估或预测提示缺少权重 | 先运行 `python train.py`，或将来自可信来源、结构匹配的权重放在 `outputs/best_model.pth`。离线自检不会留下权重 |
| 训练时内存不足 | 将 `BATCH_SIZE` 从 64 调到 32 或 16 后重试 |

## 15 分钟课堂演示

- **0–3 分钟**。展示课前生成的样本预览，让学生猜编号 3 的含义，再对照 `CLASSES`。
- **3–7 分钟**。运行模型演示，暂停在第三次池化，计算展平长度。追问批量从 8 改成 1 时哪些维度会变。
- **7–11 分钟**。用离线自检演示训练，指出 `backward()` 和 `step()` 的分工。
- **11–15 分钟**。有真实权重时，比较同一张图的第一名和第二名。没有权重时，用下面的手算题讨论模型判断。

### 动手题

1. 真实编号为 `[3, 5, 3, 0]`，预测编号为 `[3, 3, 5, 0]`，准确率是多少？猫被认成狗几次？
2. 如果正确类别的概率从 0.60 提高到 0.90，两次都排第一，准确率和交叉熵分别怎样变化？
3. 如果去掉最后一次池化，第一层全连接的输入应改为多少？先纸算，再在项目副本里运行模型核对。

<details>
<summary>展开核对答案</summary>

1. 第 1、4 张正确，准确率为 2/4 = 50%。第 3 张是真猫，预测为狗，计入混淆矩阵的第 3 号行、第 5 号列，编号从 0 开始。
2. 两次都答对，单张准确率都是 100%。交叉熵为正确类概率的负自然对数，从约 0.511 降到 0.105。
3. 空间尺寸保留在 8 × 8，输入为 128 × 8 × 8 = 8192。结构改动后旧分类头的权重尺寸不再匹配。

</details>
