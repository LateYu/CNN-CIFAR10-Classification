![CIFAR-10 · PyTorch CNN，像素猫与卷积特征图示意](assets/project_banner.png)

# CIFAR-10 图像分类实训

[![自动测试](https://github.com/LateYu/CNN-CIFAR10-Classification/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/LateYu/CNN-CIFAR10-Classification/actions/workflows/test.yml)
[![版本](https://img.shields.io/github/v/release/LateYu/CNN-CIFAR10-Classification)](https://github.com/LateYu/CNN-CIFAR10-Classification/releases)
![Python 3.11 和 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C)

用 PyTorch 搭建一个三层卷积网络，观察一张 32 × 32 的图片怎样变成十个类别分数。你可以先用模拟图片离线自检，再训练自己的模型，最后从混淆矩阵找出它最容易认错的类别。

**[Gradio 界面](#gradio-可视化预测) · [下载预训练权重](#使用预训练权重) · [快速开始](#快速开始) · [九课学习路线](#九课学习路线) · [实验结果](#实验结果) · [预测示例](#预测示例) · [常见问题](docs/09-常见问题.md)**

| 测试准确率 | 最佳验证准确率 | 最佳轮次 | 可训练参数 |
| :---: | :---: | :---: | :---: |
| **76.27%** | **77.18%** | **11 / 15** | **620,362** |

**[下载 best_model.pth（2.37 MiB）](https://github.com/LateYu/CNN-CIFAR10-Classification/releases/download/v1.2.0/best_model.pth)** · [v1.2.0 发布说明](https://github.com/LateYu/CNN-CIFAR10-Classification/releases/tag/v1.2.0) · [逐轮记录](assets/history.csv) · [测试报告](assets/test_report.txt)

![Gradio 界面实测，猫图的首选类别为猫，右侧展示十个类别的概率](assets/gradio.png)

## 快速开始

可从 [GitHub](https://github.com/LateYu/CNN-CIFAR10-Classification) 或 [Gitee](https://gitee.com/dplate/cnn-cifar10-classification) 下载源码。权重附件由 GitHub Releases 提供。使用 Python 3.11 或 3.12，在独立环境中运行。使用 PyCharm、Conda 或 Windows PowerShell 时，可先看[环境配置](docs/01-环境配置.md)。

```bash
git clone https://github.com/LateYu/CNN-CIFAR10-Classification.git
cd CNN-CIFAR10-Classification
python -m pip install -r requirements.txt
```

### Gradio 可视化预测

1. [下载 best_model.pth](https://github.com/LateYu/CNN-CIFAR10-Classification/releases/download/v1.2.0/best_model.pth)，在项目根目录创建 `weights/` 文件夹，将文件放到 `weights/best_model.pth`。从旧版升级时，请先重新安装上面的依赖。
2. 启动本地服务。终端会打印访问地址，例如 `http://127.0.0.1:7860`。在同一台电脑的浏览器中打开该地址。

```bash
python app.py --weights weights/best_model.pth
```

3. 拖入或点击上传一张图片（建议 JPG 或 PNG，最多 10 MB），点击 **开始预测**。也可以直接点击猫、狗或飞机示例，查看预测类别和按概率降序排列的十个条形。点击 **清空** 后可换图。
4. 在终端按 `Ctrl+C` 结束服务。默认仅监听本机，未启用公网分享。上传图片会由 Gradio 在本机临时缓存。

要演示自己的训练成果，可运行 `python app.py --weights outputs/quick/best_model.pth --port 7861`。省略权重参数时沿用[实验管理](#实验管理)的选择顺序。模型在启动时加载一次，切换权重后需重启服务。

### 使用预训练权重

v1.2.0 沿用 v1.0.0 第 11 轮的最佳权重。单张预测无需下载 CIFAR-10 或重新训练。

1. [下载 best_model.pth](https://github.com/LateYu/CNN-CIFAR10-Classification/releases/download/v1.2.0/best_model.pth)。权重单独发布在 GitHub Releases，克隆仓库或下载源码 ZIP 时不会自动包含它。
2. 在与 `predict.py` 同级的位置新建 `weights/` 目录，将文件保存为 `weights/best_model.pth`。如果已有同名文件，请先备份。
3. 如果偏好命令行，在项目根目录运行以下命令。第一条使用随附的猫图，第二条只显示飞机图的第一名。将图片路径替换成自己的文件即可。

```bash
python predict.py images/cat.jpg --weights weights/best_model.pth
python predict.py images/airplane.jpg --top-k 1 --weights weights/best_model.pth
```

终端默认显示分数最高的三个类别。用本版模型预测示例猫图时，第一名为猫，分数约为 **95.70%**。更多示例见[第 7 课](docs/07-图片预测.md)。

<details>
<summary>使用命令行下载或核对 SHA-256</summary>

已安装 GitHub CLI 时，在项目根目录运行以下命令即可下载到指定目录。默认保留已有的同名文件。

```bash
gh release download v1.2.0 --repo LateYu/CNN-CIFAR10-Classification --pattern best_model.pth --dir weights
```

浏览器和命令行下载的文件都可以用以下命令校验。若结果不一致，请重新下载后再加载。

```bash
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('weights/best_model.pth').read_bytes()).hexdigest())"
```

v1.2.0 的 SHA-256 为 `cddf0d2985da15830b6d25ab4d7afee18ff4db04b850c04a3e6295197ef886d2`。

</details>

若要复测 **76.27%** 的测试准确率，运行 `python evaluate.py --weights weights/best_model.pth`。这一步需要 CIFAR-10，首次运行会尝试下载数据。

### 离线自检

```bash
python config.py
python model.py
python check_project.py
```

检查设备、模型输出 `[8, 10]` 和最后的“离线自检通过”。自检结束会清理模拟权重和图表，不影响已下载的权重。

### 训练自己的模型

本节从头训练，每次创建独立目录。首次运行会下载 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)。网络受限时请参考[离线准备方法](docs/09-常见问题.md)。先用一轮试跑检查流程。复现实验时将轮数改为 15，并使用新的实验名。

```bash
python dataset.py
python train.py --name quick --epochs 1 --batch-size 64 --lr 0.001
python evaluate.py --weights outputs/quick/best_model.pth
python predict.py images/cat.jpg --weights outputs/quick/best_model.pth --top-k 3
```

### 实验管理

- 省略 `--name` 时自动按时间命名。名称可含文字、数字、下划线和短横线，保留名为 `evaluations`。指定的目录已存在时会停止，避免覆盖。使用 `--augment` 或 `--no-augment` 做[对照实验](docs/08-优化与测试.md)。
- 预测和评估优先使用 `--weights`。省略时按顺序查找最近完成的实验（按 `run.json` 修改时间）、`weights/best_model.pth`、旧版 `outputs/best_model.pth`。运行 `python config.py` 查看默认路径。
- 每次评估都会创建新目录。核对 `metrics.json` 和 `run.json` 中的 SHA-256，可以确认报告对应的权重。下载的预训练权重可与上面的校验值比较。

```text
weights/best_model.pth          下载的预训练权重
outputs/
├── samples.png                 数据集预览
├── quick/
│   ├── best_model.pth          这次训练的最佳权重
│   ├── history.csv             逐轮指标
│   ├── loss_accuracy.png       训练曲线
│   ├── run.json                参数、设备、最佳轮次和权重校验值
│   └── eval_<时间>/            test_report.txt、confusion_matrix.png、metrics.json
└── evaluations/eval_<时间>/    外部权重及旧版权重的评估结果
```

运行 `python train.py --help`、`python evaluate.py --help` 或 `python predict.py --help` 查看参数。参见[版本记录](CHANGELOG.md)和[贡献指南](CONTRIBUTING.md)。

## 九课学习路线

| 教程 | 要解决的问题 | 对照代码 |
| --- | --- | --- |
| [01 · 环境配置](docs/01-环境配置.md) | 如何检查解释器、设备和安装结果？ | [check_project.py](check_project.py) |
| [02 · 认识 CIFAR-10](docs/02-认识CIFAR10.md) | 为什么要将六万张图片分成三份？ | [dataset.py](dataset.py) |
| [03 · CNN 原理图解](docs/03-CNN原理图解.md) | 三次池化后，猫的轮廓还看得见吗？ | [model.py](model.py) |
| [04 · 模型搭建](docs/04-模型搭建.md) | 如何算出 2048 个输入和 620,362 个参数？ | [model.py](model.py) |
| [05 · 模型训练](docs/05-模型训练.md) | 哪一步改变权重，哪一轮值得保存？ | [train.py](train.py) |
| [06 · 模型评估](docs/06-模型评估.md) | 怎样从一行一列读出召回率和精确率？ | [evaluate.py](evaluate.py) |
| [07 · 图片预测](docs/07-图片预测.md) | 为什么分数接近 100% 仍可能认错？ | [predict.py](predict.py) |
| [08 · 优化与测试](docs/08-优化与测试.md) | 怎样检验数据增强有没有帮助？ | [config.py](config.py) |
| [09 · 常见问题](docs/09-常见问题.md) | 下载中断、权重缺失、路径错误怎么办？ | [requirements.txt](requirements.txt) |

## 从输入到分类

![CIFAR-10 样本，包含飞机、汽车、狗和猫](assets/dataset_samples.png)

训练、验证和测试分别使用 45,000、5,000 和 10,000 张图片。下面把[猫的示例图](images/cat.jpg)送入训练好的模型，在每次池化后各选一个通道展示。图中每幅网格单独着色，取样方法见[第 3 课](docs/03-CNN原理图解.md)。

![输入与三次池化后的实际特征图，最后展平为 2048 维向量并分类](assets/cnn_structure.png)

## 实验结果

本次共训练 15 轮。项目默认采用 Adam、交叉熵、批量大小 64 和学习率 0.001。验证准确率在第 11 轮达到 **77.18%**。到第 15 轮，训练准确率升至 89.88%，验证准确率回落到 76.12%，因此评估使用第 11 轮权重。

![15 轮训练与验证的损失、准确率变化](assets/loss_accuracy.png)

最佳权重在独立测试集上正确识别了 **7,627 / 10,000** 张图片，宏平均 F1 为 **0.7606**。最常见的单向错分是把狗认成猫，共 162 张。反方向有 121 张。试着在矩阵里找出这两个数字，再对照[第 6 课](docs/06-模型评估.md)核算猫的召回率。

<img src="assets/confusion_matrix.png" width="720" alt="CIFAR-10 测试集混淆矩阵，行是真实类别，列是预测类别">

## 预测示例

三张示例图由 AI 生成，分数来自本次训练保存的最佳权重。示例图独立于测试集。模型只能从十个类别中选择，单张图片的分数不能代表整体准确率。

![猫、狗和飞机三张示例图的 Top-3 预测](assets/prediction.png)

```bash
python predict.py images/cat.jpg --weights weights/best_model.pth
python predict.py images/dog.jpg --weights weights/best_model.pth
python predict.py images/airplane.jpg --weights weights/best_model.pth
```

## 项目文件

| 位置 | 用途 |
| --- | --- |
| [app.py](app.py) 和 [app.css](app.css) | 本地 Gradio 界面与响应式布局 |
| [assets/](assets/) | 展示图、训练历史和分类报告。重新训练不会改动这里的记录 |
| [images/](images/) | 可直接传给预测脚本的示例图片 |
| [docs/](docs/) | 分步教程、实验和排错方法 |
| `data/` | 本地 CIFAR-10 数据缓存，按需下载 |
| [tests/](tests/) | 离线回归测试 |
| `weights/` | 下载的预训练权重 |
| `outputs/` | 本地实验、曲线、样本预览和报告 |

<details>
<summary>15 分钟课堂演示安排</summary>

- **0–3 分钟**　展示样本图，猜测编号 3 的含义，再对照 `CLASSES`。
- **3–7 分钟**　运行 `python model.py`，暂停在第三次池化，计算展平长度。把批量从 8 变成 1，哪些维度会变？
- **7–11 分钟**　用离线自检演示训练，区分 `backward()` 和 `step()`，提醒学生模拟分数的用途。
- **11–15 分钟**　有权重时，比较同一张图的前两名。没有权重时，做[混淆矩阵手算题](docs/06-模型评估.md)。

</details>
