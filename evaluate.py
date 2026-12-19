"""第四课：使用独立测试集评估最佳权重，查看每类的错误分布。"""
import argparse
from datetime import datetime

import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from config import BATCH_SIZE, OUTPUTS, select_weights
from experiments import fingerprint, positive, run_cli, write_json
from dataset import CLASSES, get_test_loader
from predict import load_model


def evaluate(weights=None, batch_size=BATCH_SIZE):
    # 先查权重，再加载数据。模型缺失时可以立即提示，避免白等下载。
    weights = select_weights(weights)
    model = load_model(weights)
    digest = fingerprint(weights)
    print("使用权重", weights)
    device = next(model.parameters()).device
    test_loader = get_test_loader(batch_size)
    # 外部权重不一定有可写的父目录。每次评估保留独立记录。
    parent = weights.parent
    if parent.parent != OUTPUTS or not (parent / "run.json").is_file():
        parent = OUTPUTS / "evaluations"
    out = parent / datetime.now().strftime("eval_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)

    # 定义损失函数
    criterion = nn.CrossEntropyLoss()

    # 初始化统计变量
    running_loss = 0.0
    correct = 0
    total = 0

    # 保存所有真实标签和预测标签
    all_labels = []
    all_predictions = []

    # 测试阶段不计算梯度
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)             # 前向传播
            loss = criterion(outputs, labels)   # 计算损失
            predicted = outputs.argmax(dim=1)   # 获取预测类别

            running_loss += loss.item() * labels.size(0)    # 累计样本损失总和
            correct += (predicted == labels).sum().item()   # 统计预测正确数量
            total += labels.size(0)                         # 统计样本总数

            # sklearn 在 CPU 上统计。extend 将各批次接成一条列表，保持真实与预测一一对应。
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predicted.cpu().tolist())

    # 计算测试集平均损失和准确率
    test_loss = running_loss / total
    test_acc = correct / total

    # 输出测试结果
    print("\n========== 模型测试结果 ==========")
    print(f"测试样本数量: {total}")
    print(f"预测正确数量: {correct}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2%}")

    # precision 看“预测为猫的有多少真是猫”，recall 看“真猫有多少被找出来”。
    # F1 综合两者。固定十类顺序，即使某类从未被预测到，报告里也保留这一行。
    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    )

    print("\n========== 分类报告 ==========")
    print(report)

    # 保存测试结果和分类报告
    with open(
        out / "test_report.txt", "w", encoding="utf-8"
    ) as f:
        f.write(f"Test Samples: {total}\n")
        f.write(f"Correct: {correct}\n")
        f.write(f"Incorrect: {total - correct}\n")
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_acc:.2%}\n\n")
        f.write(report)

    # 绘制混淆矩阵
    plot_confusion_matrix(
        all_labels,
        all_predictions, out
    )
    write_json(out / "metrics.json", weights=str(weights), sha256=digest, samples=total,
               correct=correct, test_loss=test_loss, test_acc=test_acc)
    return out


# ==================== 混淆矩阵可视化 ====================
def plot_confusion_matrix(labels, predictions, out):
    # 行为真实类别，列为预测类别。例如 cm[3,5] 统计真猫被判成狗的次数。
    cm = confusion_matrix(
        labels,
        predictions,
        labels=list(range(len(CLASSES)))
    )

    # 若机房没有中文字体，图中改用英文，避免中文被显示成小方框。
    available = {f.name for f in font_manager.fontManager.ttflist}
    names = ["PingFang SC", "Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
    font = next((name for name in names if name in available), None)
    display = CLASSES if font else "plane car bird cat deer dog frog horse ship truck".split()

    # 创建画布
    fig, ax = plt.subplots(figsize=(10, 8))

    # 创建混淆矩阵显示对象
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=display
    )

    # 绘制混淆矩阵
    disp.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=45
    )

    plt.title("CNN Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    if font:
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontfamily(font)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("混淆矩阵和报告已保存至", out)


def main():
    parser = argparse.ArgumentParser(description="评估指定权重或最近完成的实验")
    parser.add_argument("--weights", help="权重文件路径")
    parser.add_argument("--batch-size", type=positive, default=BATCH_SIZE, help="每批图片数")
    evaluate(**vars(parser.parse_args()))


if __name__ == "__main__":
    run_cli(main)
