"""第三课：用训练集更新权重，用验证集决定保留哪一轮。"""
import argparse
import csv
import math

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch
from torch import nn, optim

from config import AUGMENT, BATCH_SIZE, EPOCHS, LEARNING_RATE, SEED, get_device
from experiments import check_name, fingerprint, new_run, positive, run_cli, write_json
from dataset import get_train_val_loaders
from model import CNN

device = get_device()


# ==================== 辅助函数：模型验证 ====================
def evaluate(model, loader, criterion):
    # eval() 切换 Dropout 等层的行为。它不会关闭梯度记录，下面还需要 no_grad()。
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    # 验证只打分，不调用 backward 和 step。跳过计算图可以节省内存。
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)             # 前向传播
            loss = criterion(outputs, labels)   # 计算损失
            predicted = outputs.argmax(dim=1)   # 获取预测类别

            # 交叉熵默认求批平均。若两批分别有 4 张和 1 张，平均损失为 1 和 3，
            # 全部样本的平均是 (4×1 + 1×3) / 5 = 1.4。直接平均两批会误算成 2。
            running_loss += loss.item() * labels.size(0)

            # 统计正确数量和样本总数
            # 例如 [对,错,对] 求和为 2，item() 将单元素张量取成 Python 数值。
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    # 计算平均损失和准确率
    avg_loss = running_loss / total
    accuracy = correct / total

    return avg_loss, accuracy


# ==================== 从这里开始读：模型训练 ====================
def train(*, name=None, epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, augment=AUGMENT):
    # 固定随机种子
    torch.manual_seed(SEED)
    if epochs < 1 or batch_size < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("轮数、批量大小和学习率必须是有限正数。")
    check_name(name)
    print("当前设备", device)

    # 加载训练集和验证集，不额外创建测试集
    train_loader, val_loader = get_train_val_loaders(batch_size=batch_size, augment=augment)

    out = new_run(name)
    weights = out / "best_model.pth"
    print("实验目录", out)

    # 创建CNN模型
    model = CNN().to(device)

    # 交叉熵比较 [N,10] 原始分数与 [N] 整数答案。即使都猜对，给正确类的分数不同，损失也可能不同。
    criterion = nn.CrossEntropyLoss()

    # Adam 会根据历史梯度调整各参数的更新幅度。只有 step() 才真正修改参数。
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # 记录训练过程
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []

    # 用 -1 起步，即使第一轮准确率为 0 也能存下一份可加载的权重。
    best_acc = -1.0
    best_epoch = 0

    for epoch in range(epochs):
        # 上一轮验证调用了 eval()。每轮都要重新开启训练模式，让 Dropout 参与训练。
        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # 第一步：清除上一批的梯度。PyTorch 默认累加梯度，清零不会抹去已学的权重。
            optimizer.zero_grad()

            # 第二步：让模型先作答。这里仅传图片，答案留到下一步评分。
            outputs = model(images)

            # 第三步：用正确标签计算损失。准确率只记对错，交叉熵还会惩罚自信的错误。
            loss = criterion(outputs, labels)

            # 第四步：沿计算图向后求导，得到每个参数对损失的影响。权重此时还没变。
            loss.backward()

            # 第五步：Adam 使用梯度更新权重。下一批图片才会用到这次更新后的参数。
            optimizer.step()

            # outputs 仍是更新前的答案。[N,10] 每行选一列，列号就是类别编号。
            # 若用 dim=0 就变成每个类别选一张图，无法与每张图的标签逐一比较。
            predicted = outputs.argmax(dim=1)
            running_loss += loss.item() * labels.size(0)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        # 计算训练集平均损失和准确率
        train_loss = running_loss / total
        train_acc = correct / total

        # 计算验证集平均损失和准确率
        val_loss, val_acc = evaluate(
            model, val_loader, criterion
        )

        # 保存每轮训练指标
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

        # 输出训练结果
        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2%}"
        )

        # 只看验证集。严格大于才覆盖，所以并列时保留较早一轮；测试集不参与选择。
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), weights)

    print("\n训练完成！")
    print(f"最优训练轮次: {best_epoch}")
    print(f"最优验证准确率: {best_acc:.2%}")
    print(f"模型保存路径: {weights}")

    # CSV 保存原始比例，例如 0.8 代表 80%，便于课后对照两组实验。
    with (out / "history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_acc", "val_acc"])
        writer.writerows(zip(range(1, epochs + 1), train_losses, val_losses,
                             train_accuracies, val_accuracies))

    # 绘制训练曲线
    plot_results(
        train_losses,
        val_losses,
        train_accuracies,
        val_accuracies, out
    )
    write_json(out / "run.json", epochs=epochs, batch_size=batch_size, lr=lr,
               augment=augment, seed=SEED, device=str(device), torch_version=torch.__version__,
               best_epoch=best_epoch, best_val_acc=best_acc, sha256=fingerprint(weights))
    return weights


# ==================== 结果可视化 ====================
def plot_results(train_losses, val_losses, train_accuracies, val_accuracies, out):
    epochs = range(1, len(train_losses) + 1)

    # 绘制Loss曲线
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, val_losses, marker="o", label="Val Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    # 绘制Accuracy曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accuracies, marker="o", label="Train Accuracy")
    plt.plot(epochs, val_accuracies, marker="o", label="Val Accuracy")

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.gca().yaxis.set_major_formatter(PercentFormatter(xmax=1))
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    # 先调整布局再保存，图例和坐标文字不容易被裁掉。
    plt.tight_layout()
    plt.savefig(out / "loss_accuracy.png", dpi=150)
    plt.close()
    print("曲线与每轮指标保存在", out)


def main():
    parser = argparse.ArgumentParser(description="从头训练 CNN，每次创建独立实验目录。")
    parser.add_argument("--name", help="实验名，默认按时间命名")
    parser.add_argument("--epochs", type=positive, default=EPOCHS, help="训练轮数")
    parser.add_argument("--batch-size", type=positive, default=BATCH_SIZE, help="每批图片数")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Adam 学习率")
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction,
                        default=AUGMENT, help="随机裁剪与水平翻转")
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    run_cli(main)
