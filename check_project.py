"""课前自检。用临时目录和模拟图片走完整流程，不下载数据，不覆盖课堂成果。"""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")  # 自检只写图片文件，无需打开绘图窗口。

import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

import config
import experiments
import dataset
import evaluate
import predict
import train
from config import SEED


class SampleImages:
    """只在取样时生成小图。长度模拟官方划分，不需要在内存里保存六万张图。"""

    def __init__(self, root, train, download, transform):
        self.transform = transform
        self.size = 50000 if train else 10000

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        label = index % 10
        image = Image.new("RGB", (32, 32), (label * 25, 80, 100))
        return self.transform(image), label


def check():
    if not __debug__:
        raise SystemExit("请用 python check_project.py 运行自检，优化模式会跳过断言。")
    print("模拟数据自检，以下分数不能用来评价模型能力。")
    torch.manual_seed(SEED)
    # 暂时替换下载入口，仍运行项目真实的划分与标准化代码。
    with patch.object(dataset.datasets, "CIFAR10", SampleImages):
        train_loader, val_loader, test_loader = dataset.get_dataloaders()
        aug, fixed = dataset.get_train_val_loaders(augment=True)
    loaders = (train_loader, val_loader, test_loader)
    assert [len(x.dataset) for x in loaders] == [45000, 5000, 10000]
    assert set(train_loader.dataset.indices).isdisjoint(val_loader.dataset.indices)
    assert fixed.dataset.indices == val_loader.dataset.indices
    assert fixed.dataset.dataset.transform is dataset.transform
    assert aug.dataset.dataset.transform is not dataset.transform
    assert aug.dataset[0][0].shape == (3, 32, 32)

    # 留一个不满批次，检查训练代码是否误把每批样本数写死。
    small = DataLoader(Subset(train_loader.dataset, range(9)), batch_size=4)
    valid = DataLoader(Subset(val_loader.dataset, range(5)), batch_size=4)
    exam = DataLoader(Subset(test_loader.dataset, range(10)), batch_size=4)
    with TemporaryDirectory() as folder:
        out = Path(folder)
        with patch.object(dataset, "OUTPUTS", out):
            dataset.preview(*next(iter(test_loader)))
        with patch.object(experiments, "OUTPUTS", out), patch.object(
                train, "get_train_val_loaders", return_value=(small, valid)):
            weights = train.train(name="demo", epochs=2, batch_size=4)
        with patch.object(config, "OUTPUTS", out):
            assert config.select_weights() == weights
        with (weights.parent / "history.csv").open(encoding="utf8") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 2
        model = predict.load_model(weights)
        assert not model.training
        _, accuracy = train.evaluate(model, valid, torch.nn.CrossEntropyLoss())
        assert accuracy == max(float(row["val_acc"]) for row in rows)
        with patch.multiple(evaluate, OUTPUTS=out,
                            get_test_loader=lambda batch_size: exam):
            results = evaluate.evaluate(weights)
        report = (results / "test_report.txt").read_text(encoding="utf8")
        assert report.splitlines()[0] == "Test Samples: 10"
        assert all(name in report for name in dataset.CLASSES)
        for path in (out / "samples.png", weights.parent / "loss_accuracy.png", results / "confusion_matrix.png"):
            with Image.open(path) as chart:
                chart.verify()
        for mode in ("RGB", "L", "RGBA"):
            path = out / "example.png"
            Image.new(mode, (45, 30)).save(path)
            result = predict.predict_top3(model, path)
            assert len(result) == len({name for name, _ in result}) == 3
            assert all(name in dataset.CLASSES for name, _ in result)
            assert 1 >= result[0][1] >= result[1][1] >= result[2][1] >= 0
            assert predict.predict_image(model, path)[0] == result[0][0]
    print("离线自检通过。模拟权重与图表已自动清理。")


if __name__ == "__main__":
    check()
