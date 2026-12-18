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

import dataset
import predict
import test
import train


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
    print("模拟数据自检，以下分数不能用来评价模型能力。")
    torch.manual_seed(42)
    # 暂时替换下载入口，仍运行项目真实的划分与标准化代码。
    with patch.object(dataset.datasets, "CIFAR10", SampleImages):
        tr, val, te = dataset.get_dataloaders()
        aug, fixed = dataset.get_train_val_loaders(augment=True)
    assert [len(x.dataset) for x in (tr, val, te)] == [45000, 5000, 10000]
    assert set(tr.dataset.indices).isdisjoint(val.dataset.indices)
    assert fixed.dataset.indices == val.dataset.indices
    assert fixed.dataset.dataset.transform is dataset.transform
    assert aug.dataset.dataset.transform is not dataset.transform
    assert aug.dataset[0][0].shape == (3, 32, 32)

    # 留一个不满批次，检查训练代码是否误把每批样本数写死。
    small = DataLoader(Subset(tr.dataset, range(9)), batch_size=4)
    valid = DataLoader(Subset(val.dataset, range(5)), batch_size=4)
    exam = DataLoader(Subset(te.dataset, range(10)), batch_size=4)
    with TemporaryDirectory() as folder:
        out = Path(folder)
        with patch.object(dataset, "OUTPUTS", out):
            dataset.preview(*next(iter(te)))
        weights = out / "best_model.pth"
        with patch.multiple(train, OUTPUTS=out, MODEL_PATH=weights, EPOCHS=2,
                            get_train_val_loaders=lambda batch_size: (small, valid)):
            train.train()
        with (out / "history.csv").open(encoding="utf8") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 2
        model = predict.load_model(weights)
        assert not model.training
        _, accuracy = train.evaluate(model, valid, torch.nn.CrossEntropyLoss())
        assert accuracy == max(float(row["val_acc"]) for row in rows)
        with patch.multiple(test, OUTPUTS=out, load_model=lambda: model,
                            get_test_loader=lambda batch_size: exam):
            test.evaluate()
        assert "Test Samples: 10" in (out / "test_report.txt").read_text(encoding="utf8")
        for name in ("samples.png", "loss_accuracy.png", "confusion_matrix.png"):
            with Image.open(out / name) as chart:
                chart.verify()
        for mode in ("L", "RGBA"):
            path = out / "example.png"
            Image.new(mode, (45, 30)).save(path)
            result = predict.predict_top3(model, path)
            assert len(set(name for name, _ in result)) == 3
            assert 1 >= result[0][1] >= result[1][1] >= result[2][1] >= 0
            assert predict.predict_image(model, path)[0] == result[0][0]
    print("离线自检通过。模拟权重与图表已自动清理。")


if __name__ == "__main__":
    check()
