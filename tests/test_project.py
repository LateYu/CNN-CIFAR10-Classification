"""无需下载数据或发布权重的回归测试。"""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import URLError

import torch
from torch.utils.data import DataLoader, TensorDataset

import config
import dataset
import evaluate
import experiments
import predict
import train


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "outputs"
        self.out.mkdir()
        self.legacy = self.out / "best_model.pth"
        self.pretrained = self.root / "weights" / "best_model.pth"
        self.pretrained.parent.mkdir()
        stack = ExitStack()
        self.addCleanup(stack.close)
        for module in (config, experiments, evaluate):
            stack.enter_context(patch.object(module, "OUTPUTS", self.out))
        stack.enter_context(patch.object(config, "MODEL_PATH", self.legacy))
        stack.enter_context(patch.object(config, "PRETRAINED", self.pretrained))

    def test_weight_priority(self):
        self.legacy.touch()
        self.assertEqual(config.select_weights(), self.legacy)
        self.pretrained.touch()
        self.assertEqual(config.select_weights(), self.pretrained)
        run = experiments.new_run("trial")
        weights = run / "best_model.pth"
        weights.touch()
        self.assertEqual(config.select_weights(), self.pretrained)
        (run / "run.json").write_text("{}")
        self.assertEqual(config.select_weights(), weights)
        self.assertEqual(config.select_weights(self.legacy), self.legacy)

    def test_experiment_isolation(self):
        self.pretrained.write_bytes(b"keep")
        self.legacy.write_bytes(b"legacy")
        loader = DataLoader(TensorDataset(torch.randn(3, 3, 32, 32), torch.arange(3)), batch_size=2)
        with patch.object(train, "get_train_val_loaders", return_value=(loader, loader)):
            first = train.train(name="first", epochs=1, batch_size=2)
            original = experiments.fingerprint(first)
            second = train.train(name="second", epochs=1, batch_size=2)
        self.assertEqual(config.select_weights(), second)
        self.assertEqual(original, experiments.fingerprint(first))
        self.assertEqual(self.pretrained.read_bytes(), b"keep")
        self.assertEqual(self.legacy.read_bytes(), b"legacy")
        with patch.object(evaluate, "get_test_loader", return_value=loader):
            one = evaluate.evaluate(first)
            two = evaluate.evaluate(first)
        self.assertNotEqual(one, two)
        self.assertEqual(one.parent, first.parent)
        self.assertEqual(json.loads((one / "metrics.json").read_text(encoding="utf8"))["sha256"], original)
        self.assertTrue((two / "test_report.txt").exists())
        self.assertFalse((second.parent / "test_report.txt").exists())

    def test_invalid_name_and_duplicate(self):
        experiments.new_run("baseline")
        for name in ("../outside", ".", "baseline", "evaluations", ""):
            with self.assertRaises(ValueError):
                experiments.new_run(name)

    def test_duplicate_rejected_before_download(self):
        experiments.new_run("used")
        with patch.object(train, "get_train_val_loaders") as loaders:
            with self.assertRaisesRegex(ValueError, "已存在"):
                train.train(name="used")
            loaders.assert_not_called()

    def test_invalid_arguments(self):
        with self.assertRaises(argparse.ArgumentTypeError):
            experiments.positive("0")
        with self.assertRaises(ValueError):
            train.train(lr=float("nan"))

    def test_download_error(self):
        with patch.object(dataset.datasets, "CIFAR10", side_effect=URLError("offline")):
            with self.assertRaisesRegex(RuntimeError, "常见问题"):
                dataset.get_test_loader()

    def test_weight_errors(self):
        with self.assertRaisesRegex(FileNotFoundError, "releases"):
            predict.load_model()
        self.pretrained.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "权重读取失败"):
            predict.load_model()

    def test_image_and_top_k(self):
        model = predict.CNN().eval()
        self.assertEqual(len(predict.predict_topk(model, config.ROOT / "images/cat.jpg", 5)), 5)
        with patch.object(predict, "load_model", return_value=model), patch(
                "sys.argv", ["predict.py", str(config.ROOT / "README.md")]):
            with self.assertRaisesRegex(SystemExit, "无法读取图片"):
                experiments.run_cli(predict.main)
