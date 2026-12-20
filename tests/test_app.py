"""用随机初始化模型验证网页和命令行的计算一致，无需下载权重。"""
import math
import unittest

import gradio as gr
from PIL import Image
import torch

from app import build_app, distribution, predict_upload
from config import PRETRAINED, ROOT
from dataset import CLASSES
from model import CNN
from predict import classify, predict_topk


class AppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = CNN().eval()

    def test_probabilities_and_cli_agree(self):
        path = ROOT / "images/cat.jpg"
        with Image.open(path) as image:
            scores = classify(self.model, image)
        self.assertEqual([v for _, v in scores], sorted((v for _, v in scores), reverse=True))
        self.assertCountEqual([name for name, _ in scores], CLASSES)
        self.assertTrue(math.isclose(sum(p for _, p in scores), 1, abs_tol=1e-6))
        self.assertEqual(scores[:3], predict_topk(self.model, path, 3))
        self.assertEqual(distribution(scores).count('class="track"'), 10)

    def test_empty_and_non_rgb(self):
        with self.assertRaises(gr.Error):
            predict_upload(self.model, None)
        for mode in ("L", "RGBA"):
            result = predict_upload(self.model, Image.new(mode, (45, 20)))
            self.assertIn("winner", result)
            self.assertNotIn("等待预测", result)

    async def test_interface(self):
        demo = build_app(self.model, PRETRAINED)
        self.assertTrue(any(fn.api_name == "predict" for fn in demo.fns.values()))
