"""实验目录、权重选择和命令行共用的参数检查。"""
import argparse
from datetime import datetime
import hashlib
import json
import re

from config import OUTPUTS

RELEASE = "https://github.com/LateYu/CNN-CIFAR10-Classification/releases/tag/v1.1.0"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def new_run(name=None):
    name = name or datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("实验名仅限文字、数字、下划线和短横线。")
    folder = OUTPUTS / name
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise ValueError(f"实验目录已存在：{folder}。请更换 --name，或省略它自动命名。") from None
    return folder


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, **fields):
    path.write_text(json.dumps(fields, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_cli(main):
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"运行失败：{exc}") from None
