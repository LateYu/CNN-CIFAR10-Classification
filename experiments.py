"""创建实验目录、记录校验值并统一处理命令行错误。"""
import argparse
from datetime import datetime
import hashlib
import json
import re

from config import OUTPUTS

RELEASE = "https://github.com/LateYu/CNN-CIFAR10-Classification/releases/tag/v1.2.0"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def check_name(name):
    if name is None:
        return
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("实验名仅限文字、数字、下划线和短横线。")
    if name.casefold() == "evaluations":
        raise ValueError("evaluations 用于保存外部权重的评估记录，请换一个实验名。")
    if (OUTPUTS / name).exists():
        raise ValueError(f"实验目录已存在：{OUTPUTS / name}。请更换 --name，或省略它自动命名。")


def new_run(name=None):
    check_name(name)
    folder = OUTPUTS / (name or datetime.now().strftime("run_%Y%m%d_%H%M%S_%f"))
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise ValueError(f"实验目录已存在：{folder}。请更换 --name，或省略它自动命名。") from None
    return folder


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, **fields):
    # 先写临时文件，避免中途退出时将半份记录当成完成标记。
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(fields, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def run_cli(main):
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"运行失败：{exc}") from None
