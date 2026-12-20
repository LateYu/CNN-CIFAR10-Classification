"""在本机启动 CIFAR-10 图片分类实验室。"""
import argparse
from html import escape
from pathlib import Path

import gradio as gr
from PIL import Image

from config import ROOT, select_weights
from dataset import CLASSES
from experiments import run_cli
from predict import classify, load_model

EXAMPLES = [("cat.jpg", "猫"), ("dog.jpg", "狗"), ("airplane.jpg", "飞机")]


def percentage(p):
    if 0 < p < 0.0001:
        return "&lt;0.01%"
    if 0.9999 < p < 1:
        return "&gt;99.99%"
    return f"{p:.2%}"


def distribution(scores=None):
    """按模型输出的排名展示，条形宽度始终使用未舍入的概率。"""
    title, score = ("等待预测", "—") if not scores else (scores[0][0], percentage(scores[0][1]))
    rows = []
    for i, (label, p) in enumerate(scores or [(c, 0) for c in CLASSES]):
        rows.append(f"""
        <div class="prob {'winner' if scores and i == 0 else ''}">
          <span>{label}</span>
          <div class="track"><div style="width:{p * 100:.6f}%"></div></div>
          <span>{percentage(p) if scores else '—'}</span>
        </div>""")
    return f"""
    <section class="scores" aria-live="polite">
      <div class="verdict"><div><small>预测类别</small><strong>{title}</strong></div>
      <div><small>最高概率</small><strong>{score}</strong></div></div>
      <h2>类别概率分布</h2>
      {''.join(rows)}
    </section>"""


def predict_upload(model, image):
    if image is None:
        raise gr.Error("请先上传图片或选择示例。")
    if not isinstance(image, Image.Image):
        raise gr.Error("请上传 JPG 或 PNG 格式的图片。")
    try:
        return distribution(classify(model, image))
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise gr.Error("无法读取图片，请换用完整的 JPG 或 PNG 文件。") from exc


def build_app(model, weights):
    def analyze(image):
        return predict_upload(model, image)

    def example_handler(path):
        def use_example():
            with Image.open(path) as src:
                image = src.convert("RGB")
            return image, analyze(image)
        return use_example

    device = next(model.parameters()).device.type.upper()
    with gr.Blocks(title="CIFAR-10 · 图像分类实验室", analytics_enabled=False,
                   delete_cache=(3600, 3600)) as demo:
        gr.HTML(padding=False, value=f"""
        <header class="brand">
          <div class="mark" aria-hidden="true"><i></i><i></i><i></i><i></i></div>
          <div><b>CIFAR-10</b><span> / </span>图像分类实验室</div>
          <small>本地推理 · {device}</small>
        </header>""")
        with gr.Row(elem_id="workspace"):
            with gr.Column(elem_id="source", min_width=300):
                gr.HTML(padding=False, value="<h2>输入图片</h2>")
                photo = gr.Image(type="pil", format="png", sources=["upload"], height=322,
                                 label="上传图片", show_label=False, buttons=[], elem_id="photo",
                                 placeholder="点击上传或拖入图片\n建议使用 JPG 或 PNG")
                with gr.Row(elem_id="actions"):
                    submit = gr.Button("开始预测", variant="primary", scale=3, min_width=110)
                    clear = gr.Button("清空", min_width=70)
                gr.HTML(padding=False, value="<h3>试试示例图片</h3>")
                with gr.Row(elem_id="examples"):
                    buttons = [(gr.Button(label, icon=str(ROOT / "images" / file), min_width=80),
                                ROOT / "images" / file) for file, label in EXAMPLES]
            with gr.Column(elem_id="results", min_width=300):
                output = gr.HTML(distribution(), padding=False, label="预测结果")
        gr.HTML(padding=False, value=f"""<div class="notes"><span>模型只在十类中选择，最高概率不代表实际准确率。</span>
        <span>权重 · {escape(weights.parent.name)}/{escape(weights.name)}</span></div>""")

        submit.click(analyze, photo, output, api_name="predict")
        for button, path in buttons:
            button.click(example_handler(path), outputs=[photo, output], api_visibility="private")
        photo.input(distribution, outputs=output, queue=False, api_visibility="private")
        clear.click(lambda: (None, distribution()), outputs=[photo, output],
                    queue=False, api_visibility="private")
    return demo


def main():
    parser = argparse.ArgumentParser(description="启动本地图像分类界面")
    parser.add_argument("--weights", type=Path, help="指定权重文件")
    parser.add_argument("--port", type=int, help="指定本地端口，默认自动选择")
    args = parser.parse_args()
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error("端口范围为 1 到 65535")
    weights = select_weights(args.weights)
    model = load_model(weights)
    print("使用权重", weights)
    demo = build_app(model, weights)
    demo.launch(server_name="127.0.0.1", server_port=args.port, share=False,
                max_file_size="10mb", footer_links=[], enable_monitoring=False,
                theme=gr.themes.Base(font=["system-ui", "sans-serif"]),
                css_paths=[ROOT / "app.css"])


if __name__ == "__main__":
    run_cli(main)
