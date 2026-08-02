"""Gradio interface for Route 2: cropped face + IP-Adapter + ControlNet."""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from generation.ip_adapter_controlnet_common import build_model, crop_largest_face


def runtime_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def generation_model():
    """Load the Route 2 model once and reuse it across requests."""
    return build_model(runtime_device())


def preview_face(reference_path: str | None):
    if not reference_path:
        return None, "请上传人脸参考图。"
    try:
        face = crop_largest_face(reference_path, runtime_device())
        return face, "人脸检测成功。"
    except Exception as exc:
        return None, f"人脸检测失败：{exc}"


def generate(
    reference_path: str | None,
    pose_image: Image.Image | None,
    prompt: str,
    negative_prompt: str,
    num_samples: int,
    width: int,
    height: int,
    steps: int,
    controlnet_scale: float,
    seed: int,
):
    """Generate images with the cropped-face Route 2 pipeline."""
    if not reference_path:
        return None, [], "请上传人脸参考图。"
    if pose_image is None:
        return None, [], "请上传已经提取好的 OpenPose 骨架图。"
    if not prompt.strip():
        return None, [], "请输入提示词。"

    try:
        face = crop_largest_face(reference_path, runtime_device())
        pose = pose_image.convert("RGB").resize((int(width), int(height)))
        images = generation_model().generate(
            pil_image=face,
            image=pose,
            controlnet_conditioning_scale=float(controlnet_scale),
            prompt=prompt.strip(),
            negative_prompt=negative_prompt.strip(),
            num_samples=int(num_samples),
            width=int(width),
            height=int(height),
            num_inference_steps=int(steps),
            seed=int(seed),
        )
        return face, images, f"成功生成 {len(images)} 张图片。"
    except Exception as exc:
        return None, [], f"生成失败：{exc}"


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="裁剪人脸 + IP-Adapter + ControlNet",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            "# 裁剪人脸 + IP-Adapter + ControlNet\n"
            "上传人脸参考图和已经提取好的 OpenPose 骨架图。"
        )

        with gr.Row():
            with gr.Column():
                reference_input = gr.Image(
                    label="人脸参考图", type="filepath", height=280
                )
                pose_input = gr.Image(
                    label="OpenPose 骨架图", type="pil", height=280
                )
                prompt = gr.Textbox(
                    label="提示词",
                    value="photo of a person in professional attire",
                    lines=2,
                )
                negative_prompt = gr.Textbox(
                    label="负面提示词",
                    value="low quality, blurry, bad anatomy, bad hands",
                    lines=2,
                )
                with gr.Accordion("生成参数", open=False):
                    num_samples = gr.Slider(1, 8, value=4, step=1, label="生成数量")
                    width = gr.Slider(256, 1024, value=512, step=64, label="宽度")
                    height = gr.Slider(256, 1024, value=768, step=64, label="高度")
                    steps = gr.Slider(10, 100, value=30, step=5, label="推理步数")
                    controlnet_scale = gr.Slider(
                        0.1, 1.5, value=0.5, step=0.1, label="姿态控制强度"
                    )
                    seed = gr.Number(value=2023, label="随机种子")
                generate_button = gr.Button("开始生成", variant="primary")

            with gr.Column():
                face_output = gr.Image(label="裁剪后的人脸", height=280)
                gallery = gr.Gallery(label="生成结果", columns=2, height=560)
                status = gr.Textbox(label="状态", interactive=False)

        reference_input.change(
            fn=preview_face,
            inputs=reference_input,
            outputs=[face_output, status],
        )
        generate_button.click(
            fn=generate,
            inputs=[
                reference_input,
                pose_input,
                prompt,
                negative_prompt,
                num_samples,
                width,
                height,
                steps,
                controlnet_scale,
                seed,
            ],
            outputs=[face_output, gallery, status],
        )
    return demo


if __name__ == "__main__":
    build_demo().launch(
        server_name=os.getenv("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        share=False,
    )
