"""Shared implementation for the two ordinary IP-Adapter + ControlNet routes."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    StableDiffusionControlNetPipeline,
)
from insightface.app import FaceAnalysis
from PIL import Image


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def crop_largest_face(image_path: str, device: str) -> Image.Image:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read reference image: {image_path}")

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device == "cuda"
        else ["CPUExecutionProvider"]
    )
    analyser = FaceAnalysis(name="buffalo_l", providers=providers)
    analyser.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
    faces = analyser.get(image)
    if not faces:
        raise ValueError("No face detected in the reference image")

    face = max(
        faces,
        key=lambda item: (item["bbox"][2] - item["bbox"][0])
        * (item["bbox"][3] - item["bbox"][1]),
    )
    x1, y1, x2, y2 = face["bbox"].astype(int)
    margin_x = int((x2 - x1) * 0.1)
    margin_y = int((y2 - y1) * 0.1)
    x1, y1 = max(0, x1 - margin_x), max(0, y1 - margin_y)
    x2 = min(image.shape[1], x2 + margin_x)
    y2 = min(image.shape[0], y2 + margin_y)
    cropped = image[y1:y2, x1:x2]
    cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
    return Image.fromarray(cropped).resize((256, 256))


def load_full_reference(image_path: str) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def build_model(device: str):
    ip_adapter_repo = Path(required_env("IP_ADAPTER_REPO")).expanduser().resolve()
    if not ip_adapter_repo.exists():
        raise FileNotFoundError(f"IP-Adapter repository not found: {ip_adapter_repo}")
    sys.path.insert(0, str(ip_adapter_repo))
    from ip_adapter import IPAdapter

    dtype = torch.float16 if device == "cuda" else torch.float32
    scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        set_alpha_to_one=False,
        steps_offset=1,
    )
    vae = AutoencoderKL.from_pretrained(
        required_env("VAE_MODEL_PATH"), torch_dtype=dtype
    )
    controlnet = ControlNetModel.from_pretrained(
        required_env("CONTROLNET_MODEL_PATH"), torch_dtype=dtype
    )
    pipeline = StableDiffusionControlNetPipeline.from_pretrained(
        required_env("BASE_MODEL_PATH"),
        controlnet=controlnet,
        torch_dtype=dtype,
        scheduler=scheduler,
        vae=vae,
        feature_extractor=None,
        safety_checker=None,
    ).to(device)
    if device == "cuda":
        try:
            pipeline.enable_xformers_memory_efficient_attention()
        except Exception:
            pass
    return IPAdapter(
        pipeline,
        required_env("IMAGE_ENCODER_PATH"),
        required_env("IP_ADAPTER_CHECKPOINT"),
        device,
    )


def run(use_face_crop: bool, route_name: str) -> None:
    parser = argparse.ArgumentParser(description=route_name)
    parser.add_argument("--reference-image", required=True)
    parser.add_argument(
        "--pose-image",
        required=True,
        help="An already extracted OpenPose control image, not an ordinary photo",
    )
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--negative-prompt",
        default="monochrome, lowres, bad anatomy, worst quality, blurry",
    )
    parser.add_argument("--output-dir", default=f"outputs/{route_name}")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--controlnet-scale", type=float, default=0.5)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    reference = (
        crop_largest_face(args.reference_image, device)
        if use_face_crop
        else load_full_reference(args.reference_image)
    )
    pose = Image.open(args.pose_image).convert("RGB").resize((args.width, args.height))
    model = build_model(device)
    images = model.generate(
        pil_image=reference,
        image=pose,
        controlnet_conditioning_scale=args.controlnet_scale,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        num_samples=args.num_samples,
        width=args.width,
        height=args.height,
        num_inference_steps=args.steps,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, image in enumerate(images):
        image.save(output_dir / f"output_{index:02d}.png")
