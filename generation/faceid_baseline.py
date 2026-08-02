"""Route 1: strict FaceID baseline using InsightFace embeddings."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import torch
from diffusers import AutoencoderKL, DDIMScheduler, StableDiffusionPipeline
from insightface.app import FaceAnalysis


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def extract_faceid_embedding(image_path: str, device: str) -> torch.Tensor:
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

    largest = max(
        faces,
        key=lambda face: (face["bbox"][2] - face["bbox"][0])
        * (face["bbox"][3] - face["bbox"][1]),
    )
    return torch.from_numpy(largest.normed_embedding).unsqueeze(0)


def build_model(device: str):
    ip_adapter_repo = Path(required_env("IP_ADAPTER_REPO")).expanduser().resolve()
    if not ip_adapter_repo.exists():
        raise FileNotFoundError(f"IP-Adapter repository not found: {ip_adapter_repo}")
    sys.path.insert(0, str(ip_adapter_repo))
    from ip_adapter.ip_adapter_faceid_separate import IPAdapterFaceID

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
    pipeline = StableDiffusionPipeline.from_pretrained(
        required_env("BASE_MODEL_PATH"),
        torch_dtype=dtype,
        scheduler=scheduler,
        vae=vae,
        feature_extractor=None,
        safety_checker=None,
    ).to(device)
    pipeline.load_lora_weights(required_env("FACEID_LORA_PATH"))
    pipeline.fuse_lora()
    return IPAdapterFaceID(
        pipeline,
        required_env("FACEID_IP_ADAPTER_CHECKPOINT"),
        device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict FaceID generation baseline")
    parser.add_argument("--reference-image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--negative-prompt",
        default="monochrome, lowres, bad anatomy, worst quality, blurry",
    )
    parser.add_argument("--output-dir", default="outputs/faceid_baseline")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2023)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    embedding = extract_faceid_embedding(args.reference_image, device)
    model = build_model(device)
    images = model.generate(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        faceid_embeds=embedding,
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


if __name__ == "__main__":
    main()
