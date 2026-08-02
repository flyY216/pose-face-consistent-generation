#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将原始 ControlNet 权重 (.pth/.safetensors，CLDM格式) 转换为 diffusers 的本地目录结构。

- 适配 SD1.5 的 ControlNet（如 openpose/canny/normal/scribble 等）
- 输出目录包含 `config.json` 与 `diffusion_pytorch_model.bin`，可用 `ControlNetModel.from_pretrained(<输出目录>)` 直接加载
- 兼容离线环境（不访问 Hugging Face Hub）
- 默认在 `conda` 的 `faceid` 环境中运行（示例命令见下）

用法示例：
  conda run -n faceid python convert_controlnet_pth_to_diffusers.py \
    --input ./models/control_sd15_openpose.pth \
    --output ./models/diffusers_control_sd15_openpose

可选参数：
  --save-safetensors   将权重保存为 .safetensors（否则保存为 .bin）
  --original-config    指定原始 CLDM YAML（默认 ./models/cldm_v15.yaml）
  --image-size         指定图像大小（默认 512）
"""

import os
import json
import argparse
from typing import Dict

import torch
from omegaconf import OmegaConf

# -------- transformers 兼容补丁（避免 diffusers 在某些版本上导入失败） --------
try:
    import transformers as _tf
    # SAFE_WEIGHTS_NAME / WEIGHTS_NAME 兼容
    try:
        from transformers.utils import SAFE_WEIGHTS_NAME as _S
    except Exception:
        try:
            from transformers.utils.constants import SAFE_WEIGHTS_NAME as _S
            _tf.utils.SAFE_WEIGHTS_NAME = _S
        except Exception:
            _tf.utils.SAFE_WEIGHTS_NAME = "model.safetensors"
            print("[compat] 设置SAFE_WEIGHTS_NAME占位为 'model.safetensors'.")
    try:
        from transformers.utils import WEIGHTS_NAME as _W
    except Exception:
        try:
            from transformers.utils.constants import WEIGHTS_NAME as _W
            _tf.utils.WEIGHTS_NAME = _W
        except Exception:
            _tf.utils.WEIGHTS_NAME = "pytorch_model.bin"
            print("[compat] 设置WEIGHTS_NAME占位为 'pytorch_model.bin'.")
    # CLIPImageProcessor 兼容
    try:
        from transformers import CLIPImageProcessor as _CIP  # noqa: F401
    except Exception as e:
        print("[compat] CLIPImageProcessor 不可用，尝试回退：", e)
        try:
            from transformers import CLIPFeatureExtractor as _CFE
            _tf.CLIPImageProcessor = _CFE
            print("[compat] 使用CLIPFeatureExtractor作为CLIPImageProcessor别名。")
        except Exception:
            try:
                from transformers import AutoImageProcessor as _AIP
                _tf.CLIPImageProcessor = _AIP
                print("[compat] 使用AutoImageProcessor作为CLIPImageProcessor别名。")
            except Exception as e3:
                class _Dummy:
                    def __init__(self, *args, **kwargs):
                        pass
                _tf.CLIPImageProcessor = _Dummy
                print("[compat] 无法提供真实CLIPImageProcessor，使用占位：", e3)
    # 投影类占位（旧版transformers可能缺失）
    for _name in ("CLIPTextModelWithProjection", "CLIPVisionModelWithProjection"):
        if not hasattr(_tf, _name):
            class _Dummy:
                def __init__(self, *args, **kwargs):
                    pass
            setattr(_tf, _name, _Dummy)
            print(f"[compat] 注入占位 {_name}")
except Exception as e:
    print(f"[warn] 导入transformers失败：{e}")

# -------- diffusers 转换函数（优先使用 convert_controlnet_checkpoint） --------
try:
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import (
        convert_controlnet_checkpoint,
        create_unet_diffusers_config,
    )
except Exception as e:
    convert_controlnet_checkpoint = None
    create_unet_diffusers_config = None
    print("[error] 无法导入 convert_controlnet_checkpoint 或 create_unet_diffusers_config：", e)

# 作为兼容回退：旧版接口
try:
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import convert_controlnet_state_dict
except Exception as e:
    convert_controlnet_state_dict = None
    print("[warn] convert_controlnet_state_dict 不可用：", e)

# -------- 加载原始 state_dict --------

def load_state_dict_any(path: str, device: str = "cpu") -> Dict[str, torch.Tensor]:
    assert os.path.exists(path), f"输入文件不存在：{path}"
    sd = torch.load(path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    assert isinstance(sd, dict), "加载到的权重不是字典格式"
    print(f"[info] 加载完成：{path}（键数={len(sd)}）")
    return sd

# -------- SD1.5 的 ControlNet 配置（diffusers） --------

def sd15_controlnet_config() -> Dict:
    return {
        "_class_name": "ControlNetModel",
        "_diffusers_version": "0.24.0",
        "in_channels": 4,
        "conditioning_channels": 3,
        "flip_sin_to_cos": True,
        "freq_shift": 0,
        "down_block_types": [
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "CrossAttnDownBlock2D",
            "DownBlock2D",
        ],
        "mid_block_type": "UNetMidBlock2DCrossAttn",
        "only_cross_attention": False,
        "block_out_channels": [320, 640, 1280, 1280],
        "layers_per_block": 2,
        "controlnet_conditioning_channel_order": "rgb",
    }

# -------- 主流程 --------

def main():
    parser = argparse.ArgumentParser(description="Convert ControlNet .pth (CLDM) -> diffusers directory")
    parser.add_argument("--input", type=str, required=True, help="原始ControlNet权重(.pth/.safetensors)")
    parser.add_argument("--output", type=str, required=True, help="输出diffusers目录")
    parser.add_argument("--save-safetensors", action="store_true", help="保存为safetensors格式")
    parser.add_argument("--original-config", type=str, default="./models/cldm_v15.yaml", help="原始CLDM YAML配置路径")
    parser.add_argument("--image-size", type=int, default=512, help="图像大小（通常为512）")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # 1) 读取原始CLDM权重
    orig_sd = load_state_dict_any(args.input)

    # 2) 生成 diffusers 的 ControlNet 配置
    u_cfg = None
    original_config_params = None
    if create_unet_diffusers_config is not None:
        try:
            oc = OmegaConf.load(args.original_config)
            original_config_params = oc.model.control_stage_config.params
            u_cfg = create_unet_diffusers_config(original_config_params, image_size=args.image_size, controlnet=True)
            print("[info] 使用 create_unet_diffusers_config 构建 ControlNet 配置。")
        except Exception as e:
            print("[warn] 构建配置失败，回退到 SD1.5 默认：", e)
    if u_cfg is None:
        u_cfg = sd15_controlnet_config()
        print("[info] 使用 SD1.5 默认 ControlNet 配置。")

    # 3) 采用首选的转换API进行权重加载
    controlnet = None
    if convert_controlnet_checkpoint is not None:
        print("[info] 运行 convert_controlnet_checkpoint ...")
        controlnet = convert_controlnet_checkpoint(
            checkpoint=orig_sd,
            original_config=original_config_params if original_config_params is not None else OmegaConf.create({}),
            checkpoint_path=args.input,
            image_size=args.image_size,
            upcast_attention=False,
            extract_ema=False,
            use_linear_projection=None,
            cross_attention_dim=1280,
        )
        print("[ok] 转换并构建 ControlNetModel 成功。")
    else:
        if convert_controlnet_state_dict is None:
            raise RuntimeError(
                "无法导入 diffusers 的转换函数（convert_controlnet_checkpoint / convert_controlnet_state_dict）。"
            )
        print("[info] 运行 convert_controlnet_state_dict 回退路径...")
        converted: Dict[str, torch.Tensor] = convert_controlnet_state_dict(orig_sd, u_cfg)
        from diffusers import ControlNetModel
        controlnet = ControlNetModel.from_config(u_cfg)
        controlnet.load_state_dict(converted)
        print("[ok] 回退转换并构建 ControlNetModel 成功。")

    # 4) 保存到本地 diffusers 目录
    try:
        controlnet.save_pretrained(args.output)
        print(f"[ok] save_pretrained 写出：{args.output}")
    except Exception as e:
        print("[warn] save_pretrained 失败，改用手动写出：", e)
        cfg_path = os.path.join(args.output, "config.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(u_cfg, f, ensure_ascii=False, indent=2)
        if args.save_safetensors:
            try:
                import safetensors.torch as st
                out_w = os.path.join(args.output, "diffusion_pytorch_model.safetensors")
                st.save_file(controlnet.state_dict(), out_w)
                print(f"[ok] 保存权重(safetensors)：{out_w}")
            except Exception as e2:
                print("[warn] 保存safetensors失败，改用bin：", e2)
                out_w = os.path.join(args.output, "diffusion_pytorch_model.bin")
                torch.save(controlnet.state_dict(), out_w)
                print(f"[ok] 保存权重(bin)：{out_w}")
        else:
            out_w = os.path.join(args.output, "diffusion_pytorch_model.bin")
            torch.save(controlnet.state_dict(), out_w)
            print(f"[ok] 保存权重(bin)：{out_w}")

    print("[done] 转换成功！可将 CONTROLNET_MODEL_PATH 设置为该输出目录。")


if __name__ == "__main__":
    main()
