"""Merge Diffusers-style LoRA weights into an original CLDM/ControlNet model.

This is the compatibility logic extracted from the original dynamic-LoRA
experiment. It contains no model-specific LoRA configuration and no UI.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch


DOWN_ATTENTION_MAP = {
    (0, 0): "input_blocks.1.1",
    (1, 0): "input_blocks.4.1",
    (1, 1): "input_blocks.5.1",
    (2, 0): "input_blocks.7.1",
    (2, 1): "input_blocks.8.1",
}
MID_ATTENTION = "middle_block.1"
UP_ATTENTION_MAP = {
    (0, 0): "output_blocks.3.1",
    (0, 1): "output_blocks.4.1",
    (0, 2): "output_blocks.5.1",
    (1, 0): "output_blocks.7.1",
    (1, 1): "output_blocks.8.1",
    (1, 2): "output_blocks.9.1",
    (2, 0): "output_blocks.11.1",
    (2, 1): "output_blocks.12.1",
    (2, 2): "output_blocks.13.1",
}


def compose_lora_delta(
    up: torch.Tensor, down: torch.Tensor, base: torch.Tensor
) -> torch.Tensor:
    """Return W_up @ W_down reshaped to the target linear/conv weight."""
    if base.ndim == 2:
        up_matrix = up.squeeze().reshape(base.shape[0], -1)
        down_matrix = down.squeeze().reshape(up_matrix.shape[1], base.shape[1])
        return torch.matmul(up_matrix, down_matrix)

    if base.ndim == 4:
        out_channels, in_channels, kernel_h, kernel_w = base.shape
        up_matrix = up.reshape(out_channels, -1)
        rank = up_matrix.shape[1]
        down_matrix = down.reshape(rank, -1)
        expected_inputs = in_channels * kernel_h * kernel_w
        if down_matrix.shape[1] != expected_inputs:
            raise ValueError(
                f"LoRA input size {down_matrix.shape[1]} does not match "
                f"target size {expected_inputs}"
            )
        return torch.matmul(up_matrix, down_matrix).reshape_as(base)

    raise ValueError(f"Unsupported target weight rank: {base.ndim}")


def parse_module(module: str) -> Tuple[str, str]:
    """Map a Diffusers UNet module name to a CLDM key prefix and tail."""
    parts = module.split("_")
    prefix = ""

    if len(parts) >= 3 and parts[:2] == ["down", "blocks"]:
        block = int(parts[2])
        attention = int(parts[parts.index("attentions") + 1]) if "attentions" in parts else 0
        base = DOWN_ATTENTION_MAP.get((block, attention), "")
        prefix = f"model.diffusion_model.{base}" if base else ""
    elif len(parts) >= 3 and parts[:2] == ["up", "blocks"]:
        block = int(parts[2])
        attention = int(parts[parts.index("attentions") + 1]) if "attentions" in parts else 0
        base = UP_ATTENTION_MAP.get((block, attention), "")
        prefix = f"model.diffusion_model.{base}" if base else ""
    elif len(parts) >= 2 and parts[:2] == ["mid", "block"]:
        prefix = f"model.diffusion_model.{MID_ATTENTION}"

    if not prefix:
        return "", ""

    if "attentions" in parts and "transformer" in parts:
        transformer_index = int(parts[parts.index("transformer") + 2])
        prefix += f".transformer_blocks.{transformer_index}"

    attention_name = "attn1" if "attn1" in parts else "attn2" if "attn2" in parts else ""
    if "_to_q" in module:
        tail = f"{attention_name}.to_q" if attention_name else "to_q"
    elif "_to_k" in module:
        tail = f"{attention_name}.to_k" if attention_name else "to_k"
    elif "_to_v" in module:
        tail = f"{attention_name}.to_v" if attention_name else "to_v"
    elif "_to_out" in module:
        tail = f"{attention_name}.to_out.0" if attention_name else "to_out.0"
    elif "proj_in" in module:
        tail = "proj_in"
    elif "proj_out" in module:
        tail = "proj_out"
    elif "ff_net_0_proj" in module:
        tail = "ff.net.0.proj"
    elif "ff_net_2" in module:
        tail = "ff.net.2"
    else:
        tail = ""
    return prefix, tail


def collect_lora_pairs(weights: Dict[str, torch.Tensor]) -> List[Dict]:
    modules: Dict[str, Dict[str, torch.Tensor]] = {}
    for key, value in weights.items():
        if not key.startswith("lora_unet_"):
            continue
        source = key[len("lora_unet_") :]
        for suffix in (".lora_up.weight", ".lora_down.weight", ".alpha"):
            if source.endswith(suffix):
                source = source[: -len(suffix)]
                break
        prefix, tail = parse_module(source)
        if not prefix or not tail:
            continue
        target = f"{prefix}.{tail}"
        pair = modules.setdefault(target, {})
        if key.endswith("lora_up.weight"):
            pair["up"] = value
        elif key.endswith("lora_down.weight"):
            pair["down"] = value
        elif key.endswith("alpha"):
            pair["alpha"] = value
    return [{"target": target, "pair": pair} for target, pair in modules.items()]


def load_lora_file(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    loaded = torch.load(path, map_location="cpu")
    return loaded["state_dict"] if "state_dict" in loaded else loaded


def merge_lora(model, lora_path: str, strength: float = 1.0) -> Dict[str, int]:
    """Merge matching LoRA pairs into a loaded CLDM model in place."""
    lora_weights = load_lora_file(lora_path)
    model_state = model.state_dict()
    pairs = collect_lora_pairs(lora_weights)
    applied = 0
    skipped = 0

    for item in pairs:
        weight_key = f"{item['target']}.weight"
        pair = item["pair"]
        if weight_key not in model_state or "up" not in pair or "down" not in pair:
            skipped += 1
            continue

        base = model_state[weight_key]
        rank = pair["down"].shape[0]
        lora_alpha = float(pair.get("alpha", torch.tensor(rank)).flatten()[0])
        scale = strength * lora_alpha / max(rank, 1)
        try:
            delta = compose_lora_delta(
                pair["up"].float(), pair["down"].float(), base.float()
            )
        except (RuntimeError, ValueError):
            skipped += 1
            continue
        model_state[weight_key] = (base.float() + scale * delta).to(base.dtype)
        applied += 1

    model.load_state_dict(model_state, strict=False)
    return {"discovered": len(pairs), "applied": applied, "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge a Diffusers-style LoRA into an original CLDM checkpoint"
    )
    parser.add_argument("--cldm-repo", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--lora", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()

    import sys

    sys.path.insert(0, str(Path(args.cldm_repo).expanduser().resolve()))
    from cldm.model import create_model, load_state_dict

    model = create_model(args.config).cpu()
    model.load_state_dict(load_state_dict(args.checkpoint, location="cpu"))
    report = merge_lora(model, args.lora, args.strength)
    torch.save(model.state_dict(), args.output)
    print(report)


if __name__ == "__main__":
    main()
