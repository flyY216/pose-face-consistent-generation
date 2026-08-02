# 姿态与人脸一致性图像生成

本项目探索如何在 Stable Diffusion 图像生成中同时控制人物身份特征与身体姿态。项目结合 InsightFace、IP-Adapter、IPAdapterFaceID 和 ControlNet OpenPose，分别实现严格 FaceID 身份控制、裁剪人脸参考控制和完整人物图参考控制三条技术路线。

这是一个由三人团队合作完成的项目，开发时间为 2025 年 9 月至 12 月。其中，FaceID 基线版本由本人独立完成；版本2和版本3由团队接力开发，本人参与代码整合、调试以及依赖冲突排查。

## 技术路线

### 1. FaceID 基线

文件：

```text
generation/faceid_baseline.py
```

该版本使用 InsightFace 从参考人脸中提取标准化身份向量，并通过 IPAdapterFaceID 和 FaceID LoRA 控制 Stable Diffusion 生成人物。

```text
人脸参考图
→ InsightFace
→ FaceID embedding
→ IPAdapterFaceID
→ Stable Diffusion
→ 生成图片
```

该版本主要验证：在不加入姿态控制的情况下，能否通过人脸身份向量保持生成结果中的人物身份特征。此版本由本人独立完成。

### 2. 裁剪人脸 + IP-Adapter + ControlNet

文件：

```text
generation/cropped_face_controlnet.py
```

该版本首先使用 InsightFace 检测参考图中的主要人脸并裁剪人脸区域。裁剪结果作为普通 IP-Adapter 的图像条件，已经提取好的 OpenPose 骨架图作为 ControlNet 的姿态条件。

```text
参考人物图
→ InsightFace 人脸检测
→ 裁剪人脸
→ 普通 IP-Adapter

已提取的 OpenPose 图
→ ControlNet OpenPose

文本提示词
→ Stable Diffusion

三类条件联合
→ 生成图片
```

该版本用于减少参考图中背景、服装和构图等信息对 IP-Adapter 的干扰，使图像条件更集中于人脸区域。该路线使用普通 IP-Adapter 图像编码，而不是 InsightFace embedding + IPAdapterFaceID。

### 3. 完整参考图 + IP-Adapter + ControlNet

文件：

```text
generation/full_reference_controlnet.py
```

该版本不裁剪人脸，而是将完整人物参考图直接输入普通 IP-Adapter，同时将已经提取好的 OpenPose 骨架图输入 ControlNet。

```text
完整人物参考图
→ 普通 IP-Adapter

已提取的 OpenPose 图
→ ControlNet OpenPose

文本提示词
→ Stable Diffusion

三类条件联合
→ 生成图片
```

与版本2相比，该路线可以同时保留参考图中的人脸、发型、服装和整体外观，但也可能将背景和构图等无关信息引入图像条件。

版本2和版本3由团队合作完成。开发过程中采用接力修改和调试代码的方式，逐步处理 IP-Adapter、ControlNet、diffusers、transformers 和模型权重格式之间的依赖与兼容问题。本人参与了两条联合路线的代码整合、调试和依赖冲突排查。

## 共用生成逻辑

文件：

```text
generation/ip_adapter_controlnet_common.py
```

版本2和版本3使用相同的模型加载与联合生成流程，因此共用该文件。其中包括：

- Stable Diffusion 1.5 基础模型加载；
- VAE 和 DDIM Scheduler 配置；
- OpenPose ControlNet 加载；
- 普通 IP-Adapter 初始化；
- InsightFace 人脸检测与裁剪；
- 文本、参考图和姿态图的联合生成；
- 输出图片保存。

两个版本的主要区别是传给 IP-Adapter 的参考内容：版本2使用裁剪后的人脸图，版本3使用完整人物参考图。

## Gradio 交互界面

文件：

```text
app/gradio_cropped_face.py
```

该界面由原始 `gradio_merge.py` 整理而来，适配版本2“裁剪人脸 + 普通 IP-Adapter + OpenPose ControlNet”。用户可以上传人脸参考图和已经提取好的 OpenPose 骨架图，并调整提示词、输出数量、分辨率、推理步数、姿态控制强度和随机种子。

该文件仅是版本2的交互界面，不是三个生成版本共用的 Gradio 文件。版本2的模型加载和生成逻辑仍由 `generation/ip_adapter_controlnet_common.py` 提供。

## 兼容工具

### LoRA 与 CLDM 权重融合

文件：

```text
compatibility/merge_lora_into_cldm.py
```

该工具用于处理 diffusers 风格 LoRA 权重与原始 CLDM/ControlNet 模型之间的参数命名和结构差异，主要功能包括：

- 读取 `.safetensors` 或 PyTorch LoRA 权重；
- 配对 LoRA up/down 矩阵；
- 将 diffusers UNet 参数名称映射到 CLDM 参数名称；
- 计算 LoRA 低秩权重增量；
- 将匹配成功的权重融合到原始 CLDM 模型；
- 输出融合后的模型权重。

### ControlNet 权重格式转换

文件：

```text
tools/convert_controlnet_pth_to_diffusers.py
```

该工具用于将原始 CLDM 格式的 ControlNet 权重转换为 diffusers 可以通过 `ControlNetModel.from_pretrained()` 加载的目录格式，并包含部分针对不同 diffusers 和 transformers 版本的兼容处理。

```text
原始 ControlNet .pth / .safetensors
→ 读取 CLDM 配置和权重
→ 转换模型结构与权重名称
→ diffusers ControlNet 目录
```

## 项目结构

```text
pose-face-consistent-generation/
├── app/
│   └── gradio_cropped_face.py
├── generation/
│   ├── __init__.py
│   ├── faceid_baseline.py
│   ├── cropped_face_controlnet.py
│   ├── full_reference_controlnet.py
│   └── ip_adapter_controlnet_common.py
├── compatibility/
│   └── merge_lora_into_cldm.py
├── tools/
│   └── convert_controlnet_pth_to_diffusers.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## 模型配置

模型路径通过环境变量配置，示例见 `.env.example`。主要配置包括：

```text
BASE_MODEL_PATH
VAE_MODEL_PATH
IP_ADAPTER_REPO
FACEID_IP_ADAPTER_CHECKPOINT
FACEID_LORA_PATH
CONTROLNET_MODEL_PATH
IMAGE_ENCODER_PATH
IP_ADAPTER_CHECKPOINT
```

模型权重不包含在本仓库中。

## 主要依赖

- Python
- PyTorch
- diffusers
- transformers
- InsightFace
- OpenCV
- IP-Adapter
- ControlNet / CLDM
- safetensors
- OmegaConf

项目实际推理需要较大的计算资源，推荐使用支持 CUDA 的 NVIDIA GPU。

## 代码整理说明

本仓库由原服务器数据盘中的代码备份整理而成。整理过程中：

- 将代码拆分为 FaceID 基线、裁剪人脸联合生成和完整参考图联合生成三条技术路线；
- 清理原代码中的服务器绝对路径，统一改为环境变量配置；
- 保留 LoRA 权重融合和 ControlNet 权重格式转换工具；
- 对整理后的 Python 文件进行了静态语法检查。

由于原服务器的完整运行环境和模型权重未一并保留，当前整理版本未进行端到端生成验证。

## 使用规范

本项目涉及人脸参考和身份相关图像生成。使用时应获得相关人物授权，不得用于身份冒充、欺骗、未经同意的人脸生成或其他不当用途。

## 第三方组件

本项目依赖 Stable Diffusion、ControlNet、InsightFace、IP-Adapter、diffusers 等第三方项目。相关模型、代码和权重受其各自许可证约束，本仓库不重新分发第三方模型权重。
