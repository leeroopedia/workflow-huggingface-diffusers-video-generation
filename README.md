# Diffusers Video Generation

> Generate videos from text prompts or reference images using state-of-the-art video diffusion models through Hugging Face Diffusers.

## Overview

### What is this?

This workflow generates video clips from text descriptions (or reference images) using open video diffusion models. It provides a unified interface across multiple model families so you can switch between backends without rewriting your generation code.

### Why use this?

Video diffusion models are powerful but come with significant complexity: each model family has different pipeline classes, parameter defaults, memory requirements, and output formats. This workflow handles those differences behind a common API, applies essential memory optimizations automatically, and exports results to standard video files.

Without this workflow, you would need to read the documentation for each model family separately, manually configure CPU offloading and VAE tiling, and write custom export code for each pipeline.

### When to use this?

Use this workflow when you need to:

- Generate short video clips (2-10 seconds) from text descriptions
- Animate a still image into a video sequence
- Compare output quality across different video diffusion models
- Prototype video content with reproducible generation seeds

**Example use cases:**

- Creative content generation for social media or presentations
- Prototype animations from concept art or storyboards
- Visual effects previews before committing to full production
- Research benchmarking across video diffusion architectures

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with >= 12 GB VRAM (CPU offloading enabled by default)
- ~25 GB disk space per model (weights downloaded on first use)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-diffusers-video-generation.git
cd workflow-huggingface-diffusers-video-generation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Generate a video with Wan 14B (text-to-video)
python scripts/generate_video.py \
    --config config/wan_t2v.yaml \
    --prompt "A cat playing piano in a jazz bar, cinematic lighting" \
    --seed 42

# Generate with HunyuanVideo (720p)
python scripts/generate_video.py \
    --config config/hunyuan_video.yaml \
    --prompt "Ocean waves crashing on a rocky coastline at golden hour"

# Image-to-video with Wan
python scripts/generate_video.py \
    --config config/wan_i2v.yaml \
    --prompt "The astronaut starts walking forward" \
    --image path/to/reference.png
```

---

## Project Structure

```
workflow-huggingface-diffusers-video-generation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                      # YAML configurations per model family
│   ├── wan_t2v.yaml             # Wan text-to-video defaults
│   ├── wan_i2v.yaml             # Wan image-to-video defaults
│   ├── hunyuan_video.yaml       # HunyuanVideo defaults
│   └── cogvideox.yaml           # CogVideoX defaults
├── src/                         # Core library
│   ├── __init__.py
│   ├── pipelines/               # Pipeline wrappers per model family
│   │   ├── __init__.py          # Factory function and registry
│   │   ├── base.py              # Abstract base class
│   │   ├── wan.py               # Wan T2V and I2V wrappers
│   │   ├── hunyuan.py           # HunyuanVideo wrapper
│   │   └── cogvideox.py         # CogVideoX wrapper
│   ├── memory/                  # Memory optimization utilities
│   │   ├── __init__.py
│   │   └── optimization.py      # CPU offload, VAE tiling/slicing
│   └── utils/                   # Shared utilities
│       ├── __init__.py
│       ├── config.py            # YAML config loading and merging
│       └── video_export.py      # Frame-to-MP4 export
├── scripts/                     # CLI entry points
│   ├── generate_video.py        # Main generation script
│   └── list_pipelines.py        # Print available pipelines
└── examples/
    └── quickstart.py            # Minimal end-to-end example
```

**Why this structure?** Video generation is an inference workflow, so the code is organised around pipeline selection, memory management, and output export rather than training loops or data processing. Each model family gets its own module under `src/pipelines/` to isolate family-specific logic while sharing the common `VideoPipelineWrapper` interface.

---

## Configuration

Each YAML config file sets defaults for a specific model family. CLI flags override any config value.

### Key Parameters

| Parameter | Description | Wan T2V | HunyuanVideo | CogVideoX |
|-----------|-------------|---------|--------------|-----------|
| `model_id` | Hugging Face model identifier | `Wan-AI/Wan2.1-T2V-14B-Diffusers` | `hunyuanvideo-community/HunyuanVideo` | `THUDM/CogVideoX-5b` |
| `height` | Video height in pixels | `480` | `720` | `480` |
| `width` | Video width in pixels | `832` | `1280` | `720` |
| `num_frames` | Number of frames to generate | `81` | `129` | `49` |
| `num_inference_steps` | Denoising steps | `50` | `50` | `50` |
| `guidance_scale` | Classifier-free guidance strength | `5.0` | `6.0` | `6.0` |
| `fps` | Output video frame rate | `16` | `24` | `8` |
| `enable_cpu_offload` | Move models to GPU only during forward pass | `true` | `true` | `true` |
| `enable_vae_tiling` | Decode video latents in spatial tiles | `true` | `true` | `true` |

---

## Detailed Usage

### Step-by-Step Guide

The video generation workflow proceeds through five stages:

1. **Pipeline Selection** - Choose a model family based on your quality, speed, and memory requirements.
2. **Model Loading and Memory Setup** - Load pretrained weights and enable CPU offloading and VAE tiling.
3. **Input Preparation** - Provide a text prompt (and optionally a reference image for I2V).
4. **Video Denoising** - The model iteratively removes noise from a random latent tensor, guided by your prompt.
5. **Video Decoding and Export** - The 3D VAE decodes latents into pixel-space frames, exported as MP4.

### Supported Pipelines

| Pipeline | Mode | Default Model | Typical VRAM |
|----------|------|---------------|-------------|
| `wan-t2v` | Text-to-video | Wan 14B | ~12 GB (offloaded) |
| `wan-i2v` | Image-to-video | Wan I2V 14B | ~12 GB (offloaded) |
| `hunyuan-video` | Text-to-video | HunyuanVideo | ~18 GB (offloaded) |
| `cogvideox` | Text-to-video | CogVideoX 5B | ~12 GB (offloaded) |

### Advanced Options

```bash
# Override resolution and frame count
python scripts/generate_video.py --pipeline wan-t2v \
    --prompt "A timelapse of flowers blooming" \
    --height 720 --width 1280 --num_frames 121

# Use bfloat16 precision (recommended for Ampere+ GPUs)
python scripts/generate_video.py --config config/wan_t2v.yaml \
    --prompt "Underwater coral reef scene" \
    --dtype bfloat16

# Disable memory optimizations (if you have enough VRAM)
python scripts/generate_video.py --pipeline wan-t2v \
    --prompt "City skyline at night" \
    --no-cpu-offload --no-vae-tiling

# Use a smaller model variant
python scripts/generate_video.py --pipeline wan-t2v \
    --model_id Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
    --prompt "A campfire in the woods"
```

### Python API

```python
from src.pipelines import create_pipeline

pipe = create_pipeline("wan-t2v", model_id="Wan-AI/Wan2.1-T2V-14B-Diffusers")
video_path = pipe.generate(
    prompt="A golden retriever on a beach at sunset",
    output_path="outputs/dog_beach.mp4",
    num_frames=81,
    seed=42,
)
```

---

## Supported Model Families

### Wan (v2.1 / v2.2)
High-quality open video models supporting text-to-video, image-to-video, and video-to-video. Available in 1.3B and 14B parameter variants. Uses a UMT5 text encoder and flow-matching scheduler.

### HunyuanVideo
Produces 720p videos with dual text encoders (Llama + CLIP). Supports embedded guidance for distilled models. Requires more memory than Wan but produces high-resolution output.

### CogVideoX
Uses a T5 text encoder with a 3D transformer architecture and optional dynamic classifier-free guidance scaling. Available in 2B and 5B variants.

---

## References

- [Hugging Face Diffusers Documentation](https://huggingface.co/docs/diffusers)
- [Diffusers Video Generation Guide](https://huggingface.co/docs/diffusers/using-diffusers/text-img2vid)
- [Wan Model Family](https://huggingface.co/Wan-AI)
- [HunyuanVideo](https://huggingface.co/hunyuanvideo-community/HunyuanVideo)
- [CogVideoX](https://huggingface.co/THUDM/CogVideoX-5b)
- [Diffusers GitHub Repository](https://github.com/huggingface/diffusers)

---

## License

Apache 2.0
