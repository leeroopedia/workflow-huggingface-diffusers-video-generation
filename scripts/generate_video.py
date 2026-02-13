#!/usr/bin/env python3
"""Generate a video from a text prompt using Hugging Face Diffusers.

Supports multiple video diffusion model families (Wan, HunyuanVideo,
CogVideoX) through a unified interface. Configuration can be provided via
a YAML file, command-line flags, or a combination of both.

Usage:
    # Using a config file
    python scripts/generate_video.py --config config/wan_t2v.yaml \\
        --prompt "A cat playing piano in a jazz bar"

    # Using command-line flags
    python scripts/generate_video.py --pipeline wan-t2v \\
        --prompt "Ocean waves at sunset" --num_frames 81 --seed 42

    # Image-to-video
    python scripts/generate_video.py --config config/wan_i2v.yaml \\
        --prompt "The astronaut walks forward" --image reference.png

    # List available pipelines
    python scripts/generate_video.py --list-pipelines
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipelines import create_pipeline, list_pipelines
from src.utils.config import load_config, merge_config_with_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--list-pipelines",
        action="store_true",
        help="Print available pipeline names and exit.",
    )

    # Config
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML config file (e.g. config/wan_t2v.yaml).",
    )

    # Pipeline selection
    parser.add_argument(
        "--pipeline",
        type=str,
        default=None,
        help="Pipeline name: wan-t2v, wan-i2v, hunyuan-video, cogvideox.",
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default=None,
        help="Hugging Face model ID to override the pipeline default.",
    )

    # Generation
    parser.add_argument("--prompt", type=str, default=None, help="Text prompt.")
    parser.add_argument("--negative_prompt", type=str, default=None, help="Negative prompt.")
    parser.add_argument("--image", type=str, default=None, help="Reference image path (for image-to-video).")
    parser.add_argument("--height", type=int, default=None, help="Video height in pixels.")
    parser.add_argument("--width", type=int, default=None, help="Video width in pixels.")
    parser.add_argument("--num_frames", type=int, default=None, help="Number of frames to generate.")
    parser.add_argument("--num_inference_steps", type=int, default=None, help="Number of denoising steps.")
    parser.add_argument("--guidance_scale", type=float, default=None, help="Classifier-free guidance scale.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
    parser.add_argument("--fps", type=int, default=None, help="Frames per second for the output video.")

    # Output
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/generated_video.mp4",
        help="Output video file path (default: outputs/generated_video.mp4).",
    )

    # Memory
    parser.add_argument("--no-cpu-offload", action="store_true", help="Disable model CPU offloading.")
    parser.add_argument("--no-vae-tiling", action="store_true", help="Disable VAE tiling.")
    parser.add_argument("--vae-slicing", action="store_true", help="Enable VAE slicing.")

    # Precision
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="Model precision (default: float16).",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.list_pipelines:
        print("Available pipelines:")
        for name in list_pipelines():
            print(f"  - {name}")
        return

    # Load config file if provided.
    config: dict = {}
    if args.config:
        config = load_config(args.config)

    # Merge CLI overrides.
    cli_overrides = {
        "pipeline": args.pipeline,
        "model_id": args.model_id,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "fps": args.fps,
    }
    config = merge_config_with_args(config, cli_overrides)

    pipeline_name = config.get("pipeline")
    if not pipeline_name:
        logger.error("No pipeline specified. Use --pipeline or provide a config file with 'pipeline' key.")
        logger.info("Available pipelines: %s", ", ".join(list_pipelines()))
        sys.exit(1)

    prompt = args.prompt
    if not prompt:
        logger.error("No prompt specified. Use --prompt 'your text prompt'.")
        sys.exit(1)

    # Resolve dtype.
    import torch

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(args.dtype, torch.float16)

    # Create and load pipeline.
    pipe = create_pipeline(
        pipeline_name=pipeline_name,
        model_id=config.get("model_id"),
        torch_dtype=torch_dtype,
        enable_cpu_offload=not args.no_cpu_offload and config.get("enable_cpu_offload", True),
        enable_vae_tiling=not args.no_vae_tiling and config.get("enable_vae_tiling", True),
        enable_vae_slicing=args.vae_slicing or config.get("enable_vae_slicing", False),
    )

    # Build generation kwargs.
    gen_kwargs: dict = {
        "prompt": prompt,
        "output_path": args.output,
        "negative_prompt": args.negative_prompt,
        "height": config.get("height"),
        "width": config.get("width"),
        "num_frames": config.get("num_frames"),
        "num_inference_steps": config.get("num_inference_steps"),
        "guidance_scale": config.get("guidance_scale"),
        "seed": args.seed,
        "fps": config.get("fps"),
    }

    if args.image:
        gen_kwargs["image"] = args.image

    video_path = pipe.generate(**gen_kwargs)
    logger.info("Done! Video saved to: %s", video_path)


if __name__ == "__main__":
    main()
