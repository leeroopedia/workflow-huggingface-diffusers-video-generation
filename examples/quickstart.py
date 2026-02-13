#!/usr/bin/env python3
"""Quickstart example: generate a video with a single function call.

This example shows the simplest way to generate a video using the workflow.
It uses the Wan 14B text-to-video model with default settings.

Requirements:
    - GPU with >= 12 GB VRAM (CPU offloading is enabled by default)
    - ~25 GB disk space for model weights on first run

Usage:
    python examples/quickstart.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipelines import create_pipeline


def main() -> None:
    # Create a Wan text-to-video pipeline. The model weights are downloaded
    # automatically from Hugging Face Hub on first use.
    pipe = create_pipeline("wan-t2v")

    # Generate a video from a text prompt.
    video_path = pipe.generate(
        prompt="A golden retriever playing fetch on a sandy beach at sunset, "
               "waves gently rolling in the background, cinematic lighting",
        output_path="outputs/quickstart.mp4",
        num_frames=81,      # ~5 seconds at 16 fps
        seed=42,             # For reproducibility
    )

    print(f"Video saved to: {video_path}")


if __name__ == "__main__":
    main()
