#!/usr/bin/env python3
"""List all available video generation pipelines and their default settings.

Usage:
    python scripts/list_pipelines.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipelines import PIPELINE_REGISTRY


def main() -> None:
    print("Available Video Generation Pipelines")
    print("=" * 55)
    for name, cls in sorted(PIPELINE_REGISTRY.items()):
        print(f"\n  {name}")
        print(f"    Class:      {cls.__name__}")
        print(f"    Model:      {cls.default_model_id}")
        print(f"    Resolution: {cls.default_width}x{cls.default_height}")
        print(f"    Frames:     {cls.default_num_frames}")
        print(f"    Steps:      {cls.default_num_inference_steps}")
        print(f"    Guidance:   {cls.default_guidance_scale}")
        print(f"    FPS:        {cls.default_fps}")
    print()


if __name__ == "__main__":
    main()
