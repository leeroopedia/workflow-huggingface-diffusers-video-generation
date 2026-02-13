"""HunyuanVideo text-to-video pipeline wrapper.

HunyuanVideo uses dual text encoders (Llama + CLIP) and a flow-matching
scheduler to generate high-resolution videos. It supports embedded guidance
for guidance-distilled models.
"""

import logging
from typing import Any

import torch

from src.pipelines.base import VideoPipelineWrapper

logger = logging.getLogger(__name__)


class HunyuanVideoTextToVideo(VideoPipelineWrapper):
    """Text-to-video generation using HunyuanVideoPipeline.

    Default model: hunyuanvideo-community/HunyuanVideo. Generates videos at
    720p resolution with 129 frames by default.
    """

    default_model_id = "hunyuanvideo-community/HunyuanVideo"
    default_height = 720
    default_width = 1280
    default_num_frames = 129
    default_num_inference_steps = 50
    default_guidance_scale = 6.0
    default_fps = 24

    def _load_pipeline(self) -> Any:
        from diffusers import HunyuanVideoPipeline

        pipe = HunyuanVideoPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
        )
        return pipe

    def _run_inference(self, **kwargs) -> Any:
        return self.pipeline(**kwargs)
