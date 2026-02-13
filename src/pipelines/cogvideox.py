"""CogVideoX text-to-video pipeline wrapper.

CogVideoX uses a T5 text encoder with a 3D transformer and supports dynamic
classifier-free guidance for improved generation quality.
"""

import logging
from typing import Any

import torch

from src.pipelines.base import VideoPipelineWrapper

logger = logging.getLogger(__name__)


class CogVideoXTextToVideo(VideoPipelineWrapper):
    """Text-to-video generation using CogVideoXPipeline.

    Default model: THUDM/CogVideoX-5b. Height, width, and frame count default
    to the values stored in the model config when set to ``None``.
    """

    default_model_id = "THUDM/CogVideoX-5b"
    default_height = 480
    default_width = 720
    default_num_frames = 49
    default_num_inference_steps = 50
    default_guidance_scale = 6.0
    default_fps = 8

    def _load_pipeline(self) -> Any:
        from diffusers import CogVideoXPipeline

        pipe = CogVideoXPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
        )
        return pipe

    def _run_inference(self, **kwargs) -> Any:
        return self.pipeline(**kwargs)
