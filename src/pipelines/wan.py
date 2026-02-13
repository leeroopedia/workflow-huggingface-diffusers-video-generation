"""Wan video generation pipeline wrappers (text-to-video and image-to-video).

Wan is a family of high-quality open video diffusion models supporting
text-to-video, image-to-video, and video-to-video generation modes.
"""

import logging
from typing import Any

import torch
from PIL import Image

from src.pipelines.base import VideoPipelineWrapper

logger = logging.getLogger(__name__)


class WanTextToVideo(VideoPipelineWrapper):
    """Text-to-video generation using WanPipeline.

    Default model: Wan-AI/Wan2.1-T2V-14B-Diffusers (14B parameter model).
    For lower memory, use Wan-AI/Wan2.1-T2V-1.3B-Diffusers instead.
    """

    default_model_id = "Wan-AI/Wan2.1-T2V-14B-Diffusers"
    default_height = 480
    default_width = 832
    default_num_frames = 81
    default_num_inference_steps = 50
    default_guidance_scale = 5.0
    default_fps = 16

    def _load_pipeline(self) -> Any:
        from diffusers import WanPipeline

        pipe = WanPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
        )
        return pipe

    def _run_inference(self, **kwargs) -> Any:
        return self.pipeline(**kwargs)


class WanImageToVideo(VideoPipelineWrapper):
    """Image-to-video generation using WanImageToVideoPipeline.

    Takes a reference image and animates it into a video clip guided by a
    text prompt. Default model: Wan-AI/Wan2.1-I2V-14B-480P-Diffusers.
    """

    default_model_id = "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers"
    default_height = 480
    default_width = 832
    default_num_frames = 81
    default_num_inference_steps = 50
    default_guidance_scale = 5.0
    default_fps = 16

    def _load_pipeline(self) -> Any:
        from diffusers import WanImageToVideoPipeline

        pipe = WanImageToVideoPipeline.from_pretrained(
            self.model_id,
            torch_dtype=self.torch_dtype,
        )
        return pipe

    def _run_inference(self, **kwargs) -> Any:
        # Ensure 'image' is a PIL Image if a path was provided.
        image = kwargs.get("image")
        if isinstance(image, str):
            kwargs["image"] = Image.open(image).convert("RGB")
        return self.pipeline(**kwargs)

    def generate(
        self,
        prompt: str,
        image: str | Image.Image | None = None,
        output_path: str = "output.mp4",
        **kwargs,
    ) -> str:
        """Generate a video from a reference image and text prompt.

        Args:
            prompt: Text description guiding the animation.
            image: Reference image (file path or PIL Image). Required.
            output_path: Destination MP4 file path.
            **kwargs: Additional generation parameters.

        Returns:
            Absolute path to the exported video file.
        """
        if image is None:
            raise ValueError("WanImageToVideo requires an 'image' argument.")
        kwargs["image"] = image
        return super().generate(prompt=prompt, output_path=output_path, **kwargs)
