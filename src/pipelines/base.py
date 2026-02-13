"""Base wrapper class for video generation pipelines.

All pipeline wrappers share the same load / generate / export interface so
that calling code can remain pipeline-agnostic.
"""

import abc
import logging
from pathlib import Path
from typing import Any

import torch

from src.memory.optimization import apply_memory_optimizations
from src.utils.video_export import export_video

logger = logging.getLogger(__name__)


class VideoPipelineWrapper(abc.ABC):
    """Abstract base class for video generation pipeline wrappers.

    Subclasses implement :meth:`_load_pipeline` and :meth:`_run_inference` to
    handle model-family-specific loading and generation logic.  The public
    :meth:`generate` method orchestrates the full workflow: load, optimise
    memory, run inference, and export.
    """

    # Subclasses should set these to sensible defaults.
    default_model_id: str = ""
    default_height: int = 480
    default_width: int = 832
    default_num_frames: int = 81
    default_num_inference_steps: int = 50
    default_guidance_scale: float = 5.0
    default_fps: int = 16

    def __init__(
        self,
        model_id: str | None = None,
        torch_dtype: torch.dtype = torch.float16,
        enable_cpu_offload: bool = True,
        enable_vae_tiling: bool = True,
        enable_vae_slicing: bool = False,
    ) -> None:
        self.model_id = model_id or self.default_model_id
        self.torch_dtype = torch_dtype
        self.enable_cpu_offload = enable_cpu_offload
        self.enable_vae_tiling = enable_vae_tiling
        self.enable_vae_slicing = enable_vae_slicing
        self.pipeline: Any | None = None

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _load_pipeline(self) -> Any:
        """Load and return the underlying diffusers pipeline object."""

    @abc.abstractmethod
    def _run_inference(self, **kwargs) -> Any:
        """Run generation and return raw pipeline output."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Load the model and apply memory optimizations."""
        logger.info("Loading pipeline %s with model %s", self.__class__.__name__, self.model_id)
        self.pipeline = self._load_pipeline()

        apply_memory_optimizations(
            self.pipeline,
            enable_cpu_offload=self.enable_cpu_offload,
            enable_vae_tiling=self.enable_vae_tiling,
            enable_vae_slicing=self.enable_vae_slicing,
        )
        logger.info("Pipeline ready")

    def generate(
        self,
        prompt: str,
        output_path: str = "output.mp4",
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        num_frames: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        seed: int | None = None,
        fps: int | None = None,
        **kwargs,
    ) -> str:
        """Generate a video and export it to a file.

        Args:
            prompt: Text description of the desired video.
            output_path: Where to save the resulting MP4 file.
            negative_prompt: What to avoid in the generation.
            height: Video height in pixels.
            width: Video width in pixels.
            num_frames: Number of frames to generate.
            num_inference_steps: Denoising steps.
            guidance_scale: Classifier-free guidance strength.
            seed: Random seed for reproducibility.
            fps: Frames per second for the exported video.
            **kwargs: Additional pipeline-specific parameters.

        Returns:
            Absolute path to the exported video file.
        """
        if self.pipeline is None:
            self.load()

        height = height or self.default_height
        width = width or self.default_width
        num_frames = num_frames or self.default_num_frames
        num_inference_steps = num_inference_steps or self.default_num_inference_steps
        guidance_scale = guidance_scale if guidance_scale is not None else self.default_guidance_scale
        fps = fps or self.default_fps

        generator = None
        if seed is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            generator = torch.Generator(device=device).manual_seed(seed)

        logger.info(
            "Generating video: %dx%d, %d frames, %d steps, guidance=%.1f",
            width, height, num_frames, num_inference_steps, guidance_scale,
        )

        output = self._run_inference(
            prompt=prompt,
            negative_prompt=negative_prompt,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            **kwargs,
        )

        frames = self._extract_frames(output)
        video_path = export_video(frames, output_path=output_path, fps=fps)
        logger.info("Video saved to %s", video_path)
        return video_path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_frames(output: Any) -> Any:
        """Extract frames from pipeline output."""
        if hasattr(output, "frames"):
            frames = output.frames
            # Some pipelines return a nested list [[frame1, frame2, ...]]
            if isinstance(frames, list) and len(frames) == 1 and isinstance(frames[0], list):
                return frames[0]
            return frames
        return output
