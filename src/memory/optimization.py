"""Memory optimization strategies for video diffusion pipelines.

Video models are substantially larger than image models due to temporal attention
layers and 3D VAE components. This module provides helpers to apply memory
optimizations (CPU offloading, VAE tiling/slicing) so that pipelines can run
on consumer-grade GPUs.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


def apply_memory_optimizations(
    pipeline: Any,
    enable_cpu_offload: bool = True,
    enable_vae_tiling: bool = True,
    enable_vae_slicing: bool = False,
) -> None:
    """Apply memory optimizations to a loaded diffusion pipeline in-place.

    Args:
        pipeline: A loaded ``DiffusionPipeline`` instance.
        enable_cpu_offload: Move model components to GPU only during their
            forward pass, then back to CPU. Essential for GPUs with < 24 GB.
        enable_vae_tiling: Decode the video latent in spatial tiles to reduce
            peak VRAM during the VAE decode step.
        enable_vae_slicing: Process video frames one at a time through the VAE
            instead of all at once. Saves memory at the cost of speed.
    """
    if enable_cpu_offload:
        if hasattr(pipeline, "enable_model_cpu_offload"):
            pipeline.enable_model_cpu_offload()
            logger.info("Enabled model CPU offloading")
        else:
            logger.warning(
                "Pipeline does not support enable_model_cpu_offload; skipping"
            )

    if enable_vae_tiling:
        vae = getattr(pipeline, "vae", None)
        if vae is not None and hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
            logger.info("Enabled VAE tiling")
        elif vae is not None:
            logger.warning("VAE does not support tiling; skipping")

    if enable_vae_slicing:
        vae = getattr(pipeline, "vae", None)
        if vae is not None and hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
            logger.info("Enabled VAE slicing")
        elif vae is not None:
            logger.warning("VAE does not support slicing; skipping")
