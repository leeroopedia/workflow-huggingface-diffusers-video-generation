"""Video export utilities wrapping diffusers' export_to_video."""

import logging
from pathlib import Path
from typing import Union

import numpy as np
import torch

logger = logging.getLogger(__name__)


def export_video(
    frames: Union[list, np.ndarray, torch.Tensor],
    output_path: str = "output.mp4",
    fps: int = 16,
) -> str:
    """Export video frames to an MP4 file.

    This wraps ``diffusers.utils.export_to_video`` with sensible defaults for
    the video generation workflow. If diffusers is not available it falls back
    to a direct imageio export.

    Args:
        frames: Video frames as a list of PIL Images, numpy arrays, or a tensor
            of shape ``(F, H, W, 3)`` with values in ``[0, 255]``.
        output_path: Destination file path. Parent directories are created
            automatically.
        fps: Frames per second for the output video.

    Returns:
        The absolute path to the exported video file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        from diffusers.utils import export_to_video

        result = export_to_video(frames, str(out), fps=fps)
        logger.info("Exported video to %s (%d fps)", result, fps)
        return result
    except ImportError:
        logger.warning(
            "diffusers.utils.export_to_video not available, falling back to imageio"
        )

    import imageio

    if isinstance(frames, torch.Tensor):
        frames = frames.cpu().numpy().astype(np.uint8)
    elif isinstance(frames, np.ndarray) and frames.dtype != np.uint8:
        frames = frames.astype(np.uint8)

    writer = imageio.get_writer(str(out), fps=fps, macro_block_size=1)
    for frame in frames:
        if hasattr(frame, "convert"):  # PIL Image
            frame = np.array(frame)
        writer.append_data(frame)
    writer.close()

    logger.info("Exported video to %s (%d fps)", out, fps)
    return str(out.resolve())
