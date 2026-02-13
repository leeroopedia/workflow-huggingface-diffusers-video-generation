"""Video generation pipeline factory."""

from src.pipelines.base import VideoPipelineWrapper
from src.pipelines.wan import WanTextToVideo, WanImageToVideo
from src.pipelines.hunyuan import HunyuanVideoTextToVideo
from src.pipelines.cogvideox import CogVideoXTextToVideo

PIPELINE_REGISTRY: dict[str, type[VideoPipelineWrapper]] = {
    "wan-t2v": WanTextToVideo,
    "wan-i2v": WanImageToVideo,
    "hunyuan-video": HunyuanVideoTextToVideo,
    "cogvideox": CogVideoXTextToVideo,
}


def create_pipeline(pipeline_name: str, **kwargs) -> VideoPipelineWrapper:
    """Create a video generation pipeline by name.

    Args:
        pipeline_name: One of 'wan-t2v', 'wan-i2v', 'hunyuan-video', 'cogvideox'.
        **kwargs: Passed to the pipeline constructor (model_id, torch_dtype, etc.).

    Returns:
        An initialized VideoPipelineWrapper subclass.

    Raises:
        ValueError: If pipeline_name is not recognized.
    """
    if pipeline_name not in PIPELINE_REGISTRY:
        available = ", ".join(sorted(PIPELINE_REGISTRY.keys()))
        raise ValueError(
            f"Unknown pipeline '{pipeline_name}'. Available: {available}"
        )
    return PIPELINE_REGISTRY[pipeline_name](**kwargs)


def list_pipelines() -> list[str]:
    """Return the names of all registered pipelines."""
    return sorted(PIPELINE_REGISTRY.keys())


__all__ = [
    "create_pipeline",
    "list_pipelines",
    "VideoPipelineWrapper",
    "WanTextToVideo",
    "WanImageToVideo",
    "HunyuanVideoTextToVideo",
    "CogVideoXTextToVideo",
]
