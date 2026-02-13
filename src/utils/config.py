"""Configuration loading and validation for video generation pipelines."""

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file. Can be absolute or a filename
            that will be resolved relative to the project's config/ directory.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    path = Path(config_path)
    if not path.is_absolute():
        path = CONFIG_DIR / path

    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    logger.info("Loading config from %s", path)
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}

    return config


def merge_config_with_args(
    config: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Merge a config dictionary with CLI argument overrides.

    CLI arguments take precedence over config file values. Keys with ``None``
    values in *overrides* are skipped so that unset CLI flags do not clobber
    config values.

    Args:
        config: Base configuration from YAML file.
        overrides: Override values (typically from argparse).

    Returns:
        Merged configuration dictionary.
    """
    merged = dict(config)
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value
    return merged
