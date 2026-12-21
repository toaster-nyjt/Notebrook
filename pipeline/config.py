"""config.yaml: models, downloads, checksums."""
import yaml

from pipeline.song import ROOT


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
