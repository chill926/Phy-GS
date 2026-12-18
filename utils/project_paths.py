"""Resolve historical SAM3 checkpoint locations inside this workspace."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def localize_sam3_paths(config):
    settings = config.get("sam3", config)
    value = settings.get("checkpoint")
    if value and Path(value).name == "sam3.pt":
        settings["checkpoint"] = str(ROOT / "third_party/sam3/checkpoints/sam3.pt")
    return config
