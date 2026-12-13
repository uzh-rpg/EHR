import json
from typing import List, Tuple, Optional, Dict, Any, Union
from pathlib import Path

def load_config(cfg_path: Union[str, Path]) -> dict:
    cfg_path = Path(cfg_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    return cfg