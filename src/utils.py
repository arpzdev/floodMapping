import json
import os
from dataclasses import dataclass
from typing import Any, Dict

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def save_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)

def is_windows_path(p: str) -> bool:
    return ":" in p[:3] or "\\" in p

@dataclass
class SolverCfg:
    g: float = 9.81
    manning_n: float = 0.05
    infil_mm_hr: float = 0.0
    cfl: float = 0.2
    hmin: float = 1e-4
    dt_min: float = 0.05
    dt_max: float = 2.0
    vmax: float = 20.0
