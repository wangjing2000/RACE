from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch

def save_checkpoint(
    path: Path,
    epoch: int,
    model_state: Dict,
    optim_state: Dict,
    sched_state: Optional[Dict],
    best_metric: float,
    config_dict: Dict,
    extra: Optional[Dict] = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch":       epoch,
        "model":       model_state,
        "optimizer":   optim_state,
        "scheduler":   sched_state,
        "best_metric": best_metric,
        "config":      config_dict,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)

def load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    return torch.load(Path(path), map_location=device, weights_only=False)

def capture_rng_state() -> Dict[str, Any]:
    import random

    import numpy as np

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state

def restore_rng_state(state: Optional[Dict[str, Any]]) -> bool:
    if not state:
        return False
    import random

    import numpy as np

    try:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"].cpu())
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
        return True
    except Exception:
        return False
