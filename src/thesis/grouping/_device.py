"""Shared device resolution for the torch-based grouping methods (AlertBERT,
DeepCASE). It checks mps before cuda, like the baselines cscas_bert and
cscas_securebert.
"""

from __future__ import annotations

import torch


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """None or "auto" picks mps, else cuda, else cpu. Anything else is passed to
    torch.device as an explicit override, for example "cpu" or "cuda:1".
    """
    if isinstance(device, torch.device):
        return device
    if device and device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
