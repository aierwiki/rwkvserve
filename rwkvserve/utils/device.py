"""Initialize optional runtime backends for model loading."""

import torch


def initialize_device(device):
    if device is None or str(device).partition(":")[0] != "npu":
        return
    try:
        import torch_npu  # noqa: F401 - registers the NPU device with PyTorch
    except ImportError as exc:
        raise RuntimeError("Serving on Ascend requires torch-npu matched to PyTorch and CANN") from exc
    resolved = torch.device(device)
    if not torch.npu.is_available() or (resolved.index is not None and resolved.index >= torch.npu.device_count()):
        raise RuntimeError(f"Requested Ascend device is unavailable: {device}")
