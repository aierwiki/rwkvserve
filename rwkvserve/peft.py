"""
LoRA adapter loading and merging for inference serving.

Follows vLLM's LoRA serving pattern:
- Server registers LoRA adapters at startup via --lora-modules name=path
- Each adapter is merged into the base model weights for zero-overhead inference
- API requests select the adapter via the `model` field

Supports adapter formats produced by rwkvtune and HuggingFace PEFT:
- adapter_config.json / lora_config.json  (config)
- adapter_model.bin / adapter_model.safetensors / lora_weights.pth  (weights)
"""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn


@dataclass
class LoRAModuleConfig:
    """A registered LoRA module (mirrors vLLM's --lora-modules format)."""
    name: str
    path: str
    base_model_name: Optional[str] = None

    @classmethod
    def from_string(cls, spec: str) -> "LoRAModuleConfig":
        """Parse 'name=path' or JSON format, matching vLLM CLI conventions."""
        spec = spec.strip()
        if spec.startswith("{"):
            d = json.loads(spec)
            return cls(
                name=d["name"],
                path=d["path"],
                base_model_name=d.get("base_model_name"),
            )
        if "=" not in spec:
            raise ValueError(
                f"Invalid --lora-modules format: {spec!r}\n"
                f"Expected: name=path  (e.g. my-lora=/path/to/adapter)"
            )
        name, path = spec.split("=", 1)
        return cls(name=name.strip(), path=path.strip())


@dataclass
class LoRAAdapterConfig:
    """Parsed LoRA adapter config (from adapter_config.json)."""
    r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.0
    target_modules: Optional[List[str]] = None
    modules_to_save: Optional[List[str]] = None
    use_rslora: bool = False

    @property
    def scaling(self) -> float:
        if self.use_rslora:
            return self.lora_alpha / math.sqrt(self.r)
        return self.lora_alpha / self.r

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "LoRAAdapterConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(
            r=d.get("r", 64),
            lora_alpha=d.get("lora_alpha", 128),
            lora_dropout=d.get("lora_dropout", 0.0),
            target_modules=d.get("target_modules"),
            modules_to_save=d.get("modules_to_save"),
            use_rslora=d.get("use_rslora", False),
        )


def _find_config_file(adapter_dir: Path) -> Path:
    for name in ("adapter_config.json", "lora_config.json"):
        p = adapter_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"LoRA config not found in {adapter_dir}. "
        f"Expected adapter_config.json or lora_config.json"
    )


def _find_weights_file(adapter_dir: Path) -> Path:
    for name in ("adapter_model.bin", "adapter_model.safetensors", "lora_weights.pth"):
        p = adapter_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(
        f"LoRA weights not found in {adapter_dir}. "
        f"Expected adapter_model.bin, adapter_model.safetensors, or lora_weights.pth"
    )


def _load_weights(weights_path: Path) -> Dict[str, torch.Tensor]:
    suffix = weights_path.suffix
    if suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
            return load_file(str(weights_path))
        except ImportError:
            raise ImportError("safetensors required: pip install safetensors")
    state = torch.load(str(weights_path), map_location="cpu")
    if isinstance(state, dict) and "lora_state_dict" in state:
        return state["lora_state_dict"]
    return state


def _listed(names, most=20):
    names = list(names)
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


def load_and_merge_lora(
    model: nn.Module,
    adapter_path: Union[str, Path],
) -> Tuple[nn.Module, LoRAAdapterConfig]:
    """
    Load a LoRA adapter and merge its weights into the base model.

    This is the recommended approach for inference serving: merging LoRA
    weights eliminates runtime overhead (no extra matmuls). The merged
    model behaves identically to a fully fine-tuned checkpoint.

    Every tensor of the adapter has to be used, or nothing is merged and a ValueError names those that cannot be: a
    LoRA matrix whose layer the model does not have or whose shape does not fit it, one without its partner, another
    tensor that is not the model's. (They used to be passed over: an adapter whose names did not fit merged nothing,
    and the model that was served was the base model.) The names are those rwkvtune writes: ``<layer>.lora_A`` and
    ``<layer>.lora_B``, and the tensors that were trained along with the LoRA (``modules_to_save``) by their names in
    the base model. LoRA matrices as HuggingFace PEFT names them (``base_model.model.<layer>.lora_A.weight``) are read
    as well. Where the LoRA goes is read off the file, not off ``target_modules`` in its settings.

    Args:
        model: Base model (nn.Module) with weights already loaded.
        adapter_path: Directory containing adapter config and weights.

    Returns:
        Tuple of (model with merged weights, adapter config).
    """
    adapter_path = Path(adapter_path)
    if not adapter_path.exists():
        raise FileNotFoundError(f"LoRA adapter path does not exist: {adapter_path}")

    config = LoRAAdapterConfig.from_json(_find_config_file(adapter_path))
    lora_state = _load_weights(_find_weights_file(adapter_path))
    scaling = config.scaling

    print(f"  LoRA config: r={config.r}, alpha={config.lora_alpha}, "
          f"scaling={scaling:.4f}, targets={config.target_modules}")

    # The LoRA matrices by layer, and the tensors that replace the model's (LayerNorms and whatever else was trained)
    pairs: Dict[str, Dict[str, Tuple[str, torch.Tensor]]] = {}
    saved: Dict[str, Tuple[str, torch.Tensor]] = {}
    for key, tensor in lora_state.items():
        name = key[len("base_model.model."):] if key.startswith("base_model.model.") else key
        name = name[:-len(".weight")] if name.endswith((".lora_A.weight", ".lora_B.weight")) else name
        if name.endswith((".lora_A", ".lora_B")):
            pairs.setdefault(name[:-len(".lora_A")], {})[name[-1]] = (key, tensor)
        else:
            saved[name] = (key, tensor)

    modules, own = dict(model.named_modules()), model.state_dict()
    stray = [key for name, (key, tensor) in saved.items() if name not in own or own[name].shape != tensor.shape]
    for layer, pair in pairs.items():
        linear = modules.get(layer)
        fits = (isinstance(linear, nn.Linear) and len(pair) == 2
                and pair["B"][1].shape == (linear.out_features, pair["A"][1].shape[0])
                and pair["A"][1].shape[1:] == (linear.in_features,))
        if not fits:
            stray += [key for key, _ in pair.values()]
    if stray:
        raise ValueError(f"The adapter {adapter_path} does not fit this model. {len(stray)} of its {len(lora_state)} "
                         f"tensors are not the model's, have another shape, or are a LoRA matrix without its partner: "
                         f"{_listed(stray)}")
    ranks = {pair["A"][1].shape[0] for pair in pairs.values()}
    if ranks - {config.r}:
        raise ValueError(f"The adapter {adapter_path} has LoRA matrices of rank {sorted(ranks)}, its settings say "
                         f"r={config.r}: the scaling of what was trained cannot be told")

    with torch.no_grad():
        for layer, pair in pairs.items():
            weight = modules[layer].weight
            lora_a, lora_b = (pair[part][1].to(dtype=weight.dtype, device=weight.device) for part in "AB")
            # delta_W = B @ A * scaling  (out_features x in_features)
            weight.data += (lora_b @ lora_a) * scaling
    if saved:
        # not the model's own load_state_dict, which reads how a whole model is stored off the names it is given
        nn.Module.load_state_dict(model, {name: tensor for name, (_, tensor) in saved.items()}, strict=False)
    elif config.modules_to_save:
        print(f"  The adapter holds LoRA matrices only. One written by rwkvtune before 2026-12-23 lacks what was "
              f"trained along with them (modules_to_save={config.modules_to_save}): the model served is then not "
              f"quite the model that was trained")

    print(f"  Merged {len(pairs)} LoRA modules, "
          f"overrode {len(saved)} saved modules")

    return model, config
