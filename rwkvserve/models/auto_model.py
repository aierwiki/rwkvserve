"""
AutoModel - Automatic RWKV model loading.
Follows the Transformers AutoModel design pattern.
"""

import os
import threading
import torch
from typing import Optional, Union
from .configuration import RWKVConfig


def read_pth(path, mapped, **kwargs):
    """``torch.load`` of a .pth file to the CPU.

    mapped: the tensors are views of the file's pages. For weights that are copied on, to a GPU or into a model: they take
    no host memory on the way. Whoever keeps the tensors must not map them, writing over the file would change them.
    A thread reads the file ahead of the copying: a file that is not in the page cache would otherwise come in the small
    pieces of page faults."""
    if mapped:
        try:
            state = torch.load(path, map_location="cpu", mmap=True, **kwargs)
        except RuntimeError:   # not a zip archive (an old PyTorch saved it), or a file system that cannot map files
            pass
        else:
            threading.Thread(target=_read_through, args=(path,), daemon=True).start()
            return state
    return torch.load(path, map_location="cpu", **kwargs)


def _read_through(path, block=16 << 20):
    buffer = bytearray(block)
    try:
        with open(path, "rb", buffering=0) as f:
            while f.readinto(buffer):
                pass
    except OSError:
        pass


def _straight_to(device):
    """Whether weights go from the file's pages to this device. Measured on NVIDIA GPUs only: any other device gets them
    from host memory."""
    return str(device).startswith("cuda") and getattr(torch.version, "hip", None) is None


def check_tensors(source, missing, unexpected, strict=False, allow_missing=()):
    """Make an error that names the tensors out of what ``load_state_dict(..., strict=False)`` returned for ``source``.

    A tensor of the model that the file lacks would keep its random initial value, and nothing would say so. Only those the
    caller names may be missing (``allow_missing``: the beginnings of their names). Tensors that are not the model's are
    ignored, unless strict."""
    allowed = (allow_missing,) if isinstance(allow_missing, str) else tuple(allow_missing)
    lost = [name for name in missing if not name.startswith(allowed)]
    if lost or (strict and unexpected):
        said = [f"{source} does not hold the weights of this model."]
        if lost:
            said.append(f"Not in it are {len(lost)} of the model's tensors: {_listed(lost)}.")
        if unexpected:
            said.append(f"Not the model's are {len(unexpected)} of its tensors: {_listed(unexpected)}.")
        if lost:
            said.append("To let some start from their initial values, name them: "
                        "AutoModel.from_pretrained(..., allow_missing=(...)).")
        raise ValueError(" ".join(said))
    if missing:
        print(f"Not in {source}, left at their initial values: {_listed(missing)}")


def _listed(names, most=20):
    return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")


MODEL_MAPPING = {
    "rwkv7": "RWKV7Model",
}


class AutoModel:
    """
    AutoModel - Automatically selects and loads the appropriate RWKV model.

    Selects the model class based on the model_type field in the config.

    Usage:
        model = AutoModel.from_pretrained("path/to/model")

        config = RWKVConfig.from_json_file("config.json")
        model = AutoModel.from_config(config)
        model.load_state_dict(torch.load("model.pth"))
    """

    @staticmethod
    def _get_model_class(model_type: str):
        """
        Get the model class for the given model_type.

        Args:
            model_type: Model type string (e.g. "rwkv7")

        Returns:
            The model class.
        """
        if model_type not in MODEL_MAPPING:
            raise ValueError(
                f"Unsupported model type: {model_type}\n"
                f"Supported model types: {list(MODEL_MAPPING.keys())}"
            )

        if model_type == "rwkv7":
            from rwkvserve.models.rwkv7 import RWKV7Model
            return RWKV7Model

        raise NotImplementedError(f"Model type {model_type} is not yet implemented")

    @classmethod
    def from_config(cls, config: RWKVConfig, **kwargs):
        """
        Create a model from config (without loading weights).

        Args:
            config: RWKV config object.
            **kwargs: Extra arguments passed to the model constructor.

        Returns:
            Model instance.
        """
        model_class = cls._get_model_class(config.model_type)
        return model_class(config, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: Optional[Union[str, torch.device]] = "cpu",
        dtype: Optional[Union[str, torch.dtype]] = None,
        **kwargs
    ):
        """
        Load a model from a path (directory or file).

        Args:
            model_path: Model path. Can be:
                - Directory containing config.json and weight files (model.pth, etc.)
                - A .pth weight file (config.json is looked up in the same directory)
            device: Device ("cpu", "cuda", "cuda:0", etc.)
            dtype: Data type ("fp32", "fp16", "bf16" or torch.dtype)
            **kwargs: Extra arguments:
                - strict: Tensors of the file that are not the model's are an error, too (default False: they are
                  ignored; True for a bare .pth file)
                - allow_missing: Tensors the file may lack, by the beginnings of their names, e.g. ("head.",): they
                  keep their initial values. Any other tensor that is missing is an error (default: none may be)
                - load_weights: Whether to load weights (default True)

        Returns:
            Model instance with loaded weights.
        """
        from rwkvserve.models.rwkv7.model import enable_fast_cuda_math
        enable_fast_cuda_math()   # serving: TF32 matmuls; no cuDNN autotuning (irreproducible convolutions: see there)
        from rwkvserve.utils.device import initialize_device

        initialize_device(device)
        if os.path.isdir(model_path):
            config_dir = model_path
            weight_file = None

            for filename in ["model.pth", "pytorch_model.pth", "model.safetensors"]:
                candidate = os.path.join(model_path, filename)
                if os.path.exists(candidate):
                    weight_file = candidate
                    break

        elif os.path.isfile(model_path):
            weight_file = model_path
            config_dir = os.path.dirname(model_path)

            if not config_dir:
                config_dir = "."

        else:
            raise ValueError(
                f"Path does not exist: {model_path}\n"
                f"model_path should be a model directory or weight file (.pth)"
            )

        if (weight_file is not None and weight_file.endswith(".pth")
                and not os.path.isfile(os.path.join(config_dir, "config.json"))):
            # An official RWKV-7 release (a bare .pth): read the architecture off the weights.
            return cls._from_official_pth(weight_file, device=device, dtype=dtype, strict=kwargs.pop("strict", True),
                                          allow_missing=kwargs.pop("allow_missing", ()))

        config = RWKVConfig.from_pretrained(config_dir)
        if isinstance(dtype, str):
            dtype_map = {
                "float32": torch.float32,
                "fp32": torch.float32,
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
            }
            dtype = dtype_map.get(dtype.lower(), torch.float32)

        model = state_dict = None
        load_weights = kwargs.pop("load_weights", True)
        if load_weights:
            if weight_file is None:
                raise FileNotFoundError(
                    f"Weight file not found. Supported filenames:\n"
                    f"  - model.pth\n"
                    f"  - pytorch_model.pth\n"
                    f"  - model.safetensors\n"
                    f"In directory: {config_dir}"
                )

            strict = kwargs.pop("strict", False)
            straight = _straight_to(device)

            if weight_file.endswith(".safetensors"):
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(weight_file)
                except ImportError:
                    raise ImportError(
                        "safetensors is required to load .safetensors weights:\n"
                        "  pip install safetensors"
                    )
            else:
                state_dict = read_pth(weight_file, mapped=straight)

            if isinstance(state_dict, dict) and "model" in state_dict:
                state_dict = state_dict["model"]

            model = cls._from_tensors(config, state_dict, dtype, strict,
                                      copy=not straight and weight_file.endswith(".safetensors"))

        if model is None:   # no weights are wanted, or they are stored in another way, or not all of them are there
            model = cls.from_config(config)
            if dtype is not None:
                model = model.to(dtype=dtype)
            if state_dict is not None:
                check_tensors(weight_file, *model.load_state_dict(state_dict, strict=False), strict,
                              kwargs.pop("allow_missing", ()))

        if device is not None:
            model = model.to(device)

        return model

    @classmethod
    def _from_tensors(cls, config, tensors, dtype=None, strict=False, copy=False):
        """The model with the loaded tensors as its parameters: no random values are made first only to be replaced, and
        there is no second copy in host memory. copy: the parameters are to be copies (the tensors are views of a file).
        None if a tensor is missing or has another shape, which is for ``load_state_dict`` of a complete model to sort
        out: weights stored in another way, initial values for what the file may lack, or an error message."""
        with torch.device("meta"):
            model = cls.from_config(config)
        if dtype is not None:
            model = model.to(dtype=dtype)
        own = model.state_dict()
        if (any(k not in tensors or tensors[k].shape != v.shape for k, v in own.items())
                or (strict and len(tensors) != len(own))):
            return None
        model.load_state_dict({k: tensors[k].to(v.dtype, copy=copy).contiguous() for k, v in own.items()}, assign=True)
        return None if any(t.is_meta for t in (*model.parameters(), *model.buffers())) else model

    @staticmethod
    def config_from_state_dict(state_dict, **overrides) -> RWKVConfig:
        """RWKVConfig of an official RWKV-7 (x070) state dict: sizes are read off the weight shapes
        (same rule as rwkvtune's AutoModel.config_from_state_dict)."""
        n_layer = 1 + max(int(k.split(".")[1]) for k in state_dict if k.startswith("blocks."))
        vocab_size, n_embd = state_dict["emb.weight"].shape
        r_k = state_dict["blocks.0.att.r_k"]
        n_head, head_size = r_k.reshape(-1, r_k.shape[-1]).shape
        w1, a1, g1 = (state_dict[f"blocks.0.att.{n}1"] for n in ("w", "a", "g"))
        if a1.shape[1] != w1.shape[1]:
            raise ValueError(f"a1 rank {a1.shape[1]} differs from w1 rank {w1.shape[1]}; RWKV7TimeMix ties them")
        v1 = state_dict.get("blocks.1.att.v1")
        dim_ffn = state_dict["blocks.0.ffn.key.weight"].shape[0]
        if dim_ffn != 4 * n_embd:
            raise ValueError(f"FFN width {dim_ffn} is not 4 x n_embd ({n_embd}); RWKV7ChannelMix assumes 4x")
        if n_head * head_size != n_embd:
            raise ValueError(f"r_k shape {tuple(r_k.shape)} does not match n_embd {n_embd}")
        values = dict(n_layer=n_layer, n_embd=n_embd, vocab_size=vocab_size, head_size_a=head_size,
                      dim_att_lora=w1.shape[1], dim_gate_lora=g1.shape[1],
                      dim_mv_lora=v1.shape[1] if v1 is not None else 32, dim_ffn=dim_ffn)
        values.update(overrides)
        return RWKVConfig(**values)

    @classmethod
    def _from_official_pth(cls, weight_file, device="cpu", dtype=None, strict=True, allow_missing=()):
        state_dict = read_pth(weight_file, mapped=_straight_to(device), weights_only=True)
        config = cls.config_from_state_dict(state_dict)
        if isinstance(dtype, str):
            dtype = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16,
                     "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}[dtype.lower()]
        # Build on the meta device and take the loaded tensors as parameters: no random
        # init of a multi-billion-parameter model, no second copy in host memory.
        with torch.device("meta"):
            model = cls.from_config(config)
        if dtype is not None:
            state_dict = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state_dict.items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
        check_tensors(weight_file, missing, unexpected, strict, allow_missing)
        if missing:   # allowed: a model with its initial values takes the others
            model = cls.from_config(config).to(dtype=state_dict["emb.weight"].dtype)
            model.load_state_dict(state_dict, strict=False)
        return model.to(device) if device is not None else model

    @classmethod
    def save_pretrained(
        cls,
        model,
        save_directory: str,
        save_format: str = "pth",
        **kwargs
    ):
        """
        Save a model to a directory.

        Args:
            model: The model to save.
            save_directory: Output directory.
            save_format: Save format ("pth" or "safetensors").
            **kwargs: Extra arguments.
        """
        os.makedirs(save_directory, exist_ok=True)

        if hasattr(model, "config"):
            model.config.save_pretrained(save_directory)

        if save_format == "safetensors":
            try:
                from rwkvserve.utils.safetensors_io import save_safetensors
                weight_file = os.path.join(save_directory, "model.safetensors")
                save_safetensors(model.state_dict(), weight_file)
            except ImportError:
                raise ImportError(
                    "safetensors is required to save .safetensors format:\n"
                    "  pip install safetensors"
                )
        else:
            weight_file = os.path.join(save_directory, "model.pth")
            torch.save(model.state_dict(), weight_file)
