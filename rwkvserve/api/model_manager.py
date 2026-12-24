"""
Model Manager - Multi-Model Deployment and Data Parallelism

Features:
- Manage loading and unloading of multiple models
- Route requests to the appropriate model based on the model field
- Support per-model device assignment
- Support configuration file-based model loading
- State Cache integration
- Data-parallel inference (multi-GPU)
- Pipeline (layer-split) parallelism: one model's layers on several GPUs (pp_size / pp_devices), alone or inside
  every data-parallel worker
"""

import asyncio
import os
import time
import yaml
import torch
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, TYPE_CHECKING, Union

from rwkvserve.api.protocol import ModelCard, ModelList, ErrorResponse

if TYPE_CHECKING:
    from rwkvserve.api.async_serving_chat import AsyncChatCompletionService
    from rwkvserve.api.async_serving_completion import AsyncCompletionService
    from rwkvserve.inference.state_cache import StateCache
    from rwkvserve.engine.data_parallel import DataParallelEngine


@dataclass
class LoRAModuleSpec:
    """A LoRA module registered via --lora-modules (vLLM-compatible)."""
    name: str
    path: str


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str
    path: str
    device: str = "auto"
    dtype: Optional[str] = None
    
    max_batch_size: int = 1
    prefill_chunk_size: int = 512
    description: str = ""
    
    gpu_ids: Optional[List[int]] = None

    enable_lora: bool = False
    lora_modules: Optional[List[LoRAModuleSpec]] = None

    # CUDA-graph decode (RWKVEngine cuda_graph / cuda_graph_sizes; None = default size ladder, "all" = every size)
    cuda_graph: bool = False
    cuda_graph_sizes: Optional[Union[List[int], str]] = None
    # Other RWKVEngine arguments (e.g. fused_decode), passed through unchanged (also to data-parallel workers)
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)

    # Pipeline parallelism (rwkvserve.models.rwkv7.pipeline): the layers of one model replica on pp_size devices.
    # pp_devices: the stage devices (default: pp_size consecutive devices from ``device``, e.g. cuda:0, cuda:1);
    # with gpu_ids, every pp_size consecutive ids are one data-parallel worker's stages. pp_layers: layers per stage
    # (default: balanced by parameter bytes).
    pp_size: int = 1
    pp_devices: Optional[List[str]] = None
    pp_layers: Optional[List[int]] = None
    # Intra-op CPU threads per data-parallel worker (None: RWKVSERVE_DP_WORKER_THREADS, OMP_NUM_THREADS, or
    # min(4, cores // workers): rwkvserve.engine.data_parallel)
    dp_worker_threads: Optional[int] = None

    # Function calls (rwkvserve.api.tools): how the prompt shows calls and their results, "tags" (<tool_call>,
    # <tool_response>) or "json" (a ```json fence); a request can override it with its "tool_format" field. Calls in replies
    # are found in both.
    tool_format: str = "tags"
    # A call of an offered function can only become one that can be run: whole JSON with its arguments, the required ones
    # all there (rwkvserve.inference.call_guard); a request can turn it on or off with its "tool_guard" field.
    tool_guard: bool = True

    # The most tokens of a reply when the request names no limit of its own (max_tokens or max_completion_tokens absent
    # or null). None: the protocol's defaults, 100 for a limit left out; a null one is 1024 in a chat, 16 in a completion.
    default_max_tokens: Optional[int] = None

    # Vision reader checkpoints (rwkv7_vision_reader): the chat service's re-read layouts (rwkvserve.api.reader_chat),
    # which a request can override with its "reread" / "reread_followup" fields. reader_reread: an image-first
    # message reads its images again after its text, with the text (default on: readers trained with rwkvtune
    # --reread-frac gain from it). reader_reread_followup: a later question without images of its own re-reads the
    # conversation's images with that question: "last" (the latest user message with images), "auto" (those the question
    # speaks of; when it does not say, as "last", and with an image that came alone the one before it), a number (the
    # most recent distinct ones), "all" (every distinct one) or "off". Other models ignore both.
    reader_reread: bool = True
    reader_reread_followup: Union[str, int] = "auto"
    # Images that come after the question they are for (the screenshot a function returns) get it said again with them, at most
    # this many tokens of it; 0: never. A request's "ask_again" overrides it.
    reader_ask_again: int = 256
    # The image readings a conversation may have (its images, and the follow-up and same-message re-reads); a request
    # above it gets a 400 that says so. The RWKV state has a fixed size and earlier turns come from the State Cache,
    # and a prefill puts at most ReaderRunner.batch_images images through the tower at once, so a long conversation
    # costs prefill time, not memory. Until 2026-12-23 it was 16 and fixed.
    reader_max_images: int = 64

    def __post_init__(self):
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        from rwkvserve.api.tools import tool_format_setting, tool_guard_setting
        from rwkvserve.inference.vision_reader import followup_setting
        self.tool_format = tool_format_setting(self.tool_format)
        self.tool_guard = tool_guard_setting(self.tool_guard)
        if self.default_max_tokens is not None and (isinstance(self.default_max_tokens, bool)
                                                    or not isinstance(self.default_max_tokens, int)
                                                    or self.default_max_tokens < 1):
            raise ValueError(f"default_max_tokens must be a positive integer, not {self.default_max_tokens!r}")
        if not isinstance(self.reader_reread, bool):
            raise ValueError(f"reader_reread must be true or false, not {self.reader_reread!r}")
        self.reader_reread_followup = followup_setting(self.reader_reread_followup, "reader_reread_followup")
        if isinstance(self.reader_ask_again, bool) or not isinstance(self.reader_ask_again, int) or self.reader_ask_again < 0:
            raise ValueError(f"reader_ask_again must be a number of tokens (0: never), not {self.reader_ask_again!r}")
        if isinstance(self.reader_max_images, bool) or not isinstance(self.reader_max_images, int) \
                or self.reader_max_images < 1:
            raise ValueError(f"reader_max_images must be a positive integer, not {self.reader_max_images!r}")
        if self.pp_devices and len(self.pp_devices) > 1 and self.pp_size == 1:
            self.pp_size = len(self.pp_devices)

    @property
    def stages(self) -> int:
        """Pipeline stages per model replica (1: no pipeline)."""
        return max(1, len(self.pp_devices) if self.pp_devices else int(self.pp_size or 1))

    @property
    def is_data_parallel(self) -> bool:
        return self.gpu_ids is not None and len(self.gpu_ids) > self.stages

    @property
    def gpu_groups(self) -> List[List[int]]:
        """The GPUs of each data-parallel worker (pipeline parallelism: ``stages`` ids each)."""
        if not self.gpu_ids:
            return []
        n = self.stages
        if len(self.gpu_ids) % n:
            raise ValueError(f"{len(self.gpu_ids)} GPUs cannot be split into groups of {n} pipeline stages")
        return [list(self.gpu_ids[i:i + n]) for i in range(0, len(self.gpu_ids), n)]

    @property
    def pipeline_devices(self) -> Optional[List[str]]:
        """The stage devices of an in-process pipeline (None: one device)."""
        if self.stages < 2:
            return None
        if self.pp_devices:
            return [str(d) for d in self.pp_devices]
        kind, _, index = str(self.device).partition(":")
        if kind == "cpu":   # tests: every stage on the CPU
            return ["cpu"] * self.stages
        if kind != "cuda" or (index and not index.isdigit()):
            raise ValueError(f"Pipeline parallelism runs on CUDA/ROCm GPUs (or the CPU for tests), not {self.device}")
        first = int(index) if index else 0
        return [f"cuda:{first + k}" for k in range(self.stages)]
    
    @classmethod
    def from_string(cls, config_str: str, default_device: str = "auto") -> "ModelConfig":
        """
        Parse model configuration from a string.

        Format: name:path[:device][:dtype]

        Examples:
            model1:/path/to/model1
            model2:/path/to/model2:cuda:0
            model3:/path/to/model3:cpu:bf16
        """
        parts = config_str.split(":")
        
        if len(parts) < 2:
            raise ValueError(
                f"Invalid model config: {config_str}\n"
                f"Expected format: name:path[:device][:dtype]\n"
                f"Example: model1:/path/to/model1"
            )
        
        name = parts[0]
        remaining = parts[1:]
        
        dtype = None
        device = "auto"
        
        if remaining and remaining[-1].lower() in ("fp32", "fp16", "bf16", "float32", "float16", "bfloat16"):
            dtype = remaining.pop()
            
        if remaining:
            last = remaining[-1]
            if last in ("cpu", "cuda", "npu", "auto"):
                device = remaining.pop()
            elif last.isdigit() and len(remaining) >= 2 and remaining[-2] in ("cuda", "npu"):
                device = f"{remaining[-2]}:{remaining[-1]}"
                remaining.pop()
                remaining.pop()
        
        path = ":".join(remaining)
        
        return cls(name=name, path=path, device=default_device if device == "auto" else device, dtype=dtype)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any], default_device: str = "auto") -> "ModelConfig":
        """Parse model configuration from a dictionary."""
        device = config_dict.get("device", "auto")
        return cls(
            name=config_dict["name"],
            path=config_dict["path"],
            device=default_device if device == "auto" else device,
            dtype=config_dict.get("dtype"),
            max_batch_size=config_dict.get("max_batch_size", 1),
            prefill_chunk_size=config_dict.get("prefill_chunk_size", 512),
            description=config_dict.get("description", ""),
            gpu_ids=config_dict.get("gpu_ids"),
            cuda_graph=bool(config_dict.get("cuda_graph", False)),
            cuda_graph_sizes=config_dict.get("cuda_graph_sizes"),
            pp_size=int(config_dict.get("pp_size", config_dict.get("pp", 1)) or 1),
            pp_devices=config_dict.get("pp_devices"),
            pp_layers=config_dict.get("pp_layers"),
            dp_worker_threads=config_dict.get("dp_worker_threads"),
            engine_kwargs={k: config_dict[k] for k in ("repetition_detection",) if k in config_dict},
            tool_format=config_dict.get("tool_format", "tags"),
            tool_guard=config_dict.get("tool_guard", True),
            default_max_tokens=config_dict.get("default_max_tokens"),
            reader_reread=config_dict.get("reader_reread", True),
            reader_reread_followup=config_dict.get("reader_reread_followup", "auto"),
            reader_ask_again=config_dict.get("reader_ask_again", 256),
            reader_max_images=config_dict.get("reader_max_images", 64),
        )

    @property
    def engine_options(self) -> Dict[str, Any]:
        """Extra RWKVEngine arguments of this model."""
        options = dict(self.engine_kwargs or {})
        if self.cuda_graph:
            options.update(cuda_graph=True, cuda_graph_sizes=self.cuda_graph_sizes)
        return options


@dataclass
class LoadedModel:
    """A loaded model instance."""
    config: ModelConfig
    model: Any
    tokenizer: Any
    chat_service: Any
    completion_service: Any
    state_cache: Optional[Any] = None
    data_parallel_engine: Optional[Any] = None
    
    @property
    def name(self) -> str:
        return self.config.name
    
    @property
    def device(self) -> str:
        return self.config.device
    
    @property
    def path(self) -> str:
        return self.config.path
    
    @property
    def is_data_parallel(self) -> bool:
        return self.data_parallel_engine is not None

    @property
    def pipeline(self):
        """The model's PipelinePlan (in-process pipeline parallelism), else None."""
        return getattr(self.model, "pipeline", None)

    async def shutdown(self) -> None:
        """Stop what serves this model (idempotent): the data-parallel workers, or the in-process engine's background
        loop and a vision reader's prefill thread, which otherwise keep the model and its GPU memory alive."""
        if self.is_data_parallel:
            await self.chat_service.shutdown()
            return
        engine = getattr(self.chat_service, "engine", None)
        if engine is not None:
            engine.stop_background_loop()
            task = getattr(engine, "_loop_task", None)
            if task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop():
                await task
        runner = getattr(self.chat_service, "runner", None)
        if runner is not None and hasattr(runner, "close"):
            runner.close()


class ModelManager:
    """
    Model manager for multi-model deployment.

    Responsibilities:
    - Load and manage multiple models
    - Route requests by model name
    - List available models
    - Manage State Cache
    """
    
    def __init__(self, cache_config: Optional[Dict[str, Any]] = None, reasoning_parser=None):
        self._models: Dict[str, LoadedModel] = {}
        self._default_model: Optional[str] = None
        self._cache_config = cache_config or {
            "max_cache_memory_gb": 4.0,
            "cache_level": "prefix",
            "cache_first_message": True,
        }
        self._reasoning_parser = reasoning_parser
    
    @property
    def models(self) -> Dict[str, LoadedModel]:
        return self._models
    
    @property
    def model_names(self) -> List[str]:
        return list(self._models.keys())
    
    @property
    def default_model(self) -> Optional[str]:
        return self._default_model

    def register_vision_runner(self, name: str, runner: Any, *, config: Optional[ModelConfig] = None) -> LoadedModel:
        """Register an already loaded ordered-image runner."""
        from rwkvserve.api.vision_chat import VisionChatService

        if name in self._models:
            raise ValueError(f"Model '{name}' is already loaded")
        loaded = LoadedModel(
            config=config or ModelConfig(name=name, path="", device=str(runner.device)),
            model=runner.model, tokenizer=runner.tokenizer,
            chat_service=VisionChatService(name, runner), completion_service=None,
        )
        self._models[name] = loaded
        if self._default_model is None:
            self._default_model = name
        return loaded
    
    def register_reader_runner(self, name: str, runner: Any, *, config: Optional[ModelConfig] = None) -> LoadedModel:
        """Register a loaded vision reader (``rwkv7_vision_reader``): its RWKV runs in a normal engine, image
        segments are prefilled by the runner. The chat service's re-read layouts come from the config
        (reader_reread / reader_reread_followup; default: follow-up re-read "auto", same-message re-read on), and
        so does its image limit (reader_max_images) when a config is given; without one the runner keeps its own."""
        from rwkvserve.api.reader_chat import ReaderChatService

        if name in self._models:
            raise ValueError(f"Model '{name}' is already loaded")
        if config is not None:
            runner.max_images = config.reader_max_images
        config = config or ModelConfig(name=name, path="", device=str(runner.device), max_batch_size=32)
        print(f"Vision reader re-read: follow-up {config.reader_reread_followup}, "
              f"same message {'on' if config.reader_reread else 'off'}; a question before its image said again: "
              f"{f'up to {config.reader_ask_again} tokens' if config.reader_ask_again else 'off'} (requests may override); "
              f"up to {runner.max_images} image readings a conversation")
        loaded = self._build_engine_services(config, runner.model, runner.tokenizer, ReaderChatService,
                                             runner=runner, reread=config.reader_reread,
                                             reread_followup=config.reader_reread_followup,
                                             ask_again=config.reader_ask_again)
        self._register(loaded)
        return loaded

    def _build_engine_services(self, config: ModelConfig, model, tokenizer, chat_cls, **chat_kwargs) -> LoadedModel:
        """State Cache + continuous-batching engine + chat and completion services for one model."""
        from rwkvserve.api.async_serving_completion import AsyncCompletionService
        from rwkvserve.engine.core import RWKVEngine
        from rwkvserve.inference.state_cache import create_state_cache

        state_cache = None
        if self._cache_config.get("cache_level", "prefix") != "none":
            print("Initializing State Cache...")
            try:
                state_cache = create_state_cache(
                    model=model,
                    max_cache_memory_gb=self._cache_config.get("max_cache_memory_gb", 4.0),
                    cache_level=self._cache_config.get("cache_level", "prefix"),
                    cache_first_message=self._cache_config.get("cache_first_message", True),
                )
                print("State Cache initialized")
            except Exception as e:
                print(f"State Cache init failed: {e}, continuing without cache")
                state_cache = None

        print(f"Continuous Batching Engine enabled (Max Batch: {config.max_batch_size})")
        print(f"Chunked Prefill: {config.prefill_chunk_size} tokens/chunk")

        engine = RWKVEngine(
            model,
            tokenizer,
            max_batch_size=config.max_batch_size,
            prefill_chunk_size=config.prefill_chunk_size,
            state_cache=state_cache,
            **config.engine_options,
        )
        if engine.scheduler_core.graphs is not None:
            print(f"CUDA-graph decode: batch sizes {engine.scheduler_core.graphs.sizes} "
                  f"(+{engine.scheduler_core.pool_slots - config.max_batch_size} padding slots)"
                  + (" per pipeline stage" if engine.scheduler_core.pipeline is not None else ""))

        chat_service = chat_cls(
            engine=engine,
            model=model,
            tokenizer=tokenizer,
            model_name=config.name,
            state_cache=state_cache,
            reasoning_parser=self._reasoning_parser,
            tool_format=config.tool_format,
            tool_guard=config.tool_guard,
            **chat_kwargs,
        )

        completion_service = AsyncCompletionService(
            engine=engine,
            model=model,
            tokenizer=tokenizer,
            model_name=config.name,
            state_cache=state_cache,
        )

        return LoadedModel(
            config=config,
            model=model,
            tokenizer=tokenizer,
            chat_service=chat_service,
            completion_service=completion_service,
            state_cache=state_cache,
        )

    def _register(self, loaded: LoadedModel) -> None:
        self._models[loaded.name] = loaded
        if self._default_model is None:
            self._default_model = loaded.name

    def load_model(self, config: ModelConfig) -> LoadedModel:
        """Load a single model."""
        from rwkvserve.models import AutoModel
        from rwkvserve.data.tokenizers import AutoTokenizer
        from rwkvserve.api.async_serving_chat import AsyncChatCompletionService
        
        print(f"\n{'='*60}")
        print(f"Loading model: {config.name}")
        print(f"{'='*60}")
        print(f"Path: {config.path}")
        
        if not os.path.exists(config.path):
            raise FileNotFoundError(f"Model path does not exist: {config.path}")

        from rwkvserve.inference.vision import VisionRunner, is_vision_checkpoint
        from rwkvserve.inference.vision_reader import ReaderRunner, is_reader_checkpoint

        pipeline = None if config.is_data_parallel else config.pipeline_devices
        if pipeline:
            config.device = pipeline[0]
            print(f"Pipeline parallelism: {len(pipeline)} stages on {', '.join(pipeline)}"
                  + (f" (layers {config.pp_layers})" if config.pp_layers else ""))

        if is_reader_checkpoint(config.path):
            if config.lora_modules:
                raise ValueError("Vision reader checkpoints take no extra LoRA adapters")
            if config.is_data_parallel:
                # One worker per GPU (group), each loading the reader exactly as below (2026-12-19).
                return self._load_model_data_parallel(config, supports_images=True)
            runner = ReaderRunner.from_pretrained(config.path, device=config.device, dtype=config.dtype,
                                                  pipeline=pipeline, pipeline_layers=config.pp_layers)
            if pipeline:
                print(f"Pipeline: {runner.model.pipeline}")
            started = time.time()
            if runner.warm_up():   # kernels built on first use: before the first request, not during it
                print(f"Vision reader warmed up ({time.time() - started:.1f}s)")
            return self.register_reader_runner(config.name, runner, config=config)

        if is_vision_checkpoint(config.path):
            if config.is_data_parallel or config.lora_modules or pipeline:
                raise ValueError("Vision checkpoints use one device and their bundled LoRA weights")
            runner = VisionRunner.from_pretrained(config.path, device=config.device, dtype=config.dtype)
            return self.register_vision_runner(config.name, runner, config=config)
        
        if config.is_data_parallel:
            return self._load_model_data_parallel(config)
        
        print(f"Device: {config.device}")
        if config.dtype:
            print(f"Precision: {config.dtype}")
        
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(config.path)
        print(f"Tokenizer loaded (vocab size: {len(tokenizer)})")
        
        print("Loading model...")
        if pipeline:
            # On the CPU first (the whole model may not fit on one GPU), then each part to its device; LoRA adapters
            # are merged afterwards, on each layer's own device as on one device.
            from rwkvserve.models.rwkv7.pipeline import apply_pipeline
            model = AutoModel.from_pretrained(config.path, device="cpu", dtype=config.dtype)
            plan = apply_pipeline(model, pipeline, config.pp_layers)
            print(f"Pipeline: {plan}")
        else:
            model = AutoModel.from_pretrained(config.path, device=config.device, dtype=config.dtype)

        if config.enable_lora and config.lora_modules:
            from rwkvserve.peft import load_and_merge_lora
            for lora_spec in config.lora_modules:
                print(f"Loading LoRA adapter: {lora_spec.name}")
                print(f"  Path: {lora_spec.path}")
                model, _ = load_and_merge_lora(model, lora_spec.path)
                print(f"  LoRA adapter '{lora_spec.name}' merged into base model")

        model.eval()
        param_count = sum(p.numel() for p in model.parameters())
        print(f"Model loaded (parameters: {param_count:,})")
        
        loaded_model = self._build_engine_services(config, model, tokenizer, AsyncChatCompletionService)

        self._models[config.name] = loaded_model
        
        if config.enable_lora and config.lora_modules:
            for lora_spec in config.lora_modules:
                self._models[lora_spec.name] = loaded_model
                print(f"Registered LoRA alias: '{lora_spec.name}' -> '{config.name}'")
        
        if self._default_model is None:
            if config.enable_lora and config.lora_modules:
                self._default_model = config.lora_modules[0].name
            else:
                self._default_model = config.name
            print(f"Set as default model: {self._default_model}")
        
        print(f"{'='*60}\n")
        
        return loaded_model
    
    def _load_model_data_parallel(self, config: ModelConfig, supports_images: bool = False) -> LoadedModel:
        """Load a model in data-parallel mode: one worker process per GPU (pipeline parallelism: per group of
        ``config.stages`` GPUs), each loading it with ``load_model`` exactly as a single-device server does (LoRA
        adapters merged, reasoning parser and State Cache config included); this process only routes requests
        (rwkvserve.engine.data_parallel)."""
        from rwkvserve.engine.data_parallel import DataParallelEngine
        from rwkvserve.api.dp_serving_chat import DataParallelChatService, DataParallelCompletionService

        gpu_ids = config.gpu_ids
        groups = config.gpu_groups
        device_type = str(config.device).partition(":")[0]
        if device_type not in ("cuda", "cpu"):
            raise ValueError(f"Data parallelism runs on CUDA/ROCm GPUs (or CPU for tests), not {config.device}")
        if config.stages > 1:
            print(f"Data-parallel mode: {len(groups)} workers x {config.stages} pipeline stages")
            print(f"  GPU groups: {groups}")
        else:
            print(f"Data-parallel mode: {len(gpu_ids)} {'GPUs' if device_type == 'cuda' else 'CPU workers'}")
            print(f"  GPU IDs: {gpu_ids}")
        if config.dtype:
            print(f"Precision: {config.dtype}")

        # The workers tokenize; this process loads the tokenizer only to fail early on a bad path, as load_model does.
        if supports_images:
            from rwkvserve.inference.vision_reader import official_tokenizer
            tokenizer = official_tokenizer()
        else:
            from rwkvserve.data.tokenizers import AutoTokenizer
            print("Loading tokenizer...")
            tokenizer = AutoTokenizer.from_pretrained(config.path)
            print(f"Tokenizer loaded (vocab size: {len(tokenizer)})")
        if config.enable_lora and config.lora_modules:
            for lora_spec in config.lora_modules:
                print(f"LoRA adapter (merged in every worker): {lora_spec.name} -> {lora_spec.path}")

        dp_engine = DataParallelEngine.from_config(
            config, cache_config=self._cache_config, reasoning_parser=self._reasoning_parser, device=device_type)
        chat_service = DataParallelChatService(engine=dp_engine, tokenizer=tokenizer, model_name=config.name,
                                               supports_images=supports_images)
        completion_service = DataParallelCompletionService(engine=dp_engine, model_name=config.name)

        loaded_model = LoadedModel(
            config=config,
            model=None,
            tokenizer=tokenizer,
            chat_service=chat_service,
            completion_service=completion_service,
            state_cache=None,
            data_parallel_engine=dp_engine,
        )

        self._models[config.name] = loaded_model
        if config.enable_lora and config.lora_modules:   # aliases, as in load_model
            for lora_spec in config.lora_modules:
                self._models[lora_spec.name] = loaded_model
                print(f"Registered LoRA alias: '{lora_spec.name}' -> '{config.name}'")

        if self._default_model is None:
            if config.enable_lora and config.lora_modules:
                self._default_model = config.lora_modules[0].name
            else:
                self._default_model = config.name
            print(f"Set as default model: {self._default_model}")

        print(f"{'='*60}\n")

        return loaded_model
    
    def load_models(self, configs: List[ModelConfig]) -> List[LoadedModel]:
        """Load multiple models."""
        loaded = []
        for config in configs:
            try:
                model = self.load_model(config)
                loaded.append(model)
            except Exception as e:
                print(f"Failed to load model {config.name}: {e}")
                raise
        
        return loaded
    
    def load_from_yaml(self, yaml_path: str) -> List[LoadedModel]:
        """
        Load models from a YAML configuration file.

        Config format:
        ```yaml
        models:
          - name: model1
            path: /path/to/model1
            device: cuda:0
          - name: model2
            path: /path/to/model2
            device: cuda:1
            tool_format: json              # function calls in the prompt: tags / json (default tags)
            tool_guard: true               # a call of an offered function can only be one that can be run (default true)
            default_max_tokens: 2048       # the length of a reply when the request names none (default 100)
            repetition_detection:          # end a reply that goes round in circles (default: never)
              {max_pattern_size: 160, min_count: 4, min_tokens: 48}
          - name: reader
            path: /path/to/reader_export
            reader_reread_followup: auto   # vision readers: off / last / auto / all / a number of images (default auto)
            reader_ask_again: 256          # vision readers: a question said again with images that come after it, tokens (0: never)
            reader_reread: true            # vision readers (default true; false: read image-first once)
            reader_max_images: 64          # vision readers: image readings per conversation (default 64)

        default_model: model1  # optional
        ```
        """
        with open(yaml_path, "r", encoding="utf-8") as f:
            config_data = yaml.safe_load(f)
        
        models_data = config_data.get("models", [])
        if not models_data:
            raise ValueError(f"No model configurations found in: {yaml_path}")
        
        configs = [ModelConfig.from_dict(m) for m in models_data]
        
        loaded = self.load_models(configs)
        
        default_model = config_data.get("default_model")
        if default_model and default_model in self._models:
            self._default_model = default_model
            print(f"Default model set to: {default_model}")
        
        return loaded
    
    def get_loaded_model(self, name: Optional[str] = None) -> Optional[LoadedModel]:
        """Get a loaded model instance by name, or the default model if name is None."""
        if name is None:
            name = self._default_model
        return self._models.get(name)
    
    def get_model(self, name: Optional[str] = None) -> Optional[LoadedModel]:
        """Get a model (alias for get_loaded_model)."""
        if name is None:
            name = self._default_model
        
        if name is None:
            return None
        
        return self._models.get(name)
    
    def get_chat_service(self, model_name: Optional[str] = None) -> Optional[Any]:
        """Get the chat service for the specified model."""
        model = self.get_model(model_name)
        if model:
            return model.chat_service
        return None
    
    def get_completion_service(self, model_name: Optional[str] = None) -> Optional[Any]:
        """Get the completion service for the specified model."""
        model = self.get_model(model_name)
        if model:
            return model.completion_service
        return None
    
    def limit_reply(self, model_name: Optional[str], request) -> None:
        """Give a chat or completion request without a limit of its own the model's (ModelConfig.default_max_tokens)."""
        model = self.get_model(model_name)
        limit = getattr(model.config, "default_max_tokens", None) if model else None
        if limit is not None and ("max_tokens" not in request.model_fields_set or request.max_tokens is None):
            request.max_tokens = limit

    def list_models(self) -> ModelList:
        """List all available models."""
        cards = []
        for name, loaded_model in self._models.items():
            card = ModelCard(
                id=name,
                owned_by="rwkvserve",
            )
            cards.append(card)
        
        return ModelList(data=cards)
    
    def model_exists(self, name: str) -> bool:
        return name in self._models
    
    def create_model_not_found_error(self, model_name: str) -> ErrorResponse:
        available = ", ".join(self._models.keys()) if self._models else "none"
        return ErrorResponse(
            message=f"Model '{model_name}' not found. Available models: {available}",
            type="InvalidRequestError",
            param="model",
            code="model_not_found",
        )
    
    def unload_model(self, name: str) -> bool:
        """Unload a model by name."""
        if name not in self._models:
            return False
        
        del self._models[name]
        
        if self._default_model == name:
            self._default_model = next(iter(self._models.keys()), None)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        print(f"Model {name} unloaded")
        return True
    
    def get_cache_stats(self) -> Optional[Dict[str, Any]]:
        """Get cache statistics for all models."""
        all_stats = {}
        for name, loaded_model in self._models.items():
            if loaded_model.state_cache is not None:
                all_stats[name] = loaded_model.state_cache.get_stats()
        
        if not all_stats:
            return None
        
        if len(all_stats) == 1:
            return list(all_stats.values())[0]
        
        return all_stats
    
    def __len__(self) -> int:
        return len(self._models)
    
    def __contains__(self, name: str) -> bool:
        return name in self._models
    
    def __getitem__(self, name: str) -> LoadedModel:
        return self._models[name]
