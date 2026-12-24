"""
API server CLI tool - supports multi-model deployment and data parallelism
"""

import argparse
import sys
import os
import signal
import time
import gc
import json
from typing import List, Optional
import torch

from rwkvserve.api.api_server import create_app
from rwkvserve.api.model_manager import ModelConfig, ModelManager


def stop_service(port: int = 8000, force: bool = False, verbose: bool = True) -> int:
    """
    Stop the rwkvserve service and clean up resources.

    Args:
        port: Service port (will clean port through port+10)
        force: Skip graceful shutdown and force kill
        verbose: Print detailed information

    Returns:
        0 on success, 1 on failure
    """
    import psutil

    found_any = False
    killed_pids = set()
    current_pid = os.getpid()

    def vprint(msg):
        if verbose:
            print(msg, flush=True)

    vprint("Checking for running services...")

    def is_target_process(cmdline: str, pid: int) -> bool:
        if pid == current_pid:
            return False
        if "--stop" in cmdline:
            return False
        if "rwkvserve.cli.serve" in cmdline:
            return True
        if "uvicorn" in cmdline and "rwkvserve" in cmdline:
            return True
        return False

    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = " ".join(proc.info['cmdline'] or [])
            pid = proc.info['pid']

            if is_target_process(cmdline, pid):
                found_any = True

                if pid in killed_pids:
                    continue

                if not force:
                    vprint(f"  Sending SIGTERM to PID: {pid}")
                    try:
                        os.kill(pid, signal.SIGTERM)
                        killed_pids.add(pid)
                    except (ProcessLookupError, PermissionError):
                        pass
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    if found_any and not force:
        vprint("  Waiting for graceful shutdown...")
        time.sleep(3)

    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            cmdline = " ".join(proc.info['cmdline'] or [])
            pid = proc.info['pid']

            if is_target_process(cmdline, pid) and pid not in killed_pids:
                vprint(f"  Force killing PID: {pid}")
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed_pids.add(pid)
                except (ProcessLookupError, PermissionError):
                    pass
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    for p in range(port, port + 11):
        for conn in psutil.net_connections(kind='inet'):
            if conn.laddr.port == p and conn.pid:
                pid = conn.pid
                if pid not in killed_pids:
                    found_any = True
                    vprint(f"  Port {p} occupied by PID {pid}, stopping...")
                    try:
                        os.kill(pid, signal.SIGKILL)
                        killed_pids.add(pid)
                    except (ProcessLookupError, PermissionError):
                        pass

    if killed_pids:
        vprint("  Waiting for processes to exit...")
        time.sleep(2)

    vprint("Cleaning GPU cache...")
    try:
        gc.collect()
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            for i in range(num_gpus):
                with torch.cuda.device(i):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            vprint(f"  Cleared cache on {num_gpus} GPU(s)")
    except Exception as e:
        vprint(f"  Warning: failed to clear GPU cache: {e}")

    remaining = []
    for proc in psutil.process_iter(['pid', 'cmdline']):
        try:
            cmdline = " ".join(proc.info['cmdline'] or [])
            pid = proc.info['pid']
            if is_target_process(cmdline, pid):
                remaining.append(pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass

    if remaining:
        vprint(f"Warning: remaining processes: {remaining}")
        vprint("  Please check manually or use --force")
        return 1
    else:
        if found_any or killed_pids:
            vprint(f"Stopped {len(killed_pids)} process(es), service fully cleaned up")
        else:
            vprint("No running services found")
        return 0


def apply_gpu_ids(config: ModelConfig, gpu_ids: List[int], pp: int = 1) -> None:
    """--gpus [--pp P]: the ids are taken P at a time, one model replica per group. One group: served in-process (one
    id: that GPU; it used to be ignored and the model went to the default device, 2026-12-19; P ids: a pipeline over
    them). Several groups: data parallel, one worker process per group."""
    pp = max(1, int(pp or 1))
    if not gpu_ids or len(gpu_ids) % pp:
        raise ValueError(f"--gpus lists {len(gpu_ids)} GPU(s): not a multiple of --pp {pp}")
    config.pp_size = pp
    config.pp_devices = None
    if len(gpu_ids) == pp:
        config.gpu_ids = None
        if pp == 1:
            config.device = f"cuda:{gpu_ids[0]}"
        else:
            config.pp_devices = [f"cuda:{g}" for g in gpu_ids]
            config.device = config.pp_devices[0]
    else:
        config.gpu_ids = list(gpu_ids)


def parse_pp_layers(text: Optional[str]) -> Optional[List[int]]:
    """--pp-layers "30,31" -> [30, 31] (layers per pipeline stage)."""
    if not text:
        return None
    return [int(x) for x in text.split(",") if x.strip()]


def _followup_setting(text: str):
    """--reader-reread-followup: a name or a number of images (``vision_reader.followup_setting``)."""
    from rwkvserve.inference.vision_reader import followup_setting
    try:
        return followup_setting(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _repetition_setting(text: str):
    """--repetition-detection: the fields of ``RepetitionDetectionParams`` as a JSON object."""
    from rwkvserve.sampling_params import RepetitionDetectionParams
    try:
        value = json.loads(text)
        RepetitionDetectionParams.of(value)
        return value
    except ValueError as e:   # json's own errors are ValueErrors as well
        raise argparse.ArgumentTypeError(str(e)) from None


def main():
    """Entry point for rwkvserve command (multi-model support)."""
    parser = argparse.ArgumentParser(
        description="Launch RWKVServe OpenAI-compatible API server (multi-model)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
========== Usage ==========

Option 1: Single model (backward compatible)
  rwkvserve --model-path /path/to/model

Option 2: Multiple models (CLI)
  rwkvserve \\
      --model model1:/path/to/model1 \\
      --model model2:/path/to/model2:cuda:0 \\
      --model model3:/path/to/model3:cuda:1

Option 3: Config file
  rwkvserve --model-config models.yaml

Option 4: Data parallel (multi-GPU)
  rwkvserve --model model1:/path/to/model1 --gpus 0,1,2,3

Option 5: Pipeline parallel (one model's layers across GPUs: models larger than one GPU)
  rwkvserve --model big:/path/to/13b.pth --gpus 0,1 --pp 2
  rwkvserve --model big:/path/to/13b.pth --gpus 0,1,2,3 --pp 2      # 2 data-parallel workers x 2 stages

========== Model format ==========

--model argument format: name:path[:device]

Examples:
  --model gpt:/models/gpt                  # Use default device
  --model chat:/models/chat:cuda           # Use CUDA
  --model fast:/models/fast:cuda:0         # Use cuda:0
  --model cpu-model:/models/cpu:cpu        # Use CPU

========== Data parallel mode ==========

Use --gpus to enable data-parallel inference:
  rwkvserve --model model1:/path/to/model1 --gpus 0,1,2,3

Features:
  - Single API service; one worker process per GPU, each serving the whole model
    (text models with their LoRA adapters, vision reader checkpoints)
  - Load balancing: least outstanding requests (ties round-robin); the next turn of a
    conversation goes to the GPU whose State Cache holds it, unless that GPU is much busier
  - Independent State Cache per GPU (--max-cache-memory is per worker)
  - GPU ids are CUDA ordinals as this process sees them (after CUDA_VISIBLE_DEVICES);
    a single id serves on that GPU in-process
  - GET /dp/stats: per-worker load and liveness; /health reports dead workers
  - CPU threads per worker: min(4, cores // workers) unless OMP_NUM_THREADS or
    --dp-worker-threads says otherwise (one thread per core in every worker oversubscribes the
    CPU: the kernel-launching Python loops starve and the GPUs idle)

========== Pipeline parallel mode ==========

Use --pp N to split each model's layers across N GPUs in one process:
  rwkvserve --model big:/path/to/model --pp 2                 # cuda:0, cuda:1
  rwkvserve --model big:/path/to/model --gpus 2,3 --pp 2      # cuda:2, cuda:3
  rwkvserve --model big:/path/to/model --gpus 0,1,2,3 --pp 2  # 2 workers x 2 stages

  - Contiguous layer ranges per GPU, balanced by parameter bytes (--pp-layers 30,31 to set
    them); embedding (and a vision reader's tower and reader) on the first GPU, head on the last
  - Each layer's recurrent state stays on its GPU; only the hidden state and v_first cross a
    boundary (two small copies per stage per step). Outputs equal one GPU's bit for bit
  - Capacity, not speed: the stages run one after the other (see the README)
  - Works with continuous batching, chunked prefill, the State Cache, LoRA adapters, vision
    reader checkpoints and --cuda-graph (one graph per stage and batch size)

========== API endpoints ==========

  GET  /v1/models              - List all available models
  POST /v1/chat/completions    - Chat completions (routed by model field)
  POST /v1/completions         - Text completions (routed by model field)
  GET  /health                 - Health check
  GET  /docs                   - API docs (Swagger UI)

========== API Key authentication ==========

  # Enable API Key auth
  rwkvserve --model-path /path/to/model --api-key your-secret-key

  # Multiple API Keys
  rwkvserve --model-path /path/to/model --api-key key1 --api-key key2

  # Using environment variable
  export RWKV_API_KEY=your-secret-key
  rwkvserve --model-path /path/to/model

========== Test the API ==========

  # Using curl (with API Key)
  curl http://localhost:8000/v1/chat/completions \\
    -H "Content-Type: application/json" \\
    -H "Authorization: Bearer your-secret-key" \\
    -d '{"model": "model1", "messages": [{"role": "user", "content": "Hello!"}]}'

  # Using OpenAI Python SDK (with API Key)
  from openai import OpenAI
  client = OpenAI(
      api_key="your-secret-key",
      base_url="http://localhost:8000/v1"
  )

  response = client.chat.completions.create(
      model="model1",
      messages=[{"role": "user", "content": "Hello!"}],
  )
  print(response.choices[0].message.content)
""",
    )

    model_group = parser.add_argument_group("Model arguments")

    model_group.add_argument(
        "--model",
        type=str,
        action="append",
        dest="models",
        metavar="NAME:PATH[:DEVICE]",
        help="Model config, format: name:path[:device]. Can be used multiple times",
    )

    model_group.add_argument(
        "--model-config",
        type=str,
        help="Model config file path (YAML format)",
    )

    model_group.add_argument(
        "--model-path",
        type=str,
        help="Model directory path (backward compatible, use --model instead)",
    )
    model_group.add_argument(
        "--model-name",
        type=str,
        default="rwkv-7",
        help="Model name in API (only for --model-path, default: rwkv-7)",
    )

    lora_group = parser.add_argument_group("LoRA arguments")
    lora_group.add_argument(
        "--enable-lora",
        action="store_true",
        default=False,
        help="Enable LoRA adapter support",
    )
    lora_group.add_argument(
        "--lora-modules",
        type=str,
        action="append",
        metavar="NAME=PATH",
        help=(
            "LoRA module to load, format: name=path. Can be used multiple times. "
            "Requests select the adapter via the 'model' field. "
            "Example: --lora-modules my-lora=/path/to/adapter"
        ),
    )

    reasoning_group = parser.add_argument_group("Reasoning arguments")
    reasoning_group.add_argument(
        "--enable-reasoning",
        action="store_true",
        default=False,
        help="Enable reasoning content extraction (separates <think>...</think> from response)",
    )
    reasoning_group.add_argument(
        "--reasoning-parser",
        type=str,
        default="deepseek_r1",
        help="Reasoning parser to use (default: deepseek_r1). Available: deepseek_r1, think",
    )

    reply_group = parser.add_argument_group("Reply arguments")
    reply_group.add_argument(
        "--default-max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="The most tokens of a reply when the request names no limit (max_tokens or max_completion_tokens absent or "
             "null). Many clients name none and take a cut reply for a whole one: give a chat or coding agent's server "
             "a few thousand. Default: 100 tokens for a limit left out; for a null one 1024 in a chat, 16 in a "
             "completion. Also the YAML key default_max_tokens",
    )
    reply_group.add_argument(
        "--repetition-detection",
        type=_repetition_setting,
        default=None,
        metavar="JSON",
        help="End a reply that goes round in circles, with finish_reason \"repetition\", instead of letting it run to its "
             "limit: when its last tokens are one pattern of min_pattern_size to max_pattern_size tokens, min_count times in "
             "a row and min_tokens tokens long in all, e.g. '{\"max_pattern_size\": 160, \"min_count\": 4, \"min_tokens\": 48}'. "
             "A request's \"repetition_detection\" overrides it. Off by default. Also the YAML key repetition_detection",
    )

    tool_group = parser.add_argument_group("Tool calling arguments")
    tool_group.add_argument(
        "--tool-format",
        type=str,
        default=None,
        choices=["json", "tags"],
        help="How the function calls and results of a conversation are written in the prompt: <tool_call> and "
             "<tool_response> tags (tags, the default), or a ```json fence and \"Function output:\" (json), both official "
             "RWKV-7 G1 formats. Calls in replies are found in both. A request's \"tool_format\" overrides it. Also "
             "the YAML key tool_format",
    )
    tool_group.add_argument(
        "--tool-guard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Let a call of an offered function only become one that can be run: whole JSON, that function's arguments "
             "with the required ones all there and values of their types. On by default; which function is called stays "
             "the model's choice, and what is not a call is never touched. A request's \"tool_guard\" (true / false) "
             "overrides it. Also the YAML key tool_guard",
    )

    reader_group = parser.add_argument_group("Vision reader arguments (rwkv7_vision_reader checkpoints)")
    reader_group.add_argument(
        "--reader-reread-followup",
        type=_followup_setting,
        default=None,
        metavar="{off,last,auto,all,N}",
        help="A later question without images of its own re-reads the conversation's images with that question: "
             "those of the latest user message with images (last), the ones the question speaks of (auto, the default: "
             "'in the second screenshot', 'compare both images'; when it does not say, as last and with an image that came "
             "alone the one before it), the N most recent distinct ones "
             "(a number), every distinct one (all), or none (off). Costs a reader pass and the image's positions (~1.9k for 1344x1344) per image per follow-up "
             "turn; recovered the whole follow-up loss untrained (MMBench 66.5 -> 71.0). A request's "
             "\"reread_followup\" overrides it. Also the YAML key reader_reread_followup",
    )
    reader_group.add_argument(
        "--reader-reread",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="A message whose images come before its text reads them blind, then the text, then the images again "
             "with the text (default on; --no-reader-reread: read them once). Costs one more reader pass and the "
             "image's positions (~1.9k for 1344x1344) per image of an image-first message; a reader trained with "
             "rwkvtune --reread-frac gains from it (screenshot first, 12 benchmarks: 62.9 -> 65.2, UI 52.2 -> 63.7). "
             "A request's \"reread\" overrides it. Also the YAML key reader_reread",
    )

    reader_group.add_argument(
        "--reader-max-images",
        type=int,
        default=None,
        metavar="N",
        help="Image readings a conversation may have, its images and their re-reads (default 64; a request above it "
             "gets a 400 saying so). The RWKV state has a fixed size, earlier turns come from the State Cache and a "
             "prefill puts at most 16 images through the tower at once: a long conversation costs prefill time, not "
             "memory. Also the YAML key reader_max_images",
    )
    reader_group.add_argument(
        "--reader-ask-again",
        type=int,
        default=None,
        metavar="N",
        help="Images that come after the question they are for (the screenshot a function returns, a picture sent after "
             "\"please send it\") get that question said again with them, at most N tokens of it (default 256; 0: never). A "
             "request's \"ask_again\" overrides it. Also the YAML key reader_ask_again",
    )

    runtime_group = parser.add_argument_group("Runtime arguments")
    runtime_group.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu", "npu"],
        help="Default compute device (default: auto)",
    )
    runtime_group.add_argument(
        "--dtype",
        type=str,
        choices=["fp32", "fp16", "bf16"],
        help="Model data type (default: original weight precision)",
    )
    runtime_group.add_argument(
        "--max-batch-size",
        type=int,
        default=32,
        help="Maximum batch size (default: 32). Set > 1 to enable Continuous Batching",
    )
    runtime_group.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=512,
        help="Chunked prefill block size (default: 512). Controls peak memory for long prompts",
    )
    runtime_group.add_argument(
        "--pp",
        type=int,
        default=1,
        metavar="N",
        help="Pipeline parallelism: split each model's layers across N GPUs in one process (models larger than one "
             "GPU; outputs bit-identical to one GPU). Without --gpus: N consecutive GPUs from the model's device "
             "(cuda:0..N-1). With --gpus: the ids are taken N at a time, one data-parallel worker per group "
             "(--gpus 0,1,2,3 --pp 2: 2 workers x 2 stages). Default 1",
    )
    runtime_group.add_argument(
        "--pp-layers",
        type=str,
        default=None,
        metavar="N1,N2,...",
        help="Layers per pipeline stage, e.g. 30,31 (default: balanced by parameter bytes, the embedding on the "
             "first GPU and the head on the last)",
    )
    runtime_group.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Replay CUDA graphs for decode steps (captured at startup; CUDA only, off by default; with --pp one "
             "graph per stage and batch size)",
    )
    runtime_group.add_argument(
        "--cuda-graph-sizes",
        type=str,
        default=None,
        metavar="1,2,4,...|all",
        help="Captured decode batch sizes (default: 1-8, then steps of 8/16/32 up to --max-batch-size); "
             "a batch is padded to the next size (not bit-identical to eager decoding), larger batches run "
             "eagerly. 'all': every size up to --max-batch-size (bit-identical; ~0.1 s capture per size)",
    )
    runtime_group.add_argument(
        "--fused-block",
        action="store_true",
        help="Run every block as one C++ call with fused kernels, in prefill and decoding (bit-identical, faster; bf16 on "
             "CUDA/ROCm, elsewhere without effect; compiled at the first start; off by default)",
    )

    server_group = parser.add_argument_group("Server arguments")
    server_group.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Server host address (default: 0.0.0.0)",
    )
    server_group.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port (default: 8000)",
    )
    server_group.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)",
    )
    server_group.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Data parallel mode: GPU ID list (e.g. 0,1,2,3), one worker process per GPU; requests go to the "
             "worker with the fewest in flight (a conversation stays on its GPU). One id: serve on that GPU",
    )
    server_group.add_argument(
        "--dp-worker-threads",
        type=int,
        default=None,
        metavar="N",
        help="CPU threads (PyTorch intra-op) per data-parallel worker. Default: RWKVSERVE_DP_WORKER_THREADS, else "
             "OMP_NUM_THREADS if set, else min(4, usable cores // workers). Each worker's PyTorch would otherwise "
             "start one thread per core and N workers oversubscribe the CPU (2 GPUs ran at 0.42x one GPU)",
    )
    server_group.add_argument(
        "--stop",
        action="store_true",
        help="Stop running service and clean up resources",
    )
    server_group.add_argument(
        "--force",
        action="store_true",
        help="Use with --stop to skip graceful shutdown and force kill",
    )
    server_group.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload (development mode)",
    )

    security_group = parser.add_argument_group("Security arguments")
    security_group.add_argument(
        "--api-key",
        type=str,
        action="append",
        dest="api_keys",
        metavar="KEY",
        help="API Key (can be used multiple times). Also settable via RWKV_API_KEY env var",
    )

    log_group = parser.add_argument_group("Logging arguments")
    log_group.add_argument(
        "--log-requests",
        type=str,
        metavar="DIR",
        help="Request log directory. Saves all request inputs, params and outputs",
    )

    cache_group = parser.add_argument_group("State Cache arguments")
    cache_group.add_argument(
        "--max-cache-memory",
        type=float,
        default=4.0,
        help="State cache max memory in GB (default: 4.0)",
    )
    cache_group.add_argument(
        "--cache-level",
        type=str,
        default="prefix",
        choices=["none", "exact", "prefix"],
        help="Cache level: none, exact, prefix (default: prefix)",
    )
    cache_group.add_argument(
        "--no-cache-first-message",
        action="store_true",
        help="Disable caching of the first message (system prompt)",
    )

    args = parser.parse_args()

    if args.stop:
        print("Stopping rwkvserve service...")
        return stop_service(port=args.port, force=args.force, verbose=True)

    if args.device == "auto":
        default_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        default_device = args.device

    if args.pp < 1:
        parser.error("--pp must be at least 1")
    try:
        pp_layers = parse_pp_layers(args.pp_layers)
    except ValueError:
        parser.error(f"--pp-layers takes comma-separated layer counts, got {args.pp_layers!r}")
    if pp_layers is not None and len(pp_layers) != args.pp:
        parser.error(f"--pp-layers gives {len(pp_layers)} stage sizes for --pp {args.pp}")

    gpu_ids = None
    if args.gpus:
        gpu_ids = [int(g.strip()) for g in args.gpus.split(",")]
        if len(gpu_ids) < 1:
            print("Error: --gpus requires at least one GPU")
            return 1
        if len(gpu_ids) % args.pp:
            parser.error(f"--gpus lists {len(gpu_ids)} GPU(s): not a multiple of --pp {args.pp}")
        if len(gpu_ids) > args.pp:
            print(f"\nData parallel mode: {len(gpu_ids) // args.pp} worker(s)"
                  + (f" x {args.pp} pipeline stages" if args.pp > 1 else ""))
        print(f"  GPU IDs: {gpu_ids}")
    if args.pp > 1:
        print(f"Pipeline parallel mode: {args.pp} stages per model replica")

    model_configs = []

    if args.model_config:
        if not os.path.exists(args.model_config):
            print(f"Error: config file not found: {args.model_config}")
            return 1

        print(f"Loading models from config: {args.model_config}")

        try:
            import yaml

            with open(args.model_config, "r", encoding="utf-8") as f:
                config_data = yaml.safe_load(f)

            models_data = config_data.get("models", [])
            if not models_data:
                print("Error: no model configurations found in config file")
                return 1

            model_configs = [ModelConfig.from_dict(m, default_device=default_device) for m in models_data]

        except Exception as e:
            print(f"Error: failed to parse config file: {e}")
            import traceback
            traceback.print_exc()
            return 1

    elif args.models:
        for model_str in args.models:
            try:
                config = ModelConfig.from_string(model_str, default_device=default_device)
                if config.dtype is None and args.dtype:
                    config.dtype = args.dtype
                model_configs.append(config)
            except ValueError as e:
                print(f"Error: {e}")
                return 1

    elif args.model_path:
        if not os.path.exists(args.model_path):
            print(f"Error: model path does not exist: {args.model_path}")
            return 1

        model_configs = [ModelConfig(
            name=args.model_name,
            path=args.model_path,
            device=default_device,
            dtype=args.dtype,
        )]

    else:
        print("Error: model configuration required")
        print("Usage:")
        print("  --model name:path[:device]    (can be used multiple times)")
        print("  --model-config config.yaml")
        print("  --model-path path             (backward compatible)")
        print()
        print("Run 'rwkvserve --help' for details")
        return 1

    # Parse LoRA modules (vLLM-compatible: --enable-lora --lora-modules name=path)
    lora_specs = None
    if args.enable_lora:
        if not args.lora_modules:
            print("Error: --enable-lora requires at least one --lora-modules")
            return 1
        from rwkvserve.api.model_manager import LoRAModuleSpec
        lora_specs = []
        for spec_str in args.lora_modules:
            if "=" not in spec_str:
                print(f"Error: invalid --lora-modules format: {spec_str!r}")
                print("Expected: name=path  (e.g. my-lora=/path/to/adapter)")
                return 1
            name, path = spec_str.split("=", 1)
            if not os.path.exists(path):
                print(f"Error: LoRA adapter path does not exist: {path}")
                return 1
            lora_specs.append(LoRAModuleSpec(name=name.strip(), path=path.strip()))
        print(f"\nLoRA adapters: {len(lora_specs)}")
        for spec in lora_specs:
            print(f"  {spec.name} -> {spec.path}")

    if gpu_ids and any(config.device.partition(":")[0] == "npu" for config in model_configs):
        parser.error("--gpus selects CUDA data parallelism and cannot be used with Ascend models")
    if args.pp > 1 and any(config.device.partition(":")[0] == "npu" for config in model_configs):
        parser.error("--pp runs on CUDA/ROCm GPUs and cannot be used with Ascend models")

    for config in model_configs:
        if args.max_batch_size > 1:
            config.max_batch_size = args.max_batch_size
        config.prefill_chunk_size = args.prefill_chunk_size
        if args.cuda_graph:
            from rwkvserve.inference.cuda_graph import parse_sizes
            config.cuda_graph = True
            config.cuda_graph_sizes = parse_sizes(args.cuda_graph_sizes)
        if args.fused_block:
            config.engine_kwargs["fused_block"] = True
        if args.repetition_detection is not None:
            config.engine_kwargs["repetition_detection"] = args.repetition_detection

        if args.pp > 1 or pp_layers:
            config.pp_size = args.pp
            config.pp_layers = pp_layers
        if gpu_ids:
            try:   # a model file's pp settings hold unless --pp is given
                apply_gpu_ids(config, gpu_ids, args.pp if args.pp > 1 else config.stages)
            except ValueError as error:
                parser.error(str(error))

        if lora_specs:
            config.enable_lora = True
            config.lora_modules = lora_specs
        if args.dp_worker_threads is not None:
            if args.dp_worker_threads < 1:
                parser.error("--dp-worker-threads must be at least 1")
            config.dp_worker_threads = args.dp_worker_threads
        # a model file's tool and reader settings hold unless the flag is given
        if args.tool_format is not None:
            config.tool_format = args.tool_format
        if args.tool_guard is not None:
            config.tool_guard = args.tool_guard
        if args.default_max_tokens is not None:
            if args.default_max_tokens < 1:
                parser.error("--default-max-tokens must be at least 1")
            config.default_max_tokens = args.default_max_tokens
        if args.reader_reread is not None:
            config.reader_reread = args.reader_reread
        if args.reader_reread_followup is not None:
            config.reader_reread_followup = args.reader_reread_followup
        if args.reader_max_images is not None:
            if args.reader_max_images < 1:
                parser.error("--reader-max-images must be at least 1")
            config.reader_max_images = args.reader_max_images
        if args.reader_ask_again is not None:
            if args.reader_ask_again < 0:
                parser.error("--reader-ask-again must be at least 0")
            config.reader_ask_again = args.reader_ask_again

    api_keys = args.api_keys or []
    log_requests = args.log_requests

    cache_config = {
        "max_cache_memory_gb": args.max_cache_memory,
        "cache_level": args.cache_level,
        "cache_first_message": not args.no_cache_first_message,
    }

    print("=" * 70)
    print("  RWKVServe OpenAI-Compatible API Server")
    print("=" * 70)
    print(f"Models to load: {len(model_configs)}")
    for i, config in enumerate(model_configs, 1):
        print(f"  {i}. {config.name}")
        print(f"     Path: {config.path}")
        if config.is_data_parallel:
            print(f"     Mode: data parallel (GPUs: {config.gpu_groups if config.stages > 1 else config.gpu_ids})")
        elif config.stages > 1:
            print(f"     Mode: pipeline parallel ({', '.join(config.pipeline_devices)})")
        else:
            print(f"     Device: {config.device}")
    if args.enable_lora and lora_specs:
        print(f"LoRA adapters:")
        for spec in lora_specs:
            print(f"  - {spec.name} ({spec.path})")
    print(f"Server: http://{args.host}:{args.port}")
    if api_keys:
        print(f"API Key auth: enabled ({len(api_keys)} key(s))")
    else:
        if os.environ.get("RWKV_API_KEY"):
            print("API Key auth: enabled (env var)")
        else:
            print("API Key auth: disabled")
    if log_requests:
        print(f"Request logging: {log_requests}")
    # Reasoning parser
    reasoning_parser = None
    if args.enable_reasoning:
        from rwkvserve.reasoning import ReasoningParserManager
        reasoning_parser = ReasoningParserManager.get_parser(args.reasoning_parser)
        print(f"Reasoning: enabled (parser: {args.reasoning_parser})")
    else:
        print("Reasoning: disabled")

    print("State Cache:")
    print(f"  Memory limit: {cache_config['max_cache_memory_gb']:.1f} GB")
    print(f"  Cache level: {cache_config['cache_level']}")
    print(f"  Cache first message: {'yes' if cache_config['cache_first_message'] else 'no'}")
    print("=" * 70)

    try:
        import uvicorn

        app = create_app(
            models=model_configs,
            api_keys=api_keys if api_keys else None,
            log_requests=log_requests,
            cache_config=cache_config,
            reasoning_parser=reasoning_parser,
        )

        print("\nStarting server...\n")
        print(f"API base URL: http://{args.host}:{args.port}/v1")
        print(f"API docs: http://{args.host}:{args.port}/docs")
        print(f"Health check: http://{args.host}:{args.port}/health")
        if gpu_ids:
            print(f"DP stats: http://{args.host}:{args.port}/dp/stats")
        print("\nPress Ctrl+C to stop\n")

        uvicorn.run(
            app,
            host=args.host,
            port=args.port,
            workers=args.workers if not args.reload else 1,
            reload=args.reload,
            log_level="info",
        )

    except ImportError:
        print("\nError: missing dependency 'uvicorn'")
        print("Install it with: pip install uvicorn")
        return 1

    except KeyboardInterrupt:
        print("\n\nServer stopped")
        return 0

    except Exception as e:
        print(f"\nError: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
