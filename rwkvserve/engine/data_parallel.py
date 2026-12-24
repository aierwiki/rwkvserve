"""
Data-Parallel Inference Engine - Multi-GPU Data Parallelism

One worker process per GPU behind a single API entry point. Each worker loads the model exactly as the single-device
server does (``ModelManager.load_model``: a text model with its LoRA adapters, or a vision reader checkpoint with its
tower and reader) and serves it with its own continuous-batching engine, State Cache and chat / completion services. A
request runs entirely on one worker, so its output is the single-device output (same code path, same kernels). The
workers share nothing: no NCCL, no collective communication.

Routing (``_select_worker``): least outstanding requests (a request with n choices counts n), ties broken round-robin.
A chat request whose messages start with the messages of an earlier request (the next turn of a conversation, or a
repeat) goes to the worker that served that request: its State Cache holds the conversation, so the history (and its
images) is not prefilled again on another GPU. That affinity yields to balance when its worker has more than
``affinity_slack`` requests in flight above the least loaded one.

Processes and IPC (2026-12-19):
- Workers are started with "spawn" (CUDA cannot be initialised in a forked child) and every IPC object comes from that
  same spawn context: a Queue made with the default context ("fork" on Linux) cannot be passed to a spawned process
  (RuntimeError at Process.start, so data parallelism never started on Linux before).
- Requests: one mp.Queue per worker (its feeder thread keeps large image payloads off the event loop). The request
  objects are sent as they are (pydantic, pickled): every field the client set, including explicit nulls and extra
  fields, reaches the worker's service unchanged.
- Responses: one pipe per worker, read by one thread that hands them to the event loop (on a queue shared by all
  workers, a worker killed while writing could leave a half-written message or a held lock for everyone). A worker
  that dies closes its pipe: it leaves the rotation at once, and its in-flight requests fail with an error that names
  its exit code. The event loop looks for that code: a process that holds a GPU can be reaped only a little after its
  pipes are closed.
- A client that goes away aborts its request in the worker. Workers exit when the parent process dies.

GPU ids are CUDA ordinals of this process (after CUDA_VISIBLE_DEVICES, like ``cuda:N``): each worker sees only its own
GPU, as cuda:0. ``device="cpu"`` runs the workers on the CPU (tests).

Pipeline parallelism inside the workers (``pp_size`` P > 1, rwkvserve.models.rwkv7.pipeline): every P consecutive GPU
ids are one worker's devices (``--gpus 0,1,2,3 --pp 2``: worker 0 on GPUs 0 and 1, worker 1 on 2 and 3). The worker
sees exactly its group, as cuda:0..P-1 (CUDA_VISIBLE_DEVICES in that order), and splits the model's layers across them.

CPU threads per worker (2026-12-19): a spawned worker's PyTorch starts one intra-op thread per core (28 on a 28-core box),
so N workers oversubscribe the CPU N times over; their Python loops, which launch the kernels, then fight for cores and
the GPUs idle (2 x RTX 5090, 1.5B: data parallelism gave 0.42x one GPU; with 4 threads per worker 1.52x, outputs
unchanged). Each worker therefore gets ``worker_threads`` intra-op threads: the ``worker_threads`` argument (``serve
--dp-worker-threads``), else RWKVSERVE_DP_WORKER_THREADS, else an OMP_NUM_THREADS the user set (inherited unchanged),
else min(4, usable cores // workers). It is in the environment the worker is spawned with (OMP_NUM_THREADS) and set
with torch.set_num_threads before anything else runs there.

A worker can run a setup function before loading the model: ``worker_init`` (a picklable callable or
"module:function"), default the RWKVSERVE_DP_WORKER_INIT environment variable, called with the worker's rank (e.g. to
raise vision_chat's image size limits in every worker: module-level settings of the parent do not reach them).
"""

import asyncio
import collections
import contextlib
import hashlib
import importlib
import multiprocessing as mp
import multiprocessing.connection as mp_connection
import os
import queue as queue_module
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, replace
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Union

WORKER_INIT_ENV = "RWKVSERVE_DP_WORKER_INIT"
WORKER_THREADS_ENV = "RWKVSERVE_DP_WORKER_THREADS"
MAX_DEFAULT_WORKER_THREADS = 4


def usable_cores() -> int:
    """CPU cores this process may run on (its affinity mask where the OS has one, e.g. under taskset or a container
    CPU set; else all cores)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def resolve_worker_threads(n_workers: int, option: Optional[int] = None, environ=None) -> Optional[int]:
    """Intra-op CPU threads per data-parallel worker: ``option``, else RWKVSERVE_DP_WORKER_THREADS, else None when
    OMP_NUM_THREADS is set (the workers inherit the user's setting), else min(4, usable cores // n_workers), at least 1
    (see the module docstring)."""
    environ = os.environ if environ is None else environ
    if option is None and environ.get(WORKER_THREADS_ENV, "").strip():
        option = environ[WORKER_THREADS_ENV]
    if option is not None:
        try:
            threads = int(option)
        except ValueError:
            threads = 0
        if threads < 1:
            raise ValueError(f"Data-parallel worker threads must be a positive integer, got {option!r}")
        return threads
    if environ.get("OMP_NUM_THREADS", "").strip():
        return None
    return max(1, min(MAX_DEFAULT_WORKER_THREADS, usable_cores() // max(1, n_workers)))


class WorkerError(RuntimeError):
    """A request failed in its worker (the message is the worker's exception), its worker died, or the engine is not
    running."""


@dataclass
class WorkerRequest:
    """Request sent to a worker process."""
    request_id: str
    method: str          # "chat", "completion", "abort", "stats", "shutdown"
    payload: Any = None  # ChatCompletionRequest / CompletionRequest


@dataclass
class WorkerResponse:
    """Message from a worker process."""
    request_id: str
    kind: str            # "ready" / "failed" (startup), "final", "chunk", "end", "error"
    result: Any = None
    error: str = ""


@dataclass
class _InFlight:
    worker: int
    weight: int
    queue: asyncio.Queue   # (kind, payload) events of the request


def _resolve_init(worker_init: Union[None, str, Callable[[int], Any]]) -> Optional[Callable[[int], Any]]:
    if worker_init is None or callable(worker_init):
        return worker_init
    module, _, name = str(worker_init).partition(":")
    if not module or not name:
        raise ValueError(f"worker_init must be 'module:function', got {worker_init!r}")
    return getattr(importlib.import_module(module), name)


def visible_devices(gpu_ids: List[int], visible: Optional[str] = None) -> str:
    """CUDA_VISIBLE_DEVICES of a worker for the CUDA ordinals ``gpu_ids`` of this process (in that order: the
    worker's cuda:0, cuda:1, ...)."""
    return ",".join(visible_device(g, visible) for g in gpu_ids)


def visible_device(gpu_id: int, visible: Optional[str] = None) -> str:
    """CUDA_VISIBLE_DEVICES of the worker for CUDA ordinal ``gpu_id`` of this process."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES") if visible is None else visible
    if not visible or not visible.strip():
        return str(gpu_id)
    entries = [v.strip() for v in visible.split(",") if v.strip()]
    if not 0 <= gpu_id < len(entries):
        raise ValueError(f"GPU {gpu_id} is not visible: CUDA_VISIBLE_DEVICES={visible!r} shows {len(entries)} GPU(s)")
    return entries[gpu_id]


def conversation_keys(messages) -> List[bytes]:
    """keys[k]: digest of messages[:k + 1] (role and content; image parts by URL). Unambiguous: every field is
    length-prefixed."""
    h = hashlib.blake2b(digest_size=16)

    def put(tag: bytes, text: str):
        data = text.encode("utf-8", "surrogatepass")
        h.update(tag + len(data).to_bytes(8, "little") + data)

    keys = []
    for m in messages:
        put(b"r", m.role)
        content = m.content
        if content is None:
            h.update(b"n")
        elif isinstance(content, str):
            put(b"s", content)
        else:
            for part in content:
                if part.type == "text":
                    put(b"t", part.text)
                else:
                    put(b"i", part.image_url.url)
                    put(b"g", repr(part.image_url.region))
        h.update(b"|")
        keys.append(h.copy().digest())
    return keys


@contextlib.contextmanager
def _spawn_env(visible: Optional[str], threads: Optional[int] = None):
    """CUDA_VISIBLE_DEVICES (and OMP_NUM_THREADS, when ``threads`` is given) of a process spawned inside this block.
    The spawned interpreter starts with them, so they hold even if an import made while unpickling the worker's
    arguments initialises CUDA or PyTorch's thread pool before ``_worker_main`` runs (2026-12-19). This process's own
    CUDA and thread pool, if initialised, are unaffected."""
    changes = {}
    if visible is not None:
        changes["CUDA_VISIBLE_DEVICES"] = visible
    if threads is not None:
        changes["OMP_NUM_THREADS"] = str(threads)
    saved = {key: os.environ.get(key) for key in changes}
    os.environ.update(changes)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                del os.environ[key]
            else:
                os.environ[key] = value


# ---------------------------------------------------------------------------------------------- worker process
def _worker_main(rank, visible, threads, config, cache_config, reasoning_parser, worker_init, request_queue, conn):
    """Worker process entry point: load the model as the single-device server does, then serve requests."""
    if visible is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible   # before the first CUDA call: this GPU is cuda:0 here
    if threads is not None:   # as spawned; set again in case something imported torch with other settings first
        os.environ["OMP_NUM_THREADS"] = str(threads)
        import torch
        torch.set_num_threads(threads)
    state = {"parent_gone": False}

    def send(kind, request_id="", result=None, error=""):
        if state["parent_gone"]:
            return
        try:
            conn.send(WorkerResponse(request_id, kind, result, error))
        except (OSError, EOFError):   # the parent is gone
            state["parent_gone"] = True

    print(f"[Worker {rank}] Starting (CUDA_VISIBLE_DEVICES={visible}, device {config.device}, "
          f"{threads if threads is not None else 'OMP_NUM_THREADS=' + os.environ.get('OMP_NUM_THREADS', '?')} "
          f"CPU threads)...", flush=True)
    try:
        init = _resolve_init(worker_init)
        if init is not None:
            init(rank)
        from rwkvserve.api.model_manager import ModelManager
        loaded = ModelManager(cache_config=cache_config, reasoning_parser=reasoning_parser).load_model(config)
    except BaseException:   # noqa: B902 - reported to the parent, which fails the start
        traceback.print_exc()
        send("failed", error=traceback.format_exc())
        return
    send("ready", result={
        "pid": os.getpid(),
        "supports_images": bool(getattr(loaded.chat_service, "supports_images", False)),
        "completions": loaded.completion_service is not None,
        "pipeline": loaded.pipeline.describe() if loaded.pipeline is not None else None,
        "threads": _torch_threads(),
    })
    print(f"[Worker {rank}] Ready", flush=True)
    asyncio.run(_worker_serve(rank, loaded, request_queue, send, state))
    print(f"[Worker {rank}] Exited", flush=True)


def _next_request(request_queue):
    try:
        return request_queue.get(timeout=1.0)
    except queue_module.Empty:
        return None
    except (EOFError, OSError):   # the parent closed the queue
        return WorkerRequest("", "shutdown")


async def _worker_serve(rank, loaded, request_queue, send, state):
    loop = asyncio.get_running_loop()
    chat, completion = loaded.chat_service, loaded.completion_service
    if hasattr(chat, "start"):
        await chat.start()   # the engine's background loop: without it every request waits forever
    parent = mp.parent_process()
    tasks: Dict[str, asyncio.Task] = {}
    while True:
        req = await loop.run_in_executor(None, _next_request, request_queue)
        if req is None:
            if state["parent_gone"] or (parent is not None and not parent.is_alive()):
                print(f"[Worker {rank}] The parent process is gone, exiting", flush=True)
                break
            continue
        if req.method == "shutdown":
            print(f"[Worker {rank}] Received shutdown signal", flush=True)
            break
        if req.method == "abort":   # the client went away: the cancelled handler aborts its engine sequences
            task = tasks.get(req.request_id)
            if task is not None:
                task.cancel()
            continue
        if req.method == "stats":
            send("final", req.request_id, _worker_stats(loaded, tasks))
            continue
        # Requests are handled concurrently so the engine can batch them.
        task = loop.create_task(_handle(req, chat, completion, send))
        tasks[req.request_id] = task
        task.add_done_callback(lambda t, rid=req.request_id: tasks.pop(rid, None))
    for task in list(tasks.values()):
        task.cancel()
    await asyncio.gather(*tasks.values(), return_exceptions=True)
    engine = getattr(chat, "engine", None)
    if engine is not None:
        engine.stop_background_loop()


async def _handle(req: WorkerRequest, chat, completion, send):
    rid = req.request_id
    stream = None
    try:
        if req.method == "chat":
            result = await chat.create_chat_completion(req.payload)
        elif req.method == "completion" and completion is not None:
            result = await completion.create_completion(req.payload)
        else:
            send("error", rid, error=f"Unsupported method: {req.method}")
            return
        if hasattr(result, "__aiter__"):
            stream = result
            async for chunk in stream:
                send("chunk", rid, chunk)
            send("end", rid)
        else:
            send("final", rid, result.model_dump() if hasattr(result, "model_dump") else result)
    except asyncio.CancelledError:
        raise
    except Exception as error:   # noqa: B902 - the request fails, the worker keeps serving
        traceback.print_exc()
        send("error", rid, error=str(error))
    finally:
        if stream is not None and hasattr(stream, "aclose"):
            await stream.aclose()   # a cancelled stream: its cleanup aborts the engine sequences


def _torch_threads() -> int:
    import torch
    return torch.get_num_threads()


def _worker_stats(loaded, tasks) -> Dict[str, Any]:
    out: Dict[str, Any] = {"pid": os.getpid(), "tasks": len(tasks), "threads": _torch_threads()}
    engine = getattr(loaded.chat_service, "engine", None)
    if engine is not None:
        core = engine.scheduler_core
        out.update(engine_sequences=len(engine._seqs), free_slots=len(core.free_slots),
                   max_batch_size=core.max_batch_size)
    if loaded.state_cache is not None:
        out["state_cache"] = loaded.state_cache.get_stats()
    runner = getattr(loaded.chat_service, "runner", None)
    if runner is not None and getattr(runner, "_batcher", None) is not None:
        out["prefill_batcher"] = dict(runner._batcher.stats)
    if hasattr(loaded.chat_service, "reread_followup"):   # a vision reader's re-read settings (requests may override)
        out["reader_reread"] = {"reread": loaded.chat_service.reread,
                                "reread_followup": loaded.chat_service.reread_followup}
        out["reader_max_images"] = runner.max_images if runner is not None else None
    if loaded.pipeline is not None:
        out["pipeline"] = loaded.pipeline.describe()
    out["gpu_memory"] = gpu_memory()
    return out


def gpu_memory() -> List[Dict[str, Any]]:
    """Allocated and peak CUDA memory of this process per visible GPU (MiB)."""
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return []
    return [{"device": f"cuda:{i}", "allocated_mib": round(torch.cuda.memory_allocated(i) / 2 ** 20, 1),
             "peak_mib": round(torch.cuda.max_memory_allocated(i) / 2 ** 20, 1)}
            for i in range(torch.cuda.device_count())]


# ---------------------------------------------------------------------------------------------- engine
class DataParallelEngine:
    """
    Data-parallel inference engine: one worker process per GPU (see the module docstring), least-outstanding-requests
    routing with conversation affinity.
    """

    # A worker whose pipe is closed is gone, but its exit code may not be there yet: on Linux a process that holds a
    # CUDA context can be reaped only when the context is released, after its pipes are closed (30 to 80 ms on an L4,
    # measured 2026-12-23; its sentinel is ready at once). The code is asked for every ``exit_code_poll`` seconds, by
    # the event loop; what the worker was doing fails when the code is there, or after ``exit_code_wait`` without it.
    exit_code_wait = 5.0
    exit_code_poll = 0.01

    def __init__(
        self,
        model_path: str,
        model_name: str,
        gpu_ids: List[int],
        dtype: Optional[str] = None,
        max_batch_size: int = 1,
        prefill_chunk_size: int = 512,
        cache_config: Optional[Dict[str, Any]] = None,
        engine_options: Optional[Dict[str, Any]] = None,
        *,
        device: str = "cuda",
        enable_lora: bool = False,
        lora_modules: Optional[List[Any]] = None,
        reasoning_parser: Any = None,
        worker_init: Union[None, str, Callable[[int], Any]] = None,
        startup_timeout: float = 600.0,
        affinity: bool = True,
        affinity_slack: Optional[int] = None,
        pp_size: int = 1,
        pp_layers: Optional[List[int]] = None,
        worker_threads: Optional[int] = None,
        tool_format: str = "tags",
        tool_guard: bool = True,
        reader_reread: bool = True,
        reader_reread_followup: Union[str, int] = "auto",
        reader_max_images: int = 64,
        reader_ask_again: int = 256,
    ):
        """engine_options: extra RWKVEngine arguments (e.g. cuda_graph, cuda_graph_sizes). device: "cuda" (one GPU
        per worker) or "cpu" (tests). worker_init: see the module docstring. affinity_slack: in-flight requests a
        conversation's worker may have above the least loaded one before the conversation moves (default
        max_batch_size // 4, at least 1). pp_size: pipeline stages per worker (gpu_ids taken pp_size at a time);
        pp_layers: layers per stage. worker_threads: intra-op CPU threads per worker (default: see the module
        docstring). tool_format: how function calls are written in the prompt. tool_guard: a call of an offered
        function can only be one that can be run. reader_reread / reader_reread_followup / reader_max_images / reader_ask_again: a vision reader's
        re-read settings, image limit and how much of a question is said again with images that come after it. The workers
        have all six as ModelConfig's fields of the same names and defaults."""
        from rwkvserve.api.model_manager import ModelConfig

        if not gpu_ids:
            raise ValueError("Data parallelism needs at least one GPU id")
        if device not in ("cuda", "cpu"):
            raise ValueError(f"Data-parallel workers run on 'cuda' or 'cpu', not {device!r}")
        pp_size = max(1, int(pp_size or 1))
        if len(gpu_ids) % pp_size:
            raise ValueError(f"{len(gpu_ids)} GPU ids cannot be split into groups of {pp_size} pipeline stages")
        self.model_path = model_path
        self.model_name = model_name
        self.gpu_ids = list(gpu_ids)
        self.pp_size = pp_size
        self.groups = [self.gpu_ids[i:i + pp_size] for i in range(0, len(self.gpu_ids), pp_size)]
        self.num_workers = len(self.groups)
        self.worker_threads = resolve_worker_threads(self.num_workers, worker_threads)   # None: OMP_NUM_THREADS
        self.device = device
        self.dtype = dtype
        self.max_batch_size = max_batch_size
        self.prefill_chunk_size = prefill_chunk_size
        self.cache_config = dict(cache_config) if cache_config is not None else {
            "max_cache_memory_gb": 4.0,
            "cache_level": "prefix",
            "cache_first_message": True,
        }
        options = dict(engine_options or {})
        self.engine_options = dict(options)
        # A worker's devices: cuda:0 (it sees its own GPU only), or its group's GPUs as cuda:0..P-1
        pp_devices = None
        if pp_size > 1:
            pp_devices = [f"cuda:{k}" for k in range(pp_size)] if device == "cuda" else ["cpu"] * pp_size
        self.worker_config = ModelConfig(
            name=model_name, path=model_path, device=device, dtype=dtype, max_batch_size=max_batch_size,
            prefill_chunk_size=prefill_chunk_size, enable_lora=enable_lora, lora_modules=lora_modules,
            cuda_graph=bool(options.pop("cuda_graph", False)), cuda_graph_sizes=options.pop("cuda_graph_sizes", None),
            engine_kwargs=options, pp_size=pp_size, pp_devices=pp_devices,
            pp_layers=list(pp_layers) if pp_layers else None, tool_format=tool_format,
            tool_guard=tool_guard, reader_reread=reader_reread, reader_reread_followup=reader_reread_followup,
            reader_max_images=reader_max_images, reader_ask_again=reader_ask_again,
        )
        self.reasoning_parser = reasoning_parser
        self.worker_init = worker_init if worker_init is not None else os.environ.get(WORKER_INIT_ENV) or None
        self.startup_timeout = startup_timeout
        self.affinity = affinity
        self.affinity_slack = max(1, max_batch_size // 4) if affinity_slack is None else affinity_slack
        self.affinity_capacity = 65536

        self.workers: List[mp.Process] = []
        self.request_queues: List[Any] = []
        self.worker_info: List[Optional[Dict[str, Any]]] = [None] * self.num_workers
        self.last_error = ""

        self._state = "new"   # new -> starting -> running -> closing -> closed
        self._start_task: Optional[asyncio.Task] = None
        self._closed: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._conns: List[Any] = []
        self._reader: Optional[threading.Thread] = None
        self._stop_reading = False
        self._ready: List[asyncio.Future] = []
        self._alive = [False] * self.num_workers
        self._exitcodes: List[Optional[int]] = [None] * self.num_workers
        self._load = [0] * self.num_workers
        self._served = [0] * self.num_workers
        self._last_seen = [0.0] * self.num_workers
        self._inflight: Dict[str, _InFlight] = {}
        self._affinity: "collections.OrderedDict[bytes, int]" = collections.OrderedDict()
        self._next_worker = 0

        print(f"\n{'='*60}")
        print(f"  Data-Parallel Engine Init")
        print(f"{'='*60}")
        print(f"Model: {model_name}")
        print(f"GPUs: {self.gpu_ids} ({self.num_workers} workers, device {device})"
              + (f", {pp_size} pipeline stages per worker: {self.groups}" if pp_size > 1 else ""))
        print(f"CPU threads per worker: "
              + (str(self.worker_threads) if self.worker_threads is not None
                 else f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')} (inherited)"))
        print(f"State Cache: {self.cache_config.get('cache_level', 'prefix')}")
        print(f"Routing: least outstanding requests"
              + (f", conversation affinity (slack {self.affinity_slack})" if affinity else ""))
        print(f"{'='*60}\n")

    @classmethod
    def from_config(cls, config, *, cache_config=None, reasoning_parser=None, device="cuda", **kwargs):
        """Engine for a ModelConfig with gpu_ids (what ModelManager loads for ``serve --gpus``)."""
        return cls(
            model_path=config.path, model_name=config.name, gpu_ids=config.gpu_ids, dtype=config.dtype,
            max_batch_size=config.max_batch_size, prefill_chunk_size=config.prefill_chunk_size,
            cache_config=cache_config, engine_options=config.engine_options, device=device,
            enable_lora=config.enable_lora, lora_modules=config.lora_modules, reasoning_parser=reasoning_parser,
            pp_size=config.stages, pp_layers=config.pp_layers,
            worker_threads=getattr(config, "dp_worker_threads", None), tool_format=config.tool_format,
            tool_guard=config.tool_guard, reader_reread=config.reader_reread, reader_reread_followup=config.reader_reread_followup,
            reader_max_images=config.reader_max_images, reader_ask_again=config.reader_ask_again, **kwargs,
        )

    def _gpus(self, rank: int) -> str:
        """The GPU(s) of worker ``rank`` for messages: "GPU 3" or "GPUs [2, 3]"."""
        group = self.groups[rank]
        return f"GPU {group[0]}" if len(group) == 1 else f"GPUs {group}"

    @property
    def is_running(self) -> bool:
        return self._state == "running"

    # ------------------------------------------------------------------------------------------ lifecycle
    async def start(self) -> bool:
        """Start the workers and wait until every one has loaded the model. True if all did; on failure the others
        are stopped and ``last_error`` says why. Idempotent (concurrent callers share one start)."""
        if self._start_task is None:
            self._start_task = asyncio.get_running_loop().create_task(self._start())
        return await asyncio.shield(self._start_task) and self._state == "running"

    async def _start(self) -> bool:
        self._state = "starting"
        self._loop = asyncio.get_running_loop()
        self._closed = asyncio.Event()
        try:
            visible = [visible_devices(group) if self.device == "cuda" else None for group in self.groups]
        except ValueError as error:
            self.last_error = str(error)
            self._state = "closed"
            self._closed.set()
            print(f"Data-parallel engine: {error}")
            return False

        print("Starting worker processes...")
        ctx = mp.get_context("spawn")
        errors = []
        try:
            for rank in range(self.num_workers):
                request_queue = ctx.Queue()
                reader, writer = ctx.Pipe(duplex=False)
                p = ctx.Process(
                    target=_worker_main,
                    args=(rank, visible[rank], self.worker_threads, self.worker_config, self.cache_config,
                          self.reasoning_parser, self.worker_init, request_queue, writer),
                    name=f"rwkvserve-dp-worker-{rank}",
                    daemon=True,   # never outlive the server (and never keep its exit waiting)
                )
                self._ready.append(self._loop.create_future())
                self.request_queues.append(request_queue)
                try:
                    with _spawn_env(visible[rank], self.worker_threads):
                        p.start()
                finally:
                    writer.close()   # the worker holds the only write end: its exit closes the pipe
                self.workers.append(p)
                self._conns.append(reader)
                self._alive[rank] = True
                print(f"  Worker {rank}: {self._gpus(rank)} (PID: {p.pid})")
        except Exception as error:   # noqa: B902 - e.g. an argument that cannot be sent to a spawned process
            traceback.print_exc()
            errors.append(f"starting worker {len(self.workers)} failed: {type(error).__name__}: {error}")
            del self._ready[len(self.workers):]
        self._reader = threading.Thread(target=self._read_responses, name="rwkvserve-dp-responses", daemon=True)
        self._reader.start()

        if not errors:
            print("\nWaiting for workers to load models...")
            t0 = time.time()
            _, pending = await asyncio.wait(self._ready, timeout=self.startup_timeout,
                                            return_when=asyncio.FIRST_EXCEPTION)
            failed = any(f.done() and f.exception() is not None for f in self._ready)
            for rank, future in enumerate(self._ready):
                if future in pending:
                    if not failed:
                        errors.append(f"worker {rank} ({self._gpus(rank)}) not ready after "
                                      f"{self.startup_timeout:g}s")
                elif future.exception() is not None:
                    errors.append(str(future.exception()))
                elif not self._alive[rank]:
                    errors.append(f"worker {rank} ({self._gpus(rank)}) exited after loading the model "
                                  f"(exit code {await self._exit_code_soon(rank)})")
                else:
                    self.worker_info[rank] = future.result()
                    print(f"  Worker {rank} ready ({time.time() - t0:.1f}s)")
        if not errors:
            self._state = "running"
            print(f"\nAll {self.num_workers} workers ready")
            return True
        self.last_error = "; ".join(errors)
        print(f"\nSome workers failed to start: {self.last_error}")
        await self.shutdown()
        return False

    async def shutdown(self, timeout: float = 30.0):
        """Stop every worker: in-flight requests fail with an error, the workers exit (terminated after ``timeout``
        seconds), the queues and pipes are closed. Idempotent."""
        if self._state == "new":
            self._state = "closed"
            return
        if self._state in ("closing", "closed"):
            if self._closed is not None:
                await self._closed.wait()
            return
        self._state = "closing"
        self.last_error = self.last_error or "the engine was shut down"
        print("\nShutting down data-parallel engine...")
        for rank, request_queue in enumerate(self.request_queues):
            if self._alive[rank]:
                try:
                    request_queue.put(WorkerRequest("", "shutdown"))
                except (ValueError, OSError):
                    pass
        for rid in list(self._inflight):
            self._fail(rid, "The data-parallel engine is shutting down")
        for rank in range(len(self._ready)):
            self._fail_ready(rank, "The data-parallel engine is shutting down")
        # The response thread keeps reading the pipes meanwhile (a worker blocked on a full pipe could not exit).
        await asyncio.get_running_loop().run_in_executor(None, self._join_workers, timeout)
        self._stop_reading = True
        if self._reader is not None:
            await asyncio.get_running_loop().run_in_executor(None, self._reader.join, 5.0)
        for request_queue in self.request_queues:
            request_queue.cancel_join_thread()   # a dead worker leaves unread requests: do not wait to flush them
            request_queue.close()
        self._state = "closed"
        self._closed.set()
        print("Data-parallel engine shut down")

    def _join_workers(self, timeout: float):
        deadline = time.time() + timeout
        for p in self.workers:
            p.join(max(0.0, deadline - time.time()))
        for p in self.workers:
            if p.is_alive():
                print(f"Worker PID {p.pid} did not exit, terminating")
                p.terminate()
                p.join(5)
            if p.is_alive():
                p.kill()
                p.join(5)

    # ------------------------------------------------------------------------------------------ responses
    def _post(self, fn, *args) -> bool:
        try:
            self._loop.call_soon_threadsafe(fn, *args)
            return True
        except RuntimeError:   # the event loop is closed
            return False

    def _read_responses(self):
        """Response thread: every message of every worker, in order, to the event loop; a closed pipe is an exit.
        It waits for messages and for nothing else: a worker that is gone must not keep the others' answers waiting."""
        conns = {conn: rank for rank, conn in enumerate(self._conns)}
        while conns and not self._stop_reading:
            for conn in mp_connection.wait(list(conns), timeout=0.2):
                rank = conns[conn]
                try:
                    message = conn.recv()
                except (EOFError, OSError):
                    del conns[conn]
                    conn.close()
                    if not self._post(self._worker_exited, rank):
                        return
                    continue
                if not self._post(self._dispatch, rank, message):
                    return
        for conn in conns:
            conn.close()

    def _dispatch(self, rank: int, message: WorkerResponse):
        self._last_seen[rank] = time.time()
        if message.kind == "ready":
            if not self._ready[rank].done():
                self._ready[rank].set_result(message.result)
            return
        if message.kind == "failed":
            self._fail_ready(rank, f"worker {rank} ({self._gpus(rank)}) failed to load the model:\n"
                                   f"{message.error}")
            return
        item = self._inflight.get(message.request_id)
        if item is None:   # aborted or already failed
            return
        if message.kind != "chunk":
            self._release(message.request_id)
        item.queue.put_nowait((message.kind, message.error if message.kind == "error" else message.result))

    def _worker_exited(self, rank: int):
        """The pipe of a worker is closed: it is gone, and gets no request from now on. What it was doing fails when
        its exit code is there (``_worker_gone``; see ``exit_code_wait``)."""
        if not self._alive[rank]:
            return
        self._alive[rank] = False
        self._look_for_exit_code(rank, time.monotonic() + self.exit_code_wait)

    def _look_for_exit_code(self, rank: int, deadline: float):
        code = self._exit_code(rank)
        if code is None and time.monotonic() < deadline and self._state in ("starting", "running"):
            self._loop.call_later(self.exit_code_poll, self._look_for_exit_code, rank, deadline)
        else:
            self._worker_gone(rank, code)

    def _exit_code(self, rank: int) -> Optional[int]:
        """The exit code of a worker that is gone; None as long as its process cannot be reaped."""
        if self._exitcodes[rank] is None and rank < len(self.workers) and not self._alive[rank]:
            self._exitcodes[rank] = self.workers[rank].exitcode
        return self._exitcodes[rank]

    async def _exit_code_soon(self, rank: int) -> Optional[int]:
        deadline = time.monotonic() + self.exit_code_wait
        while self._exit_code(rank) is None and time.monotonic() < deadline:
            await asyncio.sleep(self.exit_code_poll)
        return self._exit_code(rank)

    def _worker_gone(self, rank: int, code: Optional[int]):
        p = self.workers[rank]
        reason = (f"Data-parallel worker {rank} ({self._gpus(rank)}, PID {p.pid}) exited"
                  + (f" with code {code}" if code is not None else ""))
        self._fail_ready(rank, reason + " while loading the model")
        if self._state != "running":   # a failed start is reported by start(), a shutdown expects it
            return
        alive = sum(self._alive)
        print(f"ERROR: {reason}; its requests failed; {alive} of {self.num_workers} workers left")
        for rid in [rid for rid, item in self._inflight.items() if item.worker == rank]:
            self._fail(rid, reason + " before answering")

    def _fail_ready(self, rank: int, message: str):
        future = self._ready[rank]
        if not future.done():
            future.set_exception(WorkerError(message))
            future.exception()   # retrieved: start() reports it (no "never retrieved" log when it did not wait)

    def _release(self, rid: str) -> Optional[_InFlight]:
        item = self._inflight.pop(rid, None)
        if item is not None:
            self._load[item.worker] -= item.weight
        return item

    def _fail(self, rid: str, message: str):
        item = self._release(rid)
        if item is not None:
            item.queue.put_nowait(("error", message))

    def _abort(self, rid: str):
        """The caller went away: free its place, stop it in the worker."""
        item = self._release(rid)
        if item is None or not self._alive[item.worker] or self._state != "running":
            return
        try:
            self.request_queues[item.worker].put(WorkerRequest(rid, "abort"))
        except (ValueError, OSError):
            pass

    # ------------------------------------------------------------------------------------------ routing
    def _select_worker(self, keys: Optional[List[bytes]] = None) -> int:
        """Least outstanding requests, ties round-robin; a conversation's worker while within affinity_slack."""
        alive = [w for w in range(self.num_workers) if self._alive[w]]
        if not alive:
            raise WorkerError("No data-parallel worker is alive")
        least = min(self._load[w] for w in alive)
        if self.affinity and keys:
            for key in reversed(keys):   # the longest earlier request this one continues or repeats
                w = self._affinity.get(key)
                if w is None:
                    continue
                if self._alive[w] and self._load[w] <= least + self.affinity_slack:
                    return w
                break
        for i in range(self.num_workers):
            w = (self._next_worker + i) % self.num_workers
            if self._alive[w] and self._load[w] == least:
                self._next_worker = (w + 1) % self.num_workers
                return w
        return alive[0]   # unreachable

    def _remember(self, key: bytes, worker: int):
        self._affinity[key] = worker
        self._affinity.move_to_end(key)
        while len(self._affinity) > self.affinity_capacity:
            self._affinity.popitem(last=False)

    def _submit(self, method: str, request) -> (str, _InFlight):
        if self._state != "running":
            raise WorkerError(f"The data-parallel engine is not running ({self._state})")
        keys = conversation_keys(request.messages) if self.affinity and method == "chat" else None
        worker = self._select_worker(keys)
        if keys:
            self._remember(keys[-1], worker)
        rid = uuid.uuid4().hex
        item = _InFlight(worker, max(1, int(getattr(request, "n", 1) or 1)), asyncio.Queue())
        self._inflight[rid] = item
        self._load[worker] += item.weight
        self._served[worker] += 1
        try:
            self.request_queues[worker].put(WorkerRequest(rid, method, request))
        except (ValueError, OSError) as error:
            self._release(rid)
            raise WorkerError(f"Data-parallel worker {worker} is not accepting requests: {error}") from error
        return rid, item

    async def _call(self, method: str, request) -> Dict[str, Any]:
        rid, item = self._submit(method, request)
        try:
            kind, payload = await item.queue.get()
        except BaseException:   # cancelled: the client went away
            self._abort(rid)
            raise
        if kind == "error":
            raise WorkerError(payload)
        if kind != "final":
            self._abort(rid)
            raise WorkerError(f"Unexpected '{kind}' event for a non-streaming request")
        return payload

    async def _stream(self, method: str, request) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        rid, item = self._submit(method, request)
        finished = False
        try:
            while True:
                kind, payload = await item.queue.get()
                if kind == "chunk":
                    yield payload
                    continue
                finished = True
                if kind == "error":
                    raise WorkerError(payload)
                if kind == "final":   # the service answered without streaming (an error response)
                    yield payload
                return
        finally:
            if not finished:
                self._abort(rid)

    # ------------------------------------------------------------------------------------------ requests
    @staticmethod
    def _request(cls_name: str, request, kwargs, stream: bool):
        from rwkvserve.api import protocol
        if request is None:
            request = getattr(protocol, cls_name)(**kwargs)
        elif kwargs:
            raise TypeError("Pass a request object or keyword fields, not both")
        if request.stream != stream:
            request = request.model_copy(update={"stream": stream})
        return request

    async def generate(self, request=None, **kwargs) -> Dict[str, Any]:
        """Non-streaming chat completion: the worker's response as a dict (a ChatCompletionResponse, or an
        ErrorResponse with "object": "error" for a request the service rejects). request: a ChatCompletionRequest
        (sent as is) or its fields as keywords. Raises WorkerError when the request fails in the worker."""
        return await self._call("chat", self._request("ChatCompletionRequest", request, kwargs, False))

    async def generate_stream(self, request=None, **kwargs) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        """Streaming chat completion: the server-sent-event strings of the worker's chat service; a request the
        service rejects yields one dict instead (its ErrorResponse). Raises WorkerError when the request fails."""
        async for item in self._stream("chat", self._request("ChatCompletionRequest", request, kwargs, True)):
            yield item

    async def complete(self, request=None, **kwargs) -> Dict[str, Any]:
        """Non-streaming text completion (see generate)."""
        return await self._call("completion", self._request("CompletionRequest", request, kwargs, False))

    async def complete_stream(self, request=None, **kwargs) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        """Streaming text completion (see generate_stream)."""
        async for item in self._stream("completion", self._request("CompletionRequest", request, kwargs, True)):
            yield item

    async def worker_stats(self, timeout: float = 10.0) -> List[Optional[Dict[str, Any]]]:
        """Per worker (None if dead): handler tasks, engine sequences and free slots, State Cache and image-prefill
        statistics, a vision reader's re-read settings, as the worker sees them."""
        async def one(rank):
            if not self._alive[rank] or self._state != "running":
                return None
            rid = uuid.uuid4().hex
            item = _InFlight(rank, 0, asyncio.Queue())
            self._inflight[rid] = item
            self.request_queues[rank].put(WorkerRequest(rid, "stats"))
            try:
                kind, payload = await asyncio.wait_for(item.queue.get(), timeout)
            except asyncio.TimeoutError:
                self._release(rid)
                return None
            return payload if kind == "final" else None
        return list(await asyncio.gather(*[one(rank) for rank in range(self.num_workers)]))

    def get_stats(self) -> Dict[str, Any]:
        """Engine statistics (routing view of the parent process)."""
        now = time.time()
        workers = []
        for rank, group in enumerate(self.groups):
            p = self.workers[rank] if rank < len(self.workers) else None
            workers.append({
                "rank": rank,
                "gpu": group[0] if len(group) == 1 else group,
                "gpus": list(group),
                "pid": p.pid if p is not None else None,
                "alive": self._alive[rank],
                "exitcode": self._exit_code(rank),
                "in_flight": self._load[rank],
                "requests": self._served[rank],
                "seconds_since_last_message": round(now - self._last_seen[rank], 3) if self._last_seen[rank] else None,
            })
        return {
            "state": self._state,
            "num_workers": self.num_workers,
            "alive_workers": sum(self._alive),
            "gpu_ids": self.gpu_ids,
            "pipeline_stages_per_worker": self.pp_size,
            "worker_threads": self.worker_threads,
            "device": self.device,
            "load_balance_strategy": "least_outstanding_requests"
                                     + ("+conversation_affinity" if self.affinity else ""),
            "affinity_slack": self.affinity_slack,
            "pending_requests": len(self._inflight),
            "workers": workers,
        }
