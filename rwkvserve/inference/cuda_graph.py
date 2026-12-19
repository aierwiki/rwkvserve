"""CUDA graphs of the compact decode step (SchedulerCore with ``cuda_graph=True``).

One decode step of B sequences is ~50 small kernels per layer; at small B the GPU waits on Python and the launch
queue (1.5B: ~15 ms per step at B=1 against ~2 ms of weight reads). A captured graph replays the whole step
(embedding, every block in place on the state pool, ln_out, head) with one launch.

What is captured, per batch size S of ``sizes``: the model reading the token ids in a static buffer ``ids[:S]`` and
updating the state pool views ``pool[:, :S]`` in place (the compact layout keeps the decode batch in slots
0..R-1), writing fp32 logits [S, V] into rows 0..S-1 of one static output buffer shared by all graphs (they never run
concurrently, and each step's logits are read before the next replay). Everything per step that changes lives in those
static buffers: the token ids are copied into ``ids`` before each replay, the states are the pool itself (slot moves
between steps are ordinary copies), and sampling runs eagerly on the logits afterwards. A running batch of R sequences
replays the smallest captured size S >= R: rows R..S-1 are padding (token 0) that read and write pool slots holding
no sequence; the scheduler guarantees that (``SchedulerCore._clear_pad_region``, with ``pad_slots(sizes)`` extra pool
slots so the guarantee never fails). Above the largest size the step runs eagerly.

Exactness. A replay of size S computes exactly what the eager step of S rows computes (same kernels, same shapes), so
with ``sizes="all"`` (one graph per batch size 1..max_batch_size, no padding) decoding is bit-identical to eager
decoding. The default ladder pads R up to S: the matmuls then run with S rows instead of R, and cuBLAS / hipBLASLt may
pick another kernel for the other shape, so the logits can differ in the last bits from the eager step of R rows
(A100: 216/241 requests of a mixed greedy workload identical). Cost of "all" (1.5B): capture time grows linearly with
the number of sizes (W7900D: about 0.1 s per size); memory does not (intermediates share one pool, the outputs share
one buffer).

Graphs are captured once, when the pool holds no sequence (the warm-up runs execute on the pool). They refer to the
pool, the static buffers and the model weights by address: replacing any of them (a new pool, reloaded or merged
weights) needs ``invalidate()`` and a new ``capture()``; a changed pool address is detected and falls back to eager.

Backends: ``CudaGraphBackend`` (torch.cuda.CUDAGraph, one shared memory pool, captured on a side stream; the WKV
kernels launch on the current stream so they are captured too) and ``EagerBackend`` (re-runs the step function into
the same output: the buffer and slot logic without CUDA, for tests).

Pipeline parallelism (``core.pipeline``): a captured graph cannot span devices, so each batch size has one graph per
stage, each captured on its own device (one backend, stream and memory pool per stage). Stage 0 reads ``ids`` and
writes its last hidden state and v_first into static buffers on its device; stage s > 0 reads static input buffers on
its device, which the replay fills from stage s - 1's outputs (two eager device-to-device copies per boundary); the last
stage writes the logits. The kernels and shapes are those of the eager pipeline step, so a replay equals it bit for
bit (and with it the single-device step, on GPUs of one model).
"""

import bisect
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

# vLLM-style size ladder: every size up to 8 is cheap to capture and covers the latency-bound range, then steps of 8 /
# 16 / 32 (padding at most 7 / 15 / 31 rows).
DEFAULT_SIZES = (1, 2, 3, 4, 5, 6, 7, 8) + tuple(range(16, 65, 8)) + tuple(range(80, 129, 16)) \
    + tuple(range(160, 257, 32))


ALL = "all"   # sizes: every batch size 1..max_batch_size (no padding: bit-identical to eager)


def graph_sizes(max_batch_size: int, sizes=None) -> List[int]:
    """Captured sizes for a pool of ``max_batch_size`` sequences: ``sizes`` (default ladder) up to max_batch_size,
    plus max_batch_size itself when the default ladder reaches it; ``"all"``: every size 1..max_batch_size."""
    if isinstance(sizes, str):
        if sizes.strip().lower() != ALL:
            raise ValueError(f"unknown CUDA graph sizes {sizes!r} (a list of sizes, or 'all')")
        return list(range(1, max_batch_size + 1))
    if sizes is None:
        out = [s for s in DEFAULT_SIZES if s < max_batch_size]
        if max_batch_size <= DEFAULT_SIZES[-1]:
            out.append(max_batch_size)
    else:
        out = [int(s) for s in sizes if 0 < int(s) <= max_batch_size]
    out = sorted(set(out))
    if not out:
        raise ValueError(f"no CUDA graph size in {sizes} fits max_batch_size={max_batch_size}")
    return out


def pad_slots(sizes: Sequence[int]) -> int:
    """Most padding rows any running batch needs (max over R <= max(sizes) of next_size(R) - R)."""
    sizes = sorted(sizes)
    return max(b - a - 1 for a, b in zip([0] + sizes[:-1], sizes))


def parse_sizes(text: Optional[str]):
    """"1,2,4,8" -> [1, 2, 4, 8]; "all" -> "all" (every size up to max_batch_size); None / "" -> None (default
    ladder)."""
    if not text:
        return None
    if str(text).strip().lower() == ALL:
        return ALL
    return [int(x) for x in str(text).split(",") if x.strip()]


class EagerBackend:
    """Stand-in for CUDA graphs: "replay" runs the captured function again into the captured output tensor."""

    def capture(self, fn: Callable[[], torch.Tensor]) -> Tuple[Callable[[], None], torch.Tensor]:
        out = fn()
        return (lambda: out.copy_(fn())), out


class CudaGraphBackend:
    """torch.cuda.CUDAGraph capture: warm-up runs and capture on a side stream, one memory pool shared by all graphs
    of the engine (they never run concurrently, and each output is read before the next replay)."""

    def __init__(self, device, warmup: int = 2):
        self.device = torch.device(device)
        self.warmup = warmup
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream(device=self.device)

    def capture(self, fn):
        with torch.cuda.device(self.device):
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):   # lazy initialisation (cuBLAS workspaces, ...) off the graph
                for _ in range(self.warmup):
                    fn()
            torch.cuda.current_stream().wait_stream(self.stream)
            graph = torch.cuda.CUDAGraph()
            # thread_local: another thread may use the GPU meanwhile (e.g. the vision reader's prefill thread)
            with torch.cuda.graph(graph, pool=self.pool, stream=self.stream, capture_error_mode="thread_local"):
                out = fn()
        return graph.replay, out


class DecodeGraphs:
    """Captured decode steps of one SchedulerCore (compact layout) for a set of batch sizes."""

    def __init__(self, core, sizes: Sequence[int], backend=None):
        self.core = core
        self.sizes = sorted(sizes)
        self.backend = backend if backend is not None else CudaGraphBackend(core.device)
        self.plan = getattr(core, "pipeline", None)
        self.stage_backends = None
        if self.plan is not None:   # one backend (stream, memory pool) per stage device
            self.stage_backends = [self.backend if backend is not None or s == 0 else CudaGraphBackend(d)
                                   for s, d in enumerate(self.plan.devices)]
        self._bounds = None          # per stage: (x_in, v_in, x_out, v_out) static boundary buffers (or None)
        dev = core.device
        n = self.sizes[-1]
        self.ids = torch.zeros(n, 1, dtype=torch.long, device=dev)        # static input of every graph
        pinned = dev.type == "cuda"
        self._host_ids = torch.zeros(n, 1, dtype=torch.long, pin_memory=pinned)
        self._host_np = self._host_ids.numpy()
        self._copied = torch.cuda.Event() if pinned else None             # host buffer free for the next step
        self.graphs: Dict[int, Tuple[Callable[[], None], torch.Tensor]] = {}
        self.out = None   # fp32 logits [max(sizes), V] written by every graph (allocated at capture)
        self._pool_ptrs = None
        self.replays = 0                                                   # steps served by a graph (stats)

    # ------------------------------------------------------------------ capture
    def _step_fn(self, size: int) -> Callable[[], torch.Tensor]:
        """The decode step of ``size`` rows as a function of the static buffers only (everything it touches is bound
        now: a real graph freezes the Python side at capture)."""
        core = self.core
        forward, head = core._model_forward_with_state, core.model.head
        ids = self.ids[:size]
        out = self.out[:size]
        pool = core.state_pool
        views = (pool["att_x_prev"][:, :size], pool["att_kv"][:, :size], pool["ffn_x_prev"][:, :size])

        def step():
            final_x, _ = forward(ids, *views, True)
            return out.copy_(head(final_x[:, -1, :]))   # the same fp32 values as .to(torch.float32)

        return step

    def capture(self) -> None:
        """Capture every size (largest first, so the shared memory pool is sized once). The pool must hold no
        sequence: the warm-up runs advance (garbage) states of slots 0..max(sizes)-1."""
        core = self.core
        if core.has_pending_work() or any(s is not None for s in core.slots):
            raise RuntimeError("CUDA graphs are captured while no sequence holds a slot")
        self.graphs.clear()
        self.ids.zero_()
        if self.out is None:
            head = core.model.head
            self.out = torch.zeros(self.sizes[-1], head.out_features, dtype=torch.float32, device=head.weight.device)
        with torch.no_grad():
            for size in reversed(self.sizes):
                if self.plan is None:
                    self.graphs[size] = self.backend.capture(self._step_fn(size))
                else:
                    self.graphs[size] = self._capture_stages(size)
        self._pool_ptrs = self._ptrs()

    # ------------------------------------------------------------------ pipeline parallelism
    def _boundary_buffers(self):
        """Per stage (x_in, v_in, x_out, v_out): [max(sizes), 1, C] in the model dtype on the stage's device (inputs
        for stages > 0, outputs for all but the last)."""
        if self._bounds is None:
            core, n, last = self.core, self.sizes[-1], self.plan.n_stages - 1
            make = lambda dev: torch.zeros(n, 1, core.n_embd, dtype=core.dtype, device=dev)   # noqa: E731
            self._bounds = [(make(d) if s else None, make(d) if s else None,
                             make(d) if s < last else None, make(d) if s < last else None)
                            for s, d in enumerate(self.plan.devices)]
        return self._bounds

    def _stage_fn(self, size: int, stage: int) -> Callable[[], torch.Tensor]:
        """Stage ``stage`` of the decode step of ``size`` rows, from / to the static buffers (as ``_step_fn``)."""
        from rwkvserve.models.rwkv7.pipeline import run_stage
        core = self.core
        model = core.model
        x_in, v_in, x_out, v_out = (None if t is None else t[:size] for t in self._boundary_buffers()[stage])
        views = core._pp_views(slice(0, size))
        ids = self.ids[:size]
        out = self.out[:size]

        def step():
            if stage == 0:
                x, v_first = run_stage(model, 0, model.emb(ids), None, *views)
            else:
                x, v_first = run_stage(model, stage, x_in, v_in, *views)
            if x_out is None:   # the last stage: as _step_fn
                return out.copy_(model.head(model.ln_out(x)[:, -1, :]))
            x_out.copy_(x)
            v_out.copy_(v_first)
            return x_out

        return step

    def _capture_stages(self, size: int) -> Tuple[Callable[[], None], torch.Tensor]:
        """One graph per stage; the replay runs them in order with the boundary copies between them."""
        replays = [backend.capture(self._stage_fn(size, s))[0] for s, backend in enumerate(self.stage_backends)]
        bounds = self._boundary_buffers()
        copies = [(bounds[s][0][:size], bounds[s - 1][2][:size], bounds[s][1][:size], bounds[s - 1][3][:size])
                  for s in range(1, len(replays))]
        first, rest = replays[0], list(zip(copies, replays[1:]))

        def replay():
            first()
            for (x_in, x_out, v_in, v_out), stage_replay in rest:
                x_in.copy_(x_out, non_blocking=True)   # device to device, ordered with both devices' streams
                v_in.copy_(v_out, non_blocking=True)
                stage_replay()

        return replay, self.out[:size]

    def invalidate(self) -> None:
        """Drop the graphs (call capture() again while idle to use them)."""
        self.graphs.clear()
        self._pool_ptrs = None

    def _ptrs(self):
        return tuple(t.data_ptr() for pool in self.core.pools for t in pool.values())

    # ------------------------------------------------------------------ replay
    def size_for(self, batch: int) -> Optional[int]:
        """The graph size a running batch of ``batch`` sequences replays (None: eager)."""
        if not self.graphs or batch > self.sizes[-1] or batch < 1:
            return None
        if self._pool_ptrs != self._ptrs():   # the pool was reallocated: the graphs point at freed memory
            self.invalidate()
            return None
        return self.sizes[bisect.bisect_left(self.sizes, batch)]

    def run(self, tokens: List[int], size: int) -> torch.Tensor:
        """Replay the graph of ``size`` with ``tokens`` (len R <= size; rows R.. get token 0) and return its fp32
        logits [R, V] (a view of the graph's output: read it before the next replay)."""
        replay, out = self.graphs[size]
        R = len(tokens)
        if self._copied is not None:
            self._copied.synchronize()   # the previous step's copy has read the host buffer
        host = self._host_np
        host[:R, 0] = tokens
        host[R:size, 0] = 0
        self.ids[:size].copy_(self._host_ids[:size], non_blocking=True)
        if self._copied is not None:
            self._copied.record(torch.cuda.current_stream(self.ids.device))   # the stream of that copy
        replay()
        self.replays += 1
        return out[:R]
