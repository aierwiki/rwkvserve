"""
Unified Scheduler Core - shared by RWKVEngine and BatchGenerator

Provides low-level Continuous Batching scheduling logic including slot management,
State Pool management, Prefill/Decode scheduling, Chunked Prefill, and optional
State Cache integration. Supports both synchronous and asynchronous execution modes.
"""

import torch
import collections
import os
import time
from typing import List, Tuple, Optional, Dict, Any, TYPE_CHECKING, Union, Iterator
from dataclasses import dataclass, field
from enum import Enum, auto

DEBUG_MEMORY = os.environ.get("RWKV_DEBUG_MEMORY", "0") == "1"

def log_memory(tag: str):
    """Log GPU memory usage when DEBUG_MEMORY is enabled."""
    if DEBUG_MEMORY and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_alloc = torch.cuda.max_memory_allocated() / 1024**3
        print(f"[MEM] {tag}: alloc={allocated:.2f}GB, reserved={reserved:.2f}GB, max={max_alloc:.2f}GB")

if TYPE_CHECKING:
    from rwkvserve.inference.state_cache import StateCache

class SeqStatus(Enum):
    """Sequence status"""
    WAITING = auto()
    PREFILLING = auto()
    RUNNING = auto()
    FINISHED = auto()


@dataclass(eq=False)
class SequenceState:
    """
    Unified sequence state (compared by identity).

    Supports both RWKVEngine (async serving) and BatchGenerator (offline batch).
    """
    seq_id: Union[int, str]
    prompt_tokens: List[int]
    status: SeqStatus = SeqStatus.WAITING

    prefill_offset: int = 0
    generated_tokens: List[int] = field(default_factory=list)
    last_token_id: Optional[int] = None

    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    logit_bias: Optional[dict] = None
    stop: List[str] = field(default_factory=list)
    eos_token_id: Optional[int] = None

    generated_text: str = ""

    slot_id: int = -1

    original_tokens: Optional[List[int]] = None
    cached_prefix_len: int = 0
    cached_state: Optional[Any] = None
    cached_output: Optional[torch.Tensor] = None
    # State-cache key of the whole prompt when it is not the token list itself (vision readers: the
    # image segments are keyed by content hash, and the state arrives prefilled in cached_state).
    cache_key: Optional[List[Any]] = None
    stop_token_ids: List[int] = field(default_factory=list)
    sent_chars: int = 0  # visible text already pushed to the output queue

    output_queue: Optional[Any] = None

    stop_checker: Optional[Any] = None  # IncrementalStopChecker (lazy)

    enforcer: Optional[Any] = None
    enforcer_finished: bool = False

    repetition: Optional[Any] = None  # RepetitionDetectionParams: ends a reply that goes round in circles

    @property
    def repeats(self) -> bool:
        """Whether the reply ends in a repetition that ``repetition`` looks for."""
        return self.repetition is not None and self.repetition.found(self.generated_tokens)

    @property
    def is_finished(self) -> bool:
        """Check whether the sequence has finished generation."""
        if self.enforcer is not None and self.enforcer_finished:
            return True
        if self.eos_token_id is not None and self.last_token_id == self.eos_token_id:
            return True
        if self.last_token_id is not None and self.last_token_id in self.stop_token_ids:
            return True
        if len(self.generated_tokens) >= self.max_new_tokens:
            return True
        return self.repeats


def build_kernels(model, device, dtype, head_size=64):
    """Build (or load) the CUDA kernels that the requests to ``model`` run, when its scheduler is made: on a machine that has not
    compiled them yet the first request waited for the compiler, a minute or two, longer than many clients wait. Nothing on
    another device; a kernel that cannot be built has its fallback, as on first use."""
    if device.type != "cuda":
        return
    from rwkvserve.models.rwkv7 import fused_block, operators
    from rwkvserve.models.rwkv7.model import RWKV7Block
    operators.load_wkv_operator("cuda", for_inference=True, head_size=head_size)
    if dtype == torch.bfloat16 and any(isinstance(m, RWKV7Block) and fused_block.enabled(m) for m in model.modules()):
        fused_block.build(device)


class SchedulerCore:
    """
    Unified scheduler core.

    Responsibilities:
    - Slot allocation and release
    - GPU State Pool management
    - Prefill/Decode scheduling
    - Chunked Prefill
    - Optional State Cache integration

    Usage:
    - BatchGenerator: uses step_sync() for synchronous execution
    - RWKVEngine: uses step_async() for asynchronous execution

    State pool layout. compact_state=True (default): the sequences being decoded occupy slots
    0..R-1 in the order of ``running_seqs`` (running_seqs[i].slot_id == i), so a decode step runs
    the model on the views pool[:, :R] and the WKV kernel updates them in place: no per-step
    gather, copy, stack or scatter of the recurrent states. Prefilling sequences, and sequences
    whose whole prompt came from the State Cache and still owe their first token
    (``pending_seqs``), sit in slots >= R. Keeping the decode region dense costs one slot copy
    per event: a sequence joining the decode batch is moved (or swapped) to slot R, and when one
    finishes the last one moves into its slot. Sampling is batched (one device->host transfer per
    step). compact_state=False, or RWKVSERVE_LEGACY_DECODE=1: the previous scheme (slots never
    move; every step gathers the batch's states, the model returns new ones that are scattered
    back; one sample and host sync per sequence), kept for A/B comparison.

    cuda_graph=True (compact layout only): decode steps of up to max(cuda_graph_sizes) sequences
    replay CUDA graphs captured at construction (see ``rwkvserve.inference.cuda_graph``). A batch
    of R sequences replays the smallest captured size S >= R; rows R..S-1 run on slots that hold
    no sequence. For that the pool has ``pad_slots(sizes)`` extra slots (never more than
    max_batch_size sequences hold slots), new sequences take the highest free slot (prefilling and
    pending sequences collect at the top, away from the decode region), and the rare one still
    inside R..S-1 is moved up before the replay (one slot copy).

    Pipeline parallelism (``model.pipeline``, rwkvserve.models.rwkv7.pipeline): the pool is one pool per stage
    (``stage_pools[s]``: [layers of stage s, pool_slots, ...] on stage s's device; ``state_pool`` is None), with the
    same slot layout in every stage: a slot move copies the slot in each stage. A forward runs the stages in order on
    their views (``StageTensors``), x and v_first crossing each boundary; the logits come from the last device. State
    Cache entries load layer by layer onto their devices. Needs the compact layout.
    """

    def __init__(
        self,
        model,
        tokenizer,
        max_batch_size: int = 64,
        max_batch_tokens: int = 8192,
        prefill_chunk_size: int = 512,
        state_cache: Optional["StateCache"] = None,
        compact_state: Optional[bool] = None,
        cuda_graph: bool = False,
        cuda_graph_sizes: Optional[Union[List[int], str]] = None,
        graph_backend: Optional[Any] = None,
        fused_decode: Optional[bool] = None,
        fused_block: Optional[bool] = None,
    ):
        """cuda_graph: CUDA-graph decode (compact layout; captured here, which needs the model on its device).
        cuda_graph_sizes: captured batch sizes (default: 1..8, then steps of 8/16/32 up to max_batch_size; a
            batch pads to the next size, which is not bit-identical to eager decoding). "all": every size
            1..max_batch_size (no padding: bit-identical; capture time grows with max_batch_size).
        graph_backend: capture backend (tests: ``cuda_graph.EagerBackend`` runs the same buffer logic on CPU).
        fused_decode: fuse the element-wise ops of single-token steps (bit-identical; bf16 on CUDA/ROCm; see
            rwkvserve.models.rwkv7.fused_decode). None: on with cuda_graph (unless RWKVSERVE_FUSED_DECODE is set), else
            the model's setting (RWKVSERVE_FUSED_DECODE, default off); True / False: set it on this model's layers.
            Measured 12-18: with graphs 13-30% faster on an A100 (batch 1: 142 -> 182 tok/s), bit-identical on A100
            and W7900D; in eager decoding the compiled calls cost more CPU time than they save, hence graphs only.
        fused_block: every block as one C++ call with fused kernels, in prefill and decoding (bit-identical; bf16 on
            CUDA/ROCm; see rwkvserve.models.rwkv7.fused_block; takes the place of fused_decode). None: the model's setting
            (RWKVSERVE_FUSED_BLOCK, default off); True / False: set it on this model's blocks."""
        if fused_block is not None:
            from rwkvserve.models.rwkv7.model import RWKV7Block
            for m in model.modules():
                if isinstance(m, RWKV7Block):
                    m.fused_block = bool(fused_block)
        if fused_decode is None and cuda_graph and os.environ.get("RWKVSERVE_FUSED_DECODE") is None:
            fused_decode = True
        if fused_decode is not None:
            from rwkvserve.models.rwkv7.model import RWKV7ChannelMix, RWKV7TimeMix
            for m in model.modules():
                if isinstance(m, (RWKV7TimeMix, RWKV7ChannelMix)):
                    m.fused_decode = bool(fused_decode)
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device   # the embedding's (pipeline: the first device)
        self.dtype = next(model.parameters()).dtype
        self.pipeline = getattr(model, "pipeline", None)
        from rwkvserve.models.rwkv7.pipeline import head_device
        self.head_device = head_device(model)            # the logits' (pipeline: the last device)

        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.prefill_chunk_size = prefill_chunk_size

        if compact_state is None:
            compact_state = os.environ.get("RWKVSERVE_LEGACY_DECODE", "0") != "1"
        self.compact_state = bool(compact_state)
        if self.pipeline is not None and not self.compact_state:
            raise ValueError("Pipeline parallelism needs the compact state layout (compact_state=True; "
                             "unset RWKVSERVE_LEGACY_DECODE)")

        self.state_cache = state_cache
        if state_cache is not None:
            print(f"SchedulerCore: State Cache integration enabled")

        self.n_layer = model.config.n_layer
        self.n_embd = model.config.n_embd
        self.head_size = getattr(model.config, 'head_size_a', 64)
        dim_att = getattr(model.config, 'dim_att', self.n_embd)
        self.n_head = getattr(model.config, 'n_head', dim_att // self.head_size)

        self.graphs = None
        graph_sizes = None
        self.pool_slots = max_batch_size   # slots in the pool (>= max_batch_size: CUDA-graph padding room)
        if cuda_graph:
            if not self.compact_state:
                raise ValueError("cuda_graph needs the compact state layout (compact_state=True)")
            if graph_backend is None and self.device.type != "cuda":
                raise ValueError(f"cuda_graph needs a CUDA device (model is on {self.device})")
            if graph_backend is None and self.pipeline is not None \
                    and any(d.type != "cuda" for d in self.pipeline.devices):
                raise ValueError(f"cuda_graph needs CUDA devices (pipeline stages on {self.pipeline.devices})")
            from rwkvserve.inference.cuda_graph import graph_sizes as _sizes, pad_slots
            graph_sizes = _sizes(max_batch_size, cuda_graph_sizes)
            self.pool_slots = max_batch_size + pad_slots(graph_sizes)

        log_memory("Before State Pool init")
        self.stage_pools: Optional[List[Dict[str, torch.Tensor]]] = None
        if self.pipeline is not None:
            self.stage_pools = self._init_stage_pools()
            self.state_pool = None
        else:
            self.state_pool = self._init_state_pool()
        log_memory("After State Pool init")

        self.slots: List[Optional[SequenceState]] = [None] * self.pool_slots
        self.free_slots = collections.deque(range(self.pool_slots))

        self.waiting_queue: collections.deque = collections.deque()
        self.prefilling_seqs: List[SequenceState] = []
        self.running_seqs: List[SequenceState] = []   # the decode batch (compact: slot i = running_seqs[i])
        self.pending_seqs: List[SequenceState] = []   # full-cache hits owing their first token

        from rwkvserve.inference.core import TokenSampler
        self.sampler = TokenSampler

        # Ban out-of-vocabulary tokens during sampling
        if hasattr(tokenizer, 'idx2token') and tokenizer.idx2token:
            TokenSampler._max_valid_token_id = max(tokenizer.idx2token.keys())

        build_kernels(model, self.device, self.dtype, self.head_size)

        if cuda_graph:
            from rwkvserve.inference.cuda_graph import DecodeGraphs
            self.graphs = DecodeGraphs(self, graph_sizes, graph_backend)
            self.graphs.capture()

    def _init_state_pool(self) -> Dict[str, torch.Tensor]:
        """
        Initialize the State Pool.

        RWKV7 state structure (pool_slots = max_batch_size, plus CUDA-graph padding slots):
        - att_x_prev: [n_layer, pool_slots, n_embd]
        - att_kv: [n_layer, pool_slots, n_head, head_size, head_size]
        - ffn_x_prev: [n_layer, pool_slots, n_embd]
        """
        state_dtype = self.dtype
        kv_dtype = torch.float32  # KV state kept in FP32 for precision

        return {
            "att_x_prev": torch.zeros(
                (self.n_layer, self.pool_slots, self.n_embd),
                dtype=state_dtype, device=self.device
            ),
            "att_kv": torch.zeros(
                (self.n_layer, self.pool_slots, self.n_head, self.head_size, self.head_size),
                dtype=kv_dtype, device=self.device
            ),
            "ffn_x_prev": torch.zeros(
                (self.n_layer, self.pool_slots, self.n_embd),
                dtype=state_dtype, device=self.device
            ),
        }

    def _init_stage_pools(self) -> List[Dict[str, torch.Tensor]]:
        """Pipeline parallelism: the State Pool of each stage's layers on that stage's device."""
        pools = []
        for dev, a, b in self.pipeline.stages:
            n = b - a
            pools.append({
                "att_x_prev": torch.zeros((n, self.pool_slots, self.n_embd), dtype=self.dtype, device=dev),
                "att_kv": torch.zeros((n, self.pool_slots, self.n_head, self.head_size, self.head_size),
                                      dtype=torch.float32, device=dev),
                "ffn_x_prev": torch.zeros((n, self.pool_slots, self.n_embd), dtype=self.dtype, device=dev),
            })
        return pools

    @property
    def pools(self) -> List[Dict[str, torch.Tensor]]:
        """Every pool: [state_pool] on one device, the stage pools with pipeline parallelism."""
        return self.stage_pools if self.pipeline is not None else [self.state_pool]

    # =========================================================================
    # Public Interface
    # =========================================================================

    def reset(self) -> None:
        """Reset scheduler state while reusing the State Pool."""
        self.waiting_queue.clear()
        self.prefilling_seqs.clear()
        self.running_seqs.clear()
        self.pending_seqs.clear()

        self.slots = [None] * self.pool_slots
        self.free_slots = collections.deque(range(self.pool_slots))

    def add_sequences(self, sequences: List[SequenceState]) -> None:
        """Add multiple sequences to the waiting queue."""
        for seq in sequences:
            self.waiting_queue.append(seq)

    def add_sequence(self, seq: SequenceState) -> None:
        """Add a single sequence to the waiting queue."""
        self._init_stop_checker(seq)
        self.waiting_queue.append(seq)

    def _init_stop_checker(self, seq: SequenceState, always: bool = False) -> None:
        """Create the incremental stop checker when the tokenizer exposes bytes.

        always: also without stop strings (the engine streams its byte-safe text)."""
        if (seq.stop or always) and seq.stop_checker is None:
            tok = self.tokenizer
            if hasattr(tok, "idx2token") and tok.idx2token:
                from rwkvserve.inference.stop_checker import IncrementalStopChecker
                seq.stop_checker = IncrementalStopChecker(tok.idx2token, seq.stop)

    def _post_sample(self, seq: SequenceState, token_id: int) -> bool:
        """Feed the sampled token into the stop checker.

        Returns True when a stop string fired: generated_tokens/text are already
        truncated and the sequence must be finished.
        """
        if seq.stop_checker is None:
            return False
        hit, keep = seq.stop_checker.feed(token_id)
        if hit and keep is not None:
            seq.generated_tokens = seq.generated_tokens[:keep]
            seq.generated_text = seq.stop_checker.keep_text
        return hit

    def has_pending_work(self) -> bool:
        """Check whether there is pending work."""
        return bool(self.waiting_queue or self.prefilling_seqs or self.running_seqs or self.pending_seqs)

    def _n_holders(self) -> int:
        """Sequences holding a slot (at most max_batch_size)."""
        return len(self.running_seqs) + len(self.prefilling_seqs) + len(self.pending_seqs)

    def get_stats(self) -> Dict[str, int]:
        """Get current scheduler statistics."""
        return {
            "waiting": len(self.waiting_queue),
            "prefilling": len(self.prefilling_seqs),
            "running": len(self.running_seqs) + len(self.pending_seqs),
            "free_slots": self.max_batch_size - self._n_holders(),
        }

    # =========================================================================
    # Core Scheduling Logic
    # =========================================================================

    def _schedule(self) -> Tuple[List[SequenceState], List[Tuple[SequenceState, List[int]]]]:
        """
        Schedule one step of work.

        Returns:
            decode_batch: sequences to decode (pending_seqs, then running_seqs in slot order)
            prefill_batch: (sequence, chunk) pairs to prefill
        """
        current_budget = self.max_batch_tokens

        # 1. Assign slots from waiting queue (all free slots are >= len(running_seqs))
        holders = self._n_holders()
        while self.waiting_queue and holders < self.max_batch_size:
            seq = self.waiting_queue.popleft()
            slot_id = self._take_free_slot()
            holders += 1
            seq.slot_id = slot_id
            seq.status = SeqStatus.PREFILLING
            self.slots[slot_id] = seq
            self.prefilling_seqs.append(seq)

            self._init_slot_state(seq, slot_id)

            if seq.status == SeqStatus.RUNNING:
                # Whole prompt from the cache: the first token comes from the cached output in
                # the next decode step; the sequence joins the decode batch after that.
                self.prefilling_seqs.remove(seq)
                self.pending_seqs.append(seq)

        # 2. Schedule decode (higher priority, 1 token per sequence); every holder of a slot fits
        decode_batch: List[SequenceState] = self.pending_seqs + self.running_seqs

        # 3. Schedule prefill with remaining budget
        prefill_batch: List[Tuple[SequenceState, List[int]]] = []
        for seq in list(self.prefilling_seqs):
            if current_budget <= 0:
                break
            remaining = len(seq.prompt_tokens) - seq.prefill_offset
            chunk_len = min(remaining, self.prefill_chunk_size, current_budget)
            if chunk_len > 0:
                chunk = seq.prompt_tokens[seq.prefill_offset : seq.prefill_offset + chunk_len]
                prefill_batch.append((seq, chunk))
                current_budget -= chunk_len

        return decode_batch, prefill_batch

    def _take_free_slot(self) -> int:
        """Lowest free slot; with CUDA graphs the highest (non-running sequences stay clear of the padding rows)."""
        if self.graphs is None:
            return self.free_slots.popleft()
        slot = max(self.free_slots)
        self.free_slots.remove(slot)
        return slot

    def _init_slot_state(self, seq: SequenceState, slot_id: int) -> None:
        """
        Initialize slot state: load seq.cached_state when the caller already
        prefilled part of the prompt (vision readers), else query the State Cache,
        else reset to zero.
        """
        if seq.cached_state is None and self.state_cache is not None and seq.prompt_tokens:
            # One lookup per request, done here rather than in add_request so that
            # checkpoints of requests finished in the meantime are visible.
            prefix_len, state, output = self.state_cache.lookup(seq.prompt_tokens)
            if prefix_len > 0 and state is not None:
                seq.cached_state = state
                seq.cached_prefix_len = prefix_len
                seq.prefill_offset = prefix_len
                # Only a full hit samples from the cached hidden state; after a partial
                # hit the first token comes from the prefill of the rest (a stale output
                # here used to replace the second generated token).
                seq.cached_output = output if prefix_len >= len(seq.prompt_tokens) else None

        if seq.cached_state is not None:
            self._load_state_to_slot(slot_id, seq.cached_state)
            seq.cached_state = None

            if seq.prefill_offset >= len(seq.prompt_tokens) and seq.cached_output is not None:
                # Full prompt served from cache. The cached state already includes the
                # last prompt token and seq.cached_output holds the hidden state right
                # after it: the first generated token is sampled from it in the next
                # decode step instead of re-feeding prompt[-1] (D3). Both execution paths
                # (_execute_decode, RWKVEngine._run_decode_async) handle it. The status
                # change is picked up by _schedule(), which owns the queue bookkeeping.
                seq.status = SeqStatus.RUNNING
        else:
            self._reset_slot_state(slot_id)

    def _reset_slot_state(self, slot_id: int) -> None:
        """Reset slot state to zero."""
        for pools in self.pools:
            for pool in pools.values():
                pool[:, slot_id].zero_()

    def _load_state_to_slot(self, slot_id: int, state: List[Dict[str, torch.Tensor]]) -> None:
        """Load CPU state into a GPU slot."""
        if self.pipeline is not None:
            return self._pp_load_state_to_slot(slot_id, state)
        with torch.no_grad():
            for layer_idx, layer_state in enumerate(state):
                if 'att_x_prev' in layer_state:
                    self.state_pool["att_x_prev"][layer_idx, slot_id, :] = \
                        layer_state['att_x_prev'].to(self.device, dtype=self.dtype)
                if 'att_kv' in layer_state:
                    self.state_pool["att_kv"][layer_idx, slot_id, ...] = \
                        layer_state['att_kv'].to(self.device, dtype=torch.float32)
                if 'ffn_x_prev' in layer_state:
                    self.state_pool["ffn_x_prev"][layer_idx, slot_id, :] = \
                        layer_state['ffn_x_prev'].to(self.device, dtype=self.dtype)

    def _back_state_from_slot(self, slot_id: int) -> List[Dict[str, torch.Tensor]]:
        """Back up slot state to CPU (three transfers, then per-layer views of the copies).

        copy=True: on a CPU pool .cpu() would return the live pool tensor itself."""
        if self.pipeline is not None:
            return self._pp_back_state_from_slot(slot_id)
        with torch.no_grad():
            att_x = self.state_pool["att_x_prev"][:, slot_id].to("cpu", copy=True)
            att_kv = self.state_pool["att_kv"][:, slot_id].to("cpu", copy=True)
            ffn_x = self.state_pool["ffn_x_prev"][:, slot_id].to("cpu", copy=True)
        return [{'att_x_prev': att_x[i], 'att_kv': att_kv[i], 'ffn_x_prev': ffn_x[i]}
                for i in range(self.n_layer)]

    # -------------------------------------------------------------------------
    # Slot bookkeeping (compact layout: see the class docstring)
    # -------------------------------------------------------------------------

    def _copy_slot(self, src: int, dst: int) -> None:
        for pools in self.pools:
            for pool in pools.values():
                pool[:, dst].copy_(pool[:, src])

    def _swap_slots(self, a: int, b: int) -> None:
        for pools in self.pools:
            for pool in pools.values():
                tmp = pool[:, a].clone()
                pool[:, a].copy_(pool[:, b])
                pool[:, b].copy_(tmp)

    def _in_decode_region(self, seq: SequenceState) -> bool:
        run = self.running_seqs
        return 0 <= seq.slot_id < len(run) and run[seq.slot_id] is seq

    def _clear_pad_region(self, start: int, stop: int) -> None:
        """Move any sequence holding a slot in [start, stop) (CUDA-graph padding rows) to a free slot >= stop.

        One always exists: at most max_batch_size - start non-running holders, and the pool has
        max_batch_size + pad_slots slots with stop - start <= pad_slots."""
        for slot in range(start, stop):
            other = self.slots[slot]
            if other is None:
                continue
            dst = max(self.free_slots)
            if dst < stop:
                raise RuntimeError("no free slot above the CUDA-graph padding rows")
            self._copy_slot(slot, dst)
            self.free_slots.remove(dst)
            self.free_slots.append(slot)
            self.slots[dst], self.slots[slot] = other, None
            other.slot_id = dst

    def _activate(self, seq: SequenceState) -> None:
        """A RUNNING sequence that has its next input token joins the decode batch.

        Compact layout: its state moves to slot len(running_seqs) (one slot copy; a swap when a
        prefilling or pending sequence holds that slot)."""
        if self.compact_state:
            dst, src = len(self.running_seqs), seq.slot_id
            if src != dst:
                other = self.slots[dst]
                if other is None:
                    self._copy_slot(src, dst)
                    self.free_slots.remove(dst)
                    self.free_slots.append(src)
                    self.slots[src] = None
                else:
                    self._swap_slots(src, dst)
                    other.slot_id = src
                    self.slots[src] = other
                seq.slot_id = dst
                self.slots[dst] = seq
        self.running_seqs.append(seq)

    def _finish_sequence(self, seq: SequenceState) -> None:
        """Mark sequence as finished and release its slot (idempotent)."""
        seq.status = SeqStatus.FINISHED
        slot = seq.slot_id
        if self.compact_state and self._in_decode_region(seq):
            # Keep the decode region dense: the last sequence of the batch takes this slot.
            run = self.running_seqs
            last = len(run) - 1
            if slot != last:
                mover = run[last]
                self._copy_slot(last, slot)
                mover.slot_id = slot
                run[slot] = mover
                self.slots[slot] = mover
            run.pop()
            self.slots[last] = None
            self.free_slots.append(last)
            return
        for queue in (self.running_seqs, self.prefilling_seqs, self.pending_seqs):
            if seq in queue:
                queue.remove(seq)
        if 0 <= slot < len(self.slots) and self.slots[slot] is seq:
            self.slots[slot] = None
            self.free_slots.append(slot)

    # -------------------------------------------------------------------------
    # Pipeline parallelism: the stage pools (see the class docstring)
    # -------------------------------------------------------------------------

    def _pp_views(self, slots: slice):
        """(att_x_prev, att_kv, ffn_x_prev) of the pool slots ``slots`` as ``StageTensors`` (views)."""
        from rwkvserve.models.rwkv7.pipeline import StageTensors
        plan = self.pipeline
        return tuple(StageTensors([pool[name][:, slots] for pool in self.stage_pools], plan)
                     for name in ("att_x_prev", "att_kv", "ffn_x_prev"))

    def _pp_gather_states(self, indices: List[int]):
        """Copies of the states of slots ``indices`` (in that order), as ``StageTensors``."""
        from rwkvserve.models.rwkv7.pipeline import StageTensors
        idx = [torch.tensor(indices, device=dev, dtype=torch.long) for dev in self.pipeline.devices]
        return tuple(StageTensors([pool[name][:, i] for pool, i in zip(self.stage_pools, idx)], self.pipeline)
                     for name in ("att_x_prev", "att_kv", "ffn_x_prev"))

    def _pp_scatter_states(self, indices: List[int], new_states) -> None:
        dtypes = (self.dtype, torch.float32, self.dtype)
        for s, (pool, dev) in enumerate(zip(self.stage_pools, self.pipeline.devices)):
            idx = torch.tensor(indices, device=dev, dtype=torch.long)
            for name, states, dtype in zip(("att_x_prev", "att_kv", "ffn_x_prev"), new_states, dtypes):
                pool[name][:, idx] = states.parts[s].to(dtype=dtype)

    def _pp_load_state_to_slot(self, slot_id: int, state: List[Dict[str, torch.Tensor]]) -> None:
        """Each layer's state into its stage pool, on its device."""
        plan = self.pipeline
        with torch.no_grad():
            for layer_idx, layer_state in enumerate(state):
                pool, j, dev = self.stage_pools[plan.layer_stage[layer_idx]], plan.layer_local[layer_idx], \
                    plan.layer_device(layer_idx)
                if 'att_x_prev' in layer_state:
                    pool["att_x_prev"][j, slot_id, :] = layer_state['att_x_prev'].to(dev, dtype=self.dtype)
                if 'att_kv' in layer_state:
                    pool["att_kv"][j, slot_id, ...] = layer_state['att_kv'].to(dev, dtype=torch.float32)
                if 'ffn_x_prev' in layer_state:
                    pool["ffn_x_prev"][j, slot_id, :] = layer_state['ffn_x_prev'].to(dev, dtype=self.dtype)

    def _pp_back_state_from_slot(self, slot_id: int) -> List[Dict[str, torch.Tensor]]:
        """Slot state on the CPU, per layer (three transfers per stage)."""
        out = []
        with torch.no_grad():
            for pool in self.stage_pools:
                att_x = pool["att_x_prev"][:, slot_id].to("cpu", copy=True)
                att_kv = pool["att_kv"][:, slot_id].to("cpu", copy=True)
                ffn_x = pool["ffn_x_prev"][:, slot_id].to("cpu", copy=True)
                out += [{'att_x_prev': att_x[j], 'att_kv': att_kv[j], 'ffn_x_prev': ffn_x[j]}
                        for j in range(att_x.shape[0])]
        return out

    def _pp_model_forward_with_state(self, input_ids, att_x_prevs, att_kvs, ffn_x_prevs, inplace):
        """``_model_forward_with_state`` across the stages (in place on ``StageTensors``)."""
        if not inplace:
            raise ValueError("Pipeline parallelism runs the serving forward in place on the stage pools")
        from rwkvserve.models.rwkv7.pipeline import run_stage
        plan, model = self.pipeline, self.model
        x, v_first = model.emb(input_ids), None
        for s in range(plan.n_stages):
            if s:
                x, v_first = plan.transfer(x, s), plan.transfer(v_first, s)
            x, v_first = run_stage(model, s, x, v_first, att_x_prevs, att_kvs, ffn_x_prevs)
        return model.ln_out(x), (att_x_prevs, att_kvs, ffn_x_prevs)

    # =========================================================================
    # Execution Methods
    # =========================================================================

    def _gather_states(self, indices: List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather states for given slot indices."""
        if self.pipeline is not None:
            return self._pp_gather_states(indices)
        idx_tensor = torch.tensor(indices, device=self.device, dtype=torch.long)
        return (
            self.state_pool["att_x_prev"][:, idx_tensor, :],
            self.state_pool["att_kv"][:, idx_tensor, ...],
            self.state_pool["ffn_x_prev"][:, idx_tensor, :],
        )

    def _scatter_states(
        self,
        indices: List[int],
        new_states: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> None:
        """Scatter states back to pool."""
        if self.pipeline is not None:
            return self._pp_scatter_states(indices, new_states)
        idx_tensor = torch.tensor(indices, device=self.device, dtype=torch.long)
        self.state_pool["att_x_prev"][:, idx_tensor, :] = new_states[0].to(dtype=self.dtype)
        self.state_pool["att_kv"][:, idx_tensor, ...] = new_states[1].to(dtype=torch.float32)
        self.state_pool["ffn_x_prev"][:, idx_tensor, :] = new_states[2].to(dtype=self.dtype)

    def _model_forward_with_state(
        self,
        input_ids: torch.Tensor,
        att_x_prevs: torch.Tensor,
        att_kvs: torch.Tensor,
        ffn_x_prevs: torch.Tensor,
        inplace: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Run model forward pass with state.

        Args:
            input_ids: [B, T]
            att_x_prevs: [L, B, C]
            att_kvs: [L, B, H, N, N]
            ffn_x_prevs: [L, B, C]
            inplace: update the three state tensors in place (e.g. views of the state pool) and
                return them; otherwise they are left untouched and new (fp32 x_prev) ones returned

        Returns:
            final_x: [B, T, C] - last layer hidden states (after ln_out)
            new_states: (att_x_prevs, att_kvs, ffn_x_prevs)

        Pipeline parallelism: the states are ``StageTensors`` (layer i on its device; in place only).
        """
        if self.pipeline is not None:
            return self._pp_model_forward_with_state(input_ids, att_x_prevs, att_kvs, ffn_x_prevs, inplace)
        x = self.model.emb(input_ids)

        if inplace:
            v_first = None   # set by layer 0
            for i, block in enumerate(self.model.blocks):
                layer_state = {'att_x_prev': att_x_prevs[i], 'att_kv': att_kvs[i], 'ffn_x_prev': ffn_x_prevs[i]}
                x, v_first, _ = block.forward_with_state(x, v_first, layer_state, None, True)
            return self.model.ln_out(x), (att_x_prevs, att_kvs, ffn_x_prevs)

        v_first = torch.empty_like(x)

        new_att_x_prevs = []
        new_att_kvs = []
        new_ffn_x_prevs = []

        for i, block in enumerate(self.model.blocks):
            layer_state = {
                'att_x_prev': att_x_prevs[i],
                'att_kv': att_kvs[i],
                'ffn_x_prev': ffn_x_prevs[i]
            }

            x, v_first, new_layer_state = block.forward_with_state(x, v_first, layer_state)

            new_att_x_prevs.append(new_layer_state['att_x_prev'])
            new_att_kvs.append(new_layer_state['att_kv'])
            new_ffn_x_prevs.append(new_layer_state['ffn_x_prev'])

        x = self.model.ln_out(x)

        return x, (
            torch.stack(new_att_x_prevs),
            torch.stack(new_att_kvs),
            torch.stack(new_ffn_x_prevs)
        )

    def _decode_logits(self, seqs: List[SequenceState]) -> torch.Tensor:
        """One decode step of the running batch ``seqs`` (each fed its last_token_id): updates
        their states and returns fp32 logits [B, V] (rows in the order of ``seqs``).

        Compact layout: ``seqs`` must be running_seqs (slots 0..B-1) and the model works on the
        pool views; legacy: gather, forward, scatter."""
        B = len(seqs)
        if self.compact_state:
            if any(s.slot_id != i for i, s in enumerate(seqs)):
                raise RuntimeError("decode batch is not the dense slot region 0..B-1")
            graphs = self.graphs
            size = graphs.size_for(B) if graphs is not None else None
            if size is not None:
                if size > B:
                    self._clear_pad_region(B, size)
                return graphs.run([s.last_token_id for s in seqs], size)
        input_ids = torch.tensor([[s.last_token_id] for s in seqs], dtype=torch.long, device=self.device)
        if self.compact_state and self.pipeline is not None:
            final_x, _ = self._model_forward_with_state(input_ids, *self._pp_views(slice(0, B)), True)
        elif self.compact_state:
            pool = self.state_pool
            final_x, _ = self._model_forward_with_state(
                input_ids, pool["att_x_prev"][:, :B], pool["att_kv"][:, :B], pool["ffn_x_prev"][:, :B], True)
        else:
            indices = [s.slot_id for s in seqs]
            att_x, att_kv, ffn_x = self._gather_states(indices)
            final_x, new_states = self._model_forward_with_state(input_ids, att_x, att_kv, ffn_x)
            self._scatter_states(indices, new_states)
        return self.model.head(final_x[:, -1, :]).to(torch.float32)

    def _prefill_forward(self, jobs: List[Tuple[SequenceState, List[int]]]) -> torch.Tensor:
        """Run one group of equal-length prompt chunks from their slots' states (updated) and
        return the final hidden states [n, T, C] (after ln_out).

        The rows of the forward are always in the order of ``jobs``, whatever slots the sequences hold:
        on ROCm (hipBLASLt) a matmul row's result can depend on its position in the batch, so running
        the rows in slot order made a sequence's numbers depend on the slot layout (CUDA-graph mode
        allocates slots downwards; slots are reused in any order), unlike the legacy path. Compact layout:
        in place on the pool when the slots are consecutive and ascending in that order (always for one
        sequence), else on a gathered copy that is written back."""
        indices = [seq.slot_id for seq, _ in jobs]
        if self.compact_state:
            n = len(indices)
            s0 = indices[0]
            if indices == list(range(s0, s0 + n)) and self.pipeline is not None:
                input_ids = torch.tensor([chunk for _, chunk in jobs], dtype=torch.long, device=self.device)
                final_x, _ = self._model_forward_with_state(input_ids, *self._pp_views(slice(s0, s0 + n)), True)
                return final_x
            if indices == list(range(s0, s0 + n)):
                pool = self.state_pool
                input_ids = torch.tensor([chunk for _, chunk in jobs], dtype=torch.long, device=self.device)
                final_x, _ = self._model_forward_with_state(
                    input_ids, pool["att_x_prev"][:, s0:s0 + n], pool["att_kv"][:, s0:s0 + n],
                    pool["ffn_x_prev"][:, s0:s0 + n], True)
                return final_x
        input_ids = torch.tensor([chunk for _, chunk in jobs], dtype=torch.long, device=self.device)
        if self.compact_state:
            att_x, att_kv, ffn_x = self._gather_states(indices)
            final_x, new_states = self._model_forward_with_state(input_ids, att_x, att_kv, ffn_x, True)
        else:
            att_x, att_kv, ffn_x = self._gather_states(indices)
            final_x, new_states = self._model_forward_with_state(input_ids, att_x, att_kv, ffn_x)
        self._scatter_states(indices, new_states)
        return final_x

    def _cached_output_logits(self, seqs: List[SequenceState]) -> torch.Tensor:
        """fp32 logits [n, V] of full-cache-hit sequences from their cached hidden states (consumed)."""
        rows = []
        for seq in seqs:
            # The engine caches the hidden state in fp32; it was produced in the model dtype.
            hidden = seq.cached_output.to(device=self.head_device, dtype=self.dtype)
            seq.cached_output = None
            rows.append(self.model.head(hidden).to(torch.float32))
        return torch.stack(rows)

    def _complete_prefill(self, seq: SequenceState) -> None:
        """The whole prompt of ``seq`` is in its state: it is RUNNING (it joins the decode batch
        with _activate once its first token is sampled)."""
        seq.status = SeqStatus.RUNNING
        self.prefilling_seqs.remove(seq)

    def _sample(self, seqs: List[SequenceState], logits: torch.Tensor) -> List[int]:
        """Next token of each sequence from its row of ``logits`` [n, V] (fp32).

        Batched, one device->host transfer; legacy mode: one TokenSampler.sample (and sync) per row."""
        if not self.compact_state:
            return [self.sampler.sample(logits[i], temperature=s.temperature, top_p=s.top_p, top_k=s.top_k,
                                        logit_bias=s.logit_bias)[0] for i, s in enumerate(seqs)]
        return self.sampler.sample_rows(
            logits, [s.temperature for s in seqs], [s.top_p for s in seqs], [s.top_k for s in seqs],
            [s.logit_bias for s in seqs]).tolist()

    def _accept_token(self, seq: SequenceState, token_id: int, new_tokens: List) -> None:
        """Sync path: record a sampled token, finish the sequence on a stop string/EOS/length."""
        seq.last_token_id = token_id
        seq.generated_tokens.append(token_id)
        stop_hit = self._post_sample(seq, token_id)
        new_tokens.append((seq.seq_id, token_id))
        if stop_hit or seq.is_finished:
            self._finish_sequence(seq)

    def _execute_decode(self, decode_batch: List[SequenceState]) -> List[Tuple[int, int]]:
        """
        Execute decode step.

        Returns:
            new_tokens: [(seq_id, token_id), ...]
        """
        if not decode_batch:
            return []

        if DEBUG_MEMORY:
            log_memory(f"Before decode batch (batch={len(decode_batch)})")

        # Sequences whose full prompt came from the state cache still owe their
        # first generated token; sample it from the cached hidden state without a
        # forward pass (the cache state already includes the last prompt token).
        cache_pending = [s for s in decode_batch if s.cached_output is not None]
        forward_seqs = [s for s in decode_batch if s.cached_output is None]

        new_tokens = []

        if cache_pending:
            tokens = self._sample(cache_pending, self._cached_output_logits(cache_pending))
            for seq, token_id in zip(cache_pending, tokens):
                self._accept_token(seq, token_id, new_tokens)

        if forward_seqs:
            logits = self._decode_logits(forward_seqs)

            if DEBUG_MEMORY:
                log_memory(f"After decode forward (batch={len(forward_seqs)})")

            for seq, token_id in zip(forward_seqs, self._sample(forward_seqs, logits)):
                self._accept_token(seq, token_id, new_tokens)

        # The cache hits decode from the next step on (they were not part of this forward).
        for seq in cache_pending:
            if seq.status == SeqStatus.RUNNING:
                self.pending_seqs.remove(seq)
                self._activate(seq)

        return new_tokens

    def _execute_prefill(
        self,
        prefill_batch: List[Tuple[SequenceState, List[int]]]
    ) -> List[Tuple[int, int]]:
        """
        Execute prefill step, grouping by chunk length to avoid padding overhead.

        Returns:
            new_tokens: [(seq_id, token_id), ...] for sequences that completed prefill
        """
        if not prefill_batch:
            return []

        new_tokens = []

        jobs_by_len = collections.defaultdict(list)
        for seq, chunk in prefill_batch:
            jobs_by_len[len(chunk)].append((seq, chunk))

        for length, jobs in jobs_by_len.items():
            if DEBUG_MEMORY:
                log_memory(f"Before prefill batch (len={length}, batch={len(jobs)})")

            final_x = self._prefill_forward(jobs)

            if DEBUG_MEMORY:
                log_memory(f"After prefill forward (len={length})")

            done = []
            for i, (seq, chunk) in enumerate(jobs):
                seq.prefill_offset += len(chunk)
                if seq.prefill_offset >= len(seq.prompt_tokens):
                    done.append((i, seq))
            if not done:
                continue

            for i, seq in done:
                self._complete_prefill(seq)
                if self.state_cache is not None and seq.prompt_tokens:
                    self.state_cache.create_checkpoints(
                        tokens=seq.cache_key if seq.cache_key is not None else seq.prompt_tokens,
                        messages=[],
                        state=self._back_state_from_slot(seq.slot_id),
                        output=final_x[i, -1, :].cpu(),
                    )

            seqs = [seq for _, seq in done]
            logits = torch.stack([self.model.head(final_x[i, -1, :]).to(torch.float32) for i, _ in done])
            for seq, token_id in zip(seqs, self._sample(seqs, logits)):
                self._accept_token(seq, token_id, new_tokens)
            for seq in seqs:
                if seq.status == SeqStatus.RUNNING:
                    self._activate(seq)

        return new_tokens

    # =========================================================================
    # Synchronous Execution Interface (used by BatchGenerator)
    # =========================================================================

    def step_sync(self) -> List[Tuple[int, int]]:
        """
        Execute one synchronous step.

        Returns:
            new_tokens: [(seq_id, token_id), ...]
        """
        max_attempts = 10

        for attempt in range(max_attempts):
            try:
                with torch.no_grad():
                    decode_batch, prefill_batch = self._schedule()

                    if not decode_batch and not prefill_batch:
                        if not self.has_pending_work():
                            return []
                        if attempt < 5:
                            time.sleep(0.01)
                            continue
                        else:
                            return []

                    new_tokens = []

                    if decode_batch:
                        decode_result = self._execute_decode(decode_batch)
                        new_tokens.extend(decode_result)

                    if prefill_batch:
                        new_tokens.extend(self._execute_prefill(prefill_batch))

                    return new_tokens

            except RuntimeError as e:
                if "CUDA" in str(e) or "out of memory" in str(e):
                    print(f"[ERROR] step_sync attempt {attempt} failed with CUDA error: {e}")
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    # The compact layout updates states in place: a step that failed half-way
                    # cannot be repeated (the sequences' states are partly advanced).
                    if self.compact_state or attempt == max_attempts - 1:
                        raise
                    time.sleep(0.5)
                else:
                    raise

        return []

    def run_to_completion_sync(self) -> Iterator[List[Tuple[int, int]]]:
        """
        Run synchronously until all sequences complete.

        Yields:
            New tokens per step: [(seq_id, token_id), ...]
        """
        start_time = time.time()
        step_count = 0
        last_progress_step = 0
        total_generated_tokens = 0

        while self.has_pending_work():
            step_start = time.time()
            new_tokens = self.step_sync()

            if new_tokens:
                last_progress_step = step_count
                total_generated_tokens += len(new_tokens)

            step_time = time.time() - step_start
            if step_time > 5.0:
                stats = self.get_stats()
                print(f"[WARNING] Step {step_count} took {step_time:.2f}s! "
                      f"waiting={stats['waiting']}, prefilling={stats['prefilling']}, running={stats['running']}")

            if new_tokens:
                yield new_tokens
            step_count += 1

            if step_count > 100000:
                print(f"[ERROR] Too many steps ({step_count}), breaking to prevent infinite loop")
                final_stats = self.get_stats()
                print(f"[ERROR] Final stats: waiting={final_stats['waiting']}, prefilling={final_stats['prefilling']}, running={final_stats['running']}")
                break

            if step_count % 100 == 0:
                stats = self.get_stats()
                elapsed = time.time() - start_time
                print(f"[Scheduler] Step {step_count}, elapsed={elapsed:.1f}s, "
                      f"waiting={stats['waiting']}, prefilling={stats['prefilling']}, "
                      f"running={stats['running']}, total_tokens={total_generated_tokens}")

                steps_since_progress = step_count - last_progress_step
                if steps_since_progress > 500 and elapsed > 60:
                    print(f"[ERROR] No progress for {steps_since_progress} steps (>60s), breaking to prevent hang")
                    break

        total_time = time.time() - start_time
        print(f"[Scheduler] Completed in {total_time:.2f}s, total_steps={step_count}")

    # =========================================================================
    # Async Execution Interface (used by RWKVEngine)
    # =========================================================================

    async def step_async(self) -> List[Tuple[Union[int, str], int]]:
        """
        Execute one async step. The actual forward pass is synchronous (GPU);
        async is used for I/O operations like pushing to output queues.

        Returns:
            new_tokens: [(seq_id, token_id), ...]
        """
        return self.step_sync()


# =========================================================================
# Factory Function
# =========================================================================

def create_scheduler_core(
    model,
    tokenizer,
    max_batch_size: int = 64,
    max_batch_tokens: int = 8192,
    prefill_chunk_size: int = 512,
    state_cache: Optional["StateCache"] = None,
    compact_state: Optional[bool] = None,
    cuda_graph: bool = False,
    cuda_graph_sizes: Optional[Union[List[int], str]] = None,
    fused_decode: Optional[bool] = None,
    fused_block: Optional[bool] = None,
) -> SchedulerCore:
    """
    Create a SchedulerCore instance.

    Args:
        model: RWKV model
        tokenizer: Tokenizer
        max_batch_size: Maximum concurrent sequences
        max_batch_tokens: Maximum tokens per forward pass
        prefill_chunk_size: Chunked prefill chunk size
        state_cache: Optional State Cache instance
    """
    return SchedulerCore(
        model=model,
        tokenizer=tokenizer,
        max_batch_size=max_batch_size,
        max_batch_tokens=max_batch_tokens,
        prefill_chunk_size=prefill_chunk_size,
        state_cache=state_cache,
        compact_state=compact_state,
        cuda_graph=cuda_graph,
        cuda_graph_sizes=cuda_graph_sizes,
        fused_decode=fused_decode,
        fused_block=fused_block,
    )
