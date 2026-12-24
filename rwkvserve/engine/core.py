"""
RWKV Inference Engine - Continuous Batching with State Cache

Designed for async API serving, providing:
1. Continuous Batching: Multiple requests share GPU compute
2. Chunked Prefill: Controls peak memory usage for long prompts
3. State Cache integration: Accelerates repeated/similar requests
4. Requests that start from a caller-prefilled state (vision readers: the image
   segment is prefilled outside the engine; the text tail and decoding run here)

Uses SchedulerCore as the underlying scheduler, sharing scheduling logic
with BatchGenerator and LLM.

Output protocol: every request has an asyncio.Queue that receives one
``GenerationDelta`` per sampled token. ``delta.text`` is byte-safe (multi-byte
characters split across tokens are held back until complete) and never contains
a stop string or the EOS text; the last delta has ``finish_reason`` set
("stop", "length", "repetition" or "error").
"""

import asyncio
import collections
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING, Union

import torch

from rwkvserve.inference.scheduler_core import SchedulerCore, SequenceState, SeqStatus
from rwkvserve.sampling_params import RepetitionDetectionParams

if TYPE_CHECKING:
    from rwkvserve.inference.state_cache import StateCache


@dataclass
class GenerationDelta:
    """One engine event of a sequence: the sampled token and the newly visible text."""
    seq_id: str
    token_ids: List[int] = field(default_factory=list)
    text: str = ""
    finish_reason: Optional[str] = None  # None while generating; "stop" | "length" | "repetition" | "error"
    error: Optional[str] = None


class RWKVEngine:
    """
    RWKV Inference Engine with Continuous Batching and State Cache.

    Uses SchedulerCore as the underlying scheduler, sharing scheduling logic
    with BatchGenerator and LLM.
    """

    def __init__(
        self,
        model,
        tokenizer,
        max_batch_size: int = 16,
        max_prefill_tokens: int = 4096,
        prefill_chunk_size: int = 512,
        state_cache: Optional["StateCache"] = None,
        compact_state: Optional[bool] = None,
        cuda_graph: bool = False,
        cuda_graph_sizes: Optional[Union[List[int], str]] = None,
        graph_backend: Optional[Any] = None,
        fused_decode: Optional[bool] = None,
        fused_block: Optional[bool] = None,
        repetition_detection: Union[RepetitionDetectionParams, Dict[str, int], None] = None,
    ):
        """compact_state: decode in place on a dense slot region with batched sampling (default;
        see SchedulerCore). False or RWKVSERVE_LEGACY_DECODE=1: the previous gather/scatter path.
        cuda_graph: replay captured CUDA graphs for decode steps of up to max(cuda_graph_sizes)
        sequences (captured here; see rwkvserve.inference.cuda_graph). Off by default.
        cuda_graph_sizes: None (default ladder; padded batches are not bit-identical to eager) or "all"
        (every size up to max_batch_size: bit-identical) or a list of sizes.
        fused_decode: fused element-wise ops in single-token steps (bit-identical; see SchedulerCore).
        None: RWKVSERVE_FUSED_DECODE (default off).
        fused_block: every block as one C++ call, in prefill and decoding (bit-identical; see SchedulerCore).
        None: RWKVSERVE_FUSED_BLOCK (default off).
        repetition_detection: when a reply that goes round in circles is ended, for the requests that do not say so
        themselves (a RepetitionDetectionParams or a dict of its fields; default: never)."""
        self.repetition_detection = RepetitionDetectionParams.of(repetition_detection)
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.max_batch_size = max_batch_size
        self.prefill_chunk_size = prefill_chunk_size

        self.scheduler_core = SchedulerCore(
            model=model,
            tokenizer=tokenizer,
            max_batch_size=max_batch_size,
            max_batch_tokens=max_prefill_tokens,
            prefill_chunk_size=prefill_chunk_size,
            state_cache=state_cache,
            compact_state=compact_state,
            cuda_graph=cuda_graph,
            cuda_graph_sizes=cuda_graph_sizes,
            graph_backend=graph_backend,
            fused_decode=fused_decode,
            fused_block=fused_block,
        )

        self.state_cache = state_cache
        if state_cache is not None:
            print(f"RWKVEngine: State Cache enabled")

        self.state_pool = self.scheduler_core.state_pool   # None with pipeline parallelism (stage_pools)
        self.pipeline = self.scheduler_core.pipeline

        self.n_layer = self.scheduler_core.n_layer
        self.n_embd = self.scheduler_core.n_embd
        self.n_head = self.scheduler_core.n_head
        self.head_size = self.scheduler_core.head_size

        self._running_loop = False
        self._loop_task: Optional[asyncio.Task] = None
        self._wakeup: Optional[asyncio.Event] = None

        self._seqs: Dict[str, SequenceState] = {}  # in-flight sequences by id (abort)

    async def add_request(
        self,
        request_id: str,
        prompt: Union[str, Sequence[int]],
        sampling_params: Dict[str, Any],
        *,
        cached_state: Optional[List[Dict[str, torch.Tensor]]] = None,
        cache_key: Optional[List[Any]] = None,
        output_queue: Optional[asyncio.Queue] = None,
    ) -> asyncio.Queue:
        """
        Add a request to the engine.

        prompt: text, or token ids.
        cached_state: RWKV state (per layer {'att_x_prev': [C], 'att_kv': [H, N, N],
            'ffn_x_prev': [C]}) after everything before ``prompt``; the State Cache is
            then not consulted and ``prompt`` is only the tail still to prefill.
        cache_key: State Cache key of the whole prompt including what ``cached_state``
            covers (default: the prompt tokens).
        output_queue: queue to push to (several sequences may share one; deltas carry
            their seq_id).

        Returns:
            asyncio.Queue receiving GenerationDelta events.
        """
        token_ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
        if not token_ids:
            # An empty prompt is never scheduled (zero-length prefill) and would hang.
            raise ValueError("The prompt is empty")

        stop = sampling_params.get("stop", [])
        if isinstance(stop, str):
            stop = [stop]
        elif stop is None:
            stop = []
        repetition = sampling_params.get("repetition_detection")

        seq = SequenceState(
            seq_id=request_id,
            prompt_tokens=token_ids,
            max_new_tokens=sampling_params.get("max_tokens", 100),
            temperature=sampling_params.get("temperature", 1.0),
            top_p=sampling_params.get("top_p", 1.0),
            top_k=sampling_params.get("top_k", 0),
            logit_bias=sampling_params.get("logit_bias"),
            stop=list(stop),
            eos_token_id=self.tokenizer.eos_token_id,
            enforcer=sampling_params.get("enforcer"),
            stop_token_ids=list(sampling_params.get("stop_token_ids") or []),
            repetition=self.repetition_detection if repetition is None else RepetitionDetectionParams.of(repetition),
        )
        seq.original_tokens = token_ids
        seq.cache_key = cache_key
        seq.cached_state = cached_state

        queue = output_queue if output_queue is not None else asyncio.Queue()
        seq.output_queue = queue

        self.scheduler_core._init_stop_checker(seq, always=True)
        self.scheduler_core.add_sequence(seq)
        self._seqs[request_id] = seq
        if self._wakeup is not None:
            self._wakeup.set()
        return queue

    def abort_request(self, request_id: str) -> None:
        """Drop a request (client gone); its slot is freed for others."""
        seq = self._seqs.pop(request_id, None)
        if seq is None or seq.status == SeqStatus.FINISHED:
            return
        core = self.scheduler_core
        if seq in core.waiting_queue:
            core.waiting_queue.remove(seq)
            seq.status = SeqStatus.FINISHED
        else:
            core._finish_sequence(seq)

    def start(self) -> asyncio.Task:
        """Start the background loop on the running event loop (idempotent)."""
        if self._loop_task is None or self._loop_task.done():
            self._running_loop = True
            self._loop_task = asyncio.get_running_loop().create_task(self.start_background_loop())
        return self._loop_task

    async def start_background_loop(self):
        """Background scheduling loop. An exception fails the in-flight requests, not the loop."""
        self._running_loop = True
        self._wakeup = asyncio.Event()
        while self._running_loop:
            if not self.scheduler_core.has_pending_work():
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            try:
                progressed = await self.step()
            except Exception as error:
                traceback.print_exc()
                self._fail_all(f"{type(error).__name__}: {error}")
                progressed = True
            # Yield to request handlers and stream consumers between steps; back off a
            # little only if there was nothing runnable.
            await asyncio.sleep(0 if progressed else 0.001)

    def stop_background_loop(self):
        """Stop the background scheduling loop."""
        self._running_loop = False
        if self._wakeup is not None:
            self._wakeup.set()

    def _fail_all(self, message: str) -> None:
        """Finish every in-flight sequence with an error event and free all slots."""
        core = self.scheduler_core
        seqs = list(core.waiting_queue) + core.prefilling_seqs + core.pending_seqs + core.running_seqs
        seqs += [s for s in self._seqs.values() if all(s is not t for t in seqs)]   # between lists
        core.reset()
        for seq in seqs:
            seq.status = SeqStatus.FINISHED
            self._seqs.pop(seq.seq_id, None)
            if seq.output_queue is not None:
                seq.output_queue.put_nowait(GenerationDelta(seq.seq_id, [], "", "error", message))

    async def step(self) -> bool:
        """Execute one scheduling step. Returns whether any work was scheduled."""
        if not self.scheduler_core.has_pending_work():
            return False

        with torch.no_grad():
            decode_batch, prefill_batch = self.scheduler_core._schedule()

            if decode_batch:
                await self._run_decode_async(decode_batch)

            if prefill_batch:
                await self._run_prefill_async(prefill_batch)

        return bool(decode_batch or prefill_batch)

    async def _run_decode_async(self, decode_batch: List[SequenceState]):
        """Run decode step and push tokens to output queues."""
        core = self.scheduler_core
        # A caller-supplied full-prompt state with its hidden output owes its first token
        # without a forward pass (same as SchedulerCore._execute_decode).
        pending = [s for s in decode_batch if s.cached_output is not None]
        decode_batch = [s for s in decode_batch if s.cached_output is None and s.last_token_id is not None]
        if pending:
            self._sample_and_emit_batch(pending, core._cached_output_logits(pending))

        if decode_batch:
            self._sample_and_emit_batch(decode_batch, core._decode_logits(decode_batch))

        # The cache hits decode from the next step on (they were not part of this forward).
        for seq in pending:
            if seq.status == SeqStatus.RUNNING:
                core.pending_seqs.remove(seq)
                core._activate(seq)

    async def _run_prefill_async(self, prefill_batch: List[tuple]):
        """Run prefill step for queued sequences."""
        core = self.scheduler_core
        jobs_by_len = collections.defaultdict(list)
        for seq, chunk in prefill_batch:
            jobs_by_len[len(chunk)].append((seq, chunk))

        for length, jobs in jobs_by_len.items():
            final_x = core._prefill_forward(jobs)

            done = []
            for i, (seq, chunk) in enumerate(jobs):
                seq.prefill_offset += len(chunk)
                if seq.prefill_offset >= len(seq.prompt_tokens):
                    done.append((i, seq))
            if not done:
                continue

            for i, seq in done:
                core._complete_prefill(seq)
                if self.state_cache is not None:
                    self._checkpoint(seq, final_x[i, -1, :])
            seqs = [seq for _, seq in done]
            logits = torch.stack([self.model.head(final_x[i, -1, :]).to(torch.float32) for i, _ in done])
            self._sample_and_emit_batch(seqs, logits)
            for seq in seqs:
                if seq.status == SeqStatus.RUNNING:
                    core._activate(seq)

    def _checkpoint(self, seq: SequenceState, hidden: torch.Tensor) -> None:
        """Cache the state after the whole prompt (the next turn of a conversation starts with it)."""
        key = seq.cache_key if seq.cache_key is not None else seq.original_tokens
        try:
            self.state_cache.create_checkpoints(
                tokens=list(key),
                messages=[],
                state=self.scheduler_core._back_state_from_slot(seq.slot_id),
                output=hidden.to(torch.float32).cpu(),
            )
        except Exception:
            traceback.print_exc()  # a cache failure must not fail the request

    def _sample_and_emit(self, seq: SequenceState, logits: torch.Tensor) -> None:
        """Sample the next token of ``seq`` from its logits [V], update stop/length state and push its delta."""
        self._sample_and_emit_batch([seq], logits.unsqueeze(0))

    def _sample_and_emit_batch(self, seqs: List[SequenceState], logits: torch.Tensor) -> None:
        """Sample the next token of every sequence from its row of ``logits`` [n, V] (fp32; one
        device->host transfer for all of them), then update and emit each one."""
        self._mask_logits(seqs, logits)
        for seq, token_id in zip(seqs, self.scheduler_core._sample(seqs, logits)):
            self._emit(seq, token_id)

    @staticmethod
    def _mask_logits(seqs: List[SequenceState], logits: torch.Tensor) -> None:
        """Every sequence's enforcer masks its row of ``logits``, in place. A class of enforcers may offer ``mask_rows``
        (enforcers, logits, their rows) to do all of its rows in one call; it must do what ``mask_logits`` does."""
        by_class: Dict[type, List[int]] = {}
        for i, seq in enumerate(seqs):
            if seq.enforcer is not None and not seq.enforcer_finished:
                by_class.setdefault(type(seq.enforcer), []).append(i)
        for cls, rows in by_class.items():
            mask_rows = getattr(cls, "mask_rows", None)
            if mask_rows is not None:
                try:
                    mask_rows([seqs[i].enforcer for i in rows], logits, rows)
                except Exception as e:
                    print(f"Enforcer mask_rows failed: {e}")
                continue
            for i in rows:
                try:
                    logits[i] = seqs[i].enforcer.mask_logits(logits[i])
                except Exception as e:
                    print(f"Enforcer mask_logits failed: {e}")

    def _emit(self, seq: SequenceState, token_id: int) -> None:
        """Record the sampled token of ``seq``, update stop/length state and push its delta."""
        if seq.enforcer is not None and not seq.enforcer_finished:
            try:
                seq.enforcer_finished = seq.enforcer.update(token_id)
            except Exception as e:
                print(f"Enforcer update failed: {e}")
                seq.enforcer_finished = True

        seq.last_token_id = token_id
        seq.generated_tokens.append(token_id)

        finish = None
        terminator = token_id == seq.eos_token_id or token_id in seq.stop_token_ids
        if terminator:
            finish = "stop"  # the terminator's own text is not part of the output
        elif self.scheduler_core._post_sample(seq, token_id):
            finish = "stop"  # stop string: text already truncated before it
        elif seq.enforcer is not None and seq.enforcer_finished:
            finish = "stop"
        elif len(seq.generated_tokens) >= seq.max_new_tokens:
            finish = "length"
        elif seq.repeats:
            finish = "repetition"

        checker = seq.stop_checker
        if checker is not None:
            if finish:
                visible = checker.finish()
                text = visible[seq.sent_chars:]
                seq.sent_chars = len(visible)
                seq.generated_text = visible
            else:   # only the newly visible part (the whole text is not copied every token)
                safe = checker.safe_text_len
                text = checker.text_between(seq.sent_chars, safe) if safe > seq.sent_chars else ""
                seq.sent_chars = max(seq.sent_chars, safe)
        else:  # tokenizer without byte table: best effort, one token at a time
            text = "" if terminator else self.tokenizer.decode([token_id])
            seq.generated_text += text

        if finish:
            self.scheduler_core._finish_sequence(seq)
            self._seqs.pop(seq.seq_id, None)
        if seq.output_queue is not None:
            seq.output_queue.put_nowait(GenerationDelta(seq.seq_id, [token_id], text, finish))

    def _model_forward_with_state(self, input_ids, att_x_prevs, att_kvs, ffn_x_prevs, inplace=False):
        """Delegate to SchedulerCore."""
        return self.scheduler_core._model_forward_with_state(
            input_ids, att_x_prevs, att_kvs, ffn_x_prevs, inplace
        )
