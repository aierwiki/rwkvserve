"""Decode without per-step state copies (compact slot layout, in-place WKV state) and batched sampling, on CPU.

The compact layout (default) keeps the decode batch in pool slots 0..R-1 and runs the model in place on the pool
views; the legacy layout (``compact_state=False``) is the previous gather / out-of-place forward / scatter path with
one sample per sequence. Checked here:
- one decode step and one prefill chunk: compact == legacy, bit for bit (logits and states);
- greedy outputs of the async engine and of the sync scheduler under varied batch compositions (requests joining
  and finishing at different steps, more requests than slots, chunked prefill, a caller-prefilled state, prefix
  cache hits (full and partial), aborts while waiting / prefilling / decoding, logit_bias): compact == legacy ==
  plain batch-1 greedy decoding with RWKV7Model.forward_with_state, with the slot invariants checked every step;
- the in-place option of the WKV operators (CPU recurrence, and the CUDA wrapper's copy logic with a fake kernel);
- TokenSampler.sample_rows: greedy rows equal sample(), random rows draw from the same distributions;
- CUDA-graph decode (``cuda_graph=True``) with the EagerBackend stand-in: size selection, padding rows that never touch
  a held slot, greedy outputs equal to eager decoding; on a GPU (skipped otherwise) the real capture is bitwise equal
  to eager decoding at every captured size.

Model: a tiny random RWKV-7 saved as an official .pth (no config.json) and loaded through AutoModel, with large
time-mix weights and slow decay so that the recurrent state decides the next token.

Run: PYTHONPATH=<rwkvserve> python -m pytest tests/test_fast_decode.py
"""
import asyncio
import collections
import random

import pytest
import torch

from rwkvserve.engine.core import RWKVEngine
from rwkvserve.inference.core import TokenSampler
from rwkvserve.inference.scheduler_core import SchedulerCore, SequenceState, SeqStatus
from rwkvserve.inference.state_cache import create_state_cache
from rwkvserve.inference.vision_reader import official_tokenizer
from rwkvserve.models import AutoModel
from rwkvserve.models.configuration import RWKVConfig
from rwkvserve.models.rwkv7.model import RWKV7Model

L, C = 3, 128
MAX_VALID = 65529   # official vocabulary: ids above are banned by the sampler


# ---------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def model(tmp_path_factory):
    torch.manual_seed(0)
    cfg = RWKVConfig(n_layer=L, n_embd=C, vocab_size=65536, head_size_a=64, dim_att_lora=32, dim_gate_lora=32,
                     dim_mv_lora=32, dim_ffn=4 * C)
    src = RWKV7Model(cfg)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for n, p in src.named_parameters():
            if n.endswith(("ln0.weight", "ln1.weight", "ln2.weight", "ln_out.weight", "ln_x.weight")):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=g))
            elif p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=g) * (1.0 if n == "emb.weight" else 0.3 / p.shape[-1] ** 0.5))
            else:
                p.add_(0.1 * torch.randn(p.shape, generator=g))
            if n.endswith(("att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight")):
                p.mul_(6)
            elif n.endswith("att.w0"):
                p.copy_(-5 + 0.5 * torch.randn(p.shape, generator=g))
    path = tmp_path_factory.mktemp("tiny") / "tiny.pth"
    torch.save(src.state_dict(), path)
    return AutoModel.from_pretrained(str(path), device="cpu", dtype="fp32").eval().requires_grad_(False)


@pytest.fixture(scope="module")
def tok():
    return official_tokenizer()


def ids(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(300, 60000) for _ in range(n)]


def reference(model, prompt, n, eos, state=None, bias=None):
    """Plain batch-1 greedy decoding (the sampler's out-of-vocabulary ban and logit_bias, stop after EOS)."""
    out = []
    with torch.no_grad():
        logits, state = model.forward_with_state(torch.tensor([prompt]), state)
        while len(out) < n:
            row = logits[0, -1].float().clone()
            row[MAX_VALID + 1:] = float("-inf")
            for t, b in (bias or {}).items():
                row[int(t)] += b
            t = int(row.argmax())
            out.append(t)
            if t == eos:
                break
            logits, state = model.forward_with_state(torch.tensor([[t]]), state)
    return out


def check_slots(core):
    """Slot bookkeeping invariants (compact: the decode batch is the dense region 0..R-1)."""
    holders = list(core.running_seqs) + core.pending_seqs + core.prefilling_seqs
    used = [s.slot_id for s in holders]
    assert len(set(used)) == len(used) and len(used) <= core.max_batch_size
    assert sorted(used + list(core.free_slots)) == list(range(core.pool_slots))
    for s in holders:
        assert core.slots[s.slot_id] is s
    if core.compact_state:
        R = len(core.running_seqs)
        assert [s.slot_id for s in core.running_seqs] == list(range(R))
        assert all(slot >= R for slot in core.free_slots)


def fill_slots(core, seed):
    g = torch.Generator().manual_seed(seed)
    for t in core.state_pool.values():
        t.copy_(torch.randn(t.shape, generator=g).to(t.dtype))


# ---------------------------------------------------------------------------------------------- one step, bitwise
def test_decode_step_compact_equals_legacy_bitwise(model, tok):
    compact = SchedulerCore(model, tok, max_batch_size=6, compact_state=True)
    legacy = SchedulerCore(model, tok, max_batch_size=6, compact_state=False)
    fill_slots(compact, 0)
    # legacy batch: the same sequences scattered over other slots, in another order
    where = [4, 0, 5, 2]
    for i, slot in enumerate(where):
        for key in compact.state_pool:
            legacy.state_pool[key][:, slot] = compact.state_pool[key][:, i]
    tokens = [17, 4000, 261, 59000]
    seqs_c = [SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i) for i, t in enumerate(tokens)]
    seqs_l = [SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=where[i])
              for i, t in enumerate(tokens)]
    compact.running_seqs = list(seqs_c)
    with torch.no_grad():
        logits_c = compact._decode_logits(seqs_c)
        logits_l = legacy._decode_logits(seqs_l)
    assert torch.equal(logits_c, logits_l)
    for key in compact.state_pool:
        for i, slot in enumerate(where):
            assert torch.equal(compact.state_pool[key][:, i], legacy.state_pool[key][:, slot]), key
    # slots outside the batch untouched
    ref = SchedulerCore(model, tok, max_batch_size=6, compact_state=True)
    fill_slots(ref, 0)
    for key in compact.state_pool:
        assert torch.equal(compact.state_pool[key][:, 4:], ref.state_pool[key][:, 4:])


@pytest.mark.parametrize("slots", [[3], [1, 2], [4, 1], [5, 3, 4]])   # one, consecutive, scattered, permuted
def test_prefill_chunk_compact_equals_legacy_bitwise(model, tok, slots):
    compact = SchedulerCore(model, tok, max_batch_size=6, compact_state=True)
    legacy = SchedulerCore(model, tok, max_batch_size=6, compact_state=False)
    fill_slots(compact, 1)
    fill_slots(legacy, 1)
    jobs_c = [(SequenceState(seq_id=i, prompt_tokens=[], slot_id=s), ids(i, 7)) for i, s in enumerate(slots)]
    jobs_l = [(SequenceState(seq_id=i, prompt_tokens=[], slot_id=s), ids(i, 7)) for i, s in enumerate(slots)]
    with torch.no_grad():
        x_c = compact._prefill_forward(jobs_c)
        x_l = legacy._prefill_forward(jobs_l)
    assert torch.equal(x_c, x_l)
    for key in compact.state_pool:
        assert torch.equal(compact.state_pool[key], legacy.state_pool[key]), key


# ---------------------------------------------------------------------------------------------- engine scenario
EOS = 261


def engine_plan(model):
    """step -> actions. ('add', name, prompt, max_tokens, extra kwargs) / ('abort', name)."""
    with torch.no_grad():
        _, prefix_state = model.forward_with_state(torch.tensor([ids(60, 11)], device=model.emb.weight.device))
    cached = [{k: v[0].clone() for k, v in layer.items()} for layer in prefix_state]
    return {
        0: [("add", "a", ids(1, 3), 30, {}), ("add", "b", ids(2, 21), 12, {}), ("add", "c", ids(3, 1), 40, {}),
            ("add", "d", ids(4, 9), 5, {})],
        3: [("add", "e", ids(5, 17), 25, {}), ("add", "f", ids(6, 8), 18, {"logit_bias": {"4000": 1.0}})],
        5: [("add", "g", ids(7, 4), 20, {"cached_state": cached})],
        8: [("add", "h", ids(1, 3), 15, {}), ("add", "i", ids(2, 21) + ids(8, 5), 10, {})],
        12: [("abort", "c"), ("add", "j", ids(9, 6), 30, {}), ("abort", "j"), ("add", "k", ids(10, 40), 30, {})],
        14: [("abort", "k")],
        16: [("add", "l", ids(11, 2), 1, {}), ("add", "m", ids(12, 30), 33, {})],
    }, cached


def run_engine(model, tok, compact, cache_level="prefix", **engine_kwargs):
    cache = None if cache_level == "none" else create_state_cache(model=model, cache_level=cache_level,
                                                                   max_cache_memory_gb=0.2, cache_first_message=True)
    engine = RWKVEngine(model, tok, max_batch_size=4, max_prefill_tokens=24, prefill_chunk_size=8,
                        state_cache=cache, compact_state=compact, **engine_kwargs)
    plan, cached = engine_plan(model)
    queues, out, finish = {}, {}, {}

    async def run():
        step = 0
        while step <= max(plan) or engine.scheduler_core.has_pending_work():
            for action in plan.get(step, []):
                if action[0] == "add":
                    _, name, prompt, n, extra = action
                    params = {"max_tokens": n, "temperature": 0}
                    if "logit_bias" in extra:
                        params["logit_bias"] = extra["logit_bias"]
                    queues[name] = await engine.add_request(name, prompt, params,
                                                            cached_state=extra.get("cached_state"))
                else:
                    engine.abort_request(action[1])
            await engine.step()
            check_slots(engine.scheduler_core)
            step += 1
            assert step < 500

    asyncio.run(run())
    for name, q in queues.items():
        out[name] = []
        while not q.empty():
            delta = q.get_nowait()
            out[name] += delta.token_ids
            finish[name] = delta.finish_reason
    core = engine.scheduler_core
    assert len(core.free_slots) == core.pool_slots and not core.has_pending_work()
    run_engine.last = engine
    return out, finish, cached


@pytest.mark.parametrize("cache_level", ["prefix", "none"])
def test_engine_greedy_compact_equals_legacy_and_reference(model, tok, cache_level):
    new, finish, cached = run_engine(model, tok, True, cache_level)
    old, finish_old, _ = run_engine(model, tok, False, cache_level)
    assert new == old and finish == finish_old

    plan, _ = engine_plan(model)
    requests = {a[1]: a for step in plan.values() for a in step if a[0] == "add"}
    aborted = {a[1] for step in plan.values() for a in step if a[0] == "abort"}
    for name, (_, _, prompt, n, extra) in requests.items():
        state = None
        if "cached_state" in extra:
            state = [{k: v.unsqueeze(0) for k, v in layer.items()} for layer in cached]
        ref = reference(model, prompt, n, EOS, state, extra.get("logit_bias"))
        if name in aborted:
            assert new[name] == ref[:len(new[name])], name
        else:
            assert new[name] == ref, name
            assert finish[name] == ("stop" if ref[-1] == EOS else "length")
    assert len(new["a"]) == 30 and len(new["m"]) == 33   # not vacuous: long generations ran
    assert 0 < len(new["c"]) < 40 and new["j"] == [] and len(new["k"]) == 0


def test_engine_cache_hits_happened(model, tok):
    """The scenario's h (same prompt as a) and i (b's prompt + 5) start from the prefix cache."""
    cache = create_state_cache(model=model, cache_level="prefix", max_cache_memory_gb=0.2, cache_first_message=True)
    looked = []
    original = cache.lookup

    def lookup(tokens):
        result = original(tokens)
        looked.append((len(tokens), result[0]))
        return result

    cache.lookup = lookup
    engine = RWKVEngine(model, tok, max_batch_size=2, prefill_chunk_size=8, state_cache=cache)

    async def run(prompt):
        q = await engine.add_request(str(len(looked)), prompt, {"max_tokens": 3, "temperature": 0})
        while engine.scheduler_core.has_pending_work():
            await engine.step()
        tokens = []
        while not q.empty():
            tokens += q.get_nowait().token_ids
        return tokens

    a = asyncio.run(run(ids(1, 3)))
    assert asyncio.run(run(ids(1, 3))) == a == reference(model, ids(1, 3), 3, EOS)
    b = ids(2, 21) + ids(8, 5)
    asyncio.run(run(ids(2, 21)))
    assert asyncio.run(run(b)) == reference(model, b, 3, EOS)
    assert looked[1] == (3, 3) and looked[3] == (26, 21)


def test_engine_failure_mid_decode_fails_everything_then_recovers(model, tok):
    """A step that fails after some layers already advanced the in-place states: every in-flight request
    (decoding, waiting, or between prefill and the decode batch) gets an error event, all slots are freed,
    and later requests are exact again."""
    engine = RWKVEngine(model, tok, max_batch_size=3, prefill_chunk_size=8)
    core = engine.scheduler_core
    block = model.blocks[1]
    original_block, original_sample = block.forward_with_state, core._sample
    fail = {"decode": False, "sample": False}

    def flaky_block(x, *args, **kwargs):
        if fail["decode"] and x.shape[1] == 1:
            fail["decode"] = False
            raise RuntimeError("injected decode failure")
        return original_block(x, *args, **kwargs)

    def flaky_sample(seqs, logits):
        if fail["sample"]:
            fail["sample"] = False
            raise RuntimeError("injected sampling failure")
        return original_sample(seqs, logits)

    async def collect(q):
        out, reason = [], None
        while reason is None:
            delta = await asyncio.wait_for(q.get(), 30)   # a lost request fails instead of hanging
            out += delta.token_ids
            reason = delta.finish_reason
        return out, reason

    async def run():
        block.forward_with_state = flaky_block
        core._sample = flaky_sample
        try:
            qs = [await engine.add_request(f"x{i}", ids(30 + i, 5), {"max_tokens": 50, "temperature": 0})
                  for i in range(4)]   # x3 waits for a slot
            for _ in range(4):
                await engine.step()
            fail["decode"] = True
            engine.start()
            results = [await collect(q) for q in qs]
            assert [r[1] for r in results] == ["error"] * 4
            assert all(len(r[0]) > 0 for r in results[:3]) and results[3][0] == []
            assert len(core.free_slots) == 3 and not core.has_pending_work()

            q = await engine.add_request("y", ids(40, 6), {"max_tokens": 3, "temperature": 0})
            fail["sample"] = True   # the prefill completes, then its first sample fails
            assert await collect(q) == ([], "error") and len(core.free_slots) == 3

            q = await engine.add_request("z", ids(41, 7), {"max_tokens": 12, "temperature": 0})
            assert await collect(q) == (reference(model, ids(41, 7), 12, EOS), "length")
        finally:
            engine.stop_background_loop()
            block.forward_with_state = original_block

    asyncio.run(run())


# ---------------------------------------------------------------------------------------------- sync scheduler
def run_sync(model, tok, compact):
    cache = create_state_cache(model=model, cache_level="prefix", max_cache_memory_gb=0.2, cache_first_message=True)
    core = SchedulerCore(model, tok, max_batch_size=3, max_batch_tokens=20, prefill_chunk_size=6,
                         state_cache=cache, compact_state=compact)
    plan = {0: [("s0", ids(20, 5), 14), ("s1", ids(21, 13), 6), ("s2", ids(22, 2), 20), ("s3", ids(23, 7), 9)],
            4: [("s4", ids(20, 5), 7), ("s5", ids(21, 13) + ids(24, 3), 11)],
            9: [("s6", ids(25, 1), 16)]}
    seqs = {}
    step = 0
    with torch.no_grad():
        while step <= max(plan) or core.has_pending_work():
            for name, prompt, n in plan.get(step, []):
                seqs[name] = SequenceState(seq_id=name, prompt_tokens=prompt, max_new_tokens=n, temperature=0.0,
                                           eos_token_id=EOS)
                core.add_sequence(seqs[name])
            core.step_sync()
            check_slots(core)
            step += 1
    assert len(core.free_slots) == core.max_batch_size
    return {name: s.generated_tokens for name, s in seqs.items()}, plan


def test_sync_scheduler_compact_equals_legacy_and_reference(model, tok):
    new, plan = run_sync(model, tok, True)
    old, _ = run_sync(model, tok, False)
    assert new == old
    for name, prompt, n in (a for step in plan.values() for a in step):
        assert new[name] == reference(model, prompt, n, EOS), name


def test_slot_moves_keep_states(model, tok):
    """Finishing a sequence moves the last one of the batch into its slot (one slot copy); joining moves
    (or swaps) a sequence to slot R. The states travel with their sequences."""
    core = SchedulerCore(model, tok, max_batch_size=5, compact_state=True)
    fill_slots(core, 3)
    before = {key: t.clone() for key, t in core.state_pool.items()}
    seqs = [SequenceState(seq_id=i, prompt_tokens=[1], slot_id=i, status=SeqStatus.RUNNING) for i in range(5)]
    core.slots = list(seqs)
    core.free_slots.clear()
    core.running_seqs = seqs[:3]
    core.prefilling_seqs = [seqs[3]]
    core.pending_seqs = [seqs[4]]
    core._finish_sequence(seqs[0])            # seqs[2] moves 2 -> 0
    assert [s.seq_id for s in core.running_seqs] == [2, 1] and seqs[2].slot_id == 0
    core.pending_seqs.remove(seqs[4])
    core._activate(seqs[4])                   # slot 2 is free: 4 -> 2
    core._complete_prefill(seqs[3])
    core._finish_sequence(seqs[1])            # seqs[4] moves 2 -> 1
    core._activate(seqs[3])                   # 3 -> 2
    check_slots(core)
    assert [s.seq_id for s in core.running_seqs] == [2, 4, 3]
    for s, origin in zip(core.running_seqs, [2, 4, 3]):
        for key in before:
            assert torch.equal(core.state_pool[key][:, s.slot_id], before[key][:, origin])
    core._finish_sequence(seqs[1])            # idempotent
    assert len(core.free_slots) == 2


# ---------------------------------------------------------------------------------------------- operators
def test_cpu_operator_inplace(model):
    from rwkvserve.models.rwkv7.operators import load_cpu_operator
    op = load_cpu_operator(64)
    g = torch.Generator().manual_seed(5)
    r, w, k, v, a, b = (torch.randn(2, 3, 128, generator=g) * 0.5 for _ in range(6))
    state = torch.randn(2, 2, 64, 64, generator=g)
    keep = state.clone()
    y, new = op(r, w, k, v, a, b, state=state, return_state=True)
    assert torch.equal(state, keep)
    y2, same = op(r, w, k, v, a, b, state=state, return_state=True, inplace=True)
    assert same is state and torch.equal(state, new) and torch.equal(y, y2)


def test_cuda_wrapper_copy_logic_with_a_fake_kernel():
    """The wkv7s wrapper: inplace writes the given (contiguous fp32) state with no copy, else into a private
    copy (and back when inplace); inputs are made contiguous. The fake kernel runs the CPU recurrence."""
    from rwkvserve.models.rwkv7.operators.wkv_cpu import RUN_CPU_RWKV7
    from rwkvserve.models.rwkv7.operators.wkv_loader import _inference_runner
    seen = []

    def kernel(B, T, C, H, state, r, w, k, v, a, b, y):
        assert state.is_contiguous() and state.dtype == torch.float32 and all(t.is_contiguous() for t in (r, y))
        seen.append(state.data_ptr())
        out, new = RUN_CPU_RWKV7(r.view(B, T, C), w.view(B, T, C), k.view(B, T, C), v.view(B, T, C),
                                 a.view(B, T, C), b.view(B, T, C), 64, state=state.view(B, H, 64, 64))
        state.copy_(new.view_as(state))
        y.copy_(out.view_as(y))

    run = _inference_runner({torch.float32: kernel}, 64)
    g = torch.Generator().manual_seed(6)
    r, w, k, v, a, b = (torch.randn(2, 4, 128, generator=g) * 0.5 for _ in range(6))
    state = torch.randn(2, 2, 64, 64, generator=g)
    keep = state.clone()
    y_ref, s_ref = RUN_CPU_RWKV7(r, w, k, v, a, b, 64, state=keep)

    y, s = run(r, w, k, v, a, b, state=state, return_state=True)
    assert torch.equal(state, keep) and seen[-1] != state.data_ptr() and torch.equal(s, s_ref)
    y, s = run(r, w, k, v, a, b, state=state, return_state=True, inplace=True)
    assert s is state and seen[-1] == state.data_ptr() and torch.equal(state, s_ref) and torch.equal(y, y_ref)

    pool = torch.stack([keep, keep], dim=1)[:, 0]   # non-contiguous view: private copy, written back
    assert not pool.is_contiguous() and torch.equal(pool, keep)
    y, s = run(r, w, k, v, a, b, state=pool, return_state=True, inplace=True)
    assert s is pool and seen[-1] != pool.data_ptr() and torch.equal(pool, s_ref)
    y2 = run(r.transpose(0, 1).contiguous().transpose(0, 1), w, k, v, a, b, state=keep)   # strided input
    assert torch.equal(y2, y_ref)


def test_operator_namespaces_are_package_and_head_size_specific():
    from rwkvserve.models.rwkv7.operators.wkv_loader import op_namespace
    names = {op_namespace(kind, n) for kind in ("wkv7s", "wind_backstepping") for n in (32, 64)}
    assert len(names) == 4 and all(n.startswith("rwkvserve_") for n in names)
    assert not names & {"wkv7s_custom", "wind_backstepping"}   # the official / rwkvtune names


# ---------------------------------------------------------------------------------------------- sampling
@pytest.fixture
def small_vocab():
    saved = getattr(TokenSampler, "_max_valid_token_id", None)
    TokenSampler._max_valid_token_id = 9          # ids 10, 11 banned
    yield
    TokenSampler._max_valid_token_id = saved


def test_sample_rows_greedy_equals_sample(small_vocab):
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(16, 12, generator=g) * 3
    logits[3, 11] = 50                            # banned token: never chosen
    biases = [None] * 16
    biases[5] = {"2": 100.0, "7": -3}
    temps = [0.0] * 16
    rows = TokenSampler.sample_rows(logits, temps, [1.0] * 16, [0] * 16, biases).tolist()
    one = [TokenSampler.sample(logits[i], temperature=0, logit_bias=biases[i])[0] for i in range(16)]
    assert rows == one and rows[5] == 2 and rows[3] != 11
    # mixed batch: greedy rows unchanged, the logits are not modified
    keep = logits.clone()
    temps[1] = temps[8] = 0.9
    mixed = TokenSampler.sample_rows(logits, temps, [1.0] * 16, [0] * 16, biases).tolist()
    assert all(mixed[i] == one[i] for i in range(16) if temps[i] == 0) and torch.equal(logits, keep)


@pytest.mark.parametrize("temperature,top_p,top_k,bias", [
    (0.7, 1.0, 0, None), (1.3, 0.8, 0, None), (1.0, 1.0, 3, None), (0.9, 0.5, 4, None),   # top-k wins over top-p
    (1.0, 0.95, 0, {"1": 2.5, "4": -100}), (0.5, 0.3, 0, None)])
def test_sample_rows_same_distribution_as_sample(small_vocab, temperature, top_p, top_k, bias):
    logits = torch.tensor([1.0, 0.5, 2.0, -1.0, 1.5, 0.0, 0.7, 2.2, -0.3, 1.1, 9.0, 9.0])
    n = 6000
    torch.manual_seed(11)
    old = torch.bincount(torch.tensor([TokenSampler.sample(logits, temperature, top_p, top_k, bias)[0]
                                       for _ in range(n)]), minlength=12).float() / n
    torch.manual_seed(12)
    new = torch.bincount(TokenSampler.sample_rows(logits.expand(n, 12), [temperature] * n, [top_p] * n,
                                                  [top_k] * n, [bias] * n), minlength=12).float() / n
    assert new[10:].sum() == 0 and old[10:].sum() == 0
    assert (old == 0).tolist() == (new == 0).tolist()          # same support (top-k / top-p cut)
    assert (old - new).abs().sum() / 2 < 0.03                   # total variation (sampling noise ~0.01)


# ---------------------------------------------------------------------------------------------- CUDA-graph decode
def test_graph_sizes_and_padding_room():
    from rwkvserve.inference.cuda_graph import graph_sizes, pad_slots, parse_sizes
    assert graph_sizes(4) == [1, 2, 3, 4] and pad_slots([1, 2, 3, 4]) == 0
    sizes = graph_sizes(64)
    assert sizes[:8] == list(range(1, 9)) and sizes[-3:] == [48, 56, 64] and pad_slots(sizes) == 7
    assert graph_sizes(100)[-3:] == [80, 96, 100] and pad_slots(graph_sizes(128)) == 15
    assert graph_sizes(1000)[-1] == 256                       # above the ladder: eager
    assert graph_sizes(64, [1, 2, 4, 8, 16, 32, 64, 128]) == [1, 2, 4, 8, 16, 32, 64]
    assert pad_slots([1, 2, 4, 8, 16, 32, 64]) == 31 and pad_slots([4, 8]) == 3
    assert parse_sizes("1, 2,8") == [1, 2, 8] and parse_sizes("") is None
    with pytest.raises(ValueError):
        graph_sizes(4, [8])
    # "all": one graph per size, no padding
    assert parse_sizes("all") == "all" and parse_sizes(" ALL ") == "all"
    assert graph_sizes(128, "all") == list(range(1, 129)) and pad_slots(graph_sizes(128, "all")) == 0
    with pytest.raises(ValueError):
        graph_sizes(4, "some")


def test_all_sizes_graphs_share_one_output_buffer(model, tok):
    """sizes="all": a graph per batch size 1..max_batch_size, no padding slots, every graph's logits are rows of one
    shared buffer; the engine scenario gives the eager tokens."""
    eager, _, _ = run_engine(model, tok, True)
    graph, _, _ = run_engine(model, tok, True, **graph_engine_kwargs("all"))
    core = run_engine.last.scheduler_core
    assert graph == eager
    graphs = core.graphs
    assert sorted(graphs.graphs) == [1, 2, 3, 4] and core.pool_slots == 4
    assert graphs.out.shape == (4, model.head.out_features)
    for size, (_, out) in graphs.graphs.items():
        assert out.data_ptr() == graphs.out.data_ptr() and out.shape[0] == size


def graph_engine_kwargs(sizes):
    from rwkvserve.inference.cuda_graph import EagerBackend
    return {"cuda_graph": True, "cuda_graph_sizes": sizes, "graph_backend": EagerBackend()}


@pytest.mark.parametrize("sizes", [[1, 2, 4], [3], [4]])   # padding 0/1, eager above 3, padding up to 3
def test_engine_cuda_graph_equals_eager(model, tok, sizes):
    """The scenario (joins, finishes, aborts, cache hits, a caller state) through graph replays: same greedy tokens
    as eager decoding; padding rows ran (pool slots beyond max_batch_size exist) and held slots stayed intact
    (check_slots every step; any corruption would change the tokens)."""
    eager, finish_eager, _ = run_engine(model, tok, True)
    graph, finish_graph, _ = run_engine(model, tok, True, **graph_engine_kwargs(sizes))
    core = run_engine.last.scheduler_core
    assert graph == eager and finish_graph == finish_eager
    assert core.graphs.replays > 20 and sorted(core.graphs.graphs) == sizes
    assert core.pool_slots == 4 + max(b - a - 1 for a, b in zip([0] + sizes[:-1], sizes))


def test_graph_padding_moves_held_slots_out_of_the_way(model, tok):
    """A prefilling sequence sitting in the padding rows is moved above them (state intact) before the replay; the
    graph step's logits and states equal an eager step on the same states."""
    from rwkvserve.inference.cuda_graph import EagerBackend
    core = SchedulerCore(model, tok, max_batch_size=4, cuda_graph=True, cuda_graph_sizes=[4],
                         graph_backend=EagerBackend())
    ref = SchedulerCore(model, tok, max_batch_size=4)
    assert core.pool_slots == 7
    fill_slots(core, 8)
    for key in ref.state_pool:
        ref.state_pool[key].copy_(core.state_pool[key][:, :4])
    run = SequenceState(seq_id="r", prompt_tokens=[1], last_token_id=4000, slot_id=0, status=SeqStatus.RUNNING)
    pre = SequenceState(seq_id="p", prompt_tokens=[1, 2], slot_id=2, status=SeqStatus.PREFILLING)
    core.running_seqs, core.prefilling_seqs = [run], [pre]
    core.slots[0], core.slots[2] = run, pre
    core.free_slots = collections.deque([1, 3, 4, 5, 6])
    held = {key: t[:, 2].clone() for key, t in core.state_pool.items()}
    ref_run = SequenceState(seq_id="r", prompt_tokens=[1], last_token_id=4000, slot_id=0)
    ref.running_seqs = [ref_run]
    with torch.no_grad():
        logits = core._decode_logits([run])
        expected = ref._decode_logits([ref_run])
    assert pre.slot_id == 6 and core.slots[6] is pre and core.slots[2] is None
    check_slots(core)
    for key in held:
        assert torch.equal(core.state_pool[key][:, 6], held[key]), key
        # rows of a 4-row step vs a 1-row step: CPU BLAS takes another path for one row (~1e-6 apart)
        assert torch.allclose(core.state_pool[key][:, 0], ref.state_pool[key][:, 0], rtol=1e-5, atol=1e-4), key
    assert logits.shape == expected.shape and torch.allclose(logits, expected, rtol=1e-5, atol=1e-5)
    assert int(logits.argmax()) == int(expected.argmax())


def test_graphs_fall_back_to_eager_when_the_pool_moves(model, tok):
    from rwkvserve.inference.cuda_graph import EagerBackend
    core = SchedulerCore(model, tok, max_batch_size=2, cuda_graph=True, graph_backend=EagerBackend())
    assert core.graphs.size_for(1) == 1 and core.graphs.size_for(3) is None
    core.state_pool = {k: v.clone() for k, v in core.state_pool.items()}   # e.g. re-initialised
    assert core.graphs.size_for(1) is None and not core.graphs.graphs
    seq = SequenceState(seq_id=0, prompt_tokens=[1], last_token_id=17, slot_id=0)
    core.running_seqs = [seq]
    with torch.no_grad():
        assert core._decode_logits([seq]).shape == (1, 65536)   # eager
    with pytest.raises(RuntimeError):
        core.graphs.capture()    # a sequence holds a slot... (running_seqs is not empty)
    core.running_seqs = []
    core.graphs.capture()
    assert core.graphs.size_for(2) == 2


def test_cuda_graph_needs_compact_layout_and_a_device(model, tok):
    with pytest.raises(ValueError):
        SchedulerCore(model, tok, max_batch_size=2, compact_state=False, cuda_graph=True)
    with pytest.raises(ValueError):
        SchedulerCore(model, tok, max_batch_size=2, cuda_graph=True)   # CPU without a test backend


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gpu_graph_replay_is_bitwise_eager(model, tok, dtype):
    """Real torch.cuda.CUDAGraph capture: at every captured size one replay gives the same logits and states as the
    eager step, bit for bit; and the engine scenario gives the same greedy tokens with graphs as without."""
    import copy
    gpu = copy.deepcopy(model).to("cuda", dtype)
    sizes = [1, 2, 3, 4]
    graph = SchedulerCore(gpu, tok, max_batch_size=4, cuda_graph=True, cuda_graph_sizes=sizes)
    eager = SchedulerCore(gpu, tok, max_batch_size=4)
    for size in sizes:
        g = torch.Generator(device="cuda").manual_seed(size)
        for key, t in eager.state_pool.items():
            t.copy_(torch.randn(t.shape, generator=g, device="cuda").to(t.dtype))
            graph.state_pool[key][:, :4].copy_(t)
        tokens = ids(size, size)
        seqs = [[SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i) for i, t in enumerate(tokens)]
                for _ in range(2)]
        graph.running_seqs, eager.running_seqs = seqs
        with torch.no_grad():
            a = graph._decode_logits(seqs[0]).clone()
            b = eager._decode_logits(seqs[1])
        torch.cuda.synchronize()
        assert torch.equal(a, b), size
        for key in eager.state_pool:
            assert torch.equal(graph.state_pool[key][:, :size], eager.state_pool[key][:, :size]), (size, key)
    graph.running_seqs, eager.running_seqs = [], []
    assert graph.graphs.replays == len(sizes)

    out_graph, _, _ = run_engine(gpu, tok, True, cuda_graph=True, cuda_graph_sizes=[1, 2, 4])
    out_eager, _, _ = run_engine(gpu, tok, True)
    assert out_graph == out_eager


# ---------------------------------------------------------------------------------------------- fused decode ops
def _fused_flags(model):
    from rwkvserve.models.rwkv7.model import RWKV7ChannelMix, RWKV7TimeMix
    return {m.fused_decode for m in model.modules() if isinstance(m, (RWKV7TimeMix, RWKV7ChannelMix))}


def test_fused_decode_option_sets_the_layers_and_cpu_stays_eager(model, tok):
    """fused_decode=True marks the layers; on CPU (and for fp32) the decode keeps the eager ops, same results."""
    import copy
    cpu = copy.deepcopy(model)
    plain = SchedulerCore(cpu, tok, max_batch_size=3, fused_decode=False)
    assert _fused_flags(cpu) == {False}
    fill_slots(plain, 5)
    seqs = [SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i) for i, t in enumerate(ids(5, 3))]
    plain.running_seqs = seqs
    with torch.no_grad():
        a = plain._decode_logits(seqs).clone()
    states_a = {k: v.clone() for k, v in plain.state_pool.items()}
    fused = SchedulerCore(cpu, tok, max_batch_size=3, fused_decode=True)
    assert _fused_flags(cpu) == {True}
    fill_slots(fused, 5)
    fused.running_seqs = seqs
    with torch.no_grad():
        b = fused._decode_logits(seqs)
    assert torch.equal(a, b)
    assert all(torch.equal(states_a[k], fused.state_pool[k]) for k in states_a)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("graph", [False, True])
def test_gpu_fused_decode_is_bitwise_eager(model, tok, graph):
    """bf16 on the GPU: decode steps with the fused element-wise ops (torch.compile; with graph=True captured in CUDA
    graphs, padded sizes included) give the same logits and states as the unfused eager decode, bit for bit, over
    several greedy steps at several batch sizes; and the engine scenario gives the same greedy tokens."""
    import copy
    gpu = copy.deepcopy(model).to("cuda", torch.bfloat16)
    sizes = [1, 2, 4]
    cand = SchedulerCore(gpu, tok, max_batch_size=4, cuda_graph=graph, cuda_graph_sizes=sizes if graph else None,
                         fused_decode=True)
    ref = SchedulerCore(gpu, tok, max_batch_size=4, fused_decode=False)
    for batch in (1, 3, 4):
        g = torch.Generator(device="cuda").manual_seed(batch)
        for key, t in ref.state_pool.items():
            t.copy_(torch.randn(t.shape, generator=g, device="cuda").to(t.dtype))
            cand.state_pool[key][:, :4].copy_(t)
        seqs = [[SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i)
                 for i, t in enumerate(ids(batch, batch))] for _ in range(2)]
        cand.running_seqs, ref.running_seqs = seqs
        for _ in range(6):
            with torch.no_grad():
                for m in gpu.modules():
                    if hasattr(m, "fused_decode"):
                        m.fused_decode = True
                a = cand._decode_logits(seqs[0]).clone()
                for m in gpu.modules():
                    if hasattr(m, "fused_decode"):
                        m.fused_decode = False
                b = ref._decode_logits(seqs[1])
            assert torch.equal(a, b), batch
            for s0, s1, t in zip(seqs[0], seqs[1], b.argmax(-1).tolist()):
                s0.last_token_id = s1.last_token_id = t
        for key in ref.state_pool:
            assert torch.equal(cand.state_pool[key][:, :batch], ref.state_pool[key][:, :batch]), (batch, key)
    cand.running_seqs, ref.running_seqs = [], []
    if graph:
        assert cand.graphs.replays == 3 * 6

    kwargs = {"cuda_graph": True, "cuda_graph_sizes": [1, 2, 4]} if graph else {}
    out_fused, _, _ = run_engine(gpu, tok, True, fused_decode=True, **kwargs)
    out_eager, _, _ = run_engine(gpu, tok, True, fused_decode=False)
    assert out_fused == out_eager


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_all_sizes_graphs_bitwise_eager_over_steps(model, tok):
    """Real CUDA graphs with sizes="all" (no padding): for every batch size 1..16, 50 greedy steps of graph replays
    give the same logits as eager steps, bit for bit, and the same states."""
    import copy
    gpu = copy.deepcopy(model).to("cuda", torch.bfloat16)
    graph = SchedulerCore(gpu, tok, max_batch_size=16, cuda_graph=True, cuda_graph_sizes="all")
    eager = SchedulerCore(gpu, tok, max_batch_size=16)
    assert graph.graphs.sizes == list(range(1, 17)) and graph.pool_slots == 16
    for batch in range(1, 17):
        g = torch.Generator(device="cuda").manual_seed(batch)
        for key, t in eager.state_pool.items():
            t.copy_(torch.randn(t.shape, generator=g, device="cuda").to(t.dtype))
            graph.state_pool[key].copy_(t)
        seqs = [[SequenceState(seq_id=i, prompt_tokens=[1], last_token_id=t, slot_id=i)
                 for i, t in enumerate(ids(batch, batch))] for _ in range(2)]
        graph.running_seqs, eager.running_seqs = seqs
        for step in range(50):
            with torch.no_grad():
                a = graph._decode_logits(seqs[0]).clone()
                b = eager._decode_logits(seqs[1])
            assert torch.equal(a, b), (batch, step)
            for s0, s1, t in zip(seqs[0], seqs[1], b.argmax(-1).tolist()):
                s0.last_token_id = s1.last_token_id = t
        for key in eager.state_pool:
            assert torch.equal(graph.state_pool[key][:, :batch], eager.state_pool[key][:, :batch]), (batch, key)
    graph.running_seqs, eager.running_seqs = [], []
    assert graph.graphs.replays == 16 * 50
