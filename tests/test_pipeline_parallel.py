"""Pipeline (layer-split) parallelism (rwkvserve.models.rwkv7.pipeline), on CPU.

Every stage "device" is the CPU here, so these tests check the logic of the split against the unsplit model, bit for
bit: which layer and which state lives on which stage, that x and v_first cross every boundary exactly once per
forward (a counted hook), the per-stage state pools and slot moves, State Cache loads, per-stage CUDA graphs (with the
eager stand-in backend), the vision reader's image contexts mirrored per stage (state-channel injections of later
layers, the image-position LoRA, the question pass's hidden states), data-parallel workers with pipeline stages and the
CLI. Device placement itself is checked with a "meta" last stage: an op that mixes a CPU tensor with a meta tensor
raises, so a missing transfer (x, v_first, a layer's state, a mask, an injection) fails there. Real GPUs: the tests at
the end (two CUDA devices) and benchmarks/pp_check.py.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_pipeline_parallel.py
"""
import asyncio
import json
import shutil
import sys
import threading

import pytest
import torch

import dp_helpers
from rwkvserve.api.model_manager import LoRAModuleSpec, ModelConfig, ModelManager
from rwkvserve.api.protocol import ChatCompletionRequest, ChatMessage, ErrorResponse
from rwkvserve.engine.core import RWKVEngine
from rwkvserve.engine.data_parallel import DataParallelEngine, visible_devices
from rwkvserve.inference.cuda_graph import EagerBackend
from rwkvserve.inference.scheduler_core import SchedulerCore, SequenceState
from rwkvserve.inference.state_cache import create_state_cache
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner, official_tokenizer
from rwkvserve.models import AutoModel
from rwkvserve.models.configuration import RWKVConfig
from rwkvserve.models.rwkv7.image_context import ImageContext
from rwkvserve.models.rwkv7.model import RWKV7Model
from rwkvserve.models.rwkv7.pipeline import PipelinePlan, apply_pipeline, check_placement, split_layers

from test_fast_decode import EOS, engine_plan, ids, reference, run_engine
from test_vision_reader_serving import (C, D_VIS, IMG_A, IMG_B, L, FakeTower, _valid, data_url, image_part,
                                        load_official, make_reader, official_state_dict, text_part)

IMG_C = data_url(40, 96, 12)
CACHE = {"cache_level": "prefix", "max_cache_memory_gb": 0.5, "cache_first_message": False}


# ---------------------------------------------------------------------------------------------- fixtures
def tiny_state_dict(n_layer=L):
    """The test_fast_decode recipe (large time-mix weights, slow decay) with ``n_layer`` layers."""
    torch.manual_seed(0)
    cfg = RWKVConfig(n_layer=n_layer, n_embd=C, vocab_size=65536, head_size_a=64, dim_att_lora=32, dim_gate_lora=32,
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
        tok = official_tokenizer()
        for i in [0, 261] + [i for i, b in tok.idx2token.items() if not _valid(b)]:   # outputs run to max_tokens
            src.head.weight[i] = 0
    return src.state_dict()


@pytest.fixture(scope="module")
def text_dir(tmp_path_factory):
    """A serving directory (official .pth layout, the bundled vocabulary) of a 4-layer model."""
    path = tmp_path_factory.mktemp("pp_text") / "model"
    path.mkdir()
    torch.save(tiny_state_dict(), path / "model.pth")
    shutil.copy(dp_helpers_vocab(), path)
    return path


def dp_helpers_vocab():
    from test_data_parallel import VOCAB
    return VOCAB


def load(text_dir, devices=None, layers=None):
    model = AutoModel.from_pretrained(str(text_dir / "model.pth"), device="cpu", dtype="fp32").eval()
    model.requires_grad_(False)
    if devices:
        apply_pipeline(model, devices, layers)
    return model


@pytest.fixture(scope="module")
def ref(text_dir):
    return load(text_dir)


@pytest.fixture(scope="module")
def tok():
    return official_tokenizer()


SPLITS = [(["cpu", "cpu"], [2, 2]), (["cpu", "cpu", "cpu"], [1, 2, 1]), (["cpu", "cpu"], [3, 1])]


@pytest.fixture(scope="module", params=SPLITS, ids=["2x2", "1-2-1", "3-1"])
def pp(request, text_dir):
    devices, layers = request.param
    return load(text_dir, devices, layers)


def equal_states(a, b):
    return len(a) == len(b) and all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)


# ---------------------------------------------------------------------------------------------- the split
def test_split_layers_balances_parameter_bytes():
    assert split_layers([1] * 4, 2) == [2, 2]
    assert split_layers([1] * 24, 2, 2.7, 2.7) == [12, 12]
    assert split_layers([1] * 5, 2, first_extra=3) == [1, 4]       # a heavy first device takes fewer layers
    assert split_layers([1] * 61, 4, 1.3, 1.3) in ([15, 16, 16, 14], [15, 16, 15, 15], [15, 15, 16, 15])
    layers = split_layers([1] * 61, 4, 1.3, 1.3)
    assert sum(layers) == 61 and max(n + 1.3 * (i in (0, 3)) for i, n in enumerate(layers)) <= 16.3
    with pytest.raises(ValueError, match="non-empty"):
        split_layers([1, 1], 3)


def test_apply_pipeline_places_every_part(text_dir):
    model = load(text_dir)
    plan = apply_pipeline(model, ["cpu", "cpu"])   # default split: balanced by bytes
    assert model.pipeline is plan and plan.layers == [2, 2] and plan.n_stages == 2
    assert plan.layer_stage == [0, 0, 1, 1] and plan.layer_local == [0, 1, 0, 1]
    assert plan.describe() == {"devices": ["cpu", "cpu"], "layers": [2, 2], "ranges": [[0, 1], [2, 3]]}
    with pytest.raises(ValueError, match="already split"):
        apply_pipeline(model, ["cpu", "cpu"])
    for layers, match in (([1, 2], "add up to"), ([4, 0], "at least one layer"), ([4], "pipeline devices")):
        with pytest.raises(ValueError, match=match):
            apply_pipeline(load(text_dir), ["cpu", "cpu"], layers)
    with pytest.raises(ValueError, match="at least two stages"):
        PipelinePlan(["cpu"], [4])


def test_placement_on_a_meta_stage(text_dir):
    """Stage 1 on the meta device: every part lands where the plan says (check_placement), and a forward through the
    split model never mixes devices: x and v_first cross the boundary, every state is on its layer's device."""
    model = load(text_dir, ["cpu", "meta"], [1, 3])
    plan = model.pipeline
    assert model.emb.weight.device.type == "cpu" and model.head.weight.device.type == "meta"
    assert [next(b.parameters()).device.type for b in model.blocks] == ["cpu", "meta", "meta", "meta"]
    check_placement(model)
    model.blocks[2].ffn.key.to_empty(device="cpu")   # a stray CPU weight in a meta stage is caught
    with pytest.raises(RuntimeError, match="blocks.2.ffn.key.weight is on cpu"):
        check_placement(model)
    model = load(text_dir, ["cpu", "meta"], [1, 3])
    plan = model.pipeline
    with torch.no_grad():
        logits, states = model.forward_with_state(torch.tensor([ids(1, 7)]), None)
        assert logits.device.type == "meta" and logits.shape == (1, 7, 65536)
        assert [s["att_kv"].device.type for s in states] == ["cpu", "meta", "meta", "meta"]
        assert [s["att_x_prev"].device.type for s in states] == ["cpu", "meta", "meta", "meta"]
        before = plan.transfers
        logits, states = model.forward_with_state(torch.tensor([ids(2, 3)]), states)   # continues from them
        assert plan.transfers - before == 2 and logits.device.type == "meta"
        assert model(torch.tensor([ids(3, 4)])).device.type == "meta"


def test_serving_pool_on_a_meta_stage(text_dir, tok):
    """The scheduler's stage pools, slot loads and in-place forwards keep every layer's state on its device."""
    model = load(text_dir, ["cpu", "meta"], [2, 2])
    core = SchedulerCore(model, tok, max_batch_size=3)
    assert core.state_pool is None and len(core.stage_pools) == 2
    assert [t.device.type for t in core.stage_pools[0].values()] == ["cpu"] * 3
    assert [t.device.type for t in core.stage_pools[1].values()] == ["meta"] * 3
    assert core.stage_pools[1]["att_kv"].shape == (2, 3, 2, 64, 64)
    with torch.no_grad():
        _, state = load(text_dir).forward_with_state(torch.tensor([ids(4, 5)]), None)
    core._load_state_to_slot(1, [{k: v[0] for k, v in layer.items()} for layer in state])
    assert torch.equal(core.stage_pools[0]["att_kv"][1, 1], state[1]["att_kv"][0])
    seq = SequenceState(seq_id="s", prompt_tokens=ids(5, 6))
    seq.slot_id = 1
    with torch.no_grad():
        final_x = core._prefill_forward([(seq, seq.prompt_tokens)])
        assert final_x.device.type == "meta"
        other = SequenceState(seq_id="t", prompt_tokens=ids(6, 6))
        other.slot_id = 0
        final_x = core._prefill_forward([(seq, seq.prompt_tokens), (other, other.prompt_tokens)])   # gathered
        assert final_x.device.type == "meta"


# ---------------------------------------------------------------------------------------------- model passes
def test_model_passes_equal_the_unsplit_model(ref, pp):
    plan = pp.pipeline
    x = torch.tensor([ids(10, 9), ids(11, 9)])
    with torch.no_grad():
        assert torch.equal(pp(x), ref(x))
        assert torch.equal(pp(x, logits_to_keep=2), ref(x, logits_to_keep=2))
        before = plan.transfers
        la, sa = ref.forward_with_state(x[:, :5], None)
        lb, sb = pp.forward_with_state(x[:, :5], None)
        assert plan.transfers - before == 2 * (plan.n_stages - 1)   # x and v_first, once per boundary
        assert torch.equal(la, lb) and equal_states(sa, sb)
        la, sa = ref.forward_with_state(x[:, 5:], sa)
        lb, sb = pp.forward_with_state(x[:, 5:], sb)
        assert torch.equal(la, lb) and equal_states(sa, sb)
        emb = ref.emb(x)
        assert torch.equal(pp.forward_from_embeddings(emb, return_hidden=True),
                           ref.forward_from_embeddings(emb, return_hidden=True))
        assert torch.equal(pp.forward_from_embeddings(emb, logits_to_keep=1),
                           ref.forward_from_embeddings(emb, logits_to_keep=1))
        assert [s["att_kv"].shape for s in pp.init_state(3)] == [s["att_kv"].shape for s in ref.init_state(3)]
        outs, states = pp.forward_batch_dynamic([ids(1, 4), ids(2, 7)], full_output=True)
        want, want_states = ref.forward_batch_dynamic([ids(1, 4), ids(2, 7)], full_output=True)
        assert all(torch.equal(a, b) for a, b in zip(outs, want)) and equal_states(states, want_states)


def lora_context(cls, n_layer, mask, inject_layers, seed=5, collect=False):
    from rwkvtune.vision.reader.modules import ImageLoRA
    torch.manual_seed(seed)
    lora = ImageLoRA(n_layer, C, 4 * C, rank=4)
    with torch.no_grad():
        for name, p in lora.named_parameters():
            if name.startswith("B_") or name in ("w0", "a0"):
                p.normal_(std=0.05)
    B, T = mask.shape
    g = torch.Generator().manual_seed(seed)
    inject = {layer: torch.randn(B, T, C, generator=g) * 0.3 * mask[..., None] for layer in inject_layers}
    kwargs = {"collect": True} if collect else {}
    return cls(mask=mask, lora=lora, inject=inject, **kwargs), lora


@pytest.mark.parametrize("which", ["rwkvserve", "rwkvtune"])
def test_image_contexts_are_mirrored_per_stage(ref, pp, which):
    """Image-position LoRA, state-channel injections in every stage and collected hidden states (both ImageContext
    implementations: the serving final pass uses rwkvserve's, the reader's question passes rwkvtune's): bit-identical
    to the unsplit model; the hidden states come back on the first device."""
    if which == "rwkvserve":
        cls = ImageContext
    else:
        from rwkvtune.models.rwkv7.image_context import ImageContext as cls
    mask = torch.zeros(2, 10, dtype=torch.bool)
    mask[0, 2:6] = mask[1, 4:9] = True
    x = ref.emb(torch.tensor([ids(20, 10), ids(21, 10)]))
    with torch.no_grad():
        ctx_a, lora = lora_context(cls, L, mask, (0, 1, 3), collect=True)
        ctx_b = lora_context(cls, L, mask, (0, 1, 3), collect=True)[0]
        ctx_b.lora = lora   # one module for both (the stage copies come from it)
        ha = ref.forward_from_embeddings(x, img=ctx_a, return_hidden=True)
        hb = pp.forward_from_embeddings(x, img=ctx_b, return_hidden=True)
        assert torch.equal(ha, hb) and len(ctx_b.hidden) == L
        assert all(torch.equal(a, b) and b.device == pp.pipeline.first for a, b in zip(ctx_a.hidden, ctx_b.hidden))
        ctx_a, _ = lora_context(cls, L, mask, (1, 3))
        ctx_b, _ = lora_context(cls, L, mask, (1, 3))
        ctx_a.lora = ctx_b.lora = lora
        la, sa = ref.forward_from_embeddings_with_state(x, None, ctx_a, logits_to_keep=1)
        lb, sb = pp.forward_from_embeddings_with_state(x, None, ctx_b, logits_to_keep=1)
        assert torch.equal(la, lb) and equal_states(sa, sb)
        no_lora, _ = lora_context(cls, L, mask, (1, 3))
        no_lora.lora.B_r.zero_()   # not vacuous: the LoRA changes the result
        assert not torch.equal(ref.forward_from_embeddings_with_state(x, None, no_lora, logits_to_keep=1)[0], la)


def held_tensors(value, path="", seen=None):
    """(path, tensor) of every tensor an object holds, through attributes, dicts, lists and tuples; not into modules
    (what a stage's stand-in of a module keeps besides its own copies is the module itself)."""
    seen = set() if seen is None else seen
    if torch.is_tensor(value):
        yield path, value
    elif id(value) not in seen and not isinstance(value, torch.nn.Module):
        seen.add(id(value))
        items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, (list, tuple)) \
            else vars(value).items() if hasattr(value, "__dict__") else \
            [(n, getattr(value, n)) for n in getattr(type(value), "__slots__", ())]
        for k, v in items:
            yield from held_tensors(v, f"{path}.{k}", seen)


@pytest.mark.parametrize("which", ["rwkvserve", "rwkvtune"])
def test_a_later_stage_gets_every_tensor_of_the_context_on_its_device(text_dir, which):
    """Masks, positions, caches, injections and both adapters: nothing a later stage computes with stays behind on the
    first device (with all stages on one CPU, a forward would not notice)."""
    if which == "rwkvserve":
        cls = ImageContext
    else:
        from rwkvtune.models.rwkv7.image_context import ImageContext as cls
    plan = load(text_dir, ["cpu", "meta"], [2, 2]).pipeline
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, 1:4] = mask[1, 2:3] = True
    one, lora = lora_context(cls, L, mask, (0, 3), collect=True)
    ctx = cls(mask=mask, lora=lora, inject=one.inject, collect=True, mask2=~mask, lora2=lora_context(cls, L, mask, (0,), seed=6)[1])
    x = torch.randn(2, 6, C)
    ctx.offset("w0", 1, ctx.linear("k", 1, x, x))   # fills the caches on the first device
    stage = plan.stage_context(ctx, 1)
    held = dict(held_tensors(stage))
    assert len(held) > 20 and {t.device.type for t in held.values()} == {"meta"}, \
        [k for k, t in held.items() if t.device.type != "meta"]
    with torch.no_grad():
        ctx.linear("r", 0, x, x.clone())   # a pass starts with the first stage's layers
        x = x.to("meta")
        for name in ("r", "k", "v", "o"):
            assert stage.linear(name, 3, x, x).shape == x.shape
    assert stage.offset("w0", 3, stage.offset("a0", 3, stage.entry(3, x))).device.type == "meta"
    assert stage.hidden is ctx.hidden and list(stage.inject) == [3]


def test_stage_context_copies_only_its_layers_and_caches_the_lora(text_dir):
    model = load(text_dir, ["cpu", "meta"], [2, 2])
    plan = model.pipeline
    mask = torch.zeros(1, 6, dtype=torch.bool)
    mask[0, 1:4] = True
    ctx, lora = lora_context(ImageContext, L, mask, (0, 3))
    stage = plan.stage_context(ctx, 1)
    assert stage is not ctx and ctx.mask.device.type == "cpu" and stage.mask.device.type == "meta"
    assert list(stage.inject) == [3] and stage.inject[3].device.type == "meta" and list(ctx.inject) == [0, 3]
    proxy = stage.lora
    assert proxy.A_r[2].device.type == "meta" and proxy.w0[3].shape == (C,) and proxy.scale == 1.0
    with pytest.raises(IndexError, match="not in this pipeline stage"):
        proxy.A_r[1]
    y = proxy.delta("k", 3, torch.zeros(1, 6, C, device="meta"))
    assert y.device.type == "meta" and y.shape == (1, 6, C)
    assert plan.stage_context(ctx, 1).lora is proxy          # cached per stage
    lora.scale = 0.5
    assert proxy.scale == 0.5                                 # read from the module
    with torch.no_grad():
        lora.A_r.add_(1)                                       # weights changed in place: rebuilt
    assert plan.stage_context(ctx, 1).lora is not proxy
    with torch.no_grad():
        logits, _ = model.forward_from_embeddings_with_state(model.emb(torch.tensor([ids(3, 6)])), None, ctx)
    assert logits.device.type == "meta"


# ---------------------------------------------------------------------------------------------- serving engine
@pytest.mark.parametrize("cache_level", ["prefix", "none"])
def test_engine_greedy_outputs_equal_the_unsplit_model(ref, pp, tok, cache_level):
    """The test_fast_decode scenario (requests joining and finishing at different steps, more requests than slots,
    chunked prefill, full and partial State Cache hits, a caller-prefilled state, logit_bias, aborts while waiting /
    prefilling / decoding), with slot invariants checked every step: the same tokens as one device."""
    want, finish_want, _ = run_engine(ref, tok, True, cache_level)
    before = pp.pipeline.transfers
    got, finish_got, _ = run_engine(pp, tok, True, cache_level)
    assert got == want and finish_got == finish_want
    engine = run_engine.last
    core = engine.scheduler_core
    assert engine.pipeline is pp.pipeline and core.state_pool is None and engine.state_pool is None
    assert [pool["att_kv"].shape[0] for pool in core.stage_pools] == pp.pipeline.layers
    assert pp.pipeline.transfers > before
    assert len(got["a"]) == 30 and len(got["m"]) == 33    # not vacuous
    plan, _ = engine_plan(pp)
    prompt = next(a for a in plan[0] if a[1] == "a")[2]
    assert got["a"] == reference(ref, prompt, 30, EOS)


def test_engine_state_cache_with_pipeline(ref, pp, tok):
    """A cached state goes back to each layer's device; slot backups are per layer, bit for bit the unsplit ones."""
    cache = create_state_cache(model=pp, cache_level="prefix", max_cache_memory_gb=0.2, cache_first_message=False)
    assert cache.layer_devices == [pp.pipeline.layer_device(i) for i in range(L)]
    core = SchedulerCore(pp, tok, max_batch_size=2, state_cache=cache)
    ref_core = SchedulerCore(ref, tok, max_batch_size=2)
    with torch.no_grad():
        _, state = ref.forward_with_state(torch.tensor([ids(30, 12)]), None)
    single = [{k: v[0] for k, v in layer.items()} for layer in state]
    core._load_state_to_slot(1, single)
    ref_core._load_state_to_slot(1, single)
    assert equal_states(core._back_state_from_slot(1), ref_core._back_state_from_slot(1))
    cache.create_checkpoints(ids(30, 12), [], core._back_state_from_slot(1), torch.zeros(C))
    n, got, output = cache.lookup(ids(30, 12) + [5])
    assert n == 12 and equal_states(got, single) and output.device == pp.head.weight.device
    core._swap_slots(0, 1)
    core._copy_slot(0, 1)
    ref_core._swap_slots(0, 1)
    ref_core._copy_slot(0, 1)
    for s in (0, 1):
        assert equal_states(core._back_state_from_slot(s), ref_core._back_state_from_slot(s))
    core._reset_slot_state(0)
    assert all(not t[:, 0].any() for pool in core.stage_pools for t in pool.values())


def test_sync_scheduler_equals_the_unsplit_model(ref, pp, tok):
    """SchedulerCore.step_sync (BatchGenerator / LLM path) on a split model."""
    def run(model):
        core = SchedulerCore(model, tok, max_batch_size=2, prefill_chunk_size=8)
        seqs = [SequenceState(seq_id=i, prompt_tokens=ids(40 + i, 5 + 4 * i), max_new_tokens=12, temperature=0,
                              eos_token_id=EOS) for i in range(4)]
        core.add_sequences(seqs)
        out = {i: [] for i in range(4)}
        for tokens in core.run_to_completion_sync():
            for seq_id, t in tokens:
                out[seq_id].append(t)
        return out
    assert run(pp) == run(ref)


def test_legacy_layout_is_refused(pp, tok):
    with pytest.raises(ValueError, match="compact state layout"):
        SchedulerCore(pp, tok, max_batch_size=2, compact_state=False)


@pytest.mark.parametrize("sizes", [[1, 2, 4], [3], "all"])
def test_per_stage_cuda_graphs_equal_eager(ref, pp, tok, sizes):
    """CUDA-graph decode with pipeline stages (EagerBackend: the buffer logic on CPU): one captured function per
    stage and size, boundary buffers between them; the same tokens as eager decoding on one device."""
    kw = dict(cuda_graph=True, graph_backend=EagerBackend(), cuda_graph_sizes=sizes)
    want, finish_want, _ = run_engine(ref, tok, True, "prefix")
    got, finish_got, _ = run_engine(pp, tok, True, "prefix", **kw)
    assert got == want and finish_got == finish_want
    graphs = run_engine.last.scheduler_core.graphs
    assert graphs.replays > 0 and len(graphs.stage_backends) == pp.pipeline.n_stages
    bounds = graphs._boundary_buffers()
    assert bounds[0][0] is None and bounds[0][2] is not None and bounds[-1][2] is None and bounds[-1][0] is not None
    assert graphs._pool_ptrs == graphs._ptrs()


# ---------------------------------------------------------------------------------------------- vision reader
@pytest.fixture(scope="module")
def reader_sd():
    tok = official_tokenizer()
    sd = official_state_dict(0)
    with torch.no_grad():   # keep greedy outputs valid UTF-8 (as test_vision_reader_serving's rand)
        for i in [0] + [i for i, b in tok.idx2token.items() if not _valid(b)]:
            sd["head.weight"][i] = 0
    return sd


def reader(sd, tmp_path, name, devices=None, layers=None):
    vr = make_reader(1, prefix=4, lora=8, model=load_official(sd, tmp_path, name), tower=FakeTower())
    if devices:
        apply_pipeline(vr.rwkv, devices, layers)
    return vr


def user(*parts):
    return ChatMessage(role="user", content=list(parts))


@pytest.mark.parametrize("devices,layers", [(["cpu", "cpu"], [2, 2]), (["cpu", "cpu"], [1, 3]),
                                            (["cpu", "cpu", "cpu"], [2, 1, 1])])
def test_reader_prefill_equals_one_device(reader_sd, tmp_path, devices, layers):
    """Tower and reader on the first device, the state-channel layers (1 and 3) and the image LoRA spread over the
    stages: the image prefill (question pass, two looks, final pass), alone, from a cached state and batched, gives
    the unsplit states bit for bit, each layer's on its device."""
    one = ReaderRunner(reader(reader_sd, tmp_path, "one"))
    split = ReaderRunner(reader(reader_sd, tmp_path, "split", devices, layers))
    assert split.devices == [torch.device("cpu")] and split.model.pipeline.layers == layers
    convs = [[user(text_part("How many boxes?"), image_part(IMG_A))],
             [user(image_part(IMG_B), text_part("Describe it."))],
             [user(text_part("Compare."), image_part(IMG_A), image_part(IMG_C))],
             [ChatMessage(role="user", content="Hi"), ChatMessage(role="assistant", content="Hello"),
              user(image_part(IMG_C), text_part("And this?"))]]
    for conv in convs:
        rendered = one.render(conv)
        assert equal_states(split.prefill(rendered), one.prefill(rendered))
    rendered = one.render(convs[3])
    cut = 5
    with torch.no_grad():
        _, head = one.model.forward_with_state(torch.tensor([rendered.keys[:cut]]), None)
    start = [{k: v[0] for k, v in layer.items()} for layer in head]
    assert equal_states(split.prefill(rendered, cut, start), one.prefill(rendered, cut, start))
    jobs = [PrefillJob(one.render(c)) for c in convs]
    got, want = split.prefill_batch(jobs), one.prefill_batch(jobs)
    assert all(equal_states(a, b) for a, b in zip(got, want))
    assert len({tuple(s[3]["att_kv"].flatten()[:4].tolist()) for s in want}) == len(jobs)   # not vacuous


@pytest.fixture(scope="module")
def reader_dir(reader_sd, tmp_path_factory):
    """A complete reader directory (rwkvtune.vision.reader.export layout)."""
    from safetensors.torch import save_file
    from rwkvtune.vision.reader import export

    path = tmp_path_factory.mktemp("pp_reader")
    vr = reader(reader_sd, path, "src")
    sd = {k: v.contiguous() for k, v in vr.reader.state_dict().items()}
    (path / "text_model").mkdir()
    torch.save(vr.rwkv.state_dict(), path / "text_model" / "model.pth")
    save_file(sd, str(path / "reader.safetensors"))
    (path / "config.json").write_text(json.dumps({
        "model_type": "rwkv7_vision_reader", "format_version": export.FORMAT_VERSION,
        "text_model": "text_model/model.pth", "vision_tower": "vision_tower", "reader": "reader.safetensors",
        "recipe": vr.recipe.to_dict(), "reader_config": export.reader_config(sd, L, C, D_VIS),
        "state_layers": list(vr.reader.state_layers)}))
    return path


@pytest.fixture(scope="module")
def aloop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(10)
    loop.close()


def run(loop, coro, timeout=120):
    return asyncio.run_coroutine_threadsafe(coro, loop).result(timeout)


def stop(loop, *loaded):
    async def stop_all():
        for model in loaded:
            engine = model.chat_service.engine
            engine.stop_background_loop()
            if engine._loop_task is not None:
                await engine._loop_task
    run(loop, stop_all())


def served(loop, config, **manager_kw):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
        loaded = ModelManager(cache_config=CACHE, **manager_kw).load_model(config)
    run(loop, loaded.chat_service.start())
    return loaded


def answer(loop, loaded, messages, **kw):
    body = {"model": loaded.name, "messages": messages, "temperature": 0, "max_tokens": 12} | kw
    response = run(loop, loaded.chat_service.create_chat_completion(ChatCompletionRequest(**body)))
    assert not isinstance(response, ErrorResponse), response
    return [(c.message.content, c.message.reasoning_content, c.finish_reason) for c in response.choices], \
        response.usage.model_dump()


def test_reader_service_equals_one_device(reader_dir, aloop):
    """A reader checkpoint served with its RWKV split over two stages (ModelManager, pp_devices): every kind of
    request answers as on one device; the second turn of a conversation starts from its cached state (each image
    read once, as on one device)."""
    from rwkvserve.reasoning import ReasoningParserManager
    from test_data_parallel import READER_CASES, READER_FIELDS, THINK
    parser = ReasoningParserManager.get_parser("deepseek_r1")
    base = dict(name="reader", path=str(reader_dir), device="cpu", dtype="fp32", max_batch_size=8)
    one = served(aloop, ModelConfig(**base), reasoning_parser=parser)
    split = served(aloop, ModelConfig(**base, pp_devices=["cpu", "cpu"], pp_layers=[1, 3]), reasoning_parser=parser)
    try:
        assert split.pipeline is not None and split.pipeline.layers == [1, 3] and one.pipeline is None
        cases = [(m, READER_FIELDS.get(k, {})) for k, m in READER_CASES.items()] + [(READER_CASES["two images"], THINK)]
        want = [answer(aloop, one, [m.copy() for m in msgs], **kw) for msgs, kw in cases]
        got = [answer(aloop, split, [m.copy() for m in msgs], **kw) for msgs, kw in cases]
        assert got == want
        assert len({w[0][0][:2] for w in want}) == len(cases)   # not vacuous
        jobs = [loaded.chat_service.runner.batcher.stats["jobs"] for loaded in (one, split)]
        assert jobs[0] == jobs[1] > 0
        assert split.state_cache.get_stats()["total_hits"] == one.state_cache.get_stats()["total_hits"] > 0
    finally:
        threads = [m.chat_service.runner.batcher._thread for m in (one, split)]
        for m in (one, split):   # what the API server's shutdown does: the GPUs are released
            run(aloop, m.shutdown())
    assert all(t is not None and not t.is_alive() for t in threads)
    assert all(m.chat_service.engine._loop_task.done() and m.chat_service.runner._batcher is None for m in (one, split))


# ---------------------------------------------------------------------------------------------- text service, LoRA
def test_text_service_with_lora_equals_one_device(text_dir, tmp_path, aloop):
    """A LoRA adapter merged into a split model (after the split: each layer merges on its own device) and a
    modules_to_save override: the same answers as one device; the adapter changes them (not vacuous)."""
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "target_modules": ["att.key"]}))
    g = torch.Generator().manual_seed(7)
    weights = {f"blocks.{i}.att.key.{ab}": torch.randn(*shape, generator=g) * 0.3
               for i in range(L) for ab, shape in (("lora_A", (4, C)), ("lora_B", (C, 4)))}
    weights["blocks.3.att.x_r"] = torch.rand(1, 1, C, generator=g)   # a full override (modules_to_save)
    torch.save(weights, adapter / "lora_weights.pth")
    lora = dict(enable_lora=True, lora_modules=[LoRAModuleSpec(name="tuned", path=str(adapter))])
    base = dict(name="tiny", path=str(text_dir), device="cpu", dtype="fp32", max_batch_size=4)
    one = served(aloop, ModelConfig(**base, **lora))
    split = served(aloop, ModelConfig(**base, **lora, pp_size=2))
    plain = served(aloop, ModelConfig(**base))
    try:
        assert split.pipeline.devices == [torch.device("cpu")] * 2
        prompts = [[{"role": "user", "content": "Hello there"}],
                   [{"role": "user", "content": "A long question " + "with many words " * 60}],
                   [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "How are you?"}]]
        want = [answer(aloop, one, p) for p in prompts]
        assert [answer(aloop, split, p) for p in prompts] == want
        assert answer(aloop, plain, prompts[0]) != want[0]
        stream = run(aloop, split.chat_service.create_chat_completion(ChatCompletionRequest(
            model="tiny", messages=prompts[1], temperature=0, max_tokens=12, stream=True)))
        events = run(aloop, _drain(stream))
        text = "".join(json.loads(e[6:])["choices"][0]["delta"].get("content") or ""
                       for e in events if e.startswith("data: {"))
        assert text == want[1][0][0][0]
    finally:
        stop(aloop, one, split, plain)


async def _drain(stream):
    return [chunk async for chunk in stream]


def test_partial_state_dict_load_keeps_ln0(text_dir):
    """Bug (found 2026-12-19 while checking LoRA merges on split models): RWKV7Model.load_state_dict set
    blocks[0].skip_ln0 from the presence of ln0 keys in whatever dict it got, so a partial update (a LoRA adapter's
    modules_to_save, merged with model.load_state_dict) switched the first LayerNorm off: a no-op update changed every
    output. Only a dict carrying the embedding decides it now."""
    model = load(text_dir)
    x = torch.tensor([ids(50, 6)])
    with torch.no_grad():
        before = model(x)
        model.load_state_dict({"blocks.1.att.x_r": model.blocks[1].att.x_r.clone()}, strict=False)
        assert not model.blocks[0].skip_ln0
        assert torch.equal(model(x), before)
        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("blocks.0.ln0")}
        model.load_state_dict(sd, strict=False)   # a checkpoint without ln0: its embedding is pre-normalised
        assert model.blocks[0].skip_ln0


# ---------------------------------------------------------------------------------------------- data parallel x pipeline
def test_data_parallel_workers_with_pipeline_stages(text_dir, aloop):
    """--gpus 0,1,2,3 --pp 2: two workers, each splitting the model over its group (here two CPU stages), answering
    as one device; each worker sees its group as cuda:0..P-1 (CUDA_VISIBLE_DEVICES in group order)."""
    assert visible_devices([2, 3], "4,5,6,7") == "6,7" and visible_devices([1, 0], "") == "1,0"
    config = ModelConfig(name="tiny", path=str(text_dir), device="cpu", dtype="fp32", max_batch_size=4,
                         gpu_ids=[0, 1, 2, 3], pp_size=2)
    assert config.is_data_parallel and config.gpu_groups == [[0, 1], [2, 3]]
    saved = torch.get_num_threads()
    torch.set_num_threads(dp_helpers.THREADS)   # the workers' CPU threads: the same CPU kernels
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("RWKVSERVE_DP_WORKER_INIT", "dp_helpers:text_worker")
            dp = ModelManager(cache_config=CACHE).load_model(config)
        engine = dp.data_parallel_engine
        assert engine.num_workers == 2 and engine.groups == [[0, 1], [2, 3]]
        assert engine.worker_config.pp_devices == ["cpu", "cpu"]
        one = served(aloop, ModelConfig(name="tiny", path=str(text_dir), device="cpu", dtype="fp32", max_batch_size=4))
        assert run(aloop, engine.start()), engine.last_error
        try:
            assert [i["pipeline"]["devices"] for i in engine.worker_info] == [["cpu", "cpu"]] * 2
            prompts = [[{"role": "user", "content": f"Question {k}: " + "words " * (5 * k)}] for k in range(4)]
            want = [answer(aloop, one, p) for p in prompts]
            assert [answer(aloop, dp, p) for p in prompts] == want
            stats = engine.get_stats()
            assert [w["gpus"] for w in stats["workers"]] == [[0, 1], [2, 3]]
            assert stats["pipeline_stages_per_worker"] == 2 and all(w["requests"] > 0 for w in stats["workers"])
            assert all(s["pipeline"]["layers"] == [2, 2] for s in run(aloop, engine.worker_stats()))
        finally:
            run(aloop, engine.shutdown())
            stop(aloop, one)
        assert [p.exitcode for p in engine.workers] == [0, 0]
    finally:
        torch.set_num_threads(saved)
    with pytest.raises(ValueError, match="groups of 2"):
        DataParallelEngine(str(text_dir), "tiny", [0, 1, 2], pp_size=2)


# ---------------------------------------------------------------------------------------------- configuration, CLI
def test_config_and_cli_device_lists(monkeypatch):
    from rwkvserve.cli.serve import apply_gpu_ids, main
    assert ModelConfig(name="m", path="p", device="cuda", pp_size=2).pipeline_devices == ["cuda:0", "cuda:1"]
    assert ModelConfig(name="m", path="p", device="cuda:2", pp_size=3).pipeline_devices == \
        ["cuda:2", "cuda:3", "cuda:4"]
    assert ModelConfig(name="m", path="p", device="cpu", pp_size=2).pipeline_devices == ["cpu", "cpu"]
    assert ModelConfig(name="m", path="p", device="cuda").pipeline_devices is None
    explicit = ModelConfig(name="m", path="p", device="cuda", pp_devices=["cuda:1", "cuda:0"])
    assert explicit.stages == 2 and explicit.pipeline_devices == ["cuda:1", "cuda:0"]
    with pytest.raises(ValueError, match="CUDA/ROCm"):
        ModelConfig(name="m", path="p", device="npu:0", pp_size=2).pipeline_devices
    yaml_config = ModelConfig.from_dict({"name": "m", "path": "p", "device": "cuda", "pp": 2, "pp_layers": [30, 31],
                                         "gpu_ids": [0, 1, 2, 3], "dp_worker_threads": 2})
    assert yaml_config.gpu_groups == [[0, 1], [2, 3]] and yaml_config.pp_layers == [30, 31]
    assert yaml_config.dp_worker_threads == 2

    config = ModelConfig(name="m", path="p", device="cuda")
    apply_gpu_ids(config, [2, 3], 2)          # one group: in-process pipeline on those GPUs
    assert (config.pipeline_devices, config.device, config.is_data_parallel) == (["cuda:2", "cuda:3"], "cuda:2", False)
    apply_gpu_ids(config, [0, 1, 2, 3], 2)    # two groups: data parallel, two stages per worker
    assert config.is_data_parallel and config.gpu_groups == [[0, 1], [2, 3]] and config.pp_devices is None
    apply_gpu_ids(config, [5], 1)
    assert (config.device, config.is_data_parallel, config.stages) == ("cuda:5", False, 1)
    with pytest.raises(ValueError, match="multiple of --pp"):
        apply_gpu_ids(config, [0, 1, 2], 2)

    for argv, message in ((["--gpus", "0,1,2", "--pp", "2"], "not a multiple of --pp"),
                          (["--pp", "2", "--pp-layers", "1,2,3"], "3 stage sizes for --pp 2"),
                          (["--pp", "0"], "--pp must be at least 1"),
                          (["--dp-worker-threads", "0", "--gpus", "0,1"], "--dp-worker-threads must be at least 1")):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--model", "m:/nonexistent", *argv])
        with pytest.raises(SystemExit) as exit_info:
            main()
        assert exit_info.value.code == 2


# ---------------------------------------------------------------------------------------------- real GPUs
two_gpus = pytest.mark.skipif(torch.cuda.device_count() < 2, reason="needs two CUDA devices")


@two_gpus
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gpu_pipeline_is_bitwise_one_gpu(text_dir, tok, dtype):
    """cuda:0 + cuda:1 against cuda:0 alone (devices of one model): engine greedy outputs, eager and per-stage CUDA
    graphs (every size captured: no padding), bit for bit."""
    def model(devices=None):
        m = AutoModel.from_pretrained(str(text_dir / "model.pth"), device="cpu", dtype=dtype).eval()
        m.requires_grad_(False)
        if devices:
            apply_pipeline(m, devices, [2, 2])
        else:
            m.to("cuda:0")
        return m
    one, split = model(), model(["cuda:0", "cuda:1"])
    assert [next(b.parameters()).device.index for b in split.blocks] == [0, 0, 1, 1]
    x = torch.tensor([ids(1, 40)], device="cuda:0")
    with torch.no_grad():
        la, sa = one.forward_with_state(x, None)
        lb, sb = split.forward_with_state(x, None)
    assert torch.equal(la, lb.to("cuda:0")) and all(torch.equal(a[k], b[k].to("cuda:0")) for a, b in zip(sa, sb)
                                                    for k in a)
    assert [s["att_kv"].device.index for s in sb] == [0, 0, 1, 1]
    want, finish_want, _ = run_engine(one, tok, True, "prefix")
    assert run_engine(split, tok, True, "prefix")[:2] == (want, finish_want)
    graphs = dict(cuda_graph=True, cuda_graph_sizes="all")   # (bf16: with fused decode, on one GPU too)
    want, finish_want, _ = run_engine(one, tok, True, "prefix", **graphs)
    assert run_engine(split, tok, True, "prefix", **graphs)[:2] == (want, finish_want)
    graphs = run_engine.last.scheduler_core.graphs
    assert graphs.replays > 0 and [b.device.index for b in graphs.stage_backends] == [0, 1]


# ---------------------------------------------------------------------------------------------- shutdown frees the model
def reader_bodies(name="reader", n=6, tag=""):
    from test_data_parallel import READER_CASES
    cases = list(READER_CASES.values())
    return [{"model": name, "messages": [dict(m) for m in cases[i % len(cases)]], "temperature": 0,
             "max_tokens": 6 + i % 3} | ({"stream": True} if i % 4 == 3 else {}) for i in range(n)]


@pytest.mark.parametrize("pp_devices", [None, ["cpu", "cpu"]], ids=["one-device", "pipeline"])
def test_reader_shutdown_frees_the_model(reader_dir, pp_devices):
    """After LoadedModel.shutdown() (what the API server's lifespan runs) nothing of the server holds the reader:
    sequential, concurrent (batched image prefills) and streamed requests served, the model object is freed."""
    import gc
    import weakref

    async def scenario():
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
            loaded = ModelManager(cache_config=CACHE).load_model(ModelConfig(
                name="reader", path=str(reader_dir), device="cpu", dtype="fp32", max_batch_size=4,
                pp_devices=pp_devices))
        await loaded.chat_service.start()
        service = loaded.chat_service

        async def ask(body):
            result = await service.create_chat_completion(ChatCompletionRequest(**body))
            if hasattr(result, "__aiter__"):
                return [chunk async for chunk in result]
            assert not isinstance(result, ErrorResponse), result
            return result
        for body in reader_bodies():
            await ask(body)
        await asyncio.gather(*[ask(b) for b in reader_bodies(n=8)])
        assert service.runner.batcher.stats["max_jobs"] > 1   # not vacuous: batched prefills ran
        refs = [weakref.ref(loaded.model), weakref.ref(service.runner)]
        await loaded.shutdown()
        del loaded, service
        return refs

    refs = asyncio.run(scenario())
    gc.collect()
    assert [r() is None for r in refs] == [True, True]


def test_pp_check_releases_the_model_it_checks(reader_dir):
    """Bug (12-19, 2 x RTX 5090): benchmarks/pp_check.py reported 2 GiB per GPU left after shutting a reader down.
    The server had released it; the check's own phase coroutine kept a local bound to the runner (for the probe), and
    with it the whole model. Its shutdown check now also tracks the model with a weak reference."""
    import argparse
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent / "benchmarks"))
    import pp_check
    args = argparse.Namespace(cache_level="prefix", max_cache_memory=0.5, timeout=120.0, stream=1, concurrency=4)
    bodies = [b for b in reader_bodies(n=4) if not b.get("stream")]
    config = ModelConfig(name="reader", path=str(reader_dir), device="cpu", dtype="fp32", max_batch_size=4,
                         pp_devices=["cpu", "cpu"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
        out = asyncio.run(pp_check.phase("pipeline", config, args, bodies, bodies[:1], bodies, bodies[0]["messages"],
                                         ["cpu", "cpu"]))
    assert out["loop_done"] and not out["batcher_alive"] and not out["threads_left"]
    assert out["model_alive"] is False, out.get("holders")
    assert out["pipeline"]["layers"] and len(out["probe"]["state"]) == L
