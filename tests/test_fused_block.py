"""A block as one C++ call (rwkv7/fused_block.py) against the module code: outputs, v_first and states, bit for bit.

GPU tests are skipped without CUDA/ROCm."""
import copy
from types import SimpleNamespace

import pytest
import torch

from rwkvserve.models.rwkv7 import fused_block as fb
from rwkvserve.models.rwkv7.image_context import ImageContext
from rwkvserve.models.rwkv7.model import RWKV7Model

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a CUDA/ROCm GPU')
BF = torch.bfloat16


def model(C=2048, layers=3, device='cuda', dtype=BF, seed=0):
    cfg = SimpleNamespace(n_layer=layers, n_embd=C, n_head=C // 64, head_size_a=64, dim_att=C, vocab_size=64, ctx_len=1 << 20)
    torch.manual_seed(seed)
    m = RWKV7Model(cfg)
    with torch.no_grad():
        for name, p in m.named_parameters():   # every path matters: no zero matrices
            if p.dim() == 2 and 'emb' not in name:
                p.normal_(0, 0.6 * p.shape[-1] ** -0.5)
    return m.to(device, dtype).eval().requires_grad_(False)


class Adapter(torch.nn.Module):
    def __init__(self, layers, C, r=16, scale=1.0, seed=0, dtype=BF):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        n = lambda *shape, std: torch.nn.Parameter((torch.randn(*shape, generator=rng) * std).to('cuda', dtype))
        for name in fb.MAPS:
            d_in, d_out = 4 * C if name == 'fv' else C, 4 * C if name == 'fk' else C
            setattr(self, 'A_' + name, n(layers, r, d_in, std=d_in ** -0.5))
            setattr(self, 'B_' + name, n(layers, d_out, r, std=0.2))
        self.w0, self.a0, self.scale = n(layers, C, std=0.3), n(layers, C, std=0.3), scale

    def delta(self, name, i, x):
        a, b = getattr(self, 'A_' + name)[i], getattr(self, 'B_' + name)[i]
        y = torch.nn.functional.linear(torch.nn.functional.linear(x, a.to(x.dtype)), b.to(x.dtype))
        return y if self.scale == 1 else y * self.scale


def states(m, B, dtype, seed=1):
    """What earlier tokens leave behind."""
    rng, C = torch.Generator('cuda').manual_seed(seed), m.config.n_embd
    n = lambda *shape: torch.randn(*shape, generator=rng, device='cuda')
    return [{'att_x_prev': n(B, C).to(dtype), 'att_kv': 0.3 * n(B, C // 64, 64, 64), 'ffn_x_prev': n(B, C).to(dtype)}
            for _ in m.blocks]


def embeddings(m, B, T, seed=2):
    return torch.randn(B, T, m.config.n_embd, generator=torch.Generator('cuda').manual_seed(seed), device='cuda').to(BF)


def passes(m, x, fused, state=None, context=lambda: None, inplace=False):
    """Every block's output, v_first and state."""
    if state is not None:
        state = [{k: v.clone() for k, v in layer.items()} for layer in state]
    calls, original = [], fb._run
    fb._run = lambda *a: count(calls, original(*a))
    v, img, out = torch.empty_like(x), context(), []
    try:
        with torch.no_grad():
            for i, block in enumerate(m.blocks):
                block.fused_block = fused
                if state is None:
                    x, v = block(x, v, img)
                    out += [x, v]
                else:
                    x, v, new = block.forward_with_state(x, v, state[i], img, inplace)
                    assert not inplace or all(new[k] is state[i][k] for k in new)
                    out += [x, v, *(new[k] for k in ('att_x_prev', 'att_kv', 'ffn_x_prev'))]
    finally:
        fb._run = original
    assert calls == ([True] * len(m.blocks) if fused else []), calls   # the path under test ran
    return out


def count(calls, result):
    calls.append(result is not None)
    return result


def same(a, b):
    assert len(a) == len(b)
    for i, (x, y) in enumerate(zip(a, b)):
        assert x.dtype == y.dtype and x.shape == y.shape, (i, x.dtype, y.dtype, x.shape, y.shape)
        assert torch.isfinite(y).all(), i
        assert torch.equal(x, y), (i, (x != y).sum().item(), x.numel())


@pytest.fixture(scope='module')
def big():
    return model()


@gpu
@pytest.mark.parametrize('inplace', (True, False))
def test_same_bits_with_a_state(big, inplace):
    for B, T in ((1, 1), (3, 1), (8, 1), (1, 2), (3, 17), (1, 130), (9, 64), (2, 600)):
        x = embeddings(big, B, T)
        for dtype in (BF,) if inplace else (BF, torch.float32):   # a state pool's; a cache entry's
            args = dict(state=states(big, B, dtype), inplace=inplace)
            same(passes(big, x, True, **args), passes(big, x, False, **args))


@gpu
def test_same_bits_from_zero(big):
    for B, T in ((1, 1), (3, 1), (1, 16), (2, 23), (5, 160), (1, 1000)):
        x = embeddings(big, B, T)
        same(passes(big, x, True), passes(big, x, False))


@gpu
def test_other_sizes():
    for C, B, T in ((768, 4, 40), (1024, 2, 1), (64, 1, 33), (2560, 3, 5)):
        m = model(C, 2, seed=C)
        x = embeddings(m, B, T)
        same(passes(m, x, True), passes(m, x, False))
        for inplace in (True, False):
            args = dict(state=states(m, B, BF), inplace=inplace)
            same(passes(m, x, True, **args), passes(m, x, False, **args))


def added_up(v, order):
    """Sums of [n, 64] in single precision, added in the order of ``leaf`` (block_cuda.cu)."""
    leaf = (lambda i: int(format(i, '06b')[::-1], 2), lambda i: ((i & 31) << 1) | (i >> 5), lambda i: i)[order]
    v = v[:, sorted(range(64), key=leaf)]
    while v.shape[1] > 1:
        v = v[:, ::2] + v[:, 1::2]
    return v[:, 0]


def test_the_rows_that_find_the_reduction_order_tell_the_orders_apart():
    """2026-12-24: random numbers did not, and a wrong order went unnoticed on an AMD card."""
    sums, norms = fb.telling_rows()
    assert all(x.shape == (2048, 64) and torch.equal(x, x.to(BF).float()) for x in (sums, norms))
    for rows, f in ((sums, added_up), (norms, lambda v, order: added_up(v * v, order).sqrt())):
        got = [f(rows, order).to(BF) for order in range(3)]
        assert all((got[a] != got[b]).sum() > 100 for a, b in ((0, 1), (0, 2), (1, 2)))


@gpu
def test_the_reduction_order_is_the_one_of_pytorch():
    """With the order found, sums and norms are PyTorch's in a million heads: a wrong one gives some other last bits there."""
    device = torch.device('cuda', torch.cuda.current_device())
    order = fb.reduction_order(device)
    assert order is not None
    for seed, wide in ((1, True), (2, False)):
        rng = torch.Generator('cuda').manual_seed(seed)
        x = torch.randn(65536, 8, 64, generator=rng, device='cuda')
        x = (x * torch.exp2(torch.randint(-6, 7, x.shape, generator=rng, device='cuda').float()) if wide else x).to(BF)
        got = fb._ops().head_sum(x.flatten(1), order)
        assert torch.equal(got[0], torch.sum(x, -1)) and torch.equal(got[1], torch.norm(x, 2.0, -1))


@gpu
@pytest.mark.parametrize('dtype', (BF, torch.float32))
def test_same_bits_with_adapters(big, dtype):
    B, T = 3, 90
    first, second = Adapter(3, 2048, 16, seed=1, dtype=dtype), Adapter(3, 2048, 8, 0.7, seed=2, dtype=dtype)
    x, state = embeddings(big, B, T), states(big, B, torch.float32)
    mask = torch.zeros(B, T, dtype=torch.bool, device='cuda')
    mask[0, 3:50], mask[2, 40:] = True, True
    scattered = torch.zeros_like(mask)
    scattered[1, ::3] = True
    contexts = {
        'one run': lambda: ImageContext(lora=first, runs=[(5, 85)]),
        'all rows': lambda: ImageContext(lora=second, runs=[(0, B * T)]),
        'several runs': lambda: ImageContext(lora=first, runs=[(5, 60), (100, 140), (200, 270)]),
        'one run each': lambda: ImageContext(lora=first, runs=[(5, 60)], lora2=second, runs2=[(60, 101)]),
        'two adapters': lambda: ImageContext(lora=first, runs=[(5, 60), (100, 140)], lora2=second, runs2=[(60, 80), (200, 270)]),
        'masks': lambda: ImageContext(mask, first, mask2=scattered, lora2=second),
        'only the second': lambda: ImageContext(mask, None, mask_any=False, mask2=scattered, lora2=second),
        'none, additions': lambda: ImageContext(inject={1: 0.3 * x}, collect=True),
    }
    plain = passes(big, x, False, state=state)
    for name, context in contexts.items():
        expected = passes(big, x, False, state=state, context=context)
        assert any(not torch.equal(a, b) for a, b in zip(expected, plain)), name
        same(passes(big, x, True, state=state, context=context), expected)
        same(passes(big, x, True, context=context), passes(big, x, False, context=context))


@gpu
def test_same_bits_with_the_contexts_of_rwkvtune(big):
    """A vision reader's own passes run this package's model with rwkvtune's ``ImageContext``."""
    Context = pytest.importorskip('rwkvtune.models.rwkv7.image_context').ImageContext
    if not hasattr(Context, 'placed_adapters'):
        pytest.skip('an older rwkvtune')
    B, T = 3, 96
    first, second = Adapter(3, 2048, 16, seed=1), Adapter(3, 2048, 8, 0.7, seed=2)
    x, state = embeddings(big, B, T), states(big, B, torch.float32)
    mask, other = torch.zeros(B, T, dtype=torch.bool), torch.zeros(B, T, dtype=torch.bool)
    mask[0, 3:50], mask[2, 40:], other[1, ::3] = True, True, True
    contexts = {'question': lambda: Context(collect=True),
                'second look': lambda: Context(mask=mask, lora=first, collect=True, device='cuda'),
                'two adapters': lambda: Context(mask=mask.cuda(), lora=first, mask2=other.cuda(), lora2=second)}
    plain = passes(big, x, False)
    for name, context in contexts.items():
        expected = passes(big, x, False, context=context)
        assert (name == 'question') == all(torch.equal(a, b) for a, b in zip(expected, plain)), name
        same(passes(big, x, True, context=context), expected)
        same(passes(big, x, True, state=state, context=context), passes(big, x, False, state=state, context=context))


@gpu
def test_a_model_split_over_devices(big):
    """Stages on one card here; their adapters are stand-ins with one tensor per layer (``pipeline._LayerSlice``)."""
    from rwkvserve.models.rwkv7.pipeline import apply_pipeline
    split = copy.deepcopy(big)
    apply_pipeline(split, ['cuda:0', 'cuda:0'], [1, 2])
    lora, x = Adapter(3, 2048, 16, seed=3), embeddings(big, 2, 70)
    context = lambda: ImageContext(lora=lora, runs=[(5, 60), (75, 130)], inject={2: 0.3 * x}, collect=True)
    out, calls, original = [], [], fb._run
    fb._run = lambda *a: count(calls, original(*a))
    try:
        for m, fused in ((big, False), (split, True)):
            for block in m.blocks:
                block.fused_block = fused
            with torch.no_grad():
                img = context()
                logits, st = m.forward_from_embeddings_with_state(x, None, img)
                out.append([logits, *img.hidden, m.forward_from_embeddings(x, img=context()),
                            *(st[i][k] for i in range(3) for k in ('att_x_prev', 'att_kv', 'ffn_x_prev'))])
    finally:
        fb._run = original
    assert calls == [True] * 6
    same(*out)


@gpu
def test_whole_passes_and_chunks(big):
    """The model's own loops: a prefill in chunks, then single tokens, in new states."""
    ids = torch.randint(0, 64, (2, 75), generator=torch.Generator().manual_seed(0)).cuda()
    out = []
    for fused in (True, False):
        for block in big.blocks:
            block.fused_block = fused
        with torch.no_grad():
            logits, st = [big(ids)], None
            for a, b in ((0, 40), (40, 73), (73, 74), (74, 75)):
                y, st = big.forward_with_state(ids[:, a:b], st)
                logits.append(y)
        out.append(logits + [v for layer in st for v in layer.values()])
    same(*out)


@gpu
def test_cuda_graph(big):
    """Captured once, replayed on other inputs and states."""
    if getattr(torch.version, 'hip', None):
        pytest.skip('CUDA graphs')
    x, state = embeddings(big, 4, 1), states(big, 4, BF)
    x_in, st = x.clone(), [{k: v.clone() for k, v in layer.items()} for layer in state]

    def step():
        y, v = x_in, torch.empty_like(x_in)
        for block, layer in zip(big.blocks, st):
            y, v, _ = block.forward_with_state(y, v, layer, None, True)
        return y

    for block in big.blocks:
        block.fused_block = True
    with torch.no_grad():
        step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = step()
        for seed in (5, 6):
            x, state = embeddings(big, 4, 1, seed), states(big, 4, BF, seed)
            x_in.copy_(x)
            for layer, new in zip(st, state):
                for k in layer:
                    layer[k].copy_(new[k])
            graph.replay()
            expected = passes(big, x, False, state=state, inplace=True)
            same([y, *(st[-1][k] for k in ('att_x_prev', 'att_kv', 'ffn_x_prev'))], [expected[-5], *expected[-3:]])


@gpu
def test_what_it_does_not_cover_runs_the_module_code(big):
    m = copy.deepcopy(big)
    for block in m.blocks:
        block.fused_block = True
    x, v = embeddings(m, 2, 20), torch.empty(0)
    run = lambda block=m.blocks[0], x=x, **kw: fb.forward(block, x, torch.empty_like(x), **kw)
    with torch.no_grad():
        assert run() is not None
        with torch.autocast('cuda', dtype=BF):
            assert run() is None
        handle = m.blocks[0].att.key.register_forward_hook(lambda *a: None)
        assert run() is None
        handle.remove()
        assert run() is not None
        assert run(x=x.float()) is None and run(x=x[:1, :1, :64]) is None
        overlap = ImageContext(lora=Adapter(3, 2048), runs=[(0, 9), (20, 30)], lora2=Adapter(3, 2048), runs2=[(5, 12)])
        assert run(img=overlap) is None   # two adapters at one position
        other = SimpleNamespace(delta=lambda name, i, rows: 0 * rows, scale=1.0)
        assert run(img=ImageContext(lora=other, runs=[(0, 9)])) is None   # an adapter of another kind
        state = states(m, 2, BF)[0]
        state['att_kv'] = state['att_kv'].half()
        assert fb.forward_with_state(m.blocks[0], x, x, state) is None
    with torch.enable_grad():
        assert run() is None


def test_on_the_host_nothing_changes(monkeypatch):
    m = model(128, 2, 'cpu', torch.float32)
    ids = torch.arange(20).view(2, 10)
    want, st = m.forward_with_state(ids)
    assert not fb.enabled(m.blocks[0])
    monkeypatch.setenv('RWKVSERVE_FUSED_BLOCK', '1')
    assert fb.enabled(m.blocks[0])
    got, st2 = m.forward_with_state(ids)
    assert torch.equal(got, want) and all(torch.equal(a[k], b[k]) for a, b in zip(st, st2) for k in a)
    m.blocks[0].fused_block = False
    assert not fb.enabled(m.blocks[0]) and fb.enabled(m.blocks[1])


def test_the_scheduler_sets_it():
    from rwkvserve.inference.scheduler_core import SchedulerCore
    m = model(128, 2, 'cpu', torch.float32)
    core = lambda **kw: SchedulerCore(m, SimpleNamespace(idx2token={0: 0}), max_batch_size=2, **kw)
    core()
    assert m.blocks[0].fused_block is None
    core(fused_block=True)
    assert all(b.fused_block is True for b in m.blocks)
    core(fused_block=False)
    assert all(b.fused_block is False for b in m.blocks)


def test_kernels_are_built_with_the_scheduler(monkeypatch):
    """What the first request would compile is compiled when the scheduler is made: only on a GPU, the fused block's only if it will run."""
    from rwkvserve.inference import scheduler_core
    from rwkvserve.models.rwkv7 import operators
    built = []
    monkeypatch.delenv('RWKVSERVE_FUSED_BLOCK', raising=False)
    monkeypatch.setattr(operators, 'load_wkv_operator', lambda device, for_inference, head_size: built.append((device, for_inference, head_size)))
    monkeypatch.setattr(fb, 'build', lambda device: built.append(device))
    m, cuda, wkv = model(128, 2, 'cpu', torch.float32), torch.device('cuda'), ('cuda', True, 64)
    scheduler_core.SchedulerCore(m, SimpleNamespace(idx2token={0: 0}), max_batch_size=2, fused_block=True)
    assert built == []                                                      # the model is on the CPU
    scheduler_core.build_kernels(m, cuda, torch.bfloat16)
    assert built == [wkv, cuda]
    scheduler_core.build_kernels(m, cuda, torch.float16)                    # fused blocks are for bf16
    for b in m.blocks:
        b.fused_block = False
    scheduler_core.build_kernels(m, cuda, torch.bfloat16)
    assert built == [wkv, cuda, wkv, wkv]


@gpu
def test_a_scheduler_on_a_gpu_has_its_kernels(monkeypatch):
    from rwkvserve.inference.scheduler_core import SchedulerCore
    monkeypatch.setattr(fb, '_wkv', {})
    SchedulerCore(model(128, 2, 'cuda', torch.bfloat16), SimpleNamespace(idx2token={0: 0}), max_batch_size=2, fused_block=True)
    assert fb._wkv == {True: True} and fb._orders[torch.device('cuda', 0)] is not None
