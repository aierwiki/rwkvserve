"""A whole RWKV-7 block (after ``ln0``) of an inference pass as one C++ call (``operators/cuda/block_op.cpp``).

    x_mid = x + time_mix(ln1(x));   out = x_mid + channel_mix(ln2(x_mid))

The module code runs about 73 GPU kernels per block, 48 of them element-wise: each reads and writes whole tensors, and each
is launched from Python. Here they are 27 launched from C++: PyTorch's own matrix products and norms on the same operands,
the same WKV kernels, and fused kernels for the arithmetic between them, which round to bf16 wherever the module code does.
Outputs and states are bit-identical to the module code's.

Any number of tokens and sequences, with a state (in place or not) or from zero, with an ``ImageContext``'s adapters, and
inside CUDA graphs. It covers what ``fused_decode`` does for single tokens, and needs no ``torch.compile``.

Off by default: ``RWKVSERVE_FUSED_BLOCK=1``, ``SchedulerCore(fused_block=True)`` / ``RWKVEngine(fused_block=True)``,
``rwkvserve serve --fused-block``, or ``block.fused_block = True``. Only bf16 on CUDA/ROCm devices with 64-channel heads and
plain modules (no hooks, no autocast, no gradients) takes this path; everything else runs the module code.
"""
import os

import torch
from torch import nn


_ENV = "RWKVSERVE_FUSED_BLOCK"
N = 64                                    # head size
MAPS = ('r', 'k', 'v', 'o', 'fk', 'fv')   # an adapter's linear maps in the order of ``Map`` in block_op.cpp
_empty, _orders, _wkv = {}, {}, {}


def requested() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def enabled(block) -> bool:
    return requested() if block.fused_block is None else bool(block.fused_block)


def _ops():
    from .operators.wkv_loader import load_cuda_operator_block
    return load_cuda_operator_block()


def _wkv_ready(stateful) -> bool:
    """The WKV kernel that the operator calls is loaded (a failed build leaves the portable recurrence in its place)."""
    if stateful not in _wkv:
        from .operators import wkv_loader as L
        (L.load_cuda_operator_inference if stateful else L.load_cuda_operator_train)(N)
        _wkv[stateful] = hasattr(getattr(torch.ops, L.op_namespace('wkv7s' if stateful else 'wind_backstepping', N)),
                                 'forward_bf16' if stateful else 'forward')
    # RWKV_DEVICE can ask for the portable recurrence in passes without a state (wkv_loader.resolve_wkv_operator)
    return _wkv[stateful] and (stateful or os.environ.get("RWKV_DEVICE", "auto") in ("auto", "cuda"))


def reduction_order(device):
    """The order in which this PyTorch adds up the 64 channels of a head (``leaf`` in block_cuda.cu), found by comparing the
    kernel's sums and norms with ``torch.sum`` and ``torch.norm`` on wide-ranged random numbers; None if none of the known
    orders reproduces them (then the module code is used)."""
    if device not in _orders:
        rng = torch.Generator().manual_seed(0)
        x = torch.randn(256, 8, N, generator=rng) * torch.exp2(torch.randint(-6, 7, (256, 8, N), generator=rng).float())
        x = x.bfloat16().to(device)
        with torch.no_grad(), torch.autocast(device.type, enabled=False):
            want = torch.sum(x, -1), torch.norm(x, 2.0, -1)
            same = lambda order: all(torch.equal(a, b) for a, b in zip(_ops().head_sum(x.flatten(1), order), want))
            _orders[device] = next((order for order in range(3) if same(order)), None)
        print("[rwkvserve] fused block " + ("active" if _orders[device] is not None else
              "off: PyTorch's reduction order is unknown to the kernel, using the module code"), flush=True)
    return _orders[device]


def _plain(module, kind) -> bool:
    """``module`` is exactly a ``kind`` and calling it runs its ``forward`` and nothing else: its weights will do."""
    return type(module) is kind and not (module._forward_hooks or module._forward_pre_hooks)


def _weights(block, none):
    """The block's weights in the order of ``Weight`` in block_op.cpp and its norms' eps, or None if it is not plain."""
    att, ffn, ln1, ln2 = block.att, block.ffn, block.ln1, block.ln2
    a, m, f = att._parameters, att._modules, ffn._modules
    ln_x, maps = m['ln_x'], (m['receptance'], m['key'], m['value'], m['output'], f['key'], f['value'])
    if not (_plain(att, type(att)) and _plain(ffn, type(ffn)) and _plain(ln1, nn.LayerNorm) and _plain(ln2, nn.LayerNorm)
            and _plain(ln_x, nn.GroupNorm) and all(_plain(x, nn.Linear) and x.bias is None for x in maps)) or att.head_size != N:
        return None
    maps = [x.weight for x in maps]
    v0, v1, v2 = (a['v0'], a['v1'], a['v2']) if 'v0' in a else (none, none, none)
    p = [ln1.weight, ln1.bias, a['x_r'], a['x_w'], a['x_k'], a['x_v'], a['x_a'], a['x_g'], a['w0'], a['w1'], a['w2'], a['a0'],
         a['a1'], a['a2'], v0, v1, v2, a['g1'], a['g2'], a['k_k'], a['k_a'], a['r_k'], *maps[:4], ln_x.weight, ln_x.bias,
         ln2.weight, ln2.bias, ffn._parameters['x_k'], *maps[4:]]
    return None if any(t is None for t in p) else (p, [ln1.eps, ln_x.eps, ln2.eps])


class _Adapters:
    """The adapters of an ``ImageContext`` as the operator takes them: which rows of [B * T, C] each one works on, its scale,
    and its weights by layer (order of block_op.cpp: A and B of every map, then the offsets of w0 and a0)."""

    def __init__(self, used, n, device, dtype):
        self.key, self.dtype = (n, device, dtype), dtype
        self.scales, self.starts, self.cuts = [float(lora.scale) for lora, _, _ in used], [], [0]
        self.rows = self.slot = None
        names = [part + name for name in MAPS for part in ('A_', 'B_')] + ['w0', 'a0']
        stacks = [getattr(lora, name, None) for lora, _, _ in used for name in names]
        self.ok = all(t is not None for t in stacks)   # else an adapter that computes its deltas in another way
        # split into layers once; not a tensor: a pipeline stage's layers, one by one
        self.stacks = [t.to(dtype).unbind(0) if torch.is_tensor(t) else t for t in stacks]
        if not used or not self.ok:
            return
        if all(runs is not None and len(runs) == 1 for _, _, runs in used):   # slices of the tensors
            for _, _, ((a, b),) in used:
                self.starts.append(a)
                self.cuts.append(self.cuts[-1] + b - a)
            return
        rows = [some.cpu() if runs is None else torch.cat([torch.arange(a, b) for a, b in runs]) for _, some, runs in used]
        for some in rows:
            self.cuts.append(self.cuts[-1] + some.shape[0])
        rows, slot = torch.cat(rows), torch.full((n,), -1, dtype=torch.int32)
        slot[rows] = torch.arange(rows.shape[0], dtype=torch.int32)
        self.ok = int((slot >= 0).sum()) == rows.shape[0]   # a row belongs to one adapter
        self.rows, self.slot = (t.pin_memory().to(device, non_blocking=True) for t in (rows, slot))

    def layer(self, i):
        return [stack[i].to(self.dtype) for stack in self.stacks]


def _run(block, x, v_first, state, img, inplace):
    """The operator's outputs (output, v_first[, the new state unless in place]), or None where this path does not apply."""
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.dim() == 3) or torch.is_grad_enabled() or torch.is_autocast_enabled():
        return None
    device = x.device
    none = _empty.get(device)
    if none is None:
        none = _empty[device] = torch.empty(0, dtype=x.dtype, device=device)
    weights = _weights(block, none)
    if weights is None or _ops() is None or not _wkv_ready(bool(state)) or reduction_order(device) is None:
        return None
    lora, where = [], (None, None, [], [0], [])
    if img is not None:
        placed = getattr(img, 'placed_adapters', None)
        if placed is None:
            return None
        n = x.shape[0] * x.shape[1]
        fused = getattr(img, 'fused', None)
        if fused is None or fused.key != (n, device, x.dtype):
            fused = img.fused = _Adapters(placed(), n, device, x.dtype)
        if not fused.ok:
            return None
        lora, where = fused.layer(block.layer_id), (fused.rows, fused.slot, fused.starts, fused.cuts, fused.scales)
    p, eps = weights
    return _ops().forward(x, v_first, state, p, lora, *where, eps, _orders[device], inplace) or None


def forward(block, x, v_first, img=None):
    """``block.forward`` for its input x after ``ln0`` and the residual additions: (output, v_first), or None."""
    out = _run(block, x, v_first, [], img, False)
    return None if out is None else tuple(out)


def forward_with_state(block, x, v_first, state, img=None, inplace=False):
    """``block.forward_with_state`` likewise: (output, v_first, new state), or None (then nothing was changed)."""
    out = _run(block, x, v_first, [state['att_x_prev'], state['att_kv'], state['ffn_x_prev']], img, inplace)
    if out is None:
        return None
    new = (state['att_x_prev'], state['att_kv'], state['ffn_x_prev']) if inplace else out[2:]
    return out[0], out[1], dict(zip(('att_x_prev', 'att_kv', 'ffn_x_prev'), new))
