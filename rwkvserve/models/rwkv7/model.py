"""
RWKV7 Model Definition
"""
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from typing import Any, cast, List

try:
    import deepspeed
    DEEPSPEED_AVAILABLE = True
except Exception:
    DEEPSPEED_AVAILABLE = False
    deepspeed = None

def enable_fast_cuda_math(cudnn_benchmark=False):
    """TF32 matmuls on NVIDIA GPUs (no-op elsewhere); cuDNN autotuning only when asked (``cudnn_benchmark``).
    Called by the trainers and servers that want it; importing the model no longer changes the numerics of the whole
    process (it used to, which made one process's fp32 matmuls silently TF32 as soon as anything imported this module).

    Autotuning is off by default because it makes outputs irreproducible: the first time a convolution shape comes up
    cuDNN times its candidate algorithms and keeps the fastest, so which algorithm runs, and with it the rounding of the
    result, depends on timing (other work on the GPU, e.g. a concurrent decode). Loading a vision reader for serving
    used to switch it on for the whole process; the vision tower's patch embedding (Conv3d) and the reader's
    convolutions then gave slightly different features from run to run, and between two identical evaluation runs
    on an A100 1% to 91% of the greedy answers of a probe changed (12-18). The RWKV model has no convolution."""
    if torch.cuda.is_available() and not getattr(torch.version, "hip", None):
        if cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

try:
    from ..generation_mixin import GenerationMixin
except ImportError:
    from rwkvserve.models.generation_mixin import GenerationMixin

try:
    from .operators import rwkv7_wkv, load_wkv7_operator, resolve_wkv_operator
except ImportError:
    from rwkvserve.models.rwkv7.operators import rwkv7_wkv, load_wkv7_operator, resolve_wkv_operator
from . import fused_block as _fb
from . import fused_decode as _fd
from . import pipeline as _pp


class RWKV7TimeMix(nn.Module):
    """RWKV7 Time Mixing layer (attention mechanism)."""

    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.head_size = config.head_size_a
        self.n_head = config.dim_att // self.head_size

        C = config.n_embd
        H = self.n_head
        N = self.head_size

        # Official demo asserts dim_att % head_size == 0 (C must equal H * N)
        assert config.dim_att % self.head_size == 0, (
            f"dim_att ({config.dim_att}) must be divisible by head_size_a ({self.head_size})")
        assert C == H * self.head_size, (
            f"n_embd ({C}) must equal n_head * head_size ({H} * {self.head_size})")

        with torch.no_grad():
            ratio_0_to_1 = layer_id / (config.n_layer - 1)
            ratio_1_to_almost0 = 1.0 - (layer_id / config.n_layer)
            # A list, then one tensor: assigning element by element was 80% of the time a pretrained model took to load.
            ddd = torch.tensor([i / C for i in range(C)]).view(1, 1, C)

            self.x_r = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))
            self.x_w = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_v = nn.Parameter(1.0 - torch.pow(ddd, 0.7 * ratio_1_to_almost0))
            self.x_a = nn.Parameter(1.0 - torch.pow(ddd, 0.9 * ratio_1_to_almost0))
            self.x_g = nn.Parameter(1.0 - torch.pow(ddd, 0.2 * ratio_1_to_almost0))

            linear = torch.tensor([n / (C - 1) - 0.5 for n in range(C)])
            zigzag = torch.tensor([((n % N) - ((N - 1) / 2)) / ((N - 1) / 2) for n in range(C)])
            zigzag = zigzag * abs(zigzag)
            www = torch.tensor([-6 + 6 * (n / (C - 1)) ** (1 + 1 * ratio_0_to_1 ** 0.3) for n in range(C)])

            if hasattr(config, 'dim_att_lora') and config.dim_att_lora > 0:
                D_DECAY_LORA = config.dim_att_lora
            else:
                D_DECAY_LORA = max(32, int(round((2.0 * (C ** 0.5)) / 32) * 32))

            self.w1 = nn.Parameter(torch.zeros(C, D_DECAY_LORA))
            self.w2 = nn.Parameter(self._ortho_init(torch.zeros(D_DECAY_LORA, C), 0.1))
            self.w0 = nn.Parameter(www.reshape(1, 1, C) + 0.5 + zigzag * 2.5)

            D_AAA_LORA = D_DECAY_LORA
            self.a1 = nn.Parameter(torch.zeros(C, D_AAA_LORA))
            self.a2 = nn.Parameter(self._ortho_init(torch.zeros(D_AAA_LORA, C), 0.1))
            self.a0 = nn.Parameter(torch.zeros(1, 1, C) - 0.19 + zigzag * 0.3 + linear * 0.4)

            if layer_id > 0:
                if hasattr(config, 'dim_mv_lora') and config.dim_mv_lora > 0:
                    D_MV_LORA = config.dim_mv_lora
                else:
                    D_MV_LORA = max(32, int(round((1.4 * (C ** 0.5)) / 32) * 32))

                self.v1 = nn.Parameter(torch.zeros(C, D_MV_LORA))
                self.v2 = nn.Parameter(self._ortho_init(torch.zeros(D_MV_LORA, C), 0.1))
                self.v0 = nn.Parameter(torch.zeros(1, 1, C) + 0.73 - linear * 0.4)

            if hasattr(config, 'dim_gate_lora') and config.dim_gate_lora > 0:
                D_GATE_LORA = config.dim_gate_lora
            else:
                D_GATE_LORA = max(32, int(round((5.6 * (C ** 0.5)) / 32) * 32))
            self.g1 = nn.Parameter(torch.zeros(C, D_GATE_LORA))
            self.g2 = nn.Parameter(self._ortho_init(torch.zeros(D_GATE_LORA, C), 0.1))

            self.k_k = nn.Parameter(torch.zeros(1, 1, C) + 0.71 - linear * 0.1)
            self.k_a = nn.Parameter(torch.zeros(1, 1, C) + 1.02)
            self.r_k = nn.Parameter(torch.zeros(H, N) - 0.04)

        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))
        self.receptance = nn.Linear(C, C, bias=False)
        self.key = nn.Linear(C, C, bias=False)
        self.value = nn.Linear(C, C, bias=False)
        self.output = nn.Linear(C, C, bias=False)
        self.ln_x = nn.GroupNorm(H, C, eps=64e-5)

        with torch.no_grad():
            self.receptance.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.key.weight.data.uniform_(-0.05 / (C ** 0.5), 0.05 / (C ** 0.5))
            self.value.weight.data.uniform_(-0.5 / (C ** 0.5), 0.5 / (C ** 0.5))
            self.output.weight.data.zero_()

    def _wkv_op(self, device_type: str, inference: bool):
        """The WKV operator for tensors on ``device_type``, resolved once per module (not per layer call).

        inference: the stateful (RNN-mode) operator. On CUDA that is always the wkv7s kernel; elsewhere
        the same choice as ``rwkv7_wkv`` (the PyTorch recurrence)."""
        ops = self.__dict__.get('_wkv_ops')
        if ops is None:
            ops = self.__dict__['_wkv_ops'] = {}
        op = ops.get((device_type, inference))
        if op is None:
            if inference and device_type == 'cuda':
                op = load_wkv7_operator(device='cuda', for_inference=True, head_size=self.head_size)
            else:
                op = resolve_wkv_operator(device_type, inference, self.head_size)
            ops[(device_type, inference)] = op
        return op

    def __getstate__(self):
        # The operator cache holds closures (not picklable); it is rebuilt on first use.
        state = dict(super().__getstate__())
        state.pop('_wkv_ops', None)
        return state

    def _ortho_init(self, x, scale):
        """Orthogonal initialization, supports 2D and 3D tensors."""
        with torch.no_grad():
            shape = x.shape
            if len(shape) == 2:
                gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1
                nn.init.orthogonal_(x, gain=gain * scale)
            elif len(shape) == 3:
                gain = math.sqrt(shape[1] / shape[2]) if shape[1] > shape[2] else 1
                for i in range(shape[0]):
                    nn.init.orthogonal_(x[i], gain=gain * scale)
            else:
                raise ValueError(f"ortho_init only supports 2D or 3D tensors, got {len(shape)}D")
            return x

    def forward(self, x, v_first, img=None):
        """img: optional ImageContext (image-position additions; text positions are unchanged)."""
        B, T, C = x.size()
        H = self.n_head

        xx = self.time_shift(x) - x
        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w_pre = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        k = self.key(xk)
        v = self.value(xv)
        a_pre = self.a0 + (xa @ self.a1) @ self.a2
        if img is not None:
            i = self.layer_id
            r, k, v = img.linear('r', i, xr, r), img.linear('k', i, xk, k), img.linear('v', i, xv, v)
            w_pre, a_pre = img.offset('w0', i, w_pre), img.offset('a0', i, a_pre)
        w = -F.softplus(-w_pre) - 0.5

        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)

        a = torch.sigmoid(a_pre)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)

        x = self._wkv_op(r.device.type, False)(r, w, k, v, -kk, kk * a)

        # same dtype handling as forward_with_state: a model whose norm weights stayed fp32 must not fail on bf16 input
        w_ln, b_ln = self.ln_x.weight, self.ln_x.bias
        x = F.group_norm(x.view(B * T, C), H, w_ln.to(x.dtype) if w_ln is not None else None,
                         b_ln.to(x.dtype) if b_ln is not None else None, eps=self.ln_x.eps).view(B, T, C)

        x = x + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True) *
                 v.view(B, T, H, -1)).view(B, T, C)
        xg = x * g
        x = self.output(xg)
        if img is not None:
            x = img.linear('o', self.layer_id, xg, x)

        return x, v_first

    def forward_with_state(self, x, v_first, x_prev, att_kv, img=None, inplace=False):
        """
        Stateful forward pass for inference.

        Args:
            x: Input [B, T, C]
            v_first: v_first state
            x_prev: Previous step's x [B, C]
            att_kv: WKV state [B, H, N, N]
            inplace: write the new states into ``x_prev`` and ``att_kv`` (e.g. views of a serving state
                pool) and return them, instead of returning new tensors

        Returns:
            y: Output [B, T, C]
            v_first: Updated v_first
            new_x: Current x (used as next step's x_prev; fp32 unless inplace)
            new_att_kv: Updated WKV state (fp32)
        """
        B, T, C = x.size()
        H = self.n_head
        if inplace and T == 1 and img is None and _fd.enabled(self) and _fd.usable(x, x_prev):
            return self._decode_fused(x, v_first, x_prev, att_kv)

        prev = x_prev if x_prev.dtype == x.dtype else x_prev.to(x.dtype)
        if T == 1:
            xx = prev.unsqueeze(1) - x
        else:
            # Multi-token: first token uses x_prev, rest use time_shift (supports chunked prefill)
            xx = torch.cat([prev.unsqueeze(1), x[:, :-1, :]], dim=1) - x

        xr = x + xx * self.x_r
        xw = x + xx * self.x_w
        xk = x + xx * self.x_k
        xv = x + xx * self.x_v
        xa = x + xx * self.x_a
        xg = x + xx * self.x_g

        r = self.receptance(xr)
        w_pre = self.w0 + torch.tanh(xw @ self.w1) @ self.w2
        k = self.key(xk)
        v = self.value(xv)
        a_pre = self.a0 + (xa @ self.a1) @ self.a2
        if img is not None:
            i = self.layer_id
            r, k, v = img.linear('r', i, xr, r), img.linear('k', i, xk, k), img.linear('v', i, xv, v)
            w_pre, a_pre = img.offset('w0', i, w_pre), img.offset('a0', i, a_pre)

        if self.layer_id == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)

        a = torch.sigmoid(a_pre)
        g = torch.sigmoid(xg @ self.g1) @ self.g2

        kk = k * self.k_k
        kk = F.normalize(kk.view(B, T, H, -1), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * self.k_a)

        w = -F.softplus(-w_pre) - 0.5

        dtype = r.dtype
        if not (w.dtype == k.dtype == v.dtype == kk.dtype == a.dtype == dtype):
            w, k, v, kk, a = (t.to(dtype) for t in (w, k, v, kk, a))
        # The kernel reads the inputs as contiguous [B, T, C] (the operator makes them so) and updates
        # the fp32 state: a private copy unless inplace.
        y, new_att_kv = self._wkv_op(r.device.type, True)(
            r, w, k, v, -kk, kk * a, state=att_kv, return_state=True, inplace=inplace)

        # Ensure dtype matches ln_x parameters to avoid Half/Float mismatch
        y_norm_in = y.view(B * T, C)
        weight = self.ln_x.weight if self.ln_x.weight is not None else None
        bias = self.ln_x.bias if self.ln_x.bias is not None else None
        if weight is not None and weight.dtype != y_norm_in.dtype:
            weight = weight.to(y_norm_in.dtype)
        if bias is not None and bias.dtype != y_norm_in.dtype:
            bias = bias.to(y_norm_in.dtype)
        y = F.group_norm(y_norm_in, num_groups=H, weight=weight, bias=bias, eps=64e-5).view(B, T, C)

        y = y + ((r.view(B, T, H, -1) * k.view(B, T, H, -1) * self.r_k).sum(dim=-1, keepdim=True) *
                 v.view(B, T, H, -1)).view(B, T, C)
        yg = y * g
        y = self.output(yg)
        if img is not None:
            y = img.linear('o', self.layer_id, yg, y)

        if inplace:
            x_prev.copy_(x[:, -1, :])
            return y, v_first, x_prev, new_att_kv
        return y, v_first, x[:, -1, :].float(), new_att_kv

    def _decode_fused(self, x, v_first, x_prev, att_kv):
        """forward_with_state for one token in place, with the element-wise runs fused (fused_decode.py): the same
        ops on the same values as above, so bit-identical results."""
        B, T, C = x.size()
        H = self.n_head
        xr, xw, xk, xv, xa, xg = _fd.get(_fd.tmix_shift)(
            x, x_prev, self.x_r, self.x_w, self.x_k, self.x_v, self.x_a, self.x_g)   # also x_prev <- x

        r = self.receptance(xr)
        w_lora = torch.tanh(xw @ self.w1) @ self.w2
        k = self.key(xk)
        v = self.value(xv)
        a_lora = (xa @ self.a1) @ self.a2
        if self.layer_id == 0:
            v_first = v
            w, a, kk = _fd.get(_fd.tmix_pre_layer0)(self.w0, w_lora, self.a0, a_lora, k, self.k_k)
        else:
            w, a, v, kk = _fd.get(_fd.tmix_pre)(self.w0, w_lora, self.a0, a_lora, v, v_first, self.v0,
                                                (xv @ self.v1) @ self.v2, k, self.k_k)
        g = torch.sigmoid(xg @ self.g1) @ self.g2
        norm = kk.view(B, T, H, -1).norm(2.0, -1, True)   # F.normalize's norm (reduction: eager)
        neg_kk, kk_a, k, rk = _fd.get(_fd.tmix_key)(kk, norm, k, a, self.k_a, r, self.r_k)

        y, new_att_kv = self._wkv_op(r.device.type, True)(
            r, w, k, v, neg_kk, kk_a, state=att_kv, return_state=True, inplace=True)

        y_norm_in = y.view(B * T, C)
        weight = self.ln_x.weight if self.ln_x.weight is not None else None
        bias = self.ln_x.bias if self.ln_x.bias is not None else None
        if weight is not None and weight.dtype != y_norm_in.dtype:
            weight = weight.to(y_norm_in.dtype)
        if bias is not None and bias.dtype != y_norm_in.dtype:
            bias = bias.to(y_norm_in.dtype)
        y = F.group_norm(y_norm_in, num_groups=H, weight=weight, bias=bias, eps=64e-5).view(B, T, C)
        yg = _fd.get(_fd.tmix_out)(y, rk.sum(dim=-1, keepdim=True), v, g)
        return self.output(yg), v_first, x_prev, new_att_kv


class RWKV7ChannelMix(nn.Module):
    """RWKV7 Channel Mixing layer (feed-forward network)."""

    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.time_shift = nn.ZeroPad2d((0, 0, 1, -1))

        with torch.no_grad():
            ratio_1_to_almost0 = 1.0 - (layer_id / config.n_layer)
            ddd = torch.tensor([i / config.n_embd for i in range(config.n_embd)]).view(1, 1, config.n_embd)
            self.x_k = nn.Parameter(1.0 - torch.pow(ddd, ratio_1_to_almost0 ** 4))

        self.key = nn.Linear(config.n_embd, config.n_embd * 4, bias=False)
        self.value = nn.Linear(config.n_embd * 4, config.n_embd, bias=False)

        with torch.no_grad():
            self.key.weight.data.uniform_(-0.5 / (config.n_embd ** 0.5), 0.5 / (config.n_embd ** 0.5))
            self.value.weight.data.zero_()

    def forward(self, x, img=None):
        xx = self.time_shift(x) - x
        k = x + xx * self.x_k
        if img is None:
            k = torch.relu(self.key(k)) ** 2
            return self.value(k)
        k = torch.relu(img.linear('fk', self.layer_id, k, self.key(k))) ** 2
        return img.linear('fv', self.layer_id, k, self.value(k))

    def forward_with_state(self, x, x_prev, img=None, inplace=False):
        """
        Stateful forward pass for inference.

        Args:
            x: Input [B, T, C]
            x_prev: Previous step's x [B, C]
            inplace: write the new x_prev into ``x_prev`` and return it

        Returns:
            y: Output [B, T, C]
            new_x: Current x (used as next step's x_prev; fp32 unless inplace)
        """
        B, T, C = x.size()
        if inplace and T == 1 and img is None and _fd.enabled(self) and _fd.usable(x, x_prev):
            k = _fd.get(_fd.cmix_shift)(x, x_prev, self.x_k)   # also x_prev <- x
            k = _fd.get(_fd.relu2)(self.key(k))
            return self.value(k), x_prev

        prev = x_prev if x_prev.dtype == x.dtype else x_prev.to(x.dtype)
        if T == 1:
            xx = prev.unsqueeze(1) - x
        else:
            xx = torch.cat([prev.unsqueeze(1), x[:, :-1, :]], dim=1) - x

        k = x + xx * self.x_k
        if img is None:
            k = torch.relu(self.key(k)) ** 2
            y = self.value(k)
        else:
            k = torch.relu(img.linear('fk', self.layer_id, k, self.key(k))) ** 2
            y = img.linear('fv', self.layer_id, k, self.value(k))

        if inplace:
            x_prev.copy_(x[:, -1, :])
            return y, x_prev
        return y, x[:, -1, :].float()


class RWKV7Block(nn.Module):
    """RWKV7 transformer block."""

    fused_block = None   # True / False: run it as one C++ call where possible (fused_block.py); None: RWKVSERVE_FUSED_BLOCK

    def __init__(self, config, layer_id):
        super().__init__()
        self.config = config
        self.layer_id = layer_id

        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.skip_ln0 = False

        if layer_id == 0:
            self.ln0 = nn.LayerNorm(config.n_embd)

        self.att = RWKV7TimeMix(config, layer_id)
        self.ffn = RWKV7ChannelMix(config, layer_id)

    @staticmethod
    def _apply_layer_norm(ln_module: nn.LayerNorm, x: torch.Tensor) -> torch.Tensor:
        """Apply LayerNorm directly (consistent with official RWKV)."""
        return ln_module(x)

    def forward(self, x, v_first, img=None):
        if self.layer_id == 0 and not self.skip_ln0:
            x = self._apply_layer_norm(self.ln0, x)
        if img is not None:
            x = img.entry(self.layer_id, x)
        if _fb.enabled(self):
            out = _fb.forward(self, x, v_first, img)
            if out is not None:
                return out

        x_ln1 = self._apply_layer_norm(self.ln1, x)
        x_att, v_first = (self.att(x_ln1, v_first) if img is None else self.att(x_ln1, v_first, img))
        x = x + x_att

        x_ln2 = self._apply_layer_norm(self.ln2, x)
        x = x + (self.ffn(x_ln2) if img is None else self.ffn(x_ln2, img))

        return x, v_first

    def forward_with_state(self, x, v_first, layer_state, img=None, inplace=False):
        """
        Stateful forward pass for inference.

        Args:
            x: Input [B, T, C]
            v_first: v_first state
            layer_state: Dict containing att_x_prev, att_kv, ffn_x_prev
            inplace: update the tensors of ``layer_state`` in place (serving state pool views); the
                returned dict then holds those same tensors

        Returns:
            x: Output [B, T, C]
            v_first: Updated v_first
            new_layer_state: Updated layer_state dict
        """
        if self.layer_id == 0 and not self.skip_ln0:
            x = self._apply_layer_norm(self.ln0, x)
        if img is not None:
            x = img.entry(self.layer_id, x)
        if _fb.enabled(self):
            out = _fb.forward_with_state(self, x, v_first, layer_state, img, inplace)
            if out is not None:
                return out

        x_ln1 = self._apply_layer_norm(self.ln1, x)
        x_att, v_first, new_att_x, new_att_kv = self.att.forward_with_state(
            x_ln1, v_first,
            layer_state['att_x_prev'],
            layer_state['att_kv'],
            img,
            inplace,
        )
        x = x + x_att

        x_ln2 = self._apply_layer_norm(self.ln2, x)
        x_ffn, new_ffn_x = self.ffn.forward_with_state(x_ln2, layer_state['ffn_x_prev'], img, inplace)
        x = x + x_ffn

        # Saved x_prev values are post-LayerNorm (consistent with official implementation); new
        # (not in-place) states are fp32.
        new_layer_state = {'att_x_prev': new_att_x, 'att_kv': new_att_kv, 'ffn_x_prev': new_ffn_x}

        return x, v_first, new_layer_state


class RWKV7Model(GenerationMixin, nn.Module):
    """RWKV7 model with Transformers-style .generate() support."""

    def __init__(self, config):
        super().__init__()
        self.config = config

        self.emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([RWKV7Block(config, i) for i in range(config.n_layer)])
        self.ln_out = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self._emb_preprocessed = False
        # Pipeline parallelism (rwkv7/pipeline.py apply_pipeline): the layers split across devices. None: one
        # device, and the loops below run exactly as they are.
        self.pipeline = None

    def forward(self, idx, logits_to_keep=None):
        """
        Forward pass.

        Args:
            idx: Input token IDs [B, T]
            logits_to_keep: Only keep logits for the last N tokens (saves memory).
                           None returns logits for all tokens.

        Returns:
            logits: [B, T, vocab_size] or [B, logits_to_keep, vocab_size]
        """
        B, T = idx.size()
        ctx_len = getattr(self.config, 'ctx_len', None)
        if ctx_len is not None and T > ctx_len:
            # Official RWKV RNN mode can run beyond the trained context (degraded
            # quality, no crash). Warn instead of raising so long prompts still work.
            import warnings
            warnings.warn(f"Sequence length {T} exceeds trained context {ctx_len}; "
                          f"output quality may degrade.", RuntimeWarning, stacklevel=2)
        if self.pipeline is not None:
            return _pp.forward(self, idx, logits_to_keep)

        x = self.emb(idx)
        v_first = torch.empty_like(x)

        use_peft = getattr(self.config, 'use_peft', False) or getattr(self, '_is_peft_model', False)
        for block in self.blocks:
            if getattr(self.config, 'grad_cp', 0) == 1 and self.training:
                if use_peft:
                    x, v_first = torch_checkpoint(block, x, v_first, use_reentrant=False)
                elif DEEPSPEED_AVAILABLE and hasattr(deepspeed, 'checkpointing'):
                    x, v_first = deepspeed.checkpointing.checkpoint(block, x, v_first)
                else:
                    x, v_first = torch_checkpoint(block, x, v_first, use_reentrant=False)
            else:
                x, v_first = block(x, v_first)

        x = self.ln_out(x)

        if logits_to_keep is not None and logits_to_keep < T:
            x = x[:, -logits_to_keep:, :]

        x = self.head(x)

        return x

    def forward_from_embeddings(self, x, *, img=None, return_hidden=False, logits_to_keep=None, grad_ckpt=False):
        """Stateless (GPT-mode) pass on caller-supplied embeddings [B, T, C].

        img: optional ImageContext (vision readers: additions at image positions only; ``img.hidden`` collects
        every block's output). return_hidden: the last block's output (before ``ln_out``) instead of logits."""
        if self.pipeline is not None:
            return _pp.forward_from_embeddings(self, x, img=img, return_hidden=return_hidden,
                                               logits_to_keep=logits_to_keep, grad_ckpt=grad_ckpt)
        v_first = torch.empty_like(x)
        for block in self.blocks:
            if grad_ckpt and torch.is_grad_enabled():
                x, v_first = torch_checkpoint(block, x, v_first, img, use_reentrant=False)
            else:
                x, v_first = block(x, v_first) if img is None else block(x, v_first, img)
            if img is not None:
                img.keep(x)
        if return_hidden:
            return x
        if logits_to_keep is not None and logits_to_keep < x.shape[1]:
            x = x[:, -logits_to_keep:, :]
        return self.head(self.ln_out(x))

    def forward_with_state(self, idx, states=None, *, logits_to_keep=None):
        """
        Stateful forward pass for inference.

        Args:
            idx: Input tokens [B, T]
            states: List of per-layer states

        Returns:
            logits: Output logits [B, T, vocab_size]
            new_states: Updated states list
        """
        return self.forward_from_embeddings_with_state(self.emb(idx), states, logits_to_keep=logits_to_keep)

    def forward_from_embeddings_with_state(self, x, states=None, img=None, *, logits_to_keep=None):
        """Prefill recurrent state from text and already projected image embeddings.

        img: optional ImageContext (vision readers: additions at image positions only)."""
        if self.pipeline is not None:
            return _pp.forward_from_embeddings_with_state(self, x, states, img, logits_to_keep=logits_to_keep)
        if logits_to_keep is not None and logits_to_keep < 1:
            raise ValueError("logits_to_keep must be positive")
        v_first = torch.empty_like(x)

        if states is None:
            states = self.init_state(x.shape[0])

        new_states = []
        for i, block in enumerate(self.blocks):
            blk = cast(RWKV7Block, block)
            x, v_first, new_layer_state = blk.forward_with_state(x, v_first, states[i], img)
            new_states.append(new_layer_state)
            if img is not None:
                img.keep(x)

        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:, :]
        x = self.ln_out(x)
        x = self.head(x)

        return x, new_states

    def init_state(self, batch_size):
        """
        Initialize all layer states.

        Each layer has 3 states:
        - att_x_prev: Attention x_prev [B, C]
        - att_kv: WKV state [B, H, N, N]
        - ffn_x_prev: FFN x_prev [B, C]

        With pipeline parallelism each layer's state is on that layer's device.
        """
        if self.pipeline is not None:
            return _pp.init_state(self, batch_size)
        N = getattr(self.config, 'head_size_a', 64)
        H = self.config.dim_att // N
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        states = []
        for _ in range(self.config.n_layer):
            layer_state = {
                'att_x_prev': torch.zeros(batch_size, self.config.n_embd, dtype=dtype, device=device),
                'att_kv': torch.zeros(batch_size, H, N, N, dtype=torch.float32, device=device),
                'ffn_x_prev': torch.zeros(batch_size, self.config.n_embd, dtype=dtype, device=device)
            }
            states.append(layer_state)
        return states

    def forward_batch_dynamic(self, tokens_list: List[List[int]], states=None, full_output=False):
        """
        Dynamic batched forward pass for variable-length sequences.

        Processes sequences of different lengths efficiently without padding
        by tracking per-sequence positions and batching aligned chunks.

        Args:
            tokens_list: List of token sequences, each can have different length.
            states: Initial states; auto-initialized if None.
            full_output: If True, return logits for all positions (default: last only).

        Returns:
            logits: List[Tensor] per sequence.
                - full_output=False: each element is [vocab_size]
                - full_output=True: each element is [T_i, vocab_size]
            states: Updated states.
        """
        assert isinstance(tokens_list, list), "tokens_list must be a list of token sequences"

        batch_size = len(tokens_list)
        lengths = [len(tokens) for tokens in tokens_list]

        if states is None:
            states = self.init_state(batch_size)

        pos = [0] * batch_size

        if full_output:
            outputs = [torch.empty((0, self.config.vocab_size),
                                  dtype=next(self.parameters()).dtype,
                                  device=self.head.weight.device)   # the logits' device (pipeline: the last)
                      for _ in range(batch_size)]
        else:
            outputs = [None] * batch_size

        while True:
            active = [i for i in range(batch_size) if pos[i] < lengths[i]]
            if not active:
                break

            step = min(lengths[i] - pos[i] for i in active)

            batch_tokens = [tokens_list[i][pos[i]:pos[i]+step] for i in active]

            batch_ids = torch.tensor(batch_tokens, dtype=torch.long,
                                    device=next(self.parameters()).device)

            batch_states = self._extract_batch_states(states, active)

            batch_logits, batch_new_states = self.forward_with_state(batch_ids, batch_states)

            for k, i in enumerate(active):
                if full_output:
                    outputs[i] = torch.cat([outputs[i], batch_logits[k]], dim=0)
                else:
                    outputs[i] = batch_logits[k, -1, :]

                self._update_batch_state(states, i, batch_new_states, k)

                pos[i] += step

        return outputs, states

    def _extract_batch_states(self, states, indices):
        """Extract batch states for the given indices."""
        batch_states = []
        for layer_state in states:
            batch_layer_state = {}
            for key, value in layer_state.items():
                if isinstance(value, torch.Tensor):
                    batch_layer_state[key] = value[indices]
                else:
                    batch_layer_state[key] = value
            batch_states.append(batch_layer_state)
        return batch_states

    def _update_batch_state(self, states, target_idx, batch_states, source_idx):
        """Write batch_states[source_idx] back into states[target_idx]."""
        for layer_idx in range(len(states)):
            for key, value in batch_states[layer_idx].items():
                if isinstance(value, torch.Tensor):
                    states[layer_idx][key][target_idx] = value[source_idx]

    def load_state_dict(self, state_dict, strict=True, assign: bool = False):
        """Load weights in any of the ways RWKV-7 files store them: a flat ``r_k``, ``v`` parameters of the first layer (no
        model uses them), an embedding that is normalized already (there is no ``blocks.0.ln0`` then, and the model keeps
        none: ``state_dict()`` gives what was loaded).

        strict: as for any module, tensors that are missing or not the model's are an error that names them. With
        strict=False the caller has to look at the names returned: what is missing keeps the value it has."""
        # A shallow copy is enough: entries are only replaced or dropped, never modified in place
        # (a deep copy doubled peak host memory while loading).
        new_state_dict = cast(dict[str, Any], dict(state_dict))

        emb_key = 'emb.weight'
        ln0_weight_key = 'blocks.0.ln0.weight'
        ln0_bias_key = 'blocks.0.ln0.bias'

        source_has_ln0 = ln0_weight_key in state_dict or ln0_bias_key in state_dict
        # Whether the dict says how the embedding is stored: a whole checkpoint does. A partial one does not (a layer, an
        # adapter's saved modules, a new embedding by itself), and must not switch the first LayerNorm on or off.
        whole = emb_key in state_dict and 'blocks.0.ln1.weight' in state_dict and len(self.blocks) > 0

        # Flatten r_k to match module parameter shape
        for key in list(new_state_dict.keys()):
            if key.endswith('att.r_k'):
                tensor = new_state_dict[key]
                if tensor.ndim == 1:
                    H = self.config.dim_att // self.config.head_size_a
                    N = self.config.head_size_a
                    new_state_dict[key] = tensor.view(H, N)

        # Layer 0 v-params are not used in the official implementation
        drop_layer0_v_params = False
        if len(self.blocks) > 0:
            first_block = cast(RWKV7Block, self.blocks[0])
            drop_layer0_v_params = not hasattr(first_block.att, 'v1')

        for suffix in ('0', '1', '2'):
            v_key = f'blocks.0.att.v{suffix}'
            if v_key in new_state_dict and drop_layer0_v_params:
                # Official implementation ignores layer-0 v params (v_first = v there)
                new_state_dict.pop(v_key, None)

        if whole:
            # A model whose embedding is normalized already has no first LayerNorm, among its modules as in its file: what
            # it saves is then read back as the same model. (It kept the LayerNorm it does not use, saved its tensors, and
            # was read back as a model whose embedding is still to be normalized.)
            first = cast(RWKV7Block, self.blocks[0])
            if not source_has_ln0:
                first.ln0 = nn.Identity()
            elif not isinstance(first.ln0, nn.LayerNorm):
                first.ln0 = nn.LayerNorm(self.config.n_embd, device=self.emb.weight.device, dtype=self.emb.weight.dtype)
            self._emb_preprocessed = first.skip_ln0 = not source_has_ln0

        return super().load_state_dict(new_state_dict, strict=strict, assign=assign)
