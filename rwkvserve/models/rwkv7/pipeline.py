"""Pipeline (layer-split) parallelism: one RWKV-7 model's layers on several devices, in one process.

Placement (``apply_pipeline``): the blocks are cut into contiguous stages, one per device (default: balanced by
parameter bytes, ``split_layers``); the embedding sits on the first device, ``ln_out`` and the head on the last. Each
layer's recurrent state (att_x_prev, att_kv, ffn_x_prev) lives on that layer's device: the serving state pool is one
pool per stage (``SchedulerCore.stage_pools``), ``init_state`` and the State Cache place each layer's state on its
device. When a forward crosses into the next stage, the hidden state ``x`` and ``v_first`` (layer 0's value, which
every later layer reads) move to the next device (``PipelinePlan.transfer``): two contiguous [B, T, C] copies per
boundary per forward. Weights and states never move.

Exactness: every op runs on the same values with the same shapes as on one device, so on devices of the same GPU model
the outputs are bit-identical to the unsplit model (CPU tests compare bitwise; ``benchmarks/pp_check.py`` on GPUs).

Vision readers: the tower, the reader and its prefix vectors stay on the first device with the embedding. An image
context (``ImageContext``: image-position LoRA, state-channel injections, mask) made there is mirrored on each later
stage's device when the forward enters that stage (``stage_context``): the mask and that stage's injections are copied;
the LoRA runs its own ``delta`` on copies of that stage's layers (``_StageModule``, cached per stage and rebuilt when
the weights change). Hidden states the context collects (the reader reads the question through every layer's output)
are copied back to the first device.

CUDA graphs: one graph per stage and batch size, replayed in stage order with the boundary copies in between
(``rwkvserve.inference.cuda_graph``): a captured graph cannot span devices.

Not here: tensor parallelism (each layer's matmuls split across devices: time-mix by heads, channel-mix key by columns
and value by rows; see the README). The model functions below mirror ``RWKV7Model``'s loops with the stage boundaries
added; the single-device loops in model.py are untouched.
"""
import copy
import inspect
import itertools
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint

Device = Union[str, torch.device]


def _param_bytes(module) -> int:
    return sum(t.numel() * t.element_size() for t in itertools.chain(module.parameters(), module.buffers()))


def split_layers(costs: Sequence[float], n_stages: int, first_extra: float = 0.0, last_extra: float = 0.0) -> List[int]:
    """Layers per stage: the contiguous split of layers with ``costs`` into ``n_stages`` non-empty stages that
    minimises the largest stage cost (the first stage also carries ``first_extra``, the last ``last_extra``). Ties go
    to the split with more layers in earlier stages. Exact (dynamic programming)."""
    n = len(costs)
    if not 1 <= n_stages <= n:
        raise ValueError(f"Cannot split {n} layers into {n_stages} non-empty pipeline stages")
    prefix = [0.0]
    for c in costs:
        prefix.append(prefix[-1] + float(c))

    def cost(s, i, j):   # stage s holds layers [i, j)
        return prefix[j] - prefix[i] + (first_extra if s == 0 else 0.0) + (last_extra if s == n_stages - 1 else 0.0)

    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(n_stages + 1)]
    cut = [[0] * (n + 1) for _ in range(n_stages + 1)]
    best[0][0] = 0.0
    for s in range(1, n_stages + 1):
        for j in range(s, n - (n_stages - s) + 1):
            for i in range(j - 1, s - 2, -1):   # the last cut first: ties keep more layers in earlier stages
                value = max(best[s - 1][i], cost(s - 1, i, j))
                if value < best[s][j]:
                    best[s][j], cut[s][j] = value, i
    layers, j = [], n
    for s in range(n_stages, 0, -1):
        i = cut[s][j]
        layers.append(j - i)
        j = i
    return layers[::-1]


class _LayerSlice:
    """Rows [start, start + n) of a per-layer tensor, indexed by the global layer number."""
    __slots__ = ("t", "start")

    def __init__(self, t, start):
        self.t, self.start = t, start

    def __getitem__(self, layer):
        j = layer - self.start
        if not 0 <= j < self.t.shape[0]:
            raise IndexError(f"layer {layer} is not in this pipeline stage (layers {self.start}.."
                             f"{self.start + self.t.shape[0] - 1})")
        return self.t[j]


class _StageModule:
    """A module of per-layer tensors (the reader's image-position LoRA: ``A_r`` [n_layer, rank, C], ``w0`` [n_layer, C],
    ...) for the layers of one stage, on that stage's device. Its methods are the module's own code run on these copies
    (``type(module).delta(self, ...)``); other attributes (``scale``) are read from the module each time."""

    def __init__(self, module, device, start, end, n_layer):
        self.__dict__["_module"] = module
        named = itertools.chain(module.named_parameters(recurse=False), module.named_buffers(recurse=False))
        for name, t in named:
            if t is None:
                continue
            t = t.detach()
            if t.dim() >= 1 and t.shape[0] == n_layer:
                self.__dict__[name] = _LayerSlice(t[start:end].to(device), start)
            else:
                self.__dict__[name] = t.to(device)

    def __getattr__(self, name):
        module = self.__dict__.get("_module")
        if module is None:
            raise AttributeError(name)
        method = inspect.getattr_static(type(module), name, None)
        if inspect.isfunction(method):   # a plain method of the module's class: run on these tensors
            return method.__get__(self)
        return getattr(module, name)


class StageTensors:
    """One state tensor of every layer, split by stage: ``parts[s]`` is [layers of stage s, ...] on stage s's device;
    ``[i]`` is layer i's tensor (what the forward loops index; a [n_layer, ...] tensor behaves the same)."""
    __slots__ = ("parts", "plan")

    def __init__(self, parts, plan):
        self.parts, self.plan = list(parts), plan

    def __getitem__(self, layer):
        return self.parts[self.plan.layer_stage[layer]][self.plan.layer_local[layer]]

    def __len__(self):
        return self.plan.n_layer


def _indexed(device: Device) -> torch.device:
    """``device`` with its index ("cuda" -> the current CUDA device): tensors report indexed devices."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


class PipelinePlan:
    """Which layers run on which device (``model.pipeline`` after ``apply_pipeline``)."""

    def __init__(self, devices: Sequence[Device], layers: Sequence[int]):
        if len(devices) != len(layers):
            raise ValueError(f"{len(devices)} pipeline devices but {len(layers)} stage sizes")
        if len(devices) < 2:
            raise ValueError("Pipeline parallelism needs at least two stages")
        if any(int(n) < 1 for n in layers):
            raise ValueError(f"Every pipeline stage needs at least one layer: {list(layers)}")
        self.devices = [_indexed(d) for d in devices]
        self.layers = [int(n) for n in layers]
        self.n_layer = sum(self.layers)
        self.bounds: List[Tuple[int, int]] = []
        self.layer_stage: List[int] = []
        self.layer_local: List[int] = []
        start = 0
        for s, n in enumerate(self.layers):
            self.bounds.append((start, start + n))
            self.layer_stage += [s] * n
            self.layer_local += list(range(n))
            start += n
        self.transfers = 0   # boundary copies of x / v_first so far (stats, tests)
        self._modules = {}   # (id(module), stage) -> (module, versions, _StageModule)

    def __repr__(self):
        return "PipelinePlan(" + ", ".join(f"{d}: layers {a}-{b - 1}" for d, (a, b) in zip(self.devices, self.bounds)) \
            + ")"

    @property
    def n_stages(self) -> int:
        return len(self.devices)

    @property
    def stages(self) -> List[Tuple[torch.device, int, int]]:
        """(device, first layer, end layer) per stage."""
        return [(d, a, b) for d, (a, b) in zip(self.devices, self.bounds)]

    @property
    def first(self) -> torch.device:
        return self.devices[0]

    @property
    def last(self) -> torch.device:
        return self.devices[-1]

    def layer_device(self, layer: int) -> torch.device:
        return self.devices[self.layer_stage[layer]]

    def describe(self) -> dict:
        return {"devices": [str(d) for d in self.devices], "layers": list(self.layers),
                "ranges": [[a, b - 1] for a, b in self.bounds]}

    # ------------------------------------------------------------------ crossing a boundary
    def transfer(self, t: torch.Tensor, stage: int) -> torch.Tensor:
        """``t`` on stage ``stage``'s device (x and v_first at a boundary; asynchronous between GPUs)."""
        self.transfers += 1
        return t.to(self.devices[stage], non_blocking=True)

    def stage_context(self, img, stage: int):
        """The image context ``img`` (made on the first device) for the layers of ``stage``, on its device: tensors
        copied (the injections of that stage's layers only), per-dtype caches copied, the LoRA as a ``_StageModule``.
        Collected hidden states are not touched (the forward copies them to the first device itself)."""
        if img is None:
            return None
        dev = self.devices[stage]
        start, end = self.bounds[stage]
        if hasattr(img, "mirror"):   # it knows its parts (rwkvtune's ImageContext)
            return img.mirror(lambda t: t.to(dev, non_blocking=True), lambda m: self.stage_module(m, stage), range(start, end))
        out = copy.copy(img)
        state = out.__dict__
        for name, value in list(state.items()):
            if name == "hidden":
                continue
            if torch.is_tensor(value):
                state[name] = value.to(dev, non_blocking=True)
            elif isinstance(value, dict):
                if name == "inject":
                    state[name] = {layer: t.to(dev, non_blocking=True) for layer, t in value.items()
                                   if start <= layer < end}
                else:   # caches keyed by dtype (the mask as 0/1)
                    state[name] = {k: v.to(dev, non_blocking=True) if torch.is_tensor(v) else v
                                   for k, v in value.items()}
            elif isinstance(value, torch.nn.Module):
                state[name] = self.stage_module(value, stage)
        return out

    def stage_module(self, module, stage: int) -> _StageModule:
        """``module``'s per-layer tensors for ``stage`` on its device (cached; rebuilt when a tensor of the module was
        modified in place or replaced)."""
        tensors = [t for _, t in itertools.chain(module.named_parameters(recurse=False),
                                                  module.named_buffers(recurse=False)) if t is not None]
        versions = tuple((id(t), t._version) for t in tensors)
        key = (id(module), stage)
        hit = self._modules.get(key)
        if hit is not None and hit[0] is module and hit[1] == versions:
            return hit[2]
        start, end = self.bounds[stage]
        with torch.no_grad():
            proxy = _StageModule(module, self.devices[stage], start, end, self.n_layer)
        self._modules[key] = (module, versions, proxy)
        return proxy


# ---------------------------------------------------------------------------------------------- placement
def layer_devices(model) -> Optional[List[torch.device]]:
    """Device of every layer of a split model (None: one device)."""
    plan = getattr(model, "pipeline", None)
    return None if plan is None else [plan.layer_device(i) for i in range(plan.n_layer)]


def head_device(model) -> torch.device:
    head = getattr(model, "head", None)
    if head is not None and getattr(head, "weight", None) is not None:
        return head.weight.device
    return next(model.parameters()).device


def apply_pipeline(model, devices: Sequence[Device], layers: Optional[Sequence[int]] = None,
                   first_extra_bytes: int = 0) -> PipelinePlan:
    """Split ``model`` (an RWKV7Model, on any one device) across ``devices`` in place: the embedding and blocks
    [0, layers[0]) on devices[0], ..., ``ln_out`` and the head on devices[-1]; ``model.pipeline`` is set.

    layers: layers per stage (default ``split_layers`` by parameter bytes: the embedding counts for the first stage,
    ln_out + head for the last, and ``first_extra_bytes`` (e.g. a vision tower and reader placed there) too). Apply it
    before any LoRA merge, so merges run on each layer's own device as on one device."""
    if getattr(model, "pipeline", None) is not None:
        raise ValueError("The model is already split across devices")
    for name in ("emb", "blocks", "ln_out", "head"):
        if not hasattr(model, name):
            raise TypeError(f"Pipeline parallelism needs an RWKV7Model (no '{name}')")
    devices = [_indexed(d) for d in devices]
    n_layer = len(model.blocks)
    if layers is None:
        layers = split_layers([_param_bytes(b) for b in model.blocks], len(devices),
                              first_extra=_param_bytes(model.emb) + first_extra_bytes,
                              last_extra=_param_bytes(model.ln_out) + _param_bytes(model.head))
    layers = [int(n) for n in layers]
    if sum(layers) != n_layer:
        raise ValueError(f"Pipeline stage sizes {layers} add up to {sum(layers)}, the model has {n_layer} layers")
    plan = PipelinePlan(devices, layers)
    with torch.no_grad():
        model.emb.to(plan.first)
        for dev, a, b in plan.stages:
            for i in range(a, b):
                model.blocks[i].to(dev)
        model.ln_out.to(plan.last)
        model.head.to(plan.last)
    model.pipeline = plan
    check_placement(model)
    return plan


def check_placement(model) -> None:
    """Raise unless every parameter and buffer of a split model is on its stage's device."""
    plan = model.pipeline

    def expect(module, dev, what):
        for name, t in itertools.chain(module.named_parameters(), module.named_buffers()):
            if t.device != dev:
                raise RuntimeError(f"{what}.{name} is on {t.device}, its pipeline stage on {dev}")

    expect(model.emb, plan.first, "emb")
    for i, block in enumerate(model.blocks):
        expect(block, plan.layer_device(i), f"blocks.{i}")
    expect(model.ln_out, plan.last, "ln_out")
    expect(model.head, plan.last, "head")
    known = {id(t) for m in [model.emb, model.ln_out, model.head, *model.blocks]
             for t in itertools.chain(m.parameters(), m.buffers())}
    stray = [n for n, t in itertools.chain(model.named_parameters(), model.named_buffers()) if id(t) not in known]
    if stray:
        raise RuntimeError(f"Tensors outside the embedding, blocks, ln_out and head are not placed: {stray[:4]}")


# ---------------------------------------------------------------------------------------------- forward passes
# The loops of RWKV7Model (model.py) with the stage boundaries; RWKV7Model dispatches here when model.pipeline is set.
def _keep(img, x, home):
    """``img.keep(x)``; collected hidden states go to the first device (the reader mixes them all there)."""
    if getattr(img, "hidden", None) is not None and x.device != home:
        x = x.to(home, non_blocking=True)
    img.keep(x)


def forward(model, idx, logits_to_keep=None):
    """RWKV7Model.forward (stateless; no gradient checkpointing)."""
    plan = model.pipeline
    x = model.emb(idx)
    v_first = torch.empty_like(x)
    for s, (_, a, b) in enumerate(plan.stages):
        if s:
            x, v_first = plan.transfer(x, s), plan.transfer(v_first, s)
        for i in range(a, b):
            x, v_first = model.blocks[i](x, v_first)
    x = model.ln_out(x)
    if logits_to_keep is not None and logits_to_keep < x.shape[1]:
        x = x[:, -logits_to_keep:, :]
    return model.head(x)


def forward_from_embeddings(model, x, *, img=None, return_hidden=False, logits_to_keep=None, grad_ckpt=False):
    """RWKV7Model.forward_from_embeddings (the returned hidden state / logits are on the last device)."""
    plan = model.pipeline
    home = x.device
    v_first = torch.empty_like(x)
    for s, (_, a, b) in enumerate(plan.stages):
        stage_img = img
        if s:
            x, v_first = plan.transfer(x, s), plan.transfer(v_first, s)
            stage_img = plan.stage_context(img, s)
        for i in range(a, b):
            block = model.blocks[i]
            if grad_ckpt and torch.is_grad_enabled():
                x, v_first = torch_checkpoint(block, x, v_first, stage_img, use_reentrant=False)
            else:
                x, v_first = block(x, v_first) if img is None else block(x, v_first, stage_img)
            if img is not None:
                _keep(img, x, home)
    if return_hidden:
        return x
    if logits_to_keep is not None and logits_to_keep < x.shape[1]:
        x = x[:, -logits_to_keep:, :]
    return model.head(model.ln_out(x))


def forward_from_embeddings_with_state(model, x, states=None, img=None, *, logits_to_keep=None):
    """RWKV7Model.forward_from_embeddings_with_state: ``states[i]`` (and the returned new state of layer i) on layer
    i's device, the logits on the last device."""
    if logits_to_keep is not None and logits_to_keep < 1:
        raise ValueError("logits_to_keep must be positive")
    plan = model.pipeline
    home = x.device
    v_first = torch.empty_like(x)
    if states is None:
        states = init_state(model, x.shape[0])
    new_states = []
    for s, (_, a, b) in enumerate(plan.stages):
        stage_img = img
        if s:
            x, v_first = plan.transfer(x, s), plan.transfer(v_first, s)
            stage_img = plan.stage_context(img, s)
        for i in range(a, b):
            x, v_first, new_layer_state = model.blocks[i].forward_with_state(x, v_first, states[i], stage_img)
            new_states.append(new_layer_state)
            if img is not None:
                _keep(img, x, home)
    if logits_to_keep is not None:
        x = x[:, -logits_to_keep:, :]
    return model.head(model.ln_out(x)), new_states


def init_state(model, batch_size):
    """RWKV7Model.init_state with each layer's state on its device."""
    plan = model.pipeline
    cfg = model.config
    N = getattr(cfg, 'head_size_a', 64)
    H = cfg.dim_att // N
    dtype = next(model.parameters()).dtype
    states = []
    for i in range(cfg.n_layer):
        dev = plan.layer_device(i)
        states.append({
            'att_x_prev': torch.zeros(batch_size, cfg.n_embd, dtype=dtype, device=dev),
            'att_kv': torch.zeros(batch_size, H, N, N, dtype=torch.float32, device=dev),
            'ffn_x_prev': torch.zeros(batch_size, cfg.n_embd, dtype=dtype, device=dev),
        })
    return states


def run_stage(model, stage: int, x, v_first, att_x_prevs, att_kvs, ffn_x_prevs):
    """The blocks of one stage, in place on the state views (``StageTensors``) of the serving pool: the serving
    decode / prefill step (``SchedulerCore``) and the per-stage CUDA graphs. ``x`` / ``v_first`` already on the stage's
    device (v_first None before layer 0)."""
    _, a, b = model.pipeline.stages[stage]
    blocks = model.blocks
    for i in range(a, b):
        layer_state = {'att_x_prev': att_x_prevs[i], 'att_kv': att_kvs[i], 'ffn_x_prev': ffn_x_prevs[i]}
        x, v_first, _ = blocks[i].forward_with_state(x, v_first, layer_state, None, True)
    return x, v_first
