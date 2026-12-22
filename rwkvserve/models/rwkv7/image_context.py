"""Extra computation at image positions of a frozen RWKV-7 (question-first vision readers).

An ``ImageContext`` is passed along one forward pass. At text positions every value is computed exactly as
without it (only image positions' rows are changed), so a text-only input, or any text token after an
image, runs the original weights and gives bit-identical outputs.

What it can do at image positions:
- ``linear``: add a low-rank delta ``B(A x)`` to receptance / key / value / output (time mix) and key / value
  (channel mix);
- ``offset``: add per-channel offsets to the decay (``w0``) and in-context learning rate (``a0``) pre-activations;
- ``entry``: add a vector to the residual stream at the entry of chosen layers (after ``ln0`` at layer 0);
- ``hidden``: keep every block's output (the reader reads the question through them).
"""
import torch


def stretches(rows, at_least=32):
    """[(start, stop)] of the stretches of neighbouring values in ``rows`` (ascending), or None when they are shorter than
    ``at_least`` on average: slices of a tensor cost less than gathers and scatters only when they are long."""
    r = rows.cpu()
    first = torch.cat([r.new_zeros(1), ((r[1:] - r[:-1]) != 1).nonzero()[:, 0] + 1])
    if r.shape[0] < at_least * first.shape[0]:
        return None
    last = torch.cat([first[1:], r.new_tensor([r.shape[0]])]) - 1
    return list(zip(r[first].tolist(), (r[last] + 1).tolist()))


def add_delta_(y, x, rows, runs, delta):
    """y[rows] += delta(x[rows]) in place, x and y [B, T, channels] (contiguous), each row once; runs: ``stretches(rows)``."""
    x, flat = x.flatten(0, 1), y.view(-1, y.shape[-1])
    if runs is None:
        flat.index_add_(0, rows, delta(x.index_select(0, rows)).to(y.dtype))
    elif len(runs) == 1:
        (a, b), = runs
        flat[a:b].add_(delta(x[a:b]))
    else:
        d = delta(torch.cat([x[a:b] for a, b in runs]))
        for (a, b), part in zip(runs, d.split([b - a for a, b in runs])):
            flat[a:b].add_(part)
    return y


class ImageContext:
    def __init__(self, mask=None, lora=None, inject=None, collect=False, mask_any=None, mask2=None, lora2=None, runs=None,
                 runs2=None):
        """mask: [B, T] bool, positions whose linear maps get the low-rank delta (ignored without ``lora``).
        lora: module with ``delta(name, layer, x)``, ``w0`` / ``a0`` of shape [n_layer, C] and ``scale``
            (``rwkvtune.vision.reader.ImageLoRA``). One that holds the delta's factors as ``A_<name>`` [n_layer, r, in] and
            ``B_<name>`` [n_layer, out, r] can be part of a fused block (``fused_block.py``).
        inject: {layer: [B, T, C]} residual additions (zero outside image positions).
        collect: keep every block's output in ``self.hidden``.
        mask_any: False when the caller knows that ``mask`` has no True position (saves a device sync).
        mask2, lora2: a second adapter at its own positions (the reader's second look).
        runs, runs2: in place of a mask, for a caller that knows its True positions: their stretches [(start, stop)] as rows
            of a [B * T, C] tensor. Nothing is read back from the device then."""
        self.lora, self.lora2 = lora, lora2
        self.rows, self.runs = (None, None) if mask_any is False else self._positions(mask, runs, lora)
        self.rows2, self.runs2 = self._positions(mask2, runs2, lora2)
        self.mask = None if self.rows is None else mask.unsqueeze(-1)
        self.inject = inject or {}
        self.hidden = [] if collect else None
        self.fused = None   # the adapters as ``fused_block.py`` takes them, made by the first block that does

    @staticmethod
    def _positions(mask, runs, lora):
        """An adapter's positions as (rows of [B * T, C], their stretches): one of the two may be None, both if it has none."""
        if lora is None or (mask is None and not runs):
            return None, None
        if runs is not None:
            return None, runs
        rows = mask.flatten().nonzero()[:, 0]
        return (rows, stretches(rows)) if rows.shape[0] else (None, None)

    def placed_adapters(self):
        """[(lora, rows of [B * T, C], their stretches)] of the adapters in use, rows or stretches: all that ``linear`` and
        ``offset`` add. ``fused_block.py`` runs any context that tells it this (rwkvtune's too)."""
        return [(lora, rows, runs) for lora, rows, runs in ((self.lora, self.rows, self.runs), (self.lora2, self.rows2, self.runs2))
                if rows is not None or runs is not None]

    def linear(self, name, layer, x, y):
        """Adds the adapters' deltas to y (contiguous, changed in place), a linear map's output for x. They are computed for
        their positions only, like rwkvtune's ImageContext: products of the same shapes, so both give the same bits."""
        for lora, rows, runs in self.placed_adapters():
            add_delta_(y, x, rows, runs, lambda rows_of_x: lora.delta(name, layer, rows_of_x))
        return y

    def offset(self, name, layer, pre):
        """Adds the adapters' per-channel offsets to pre (contiguous, changed in place) at their positions."""
        flat = pre.view(-1, pre.shape[-1])
        for lora, rows, runs in self.placed_adapters():
            d = lora.scale * getattr(lora, name)[layer].to(pre.dtype)
            if runs is None:
                flat.index_add_(0, rows, d.expand(rows.shape[0], -1))
            for a, b in runs or ():
                flat[a:b].add_(d)
        return pre

    def entry(self, layer, x):
        add = self.inject.get(layer)
        return x if add is None else x + add.to(x.dtype)

    def keep(self, x):
        if self.hidden is not None:
            self.hidden.append(x)
