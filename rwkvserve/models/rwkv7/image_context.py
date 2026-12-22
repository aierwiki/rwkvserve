"""Extra computation at image positions of a frozen RWKV-7 (question-first vision readers).

An ``ImageContext`` is passed along one forward pass. At text positions every value is computed exactly as
without it (``torch.where`` keeps the original tensor there), so a text-only input, or any text token after an
image, runs the original weights and gives bit-identical outputs.

What it can do at image positions:
- ``linear``: add a low-rank delta ``B(A x)`` to receptance / key / value / output (time mix) and key / value
  (channel mix);
- ``offset``: add per-channel offsets to the decay (``w0``) and in-context learning rate (``a0``) pre-activations;
- ``entry``: add a vector to the residual stream at the entry of chosen layers (after ``ln0`` at layer 0);
- ``hidden``: keep every block's output (the reader reads the question through them).
"""
import torch


class ImageContext:
    def __init__(self, mask=None, lora=None, inject=None, collect=False, mask_any=None, mask2=None, lora2=None):
        """mask: [B, T] bool, positions whose linear maps get the low-rank delta (ignored without ``lora``).
        lora: module with ``delta(name, layer, x)``, ``w0`` / ``a0`` of shape [n_layer, C] and ``scale``
            (``rwkvtune.vision.reader.ImageLoRA``).
        inject: {layer: [B, T, C]} residual additions (zero outside image positions).
        collect: keep every block's output in ``self.hidden``.
        mask_any: whether ``mask`` has a True position, when the caller knows it (saves a device sync).
        mask2, lora2: a second adapter at its own positions (the reader's second look), computed for those only."""
        self.lora = lora
        self.lora2, self.at = lora2, None   # at: (rows, positions) of the second adapter
        if mask2 is not None and lora2 is not None:
            at = mask2.nonzero(as_tuple=True)
            self.at = at if at[0].shape[0] else None
        if mask is None or lora is None:
            self.mask = None
        else:
            self.mask = mask.unsqueeze(-1) if (bool(mask.any()) if mask_any is None else mask_any) else None
        self.inject = inject or {}
        self.hidden = [] if collect else None

    def _mask_as(self, dtype):
        """The mask as 0/1 in ``dtype``: where(mask, y + d, y) == addcmul(y, d, m) value for value (y + d*1 rounds once
        like y + d; y + d*0 = y), one kernel instead of two (rwkvtune's ImageContext does the same, 12-17)."""
        cache = self.__dict__.setdefault('_mask_cache', {})
        m = cache.get(dtype)
        if m is None:
            m = cache[dtype] = self.mask.to(dtype)
        return m

    def linear(self, name, layer, x, y):
        if self.mask is not None:
            y = torch.addcmul(y, self.lora.delta(name, layer, x).to(y.dtype), self._mask_as(y.dtype))
        if self.at is not None:
            y = y.index_put(self.at, self.lora2.delta(name, layer, x[self.at]).to(y.dtype), accumulate=True)
        return y

    def offset(self, name, layer, pre):
        if self.mask is not None:
            pre = torch.addcmul(pre, self.lora.scale * getattr(self.lora, name)[layer].to(pre.dtype), self._mask_as(pre.dtype))
        if self.at is not None:
            d = self.lora2.scale * getattr(self.lora2, name)[layer].to(pre.dtype)
            pre = pre.index_put(self.at, d.expand(self.at[0].shape[0], -1), accumulate=True)
        return pre

    def entry(self, layer, x):
        add = self.inject.get(layer)
        return x if add is None else x + add.to(x.dtype)

    def keep(self, x):
        if self.hidden is not None:
            self.hidden.append(x)
