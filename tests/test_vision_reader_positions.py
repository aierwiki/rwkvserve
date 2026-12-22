"""Image positions: ``ReaderRunner.image_positions`` (from the image header, before any image work; it gives
usage.prompt_tokens and the batcher's position budget) = the embeddings the reader returns in ``prefill_batch``, first
and second look apart (the second look's count also places the LoRA boundary of ``lora_skip_second``).

Regression (A100 run, 12-18: "the tower read 351 image positions, the header predicted 352"): the prediction took
the K asked of each look as its token count, but the reader pools an h x w grid to ``grid_for(K, h, w)`` cells, about
K and often not exactly. A 13 x 16 grid (a 500 x 400 image) reads 208 + 143 = 351 positions, the header said
208 + 144; a 640 x 480 image (15 x 20) reads 300 + 140, the header said 444. The second-look count ``e.k2`` was the
asked K2 too, so the LoRA boundary was off by the same amount (training and serving alike). With the default recipe
the first look is never pooled (K = all features up to 1344 x 1344); pooled-first recipes (k_small 144) had the same
mismatch on the first look. Every serving test turns ``ImagePositionsWarning`` into an error (conftest.py).

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_positions.py
"""
import random
from types import SimpleNamespace

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import ImagePositionsWarning, PrefillJob, ReaderRunner

from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, pick_k
from rwkvtune.vision.reader.modules import grid_for

from test_vision_reader_serving import data_url, image_part, rand, text_part  # noqa: F401

RECIPES = {
    "default": ReaderRecipe(),                                              # first look unpooled, second 144
    "pooled first look": ReaderRecipe(k_small=144, k_large=576),            # both looks pooled
    "one look, pooled": ReaderRecipe(k_small=144, k_large=576, two_look_k=0),
}
# (width, height) for the fake tower (one cell per 16 x 16 px): tower grid, second look's 144 -> tokens
SIZES = [
    (256, 208),   # 13 x 16: 143, the A100 case (208 + 143 = 351, predicted 352)
    (208, 256),   # 16 x 13: 143
    (320, 240),   # 15 x 20 (a 640 x 480 image's grid): 140
    (416, 128),   # 8 x 26: 147
    (64, 784),    # 49 x 4: 126
    (48, 1008),   # 63 x 3: 165
    (224, 224),   # 14 x 14: 144 (square: exact)
    (64, 48),     # 3 x 4: unpooled, 12
]


def cells(K, h, w):
    gh, gw = grid_for(K, h, w)
    return gh * gw


def with_recipe(vr, recipe):
    """The fixture's reader and weights under another recipe."""
    return VisionReaderRWKV(vr.rwkv, vr.tower, vr.tok, vr.reader, recipe).eval()


def prefill_recording(runner, rendered):
    """prefill_batch through the whole prompt; returns (embeds read, _assemble_parts output)."""
    seen = {}
    original = runner._assemble_parts

    def record(keys, embeds, vecs):
        out = original(keys, embeds, vecs)
        seen.update(embeds=embeds, out=out)
        return out

    runner._assemble_parts = record
    try:
        runner.prefill_batch([PrefillJob(rendered, 0, None, end=len(rendered.keys))])
    finally:
        del runner._assemble_parts
    return seen["embeds"], seen["out"]


@pytest.mark.parametrize("recipe", list(RECIPES))
@pytest.mark.parametrize("size", SIZES)
def test_header_prediction_is_what_the_reader_reads(rand, recipe, size):
    vr = with_recipe(rand, RECIPES[recipe])
    runner = ReaderRunner(vr)
    r = vr.recipe
    h, w = vr.tower.grid_size(SimpleNamespace(width=size[0], height=size[1]))
    n = h * w
    # independent statement of the rule: each look yields its K's grid_for cells
    want = (cells(pick_k(n, train=False, k_small=r.k_small, k_large=r.k_large), h, w),
            cells(min(r.two_look_k, n), h, w) if r.two_look_k else 0)
    assert runner.image_positions(size) == want

    rendered = runner.render([ChatMessage(role="user", content=[text_part("What is it?"), image_part(
        data_url(*size, seed=20))])])
    embeds, (x, mask, inject, spans, _) = prefill_recording(runner, rendered)
    (e,) = embeds
    assert (e.shape[0] - getattr(e, "k2", 0), getattr(e, "k2", 0)) == want
    # usage.prompt_tokens = the positions the model actually ran
    assert rendered.positions == x.shape[1]
    # the LoRA covers exactly the first look (the default recipe skips the second look), the state channel both
    (start, n_lora), = spans
    assert n_lora == want[0] and int(mask.sum()) == want[0]
    layer = vr.reader.state_layers[0]
    assert int((inject[layer][0].abs().sum(-1) > 0).sum()) == sum(want)
    assert mask[0, start:start + n_lora].all()


def test_the_a100_case(rand):
    """A 13 x 16 grid, default recipe: 208 + 143 = 351 positions (the header used to say 352)."""
    runner = ReaderRunner(rand)
    assert runner.image_positions((256, 208)) == (208, 143)
    rendered = runner.render([ChatMessage(role="user", content=[text_part("Q?"), image_part(
        data_url(256, 208, seed=21))])])
    embeds, (x, *_) = prefill_recording(runner, rendered)
    assert embeds[0].shape[0] == 351 and embeds[0].k2 == 143 and rendered.positions == x.shape[1]


def test_a_wrong_prediction_warns(rand, monkeypatch):
    """The check in prefill_batch is live (conftest.py makes it an error everywhere else)."""
    runner = ReaderRunner(rand)
    rendered = runner.render([ChatMessage(role="user", content=[text_part("Q?"), image_part(
        data_url(256, 208, seed=21))])])
    monkeypatch.setattr(runner, "image_positions", lambda size: (208, 144))   # the old prediction
    with pytest.warns(ImagePositionsWarning, match=r"\(208, 143\).*\(208, 144\)"):
        runner.prefill(rendered)


# ---------------------------------------------------------------------------------------------- the tower grid
def processors():
    """Qwen3.5's image processor classes available here (PIL always; torchvision when installed)."""
    out = []
    try:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
        out.append(Qwen2VLImageProcessorPil)
    except ImportError:
        pass
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        out.append(Qwen2VLImageProcessor)
    except ImportError:   # needs torchvision
        pass
    return out


def header_sizes():
    rng = random.Random(0)
    sizes = [(500, 400), (400, 500), (640, 480), (448, 448), (447, 449), (1344, 1344), (1345, 1343), (1920, 1080),
             (300, 200), (100, 100), (4000, 3000), (4000, 30), (30, 4000), (1023, 767), (2016, 2016), (33, 6000)]
    return sizes + [(rng.randint(16, 3000), rng.randint(16, 3000)) for _ in range(40)]


@pytest.mark.parametrize("processor", processors(), ids=lambda c: c.__name__)
def test_tower_grid_from_the_header_is_the_processor_grid(processor):
    """``Tower.grid_size`` (header only) = the merged grid of the processor's image_grid_thw (what ``forward``
    reads), with the processor configured as ``Tower.__init__`` does for Qwen3.5 (patch 16, merge 2), across the
    pixel budget's lower and upper clamps and extreme aspect ratios."""
    from PIL import Image
    from rwkvtune.vision.reader.tower import Tower

    r = ReaderRecipe()
    tower = Tower.__new__(Tower)
    torch.nn.Module.__init__(tower)
    tower.merge = 2
    tower.proc = processor(patch_size=16, merge_size=2, temporal_patch_size=2)
    tower.proc.size = {"shortest_edge": r.min_pixels, "longest_edge": r.max_pixels}
    for W, H in header_sizes():
        thw = tower.prepare([Image.new("RGB", (W, H))])["image_grid_thw"][0].tolist()
        assert tower.grid_size(SimpleNamespace(width=W, height=H)) == (thw[1] // 2, thw[2] // 2), (W, H)
