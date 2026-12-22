"""A reader directory is served at the pixel budget of its own recipe (2026-12-20).

rwkvtune's reader trainer can train with a raised tower budget (--max-pixels, e.g. 1792 x 1792 instead of the default
1344 x 1344); the exported directory's recipe then carries max_pixels and a k_large that keeps large images unpooled.
Serving must not assume 1344 x 1344 anywhere:

- ``ReaderRunner.from_pretrained`` builds the tower with the directory's min_pixels / max_pixels;
- a page above 1344 x 1344 is read at 1692 features from a default directory and at 3087 from a 1792 x 1792 one (the
  Qwen processor's own resize rule under each budget), unpooled both times, and the positions predicted from the image
  header are the ones the prefill runs (``ImagePositionsWarning`` is an error in every serving test, conftest.py).

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_max_pixels.py
"""
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import ReaderRunner

from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV
from rwkvtune.vision.reader.model import pixel_budget
from rwkvtune.vision.reader.modules import look_tokens
from rwkvtune.vision.reader.tower import Tower

from test_vision_reader_positions import prefill_recording
from test_vision_reader_serving import C, D_VIS, L, FakeTower, image_part, rand, text_part  # noqa: F401

LO, HI = 1344 * 1344, 1792 * 1792
PAGE = (1700, 2200)            # a scanned letter page, 3.74 M pixels: above both budgets
RECIPES = {"default": ReaderRecipe(), "1792 x 1792": ReaderRecipe(**pixel_budget(HI))}
GRIDS = {"default": (47, 36), "1792 x 1792": (63, 49)}     # the page's tower grid (h, w) under each budget


def qwen_grid_tower(recipe):
    """``Tower`` with Qwen3.5's image processor (patch 16, merge 2) and no weights, at the recipe's pixel budget."""
    try:
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil as Processor
    except ImportError:
        try:
            from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor as Processor
        except ImportError:
            pytest.skip("no Qwen image processor in this transformers")
    tower = Tower.__new__(Tower)
    torch.nn.Module.__init__(tower)
    tower.merge = 2
    tower.proc = Processor(patch_size=16, merge_size=2, temporal_patch_size=2)
    tower.set_pixels(recipe.min_pixels, recipe.max_pixels)
    return tower


class BudgetTower(FakeTower):
    """FakeTower's features on the grid the Qwen processor gives an image under the recipe's pixel budget."""

    def __init__(self, recipe):
        super().__init__()
        self.real = qwen_grid_tower(recipe)

    def grid_size(self, image):
        return self.real.grid_size(image)


def page_url(size=PAGE):
    buffer = BytesIO()
    Image.new("RGB", size, (250, 248, 240)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def write_directory(path, vr, recipe):
    """A complete reader directory as rwkvtune's export writes it (the tower's files are not read: it is patched)."""
    from safetensors.torch import save_file
    from rwkvtune.vision.reader import export

    sd = {k: v.contiguous() for k, v in vr.reader.state_dict().items()}
    (path / "text_model").mkdir(parents=True)
    torch.save(vr.rwkv.state_dict(), path / "text_model" / "model.pth")
    save_file(sd, str(path / "reader.safetensors"))
    (path / "config.json").write_text(json.dumps({
        "model_type": "rwkv7_vision_reader", "format_version": export.FORMAT_VERSION,
        "text_model": "text_model/model.pth", "vision_tower": "vision_tower", "reader": "reader.safetensors",
        "recipe": recipe.to_dict(), "reader_config": export.reader_config(sd, L, C, D_VIS),
        "state_layers": list(vr.reader.state_layers)}))
    return str(path)


@pytest.mark.parametrize("name", list(RECIPES))
def test_runner_builds_the_tower_at_the_directorys_budget(rand, tmp_path, monkeypatch, name):
    recipe = RECIPES[name]
    built = []

    def tower(path, **kw):
        built.append(kw)
        return BudgetTower(SimpleNamespace(**kw))

    monkeypatch.setattr("rwkvtune.vision.reader.tower.Tower", tower)
    runner = ReaderRunner.from_pretrained(write_directory(tmp_path / "model", rand, recipe), device="cpu",
                                          dtype=torch.float32)
    assert built == [{"min_pixels": 448 * 448, "max_pixels": recipe.max_pixels}]
    assert runner.vr.recipe == recipe and runner.vr.largest_image_features == recipe.max_pixels // 1024
    # the header prediction of a large page uses that tower: unpooled first look, the second look's 144
    h, w = GRIDS[name]
    assert runner.image_positions(PAGE) == (h * w, look_tokens(144, h, w))
    assert runner.image_positions((640, 480)) == (300, look_tokens(144, 15, 20))     # small images: the same either way


@pytest.mark.parametrize("name", list(RECIPES))
def test_a_large_page_is_read_at_the_recipes_budget(rand, name):
    recipe = RECIPES[name]
    vr = VisionReaderRWKV(rand.rwkv, BudgetTower(recipe), rand.tok, rand.reader, recipe).eval()
    runner = ReaderRunner(vr)
    h, w = GRIDS[name]
    want = (h * w, look_tokens(144, h, w))
    assert want[0] == {"default": 1692, "1792 x 1792": 3087}[name] and want[0] <= vr.largest_image_features
    assert runner.image_positions(PAGE) == want
    rendered = runner.render([ChatMessage(role="user", content=[text_part("What is the total?"), image_part(page_url())])])
    embeds, (x, mask, inject, spans, _) = prefill_recording(runner, rendered)
    (e,) = embeds
    assert (e.shape[0] - e.k2, e.k2) == want                 # what the reader read = the header's prediction
    assert rendered.positions == x.shape[1]                  # usage.prompt_tokens = the positions the model ran
    (start, n_lora), = spans
    assert n_lora == want[0] and int(mask.sum()) == want[0]  # the LoRA covers exactly the unpooled first look


def test_default_recipe_is_the_1344_budget():
    """The serving default did not move: a directory exported before the option existed has these values."""
    r = ReaderRecipe()
    assert (r.min_pixels, r.max_pixels, r.k_small, r.k_large) == (448 * 448, LO, 400, 1764)
    assert ReaderRecipe(**{k: v for k, v in r.to_dict().items()}) == r
