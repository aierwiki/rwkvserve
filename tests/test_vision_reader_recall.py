"""A reader whose recipe recalls cells (rwkvtune's ``ReaderRecipe.recall``: the cells of the first look that the RWKV's states
mark as the answer's place come once more before the second look), served: the same reading as rwkvtune's.

- the header's position count is what is read, blind readings without recalled cells;
- the runner's prefill is the reader's own, one at a time and in a batch; the engine's greedy answer is rwkvtune's;
- a follow-up and an image-first message (read twice: blind, then with the question) count and read alike;
- an exported directory brings the head that chooses the cells.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_recall.py
"""
import copy
import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner

from rwkvtune.vision.reader import VisionReaderRWKV

import test_vision_reader_serving as serving
from test_vision_reader_positions import SIZES, prefill_recording
from test_vision_reader_serving import C, D_VIS, IMG_A, IMG_B, L, data_url, image_part, rand, text_part  # noqa: F401

N = 5


@pytest.fixture(scope="module")
def recall(rand):  # noqa: F811
    """The fixture's weights with a head at block 2 (whitened on random states) and a recipe that recalls N cells."""
    reader = copy.deepcopy(rand.reader)
    head = reader.enable_places([2], C, 32)
    g = torch.Generator().manual_seed(5)
    head.fit(0, torch.randn(500, C, generator=g))
    with torch.no_grad():
        head.w.normal_(generator=g)
    recipe = dataclasses.replace(rand.recipe, recall=N)
    return VisionReaderRWKV(rand.rwkv, rand.tower, rand.tok, reader, recipe).eval().requires_grad_(False)


def asked(*parts):
    return ChatMessage(role="user", content=[image_part(p) if p.startswith("data:") else text_part(p) for p in parts])


@pytest.mark.parametrize("size", SIZES)
def test_header_prediction_with_recalled_cells(rand, recall, size):  # noqa: F811
    plain, runner = ReaderRunner(rand), ReaderRunner(recall)
    h, w = recall.tower.grid_size(SimpleNamespace(width=size[0], height=size[1]))
    first, second = plain.image_positions(size)
    r = min(N, first // 4)
    assert runner.image_positions(size) == (first + r, second) and runner.image_positions(size, blind=True) == (first, second)
    url = data_url(*size, seed=20)
    for message, blind in ((asked("What is it?", url), False), (asked(url, "What is it?"), True)):
        rendered = runner.render([message])
        (e,), (x, mask, _, spans, _) = prefill_recording(runner, rendered)
        want = first + (0 if blind else r)
        assert (e.shape[0] - e.k2, e.k2) == (want, second) and rendered.positions == x.shape[1]
        (start, n_lora), = spans      # the LoRA on the recalled cells too
        assert n_lora == want and int(mask.sum()) == want
        assert runner.job_size(PrefillJob(rendered, 0, None, end=len(rendered.keys)))[1] == x.shape[1]


def test_prefill_and_answers_are_the_readers(recall):
    serving.test_runner_prefill_equals_reader_prefill(recall, "qiq")
    for fmt in ("qiq", "image_first"):
        serving.test_engine_greedy_matches_reader_generate(recall, fmt)


def test_the_recall_changes_the_reading_and_a_batch_does_not(rand, recall):  # noqa: F811
    runner = ReaderRunner(recall)
    messages = [[asked("What is it?", IMG_A)], [asked("Where is the red box?", IMG_B)], [asked(IMG_A, "And here?")],
                [asked("What is it?", IMG_A), ChatMessage(role="assistant", content="A box"), asked("Its colour?")]]
    jobs = lambda: [PrefillJob(runner.render(m), 0, None) for m in messages]
    together, alone = runner.prefill_batch(jobs()), [runner.prefill_batch([j])[0] for j in jobs()]
    assert all(serving.rel_diff(a, b) <= 2e-6 for a, b in zip(together, alone))
    plain = [ReaderRunner(rand).prefill(runner.render(m)) for m in messages]
    moved = [serving.rel_diff(a, b) for a, b in zip(alone, plain)]
    assert moved[0] > 1e-3 and moved[1] > 1e-3 and moved[2] <= 2e-6      # read without the question: as before


def test_a_message_read_twice(recall):
    """Image first, read again with the text: the first reading blind, the second with its cells recalled."""
    runner = ReaderRunner(recall)
    rendered = runner.render([asked(IMG_A, "What is it?")], reread=True)
    assert [ref.blind for ref in rendered.images] == [True, False]
    (a, b), (x, *_) = prefill_recording(runner, rendered)
    first, second = runner.image_positions((64, 48), blind=True)
    assert (a.shape[0], b.shape[0]) == (first + second, first + min(N, first // 4) + second) and rendered.positions == x.shape[1]


def test_an_exported_directory_brings_the_head(recall, tmp_path):
    from safetensors.torch import save_file
    from rwkvtune.vision.reader import export
    sd = {k: v.float().contiguous() for k, v in recall.reader.state_dict().items()}
    save_file(sd, str(tmp_path / "reader.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "rwkv7_vision_reader", "format_version": export.FORMAT_VERSION, "text_model": "model.pth",
        "vision_tower": "vision_tower", "reader": "reader.safetensors", "recipe": recall.recipe.to_dict(),
        "reader_config": export.reader_config(sd, L, C, D_VIS), "state_layers": list(recall.reader.state_layers)}))
    _, reader, recipe, *_ = export.load_reader_parts(str(tmp_path))
    assert recipe == recall.recipe and reader.places.at == (2,)
    assert all(torch.equal(v, sd[k]) for k, v in reader.state_dict().items() if k != "places.blocks")
    runner = ReaderRunner(VisionReaderRWKV(recall.rwkv, recall.tower, recall.tok, reader, recipe).eval())
    (e,), _ = prefill_recording(runner, runner.render([asked("What is it?", IMG_A)]))
    assert e.recalled == min(N, runner.image_positions((64, 48), blind=True)[0] // 4)
