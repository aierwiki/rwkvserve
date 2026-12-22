"""Strip order of a re-read's second reading (the recipe's ``reread_strip``, rwkvtune's --reread-strip, 2026-12-22),
CPU, fp32.

Both re-read layouts read an image again with the question; with a strip width W that reading is laid out in vertical
strips of W columns instead of row by row (``rwkvtune.vision.reader.modules.strip_order``). Pinned down here:

- the rendering: W marks the added readings only (the second readings of an image-first message, all readings of a
  follow-up re-read), in their keys and references; the rest, every count and every rendering without a width is as
  before; the recipe's width is the default and ``render(reread_strip=...)`` wins over it;
- what is prefilled = what rwkvtune trains: the same sequence, bit for bit the same inputs, the same RWKV state at the
  end of the prompt, with and without learned boundary vectors, thinking, several images;
- the State Cache: another width is another key (a wrong hit would serve the other order's state); the keys without a
  width are the ones before the option;
- requests of different widths in one batch, the request field, its checks, and an exported directory's recipe.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_strip.py
"""
import dataclasses

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner, strip_setting

from rwkvtune.vision.reader.export import load_reader_parts
from rwkvtune.vision.reader.modules import grid_for, strip_order

from test_vision_reader_boundary import models, weights  # noqa: F401
from test_vision_reader_chat_reread import (IMAGE_FIRST, QFIRST, TWO_IMAGE_TURNS, cached, export_reader, follow,
                                            rendered, usage)
from test_vision_reader_multi_image import serving_prefill, training_sample
from test_vision_reader_reread_training import CASES, expand, training_stream, with_recipe
from test_vision_reader_serving import (CHAT, IMG_A, IMG_B, app_client, chat, image_part, max_diff, rand,  # noqa: F401
                                        reference_read, rel_diff, text_part)

Q = "How many red boxes?"
OPTIONS = dict(reread=True, reread_followup="all")


def user(*parts):
    return [ChatMessage(role="user", content=list(parts))]


def images(rendered_prompt):
    """(sha, question seen, strip width) of every image reading, from the keys and from the references."""
    keys = [k for k in rendered_prompt.keys if not isinstance(k, int) and k[0] == "image"]
    refs = [(r.sha, r.question, r.strip) for r in rendered_prompt.images]
    assert [(k[1], k[2], k[3] if len(k) == 4 else 0) for k in keys] == refs and all(len(k) == 3 or k[3] for k in keys)
    return refs


def without_strips(rendered_prompt):
    keys = [k if isinstance(k, int) else k[:3] for k in rendered_prompt.keys]
    return dataclasses.replace(rendered_prompt, keys=keys,
                               images=[dataclasses.replace(r, strip=0) for r in rendered_prompt.images])


# ---------------------------------------------------------------------------------------------- rendering
def test_only_the_added_readings_are_in_strips(rand):
    runner = ReaderRunner(rand)
    assert rand.recipe.reread_strip == 0
    mixed = follow(IMAGE_FIRST, "A drawing.", "What colour is it?")
    cases = {   # conversation -> which of its readings (with both layouts on) are second ones
        "image first": (IMAGE_FIRST, [False, True]),
        "question first": (QFIRST, [False]),
        "question first, follow-up": (follow(QFIRST, "Two boxes.", "And the colours?"), [False, True]),
        "image first, follow-up": (mixed, [False, True, True]),
        "two image turns, follow-up on all": (TWO_IMAGE_TURNS, [False, False, True, True]),
    }
    for name, (messages, second) in cases.items():
        plain, on = rendered(runner, messages, **OPTIONS), rendered(runner, messages, reread_strip=2, **OPTIONS)
        assert [W for *_, W in images(plain)] == [0] * len(second), name
        assert [W for *_, W in images(on)] == [2 * s for s in second], name
        assert without_strips(on) == plain and (on == plain) == (True not in second), name   # nothing else differs
        assert rendered(runner, messages, reread_strip=0, **OPTIONS) == plain
        # the re-read layouts off: no reading for the width to act on
        assert rendered(runner, messages, reread_strip=2) == rendered(runner, messages)
        # the recipe's width is the default; the argument wins, 0 included
        trained = ReaderRunner(with_recipe([rand], reread_strip=3)[0])
        assert rendered(trained, messages, **OPTIONS) == rendered(runner, messages, reread_strip=3, **OPTIONS)
        assert rendered(trained, messages, reread_strip=2, **OPTIONS) == on
        assert rendered(trained, messages, reread_strip=0, **OPTIONS) == plain
    text = [{"role": "user", "content": "Just text"}]
    assert rendered(runner, text, reread_strip=2, **OPTIONS) == rendered(runner, text)
    for bad in (-1, True, 2.0, "2"):
        with pytest.raises(ValueError, match="reread_strip"):
            rendered(runner, IMAGE_FIRST, reread_strip=bad)
        with pytest.raises(ValueError, match="reread_strip"):
            strip_setting(bad)


# ---------------------------------------------------------------------------------------------- what is prefilled
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("kind", ["plain", "moved"])
@pytest.mark.parametrize("W", [1, 2])
def test_trained_strips_are_the_served_ones(models, case, kind, W):   # noqa: F811
    think = W == 1
    vr, train = with_recipe(models[kind], reread_strip=W)
    runner, content = ReaderRunner(vr), CASES[case]
    prompt = runner.render(user(*content), think, reread=True)
    sample = training_sample(content, "reread")
    n = len(sample["images"])
    assert [r.strip for r in prompt.images] == [0] * n + [W] * n
    state_s, seen = serving_prefill(runner, prompt)
    x_s, mask_s, inject_s, *_ = seen["out"]

    with torch.no_grad():
        grids = train.tower(sample["images"])
        embeds_t, vecs_t = train.read_samples([sample], grids, train=False)
    item = {"question": sample["question"], "has_image": True, "n_images": n, "fmt": "reread", "think": think,
            "target": train.tok.encode(train.recipe.answer_prefix)}
    x_t, ctx_t, _, lens, idx = train.assemble([item], embeds_t, vecs_t, pad=False)
    T = lens[0]
    assert x_s.shape[1] == T == prompt.positions
    assert training_stream(train, idx[0, :T].tolist(), train._img_pos[0]) == expand(vr, prompt.keys, seen["embeds"])
    for a, b in zip(embeds_t + sum(vecs_t, []), seen["embeds"] + sum(seen["vecs"], [])):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)   # two RWKV implementations in the reader's passes
    assert [e.k2 for e in embeds_t] == [e.k2 for e in seen["embeds"]]
    # with the server's reads the training assembly is the server's, bit for bit
    x_same, ctx_same, *_ = train.assemble([item], seen["embeds"], seen["vecs"], pad=False)
    assert torch.equal(x_same, x_s) and torch.equal(ctx_same.mask[0, :, 0], mask_s[0])
    assert all(torch.equal(ctx_same.inject[layer], inject_s[layer]) for layer in inject_s)
    with torch.no_grad():
        _, st_t = train.rwkv.forward_from_embeddings_with_state(x_t, img=ctx_t)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st_t], state_s) <= 1e-5

    # the served reads are the row-by-row ones, reordered (first look only), and the order reaches the state
    rows = runner.render(user(*content), think, reread=True, reread_strip=0)
    state_0, seen_0 = serving_prefill(runner, rows)
    for j, ref in enumerate(prompt.images):
        h, w = vr.tower.grid_size(type("size", (), dict(width=ref.size[0], height=ref.size[1])))
        gh, gw = grid_for(vr.inference_k(h * w), h, w)
        assert gw > W
        a, b = seen_0["embeds"][j], seen["embeds"][j]
        order = torch.arange(len(a))
        if j >= n:
            order[:gh * gw] = strip_order(gh, gw, W)
            assert not torch.equal(a, b)
        assert torch.equal(a[order], b)
        for li in range(len(vr.reader.state_layers)):
            assert torch.equal(seen_0["vecs"][li][j][order], seen["vecs"][li][j])
    assert max_diff(state_0, state_s) > 1e-3


def test_followup_reading_and_batches_of_several_widths(rand):   # noqa: F811
    runner = ReaderRunner(rand)
    messages = follow(QFIRST, "Two boxes.", Q)
    prompts = [rendered(runner, messages, reread_strip=W, **OPTIONS) for W in (0, 1, 2, 100)]
    alone = [serving_prefill(runner, p) for p in prompts]
    want, vecs = reference_read(rand, IMG_B, Q, False)   # IMG_B: a 5 x 5 grid
    for W, (_, seen) in zip((1, 2), alone[1:3]):
        order = torch.cat([strip_order(5, 5, W), torch.arange(25, len(want))])
        torch.testing.assert_close(seen["embeds"][1], want[order], rtol=1e-4, atol=1e-5)
        for li, v in enumerate(vecs):
            torch.testing.assert_close(seen["vecs"][li][1], v[order], rtol=1e-4, atol=1e-5)
    # one strip as wide as the grid = row by row, although its key differs
    assert torch.equal(alone[3][1]["embeds"][1], alone[0][1]["embeds"][1]) and max_diff(alone[3][0], alone[0][0]) == 0
    # one batch with every width: each request gets its own order
    jobs = [PrefillJob(p, 0, None, end=len(p.keys)) for p in prompts]
    for got, (state, _) in zip(runner.prefill_batch(jobs), alone):
        assert rel_diff(got, state) <= 1e-5
    states = [s for s, _ in alone[:3]]
    assert min(max_diff(a, b) for i, a in enumerate(states) for b in states[:i]) > 1e-3


# ---------------------------------------------------------------------------------------------- the service
def test_request_field_and_state_cache(rand):   # noqa: F811
    runner = ReaderRunner(rand)
    starts = []   # where the image prefill of every request began: the cached prefix of its conversation
    original = runner.load_images
    runner.load_images = lambda prompt, start=0: starts.append(start) or original(prompt, start)
    turn2 = follow(IMAGE_FIRST, "A drawing.", "What colour is it?")
    prompt = lambda messages, W: rendered(runner, messages, reread=True, reread_followup="last",   # noqa: E731
                                          reread_strip=W).keys
    assert len({tuple(prompt(turn2, W)) for W in (0, 1, 2)}) == 3
    with app_client(runner) as client:
        body = chat(client, IMAGE_FIRST, max_tokens=4)
        assert cached(prompt(IMAGE_FIRST, 0)) and not cached(prompt(IMAGE_FIRST, 1)) and starts == [0]
        assert usage(body) == rendered(runner, IMAGE_FIRST, reread=True, reread_strip=1).positions   # the same count
        # the next turn in strips: the earlier turn's state is another order's, so nothing of it is used
        chat(client, turn2, max_tokens=4, reread_strip=1)
        assert cached(prompt(turn2, 1)) and not cached(prompt(turn2, 0)) and starts[1:] == [0]
        # without a width (null, 0 and absent are the recipe's / row by row) it goes on from the earlier turn
        chat(client, turn2, max_tokens=4, reread_strip=None)
        assert cached(prompt(turn2, 0)) and starts[2:] == [len(prompt(IMAGE_FIRST, 0))]
        # and a conversation held in strips goes on from its own
        chat(client, IMAGE_FIRST, max_tokens=4, extra_body={"reread_strip": 2})
        assert cached(prompt(IMAGE_FIRST, 2)) and starts[3:] == [0]
        chat(client, turn2, max_tokens=4, reread_strip=2)
        assert cached(prompt(turn2, 2)) and starts[4:] == [len(prompt(IMAGE_FIRST, 2))]
        for bad in (-1, "2", 1.5, True):
            response = client.post(CHAT, json={"model": "reader", "messages": turn2, "max_tokens": 4,
                                               "reread_strip": bad})
            assert response.status_code == 400 and "reread_strip" in response.json()["message"], bad


def test_exported_recipe_serves_its_strips(rand, tmp_path):   # noqa: F811
    trained, = with_recipe([rand], reread_strip=2)
    (tmp_path / "on").mkdir()
    (tmp_path / "off").mkdir()
    assert load_reader_parts(str(export_reader(trained, tmp_path / "on")))[2].reread_strip == 2
    assert load_reader_parts(str(export_reader(rand, tmp_path / "off")))[2].reread_strip == 0
    assert "reread_strip" not in (tmp_path / "off" / "config.json").read_text()
    with app_client(ReaderRunner(trained)) as client:   # requests that say nothing get the recipe's
        chat(client, IMAGE_FIRST, max_tokens=4)
        runner = ReaderRunner(rand)
        assert cached(rendered(runner, IMAGE_FIRST, reread=True, reread_strip=2).keys)
        assert not cached(rendered(runner, IMAGE_FIRST, reread=True).keys)
