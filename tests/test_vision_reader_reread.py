"""The re-read layout (``ReaderRunner.render(reread=True)``, 2026-12-21), CPU, fp32.

An image that comes before its question is read without it. With ``reread`` a user message whose images come first is
laid out as its image-first sequence followed by what the question-first layout puts after "User: {q}": every image
once more, this time read with the text, and the text again (unless the recipe's question_after is off):

  [prefix] "User:" (segment, blind)... "\\n{q}" (segment, read with q)... "\\n{q}" "\\n\\nAssistant: ..."

The reference here is the two layouts it is made of, each as it was rendered and prefilled before (and as the other
tests tie them to the trainer; rwkvtune's own re-read sample, --reread-frac, is held to this rendering in
test_vision_reader_reread_training.py):

- the rendering: the image-first rendering up to its assistant marker, then the question-first rendering from its
  first image segment on (keys, image references, positions); with learned boundary vectors, with thinking on, with
  several images, with a recipe whose question_after is off;
- the inputs of the prefill: the first reading of an image is the blind one, the second the one conditioned on the
  question (both = the trainer's ``read_images``), LoRA on the first look of every segment, state-channel vectors at
  all image positions, the tower run once per distinct image;
- the state at the end of the prompt = the image-first prompt prefilled up to its assistant marker, then the
  question-first rendering's tail continued from that state; greedy decoding from it gives the same tokens;
- every message that is not image-first with text, and every message without the option, is rendered as before.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_reread.py
"""
import dataclasses

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner, _key_positions

from rwkvtune.vision.reader import VisionReaderRWKV
from rwkvtune.vision.reader.model import ASSISTANT_THINK, clean_question

from test_vision_reader_multi_image import serving_prefill
from test_vision_reader_serving import (IMG_A, IMG_B, FakeTower, batched, data_url, greedy, image_part, make_reader,
                                        max_diff, rand, reference_read, rel_diff, text_part)  # noqa: F401

IMG_C = data_url(160, 96, 12)
Q = "How many  red\n\n\nboxes?\nOptions: A: one, B: two"
IMAGES = {"one image": [IMG_A], "three images, one repeated": [IMG_B, IMG_C, IMG_B]}


@pytest.fixture(scope="module")
def readers(rand):
    """{kind: served model}: `rand` (prefix, LoRA, state channel, second look), and the same RWKV and reader weights
    with learned image boundary vectors moved away from the delimiters' embeddings."""
    moved = make_reader(1, prefix=4, lora=8, model=rand.rwkv, tower=FakeTower())
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        for p in moved.enable_boundary().parameters():
            p.add_(0.5 * torch.randn(p.shape, generator=g))
    return {"plain": rand, "boundary": moved.requires_grad_(False)}


def with_recipe(vr, **changes):
    return VisionReaderRWKV(vr.rwkv, vr.tower, vr.tok, vr.reader, dataclasses.replace(vr.recipe, **changes)).eval()


def user(*parts):
    return [ChatMessage(role="user", content=list(parts))]


def layouts(runner, urls, q=Q, think=False):
    """(re-read rendering, image-first rendering, question-first rendering, cut, head) of one user message:
    first.keys[:cut] is the image-first prompt before its assistant marker, second.keys[head:] the question-first
    prompt after "User: {q}"."""
    vr = runner.vr
    images = [image_part(u) for u in urls]
    first = runner.render(user(*images, text_part(q)), think)
    second = runner.render(user(text_part(q), *images), think)
    both = runner.render(user(*images, text_part(q)), think, reread=True)
    marker = (vr.tok.encode(ASSISTANT_THINK) if think else list(vr.ids_asst)) + vr.tok.encode(vr.recipe.answer_prefix)
    cut = len(first.keys) - len(marker)
    head = (1 if vr.reader.prefix is not None else 0) + len(vr.tok.encode("User: " + clean_question(q)))
    assert first.keys[cut:] == second.keys[-len(marker):] == marker
    return both, first, second, cut, head


def positions(runner, rendered, stop):
    """Model input positions of rendered.keys[:stop]."""
    n = sum(map(_key_positions, rendered.keys[:stop]))
    return n + sum(sum(runner.image_positions(rendered.images[j].size)) for i, j in rendered.image_at.items()
                   if i < stop)


def image_mask(runner, rendered):
    """[1, T] bool: the positions of the image embeddings of a rendering."""
    out = []
    for i, k in enumerate(rendered.keys):
        n = _key_positions(k)
        out += [False] * n if n else [True] * sum(runner.image_positions(rendered.images[rendered.image_at[i]].size))
    return torch.tensor([out])


class CountingTower(FakeTower):
    """The fake tower (the same grids), recording the number of images of every call."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __call__(self, images, prepared=None):
        self.calls.append(len(images))
        return super().__call__(images, prepared)


# ---------------------------------------------------------------------------------------------- the rendering
@pytest.mark.parametrize("images", list(IMAGES))
@pytest.mark.parametrize("kind", ["plain", "boundary"])
@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize("question_after", [True, False])
def test_rendering_is_the_image_first_prompt_then_the_question_first_tail(readers, images, kind, think,
                                                                          question_after):
    vr = with_recipe(readers[kind], question_after=question_after)
    runner, urls = ReaderRunner(vr), IMAGES[images]
    both, first, second, cut, head = layouts(runner, urls, think=think)
    n = len(urls)

    assert both.keys == first.keys[:cut] + second.keys[head:]
    assert both.images == first.images + second.images and len(both.images) == 2 * n
    assert [(ref.question, ref.blind) for ref in both.images] == [("", True)] * n + [(clean_question(Q), False)] * n
    assert [ref.sha for ref in both.images[:n]] == [ref.sha for ref in both.images[n:]]   # the same images again
    shift = cut - head
    assert both.image_at == {**first.image_at, **{i + shift: j + n for i, j in second.image_at.items()}}
    assert both.last_image_end == second.last_image_end + shift
    assert both.positions == positions(runner, first, cut) + second.positions - positions(runner, second, head)
    # what the second reading adds to the image-first prompt: every segment once more, and the question
    again = sum(len(vr.ids_open) + sum(runner.image_positions(ref.size)) + len(vr.ids_close) for ref in second.images)
    assert both.positions - first.positions == again + (len(vr.tok.encode("\n" + clean_question(Q)))
                                                        if question_after else 0)

    # as text: the question after the blind segments always, after the second ones as the recipe says
    text = vr.tok.decode([k for k in both.keys if isinstance(k, int)])
    q = clean_question(Q)
    if kind == "plain":
        seg = "\n<image></image>" * n
        tail = "\n\nAssistant: <think" + ("" if think else "></think") + ">"
        assert text == "User:" + seg + "\n" + q + seg + ("\n" + q if question_after else "") + tail
    else:   # the delimiters are learned vectors: one key each, around every segment
        assert both.keys.count(("open", 4)) == both.keys.count(("close", 3)) == 2 * n
        assert text.count(q) == (2 if question_after else 1) and "image>" not in text
    # the State Cache keys of the two readings of an image differ (the question the reader saw is part of the key)
    assert [both.keys[i] for i in sorted(both.image_at)] == [("image", ref.sha, ref.question) for ref in both.images]
    assert len({both.keys[i] for i in both.image_at}) == 2 * len(set(urls))


def test_every_other_message_is_rendered_as_before(readers):
    """The option changes image-first messages that have text, nothing else; and without it nothing at all."""
    runner = ReaderRunner(readers["plain"])
    a, b = image_part(IMG_A), image_part(IMG_B)
    same = [
        user(text_part("Hello there")),                                           # text only: the base model's prompt
        [ChatMessage(role="user", content="Hello there")],
        user(text_part(Q), a),                                                    # question first
        user(text_part(Q), a, b, text_part("Answer with its number.")),           # text between images, question first
        user(a),                                                                  # an image and nothing to read it with
        user(a, b, text_part("   ")),
        [ChatMessage(role="system", content="Be brief."), *user(text_part(Q), a),
         ChatMessage(role="assistant", content="Two."), *user(text_part("And this one?"), b),
         ChatMessage(role="assistant", content="One."), ChatMessage(role="user", content="Why?")],
    ]
    for msgs in same:
        for think in (False, True):
            assert runner.render(msgs, think, reread=True) == runner.render(msgs, think)
    changed = [user(a, text_part(Q)), user(a, text_part(Q), b), user(a, b, text_part(Q), text_part("Then?")),
               [*user(a, text_part(Q)), ChatMessage(role="assistant", content="Two."), *user(text_part("Why?"))]]
    for msgs in changed:
        plain, again = runner.render(msgs), runner.render(msgs, reread=True)
        assert runner.render(msgs, False) == runner.render(msgs, reread=False) == plain
        assert len(again.images) == 2 * len(plain.images) and again.positions > plain.positions
        assert all(ref.blind for ref in plain.images)
    # an earlier image-first turn of a conversation is laid out the same way; the turn after it is text
    turn, whole = runner.render(changed[0], reread=True), runner.render(changed[3], reread=True)
    assert whole.keys[:len(turn.keys)] == turn.keys and all(isinstance(k, int) for k in whole.keys[len(turn.keys):])
    # text between the images of an image-first message: all images blind, then all of them with the joined text
    mixed = runner.render(changed[1], reread=True)
    assert [(ref.question, ref.blind) for ref in mixed.images] == [("", True)] * 2 + [(clean_question(Q), False)] * 2


def test_image_limit_counts_both_readings(readers):
    """16 image segments a conversation (the server's reader_max_images, 16 here): 8 images that are read twice."""
    runner = ReaderRunner(readers["plain"])
    runner.max_images = 16
    urls = [data_url(32, 32, 40 + i) for i in range(9)]
    msg = lambda n: user(*[image_part(u) for u in urls[:n]], text_part("Which one?"))   # noqa: E731
    assert len(runner.render(msg(8), reread=True).images) == 16 and len(runner.render(msg(9)).images) == 9
    with pytest.raises(ValueError, match="up to 16 images"):
        runner.render(msg(9), reread=True)


# ---------------------------------------------------------------------------------------------- the prefill
@pytest.mark.parametrize("images", list(IMAGES))
@pytest.mark.parametrize("kind", ["plain", "boundary"])
@pytest.mark.parametrize("think", [False, True])
def test_prefill_is_the_two_layouts_in_a_row(readers, images, kind, think):
    vr = readers[kind]
    runner, urls = ReaderRunner(vr), IMAGES[images]
    both, first, second, cut, head = layouts(runner, urls, think=think)
    n = len(urls)
    read, reading, tower = [], runner._read, vr.tower
    runner._read = lambda grids, qs, blinds, Ks: read.append(list(zip(qs, blinds))) or reading(grids, qs, blinds, Ks)
    vr.tower = CountingTower()
    try:
        state, seen = serving_prefill(runner, both)
        # one tower call over the distinct images; every distinct image read twice: blind, and with the question
        assert vr.tower.calls == [len(set(urls))]
    finally:
        vr.tower = tower
        del runner._read
    assert len(read) == 1 and sorted(read[0]) == sorted([("", True), (clean_question(Q), False)] * len(set(urls)))

    # 1. the readings: first every image blind, then every image with the question = the trainer's read_images
    embeds, vecs = seen["embeds"], seen["vecs"]
    assert len(embeds) == 2 * n
    for j, url in enumerate(urls + urls):
        want, want_vecs = reference_read(vr, url, clean_question(Q), blind=j < n)
        torch.testing.assert_close(embeds[j], want, rtol=1e-4, atol=1e-5)
        assert embeds[j].k2 == want.k2 > 0
        for li in range(len(vr.reader.state_layers)):
            torch.testing.assert_close(vecs[li][j], want_vecs[li], rtol=1e-4, atol=1e-5)
    for j in range(n):   # not vacuous: the question changes the reading of the same image
        assert (embeds[j] - embeds[j + n]).abs().max() > 1e-3

    # 2. the inputs: those of the image-first prompt up to its assistant marker, then those of the question-first
    #    prompt after "User: {q}" (text, prefix and boundary positions bit for bit; the reads up to batch rounding)
    state1, s1 = serving_prefill(runner, first)
    state2, s2 = serving_prefill(runner, second)
    c, h = positions(runner, first, cut), positions(runner, second, head)
    (x, mask, inject, spans), (x1, mask1, inject1, spans1), (x2, mask2, inject2, spans2) = (
        out["out"][:4] for out in (seen, s1, s2))
    assert x.shape[1] == both.positions == c + x2.shape[1] - h
    joined = torch.cat([x1[:, :c], x2[:, h:]], 1)
    torch.testing.assert_close(x, joined, rtol=1e-4, atol=1e-5)
    image = image_mask(runner, both)
    assert torch.equal(x[~image], joined[~image]) and int(image.sum()) == sum(e.shape[0] for e in embeds)
    assert torch.equal(mask, torch.cat([mask1[:, :c], mask2[:, h:]], 1))        # LoRA: the first look of every segment
    assert spans == spans1 + [(s + c - h, k) for s, k in spans2] and len(spans) == 2 * n
    assert int(mask.sum()) == sum(e.shape[0] - e.k2 for e in embeds)
    for layer in inject:                                                         # state channel: all image positions
        torch.testing.assert_close(inject[layer], torch.cat([inject1[layer][:, :c], inject2[layer][:, h:]], 1),
                                   rtol=1e-4, atol=1e-5)
        assert torch.equal(inject[layer].abs().sum(-1) > 0, image)

    # 3. the state: the image-first prompt up to its assistant marker, then the question-first tail from that state
    head_state = runner.prefill_batch([PrefillJob(first, 0, None, end=cut)])[0]
    want = runner.prefill_batch([PrefillJob(second, head, head_state, end=len(second.keys))])[0]
    assert rel_diff(state, want) <= 1e-5
    # not vacuous: neither layout alone ends in this state
    assert max_diff(state, state1) > 1e-3 and max_diff(state, state2) > 1e-3

    # 4. as the service prefills it (through the text tail, all but the forced ">"), and greedy decoding from there
    end = runner.prefill_end(both)
    assert end == len(both.keys) - 1 and both.last_image_end < end
    served = runner.prefill_batch([PrefillJob(both, 0, None, runner.load_images(both), end)])[0]
    ref = runner.prefill_batch([PrefillJob(second, head, head_state, end=len(second.keys) - 1)])[0]
    assert rel_diff(served, ref) <= 1e-5
    out = greedy(vr.rwkv, both.keys[end:], 12, batched(served))
    assert out == greedy(vr.rwkv, second.keys[-1:], 12, batched(ref)) and len(out) > 2


def test_rereading_continues_a_cached_image_first_state(readers):
    """The re-read prompt starts with the image-first prompt (before its assistant marker), so a state cached there
    is a start for it: prefilling only the second reading from that state = prefilling the whole prompt."""
    runner = ReaderRunner(readers["plain"])
    both, first, second, cut, head = layouts(runner, [IMG_A])
    state = runner.prefill_batch([PrefillJob(first, 0, None, end=cut)])[0]
    rest = runner.prefill_batch([PrefillJob(both, cut, state, end=len(both.keys) - 1)])[0]
    whole = runner.prefill_batch([PrefillJob(both, 0, None, end=len(both.keys) - 1)])[0]
    assert rel_diff(rest, whole) <= 1e-5
    assert [ref.blind for ref in runner._span_refs(both, cut)] == [False]   # only the second reading is read
