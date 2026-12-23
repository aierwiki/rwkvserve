"""The follow-up re-read (``ReaderRunner.render(reread_followup=...)``, 2026-12-21), CPU, fp32.

An image shared in an earlier turn was read with that turn's text (or blind). With ``reread_followup`` a later user
message that has text and no images of its own is laid out as the question-first message that brings those images
after its text, so the reader reads them once more, this time with the new question:

  ... earlier turns, as before ... [prefix] "User: {q}" (segment, read with q)... "\\n{q}" "\\n\\nAssistant: ..."

("\\n{q}" unless the recipe's question_after is off). The reference is that question-first message, as it was always
rendered and prefilled:

- the rendering: the earlier turns exactly as without the option, then the follow-up laid out key by key (prefix,
  "User: {q}", opener, the image read with q, closer, per image; the question again; the assistant marker), with
  learned boundary vectors, thinking on, several images (one twice), question_after off, and after a first turn in
  each layout (question first, image first, image first re-read); = the conversation whose follow-up message carries
  the images after its text;
- which images: the most recent user message that had images ("last", = True), or every distinct earlier image
  ("all"); every follow-up question of a conversation (the rendering of a conversation starts with that of its
  earlier turns); the image limit (the most recent images that fit; none: the turn is text, no error);
- the prefill: the tower runs once per distinct image, the reader once per (image, question); the follow-up readings
  = the trainer's ``read_images`` with the new question; the state = the earlier turns prefilled, then the
  question-first message continued from that state; continuing from a cached state of the earlier turns gives the
  same state; greedy decoding from it gives the same tokens;
- without the option (default, False, None) every rendering is the one before; with it, every conversation without a
  follow-up question too.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_reread_followup.py
"""
import dataclasses
import hashlib

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import ImageRef, PrefillJob, ReaderRunner, _image_payload

from rwkvtune.vision.reader import VisionReaderRWKV
from rwkvtune.vision.reader.model import ASSISTANT_THINK, clean_question

from test_vision_reader_multi_image import serving_prefill
from test_vision_reader_reread import CountingTower, readers  # noqa: F401
from test_vision_reader_serving import (IMG_A, IMG_B, batched, data_url, greedy, image_part, max_diff,  # noqa: F401
                                        rand, reference_read, rel_diff, text_part)

IMG_C = data_url(160, 96, 12)
Q1 = "Describe the image in detail."
Q2 = "How many  red\n\n\nboxes?\nOptions: A: one, B: two"
IMAGES = {"one image": [IMG_A], "three images, one repeated": [IMG_B, IMG_C, IMG_B]}
FIRST = {   # the first turn's layout: (content of the first user message from its images, render's reread)
    "question first": (lambda urls: [text_part(Q1)] + [image_part(u) for u in urls], False),
    "image first": (lambda urls: [image_part(u) for u in urls] + [text_part(Q1)], False),
    "image first, re-read": (lambda urls: [image_part(u) for u in urls] + [text_part(Q1)], True),
}


def with_recipe(vr, **changes):
    return VisionReaderRWKV(vr.rwkv, vr.tower, vr.tok, vr.reader, dataclasses.replace(vr.recipe, **changes)).eval()


def msg(role, content):
    return ChatMessage(role=role, content=content)


def sha(url):
    return hashlib.sha256(_image_payload(url)[0]).hexdigest()


def marker(vr, think):
    return (vr.tok.encode(ASSISTANT_THINK) if think else list(vr.ids_asst)) + vr.tok.encode(vr.recipe.answer_prefix)


def followup_keys(runner, urls, q, think):
    """The keys of a follow-up turn, from the pieces: [prefix] "User: {q}" (opener, the image read with q, closer)
    per image, "\\n{q}" unless question_after is off, the assistant marker."""
    vr, tok = runner.vr, runner.vr.tok
    learned = vr.reader.boundary is not None
    opener = [("open", len(vr.ids_open))] if learned else list(vr.ids_open)
    closer = [("close", len(vr.ids_close))] if learned else list(vr.ids_close)
    cq = clean_question(q)
    keys = ([("prefix", vr.reader.prefix.shape[0])] if vr.reader.prefix is not None else [])
    keys += tok.encode("User: " + cq)
    for u in urls:
        keys += opener + [("image", sha(u), cq)] + closer
    keys += tok.encode("\n" + cq) if vr.recipe.question_after else []
    return keys + marker(vr, think)


def conversation(first, urls, q2=Q2):
    content, reread = FIRST[first]
    return [msg("user", content(urls)), msg("assistant", "Two."), msg("user", q2)], reread


# ---------------------------------------------------------------------------------------------- the rendering
@pytest.mark.parametrize("images", list(IMAGES))
@pytest.mark.parametrize("first", list(FIRST))
@pytest.mark.parametrize("kind", ["plain", "boundary"])
@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize("question_after", [True, False])
def test_followup_turn_is_the_question_first_message_with_those_images(readers, images, first, kind, think,
                                                                       question_after):
    vr = with_recipe(readers[kind], question_after=question_after)
    runner, urls = ReaderRunner(vr), IMAGES[images]
    msgs, reread = conversation(first, urls)
    got = runner.render(msgs, think, reread, reread_followup=True)
    before = runner.render(msgs, think, reread)
    cq, n = clean_question(Q2), len(urls)

    # the earlier turns exactly as without the option; the follow-up turn from its pieces
    cut = len(before.keys) - len(vr.tok.encode("User: " + cq)) - len(marker(vr, think))
    assert before.keys[cut:] == vr.tok.encode("User: " + cq) + marker(vr, think)   # (the text turn it replaces)
    assert got.keys[:cut] == before.keys[:cut] and got.keys[cut:] == followup_keys(runner, urls, Q2, think)
    m = len(before.images)
    assert got.images[:m] == before.images and {i: j for i, j in got.image_at.items() if i < cut} == before.image_at
    sizes = [before.images[urls.index(u)].size for u in urls]
    assert got.images[m:] == [ImageRef(u, sha(u), cq, False, s) for u, s in zip(urls, sizes)]
    assert [got.keys[i] for i in sorted(got.image_at)] == [("image", r.sha, r.question) for r in got.images]
    last = max(i for i in got.image_at) + 1 + (1 if kind == "boundary" else 0)
    assert got.last_image_end == last
    # what the follow-up re-read adds: the prefix, every segment once more, and the question once more
    again = sum(len(vr.ids_open) + sum(runner.image_positions(s)) + len(vr.ids_close) for s in sizes)
    P = vr.reader.prefix.shape[0]
    assert got.positions - before.positions == P + again + (len(vr.tok.encode("\n" + cq)) if question_after else 0)

    # = the conversation in which the follow-up message brings the images after its text (rendered as always)
    brought = msgs[:2] + [msg("user", [text_part(Q2)] + [image_part(u) for u in urls])]
    assert got == runner.render(brought, think, reread)
    assert runner.render(msgs, think, reread, reread_followup="last") == got
    if kind == "plain":   # as text
        text = vr.tok.decode([k for k in got.keys[cut:] if isinstance(k, int)])
        tail = "\n\nAssistant: <think" + ("" if think else "></think") + ">"
        assert text == "User: " + cq + "\n<image></image>" * n + ("\n" + cq if question_after else "") + tail


def user(*parts):
    return msg("user", list(parts))


def readings(rendered):
    return [(r.url, r.question, r.blind) for r in rendered.images]


def test_which_images_and_every_followup(readers):
    runner = ReaderRunner(readers["boundary"])
    a, b, c = image_part(IMG_A), image_part(IMG_B), image_part(IMG_C)
    conv = [user(a, text_part("Q1")), msg("assistant", "x"), user(text_part("Q2"), b, c), msg("assistant", "y"),
            msg("user", "Q3"), msg("assistant", "z"), user(text_part("  "), text_part("Q4"))]
    last = runner.render(conv, reread_followup="last")
    assert readings(last) == [(IMG_A, "", True), (IMG_B, "Q2", False), (IMG_C, "Q2", False),
                              (IMG_B, "Q3", False), (IMG_C, "Q3", False), (IMG_B, "Q4", False), (IMG_C, "Q4", False)]
    assert runner.render(conv, reread_followup=True) == last
    every = runner.render(conv, reread_followup="all")
    assert readings(every)[3:] == [(IMG_A, "Q3", False), (IMG_B, "Q3", False), (IMG_C, "Q3", False),
                                   (IMG_A, "Q4", False), (IMG_B, "Q4", False), (IMG_C, "Q4", False)]
    # 'all': every distinct image once, in order of first appearance; 'last': that message's images as they came
    dup = [user(a, b, text_part("Q1")), msg("assistant", "x"), user(text_part("Q2"), b, c, b), msg("assistant", "y"),
           msg("user", "Q3")]
    assert [u for u, q, _ in readings(runner.render(dup, reread_followup="all")) if q == "Q3"] == [IMG_A, IMG_B, IMG_C]
    assert [u for u, q, _ in readings(runner.render(dup, reread_followup="last")) if q == "Q3"] == [IMG_B, IMG_C, IMG_B]

    # the rendering of a conversation starts with that of its earlier turns (a State Cache prefix), for every turn
    for mode in ("last", "all"):
        whole = runner.render(conv, reread_followup=mode)
        for k in (1, 3, 5):
            part = runner.render(conv[:k], reread_followup=mode)
            assert whole.keys[:len(part.keys)] == part.keys and whole.images[:len(part.images)] == part.images
    # nothing to re-read yet, a new image message, an empty follow-up: as before
    early = [msg("user", "Hi"), msg("assistant", "Hello."), user(text_part("Q"), a), msg("assistant", "x"),
             user(b, text_part("And this?"))]
    assert runner.render(early, reread_followup="all") == runner.render(early)
    for bad in ("both", 2, "Last", [True]):
        with pytest.raises(ValueError, match="reread_followup"):
            runner.render(early, reread_followup=bad)
    with pytest.raises(ValueError, match="nonempty user message"):
        runner.render(conv[:-1] + [user(text_part("   "))], reread_followup="last")
    # a system message first, consecutive user messages merged into one turn: the follow-up is the later turn
    merged = [msg("system", "Be brief."), user(a), user(text_part("Q1")), msg("assistant", "x"), msg("user", "Q2")]
    assert readings(runner.render(merged, reread_followup="last")) == [(IMG_A, "", True), (IMG_A, "Q2", False)]


def test_the_image_limit(readers):
    """16 image segments a conversation: a follow-up question re-reads the most recent images that fit, or none
    (its turn is then text, as without the option); it never fails. A later message with images of its own keeps
    their room: the follow-ups before it re-read only what is left (until 2026-12-23 it counted every reading before
    it, and a conversation whose follow-ups had used the room failed at its next image, and at every message after).
    The limit is the server's (reader_max_images, default 64): 16 here."""
    runner = ReaderRunner(readers["plain"])
    runner.max_images = 16
    a = image_part(IMG_A)
    conv = [user(text_part("Q0"), a)]
    for t in range(1, 17):
        conv += [msg("assistant", "x"), msg("user", f"Q{t}")]
    got = runner.render(conv, reread_followup="last")
    assert len(got.images) == 16 and [r.question for r in got.images] == [f"Q{t}" for t in range(16)]
    tail = runner.vr.tok.encode("User: Q16") + marker(runner.vr, False)   # the last turn: text, as without it
    assert got.keys[-len(tail):] == tail and got.last_image_end < len(got.keys) - len(tail)
    # three images, room for two: the last two of them
    three = [user(*[image_part(data_url(32, 32, 40 + i)) for i in range(11)], text_part("Q0")),
             msg("assistant", "x"), user(text_part("Q1"), image_part(IMG_A), image_part(IMG_B), image_part(IMG_C)),
             msg("assistant", "y"), msg("user", "Q2")]
    got = runner.render(three, reread_followup="last")
    assert len(got.images) == 16 and [(r.url, r.question) for r in got.images[14:]] == [(IMG_B, "Q2"), (IMG_C, "Q2")]
    # a later message with images of its own: they keep their room, so the last follow-up before them (Q15) is text
    new = conv[:-1] + [user(text_part("New?"), image_part(IMG_B))]
    got = runner.render(new, reread_followup="last")
    assert [(r.url, r.question) for r in got.images] == [(IMG_A, f"Q{t}") for t in range(15)] + [(IMG_B, "New?")]
    assert len(runner.render(new).images) == 2
    # a message whose own images are more than 16: the limit holds
    with pytest.raises(ValueError, match="up to 16 images"):
        runner.render([user(*[image_part(data_url(32, 32, 60 + i)) for i in range(17)], text_part("All?"))])


def test_without_the_option_every_rendering_is_the_one_before(readers):
    """Off (default, False, None): the rendering does not depend on the option, follow-up questions included. On:
    a conversation without a follow-up question renders as before. (Against the committed rwkvserve before the
    option: 6,400 random conversations x layouts, scratch comparison, see the commit message.)"""
    runner = ReaderRunner(readers["plain"])
    a, b = image_part(IMG_A), image_part(IMG_B)
    follow = [
        [user(text_part(Q1), a), msg("assistant", "Two."), msg("user", "Why?")],
        [user(a, text_part(Q1)), msg("assistant", "Two."), user(text_part("Why?")), msg("assistant", "Red."),
         msg("user", "Sure?")],
        [user(a), msg("assistant", "Got it."), msg("user", "What is it?")],
        [msg("system", "Be brief."), user(a, b, text_part(Q1)), msg("assistant", "x"), msg("user", "And?")],
    ]
    plain = [
        [msg("user", "Hello there")],
        [user(text_part(Q1), a)],
        [user(a, text_part(Q1), b)],
        [user(a)],
        [msg("user", "Hi"), msg("assistant", "Hello."), user(a, text_part(Q1))],
        [user(text_part(Q1), a), msg("assistant", "x"), user(b, text_part("And this one?"))],
    ]
    for msgs in follow + plain:
        for think in (False, True):
            for reread in (False, True):
                want = runner.render(msgs, think, reread)
                assert runner.render(msgs, think, reread, reread_followup=False) == want
                assert runner.render(msgs, think, reread, reread_followup=None) == want
                assert runner.render(msgs, think=think, reread=reread) == want
                on = runner.render(msgs, think, reread, reread_followup="last")
                assert (on == want) == (msgs in plain) and runner.render(msgs, think, reread, reread_followup="all") \
                    == on


# ---------------------------------------------------------------------------------------------- the prefill
@pytest.mark.parametrize("images", list(IMAGES))
@pytest.mark.parametrize("kind", ["plain", "boundary"])
@pytest.mark.parametrize("think", [False, True])
def test_prefill_is_the_earlier_turns_then_the_question_first_message(readers, images, kind, think):
    vr = readers[kind]
    runner, urls = ReaderRunner(vr), IMAGES[images]
    msgs, _ = conversation("question first", urls)
    got = runner.render(msgs, think, reread_followup=True)
    before = runner.render(msgs, think)
    cut = len(before.keys) - len(vr.tok.encode("User: " + clean_question(Q2))) - len(marker(vr, think))
    distinct = len(set(urls))
    read, reading, tower = [], runner._read, vr.tower
    runner._read = lambda grids, qs, blinds, Ks: read.append(list(zip(qs, blinds))) or reading(grids, qs, blinds, Ks)
    vr.tower = CountingTower()
    try:
        state, seen = serving_prefill(runner, got)
        # one tower call over the distinct images; each read twice: with the first question, with the follow-up
        assert vr.tower.calls == [distinct]
        assert len(read) == 1 and sorted(read[0]) == sorted([(Q1, False), (clean_question(Q2), False)] * distinct)
        # a State Cache start after the earlier turns: only the follow-up readings (the tower runs for them again)
        head = runner.prefill_batch([PrefillJob(before, 0, None, end=cut)])[0]
        read.clear()
        vr.tower.calls.clear()
        rest = runner.prefill_batch([PrefillJob(got, cut, head, end=len(got.keys))])[0]
        assert vr.tower.calls == [distinct] and read == [[(clean_question(Q2), False)] * distinct]
    finally:
        vr.tower = tower
        del runner._read
    assert rel_diff(rest, state) <= 1e-5

    # the follow-up readings = the trainer's read_images of each image with the new question
    n = len(urls)
    embeds, vecs = seen["embeds"], seen["vecs"]
    assert len(embeds) == 2 * n
    for j, url in enumerate(urls):
        want, want_vecs = reference_read(vr, url, Q2, blind=False)
        torch.testing.assert_close(embeds[n + j], want, rtol=1e-4, atol=1e-5)
        assert embeds[n + j].k2 == want.k2 > 0
        for li in range(len(vr.reader.state_layers)):
            torch.testing.assert_close(vecs[li][n + j], want_vecs[li], rtol=1e-4, atol=1e-5)
        assert (embeds[j] - embeds[n + j]).abs().max() > 1e-3   # not vacuous: the question changes the reading

    # the state: the earlier turns prefilled, then the question-first message with those images from that state
    single = runner.render([user(text_part(Q2), *[image_part(u) for u in urls])], think)
    assert got.keys[cut:] == single.keys
    want = runner.prefill_batch([PrefillJob(single, 0, head, end=len(single.keys))])[0]
    assert rel_diff(state, want) <= 1e-5
    assert max_diff(state, runner.prefill_batch([PrefillJob(before, 0, None, end=len(before.keys))])[0]) > 1e-3

    # as the service prefills it (all but the forced ">"), and greedy decoding from there
    end = runner.prefill_end(got)
    assert end == len(got.keys) - 1 and got.last_image_end < end
    served = runner.prefill_batch([PrefillJob(got, 0, None, runner.load_images(got), end)])[0]
    ref = runner.prefill_batch([PrefillJob(single, 0, head, end=len(single.keys) - 1)])[0]
    assert rel_diff(served, ref) <= 1e-5
    out = greedy(vr.rwkv, got.keys[end:], 12, batched(served))
    assert out == greedy(vr.rwkv, single.keys[-1:], 12, batched(ref)) and len(out) > 2
