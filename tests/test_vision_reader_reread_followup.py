"""The follow-up re-read (``ReaderRunner.render(reread_followup=...)``, 2026-12-21), CPU, fp32.

An image shared in an earlier turn was read with that turn's text (or blind). With ``reread_followup`` the question to
be answered (the last message), when it has text and no images of its own, is laid out as the question-first message that
brings those images after its text, so the reader reads them once more, this time with the new question:

  ... earlier turns, as before ... [prefix] "User: {q}" (segment, read with q)... "\\n{q}" "\\n\\nAssistant: ..."

("\\n{q}" unless the recipe's question_after is off). The reference is that question-first message, as it was always
rendered and prefilled:

- the rendering: the earlier turns exactly as without the option, then the follow-up laid out key by key (prefix,
  "User: {q}", opener, the image read with q, closer, per image; the question again; the assistant marker), with
  learned boundary vectors, thinking on, several images (one twice), question_after off, and after a first turn in
  each layout (question first, image first, image first re-read); = the conversation whose follow-up message carries
  the images after its text;
- which images: the most recent user message that had images ("last"; "auto", = True, when the question does not say), the
  ones the question speaks of ("auto"), the N most recent distinct ones, or every
  distinct earlier image ("all"); only the question being asked (since 2026-12-24: before, every follow-up question of a
  conversation kept its re-readings, and after some 60 of them nothing was read again), the ones before it as the text
  they are; ``lasting``, up to where the next prompt of the conversation is this one; the image limit (the most recent
  images that fit; none: the turn is text, no error);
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
from rwkvserve.api.vision_chat import image_payload
from rwkvserve.inference.vision_reader import ImageRef, PrefillJob, ReaderRunner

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
    return hashlib.sha256(image_payload(url)).hexdigest()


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

    # = the conversation in which the follow-up message brings the images after its text (rendered as always), but the
    # next prompt repeats only what is before it
    brought = msgs[:2] + [msg("user", [text_part(Q2)] + [image_part(u) for u in urls])]
    assert got.lasting == cut and dataclasses.replace(got, lasting=0) == runner.render(brought, think, reread)
    assert runner.render(msgs, think, reread, reread_followup="last") == got
    if kind == "plain":   # as text
        text = vr.tok.decode([k for k in got.keys[cut:] if isinstance(k, int)])
        tail = "\n\nAssistant: <think" + ("" if think else "></think") + ">"
        assert text == "User: " + cq + "\n<image></image>" * n + ("\n" + cq if question_after else "") + tail


def user(*parts):
    return msg("user", list(parts))


def readings(rendered):
    return [(r.url, r.question, r.blind) for r in rendered.images]


def lasts(rendered):
    """What the conversation's next prompt starts with."""
    return rendered.keys[:rendered.lasting] if rendered.lasting else rendered.keys


def test_which_images_and_which_question(readers):
    runner = ReaderRunner(readers["boundary"])
    a, b, c = image_part(IMG_A), image_part(IMG_B), image_part(IMG_C)
    conv = [user(a, text_part("Q1")), msg("assistant", "x"), user(text_part("Q2"), b, c), msg("assistant", "y"),
            msg("user", "Q3"), msg("assistant", "z"), user(text_part("  "), text_part("Q4"))]
    sent = [(IMG_A, "", True), (IMG_B, "Q2", False), (IMG_C, "Q2", False)]
    last = runner.render(conv, reread_followup="last")
    assert readings(last) == sent + [(IMG_B, "Q4", False), (IMG_C, "Q4", False)]
    assert runner.render(conv, reread_followup=True) == last
    every = runner.render(conv, reread_followup="all")
    assert readings(every) == sent + [(u, "Q4", False) for u in (IMG_A, IMG_B, IMG_C)]
    # the N most recent ones; as many as there are
    for n, urls in ((1, [IMG_C]), (2, [IMG_B, IMG_C]), (3, [IMG_A, IMG_B, IMG_C]), (8, [IMG_A, IMG_B, IMG_C])):
        assert readings(runner.render(conv, reread_followup=n))[3:] == [(u, "Q4", False) for u in urls]
    # 'all': every distinct image once, in order of first appearance; 'last': that message's images as they came
    dup = [user(a, b, text_part("Q1")), msg("assistant", "x"), user(text_part("Q2"), b, c, b), msg("assistant", "y"),
           msg("user", "Q3")]
    again = lambda mode: [u for u, q, _ in readings(runner.render(dup, reread_followup=mode)) if q == "Q3"]   # noqa: E731
    assert again("all") == [IMG_A, IMG_B, IMG_C] and again("last") == [IMG_B, IMG_C, IMG_B] and again(2) == [IMG_B, IMG_C]

    # the questions that were asked before stand as text: the rendering up to the last message is the one without the
    # option, and that of the next prompt of the conversation (a State Cache prefix), for every turn
    plain = runner.render(conv)
    for mode in ("last", 2, "all"):
        whole = runner.render(conv, reread_followup=mode)
        assert 0 < whole.lasting < len(whole.keys) and whole.keys[:whole.lasting] == plain.keys[:whole.lasting]
        for k in (1, 3, 5):
            part = runner.render(conv[:k], reread_followup=mode)
            assert (part.lasting > 0) == (k == 5)   # only a question without images reads earlier ones again
            assert whole.keys[:len(lasts(part))] == lasts(part)
        assert runner.render(conv[:5], reread_followup=mode).keys != whole.keys[:len(part.keys)]   # not with its re-reading
    # nothing to re-read yet, a new image message, an empty follow-up: as before
    early = [msg("user", "Hi"), msg("assistant", "Hello."), user(text_part("Q"), a), msg("assistant", "x"),
             user(b, text_part("And this?"))]
    assert runner.render(early, reread_followup="all") == runner.render(early)
    for bad in ("both", 0, -1, 1.5, "Last", [True]):
        with pytest.raises(ValueError, match="reread_followup"):
            runner.render(early, reread_followup=bad)
    with pytest.raises(ValueError, match="nonempty user message"):
        runner.render(conv[:-1] + [user(text_part("   "))], reread_followup="last")
    # a system message first, consecutive user messages merged into one turn: the follow-up is the later turn
    merged = [msg("system", "Be brief."), user(a), user(text_part("Q1")), msg("assistant", "x"), msg("user", "Q2")]
    assert readings(runner.render(merged, reread_followup="last")) == [(IMG_A, "", True), (IMG_A, "Q2", False)]


def test_auto_reads_the_images_the_question_speaks_of(readers):
    runner = ReaderRunner(with_recipe(readers["boundary"], image_numbers=True))
    turn = lambda q, *urls: [user(text_part(q), *map(image_part, urls)), msg("assistant", "x")]   # noqa: E731
    three = turn("Q1", IMG_A) + turn("Q2", IMG_B) + turn("Q3", IMG_C)

    def again(conv, *questions, **kw):
        conv = conv + [m for q in questions[:-1] for m in (msg("user", q), msg("assistant", "y"))]
        got = runner.render(conv + [msg("user", questions[-1])], reread_followup="auto", **kw)
        return [(r.url, r.place) for r in got.images[shown(conv):]], got

    shown = lambda conv: sum(p.type != "text" for m in conv if isinstance(m.content, list) for p in m.content)   # noqa: E731
    every = [(u, f"[Image {i} of 3]") for i, u in enumerate((IMG_A, IMG_B, IMG_C), 1)]
    last, first, second = [(IMG_C, "")], [(IMG_A, "")], [(IMG_B, "")]
    for q, want in (("And the total?", every[1:]), ("现在修好了吗？", every[1:]), ("And in the current screenshot?", last), ("In the second image, what is the total?", second), ("第一张图的标题是什么", first),
                    ("Compare the first and the third screenshot.", [every[0], every[2]]), ("Which image is the largest?", every),
                    ("What changed since the first screenshot?", every), ("In image 7, who is it?", every), ("最后一张图呢？", last)):
        assert again(three, q)[0] == want, q
    # as the named setting, token by token
    ask = lambda q: three + [msg("user", q)]   # noqa: E731
    assert again(three, "And the total?")[1] == runner.render(ask("And the total?"), reread_followup=2)
    assert again(three, "Which image is the largest?")[1] == runner.render(ask("Which image is the largest?"), reread_followup="all")
    assert runner.render(ask("Why?"), reread_followup=True) == runner.render(ask("Why?"), reread_followup="auto")

    # the conversation stays with the image it speaks of, until a new one comes or it says otherwise
    assert again(three, "In the first image, what is the total?", "And the tax?")[0] == first
    assert again(three, "In the first image, what is the total?", "And in the last image?", "And the tax?")[0] == last
    assert again(three[:2] + turn("Is it the first image?", IMG_B), "And the tax?")[0] == [(IMG_A, "[Image 1 of 2]"), (IMG_B, "[Image 2 of 2]")]
    # the results of functions are not the user's words
    called = "<tool_response>\nimage 2 of 3\n</tool_response>"
    assert again(three, called)[0] == last and again(three, "Find the code of the first screenshot.", called)[0] == first

    # a question that does not say, after a message of several images: those, however many; the one before only next to one
    many = turn("Q1", IMG_A) + turn("Q2", *(data_url(32, 32, 70 + i) for i in range(10)))
    assert len(again(many, "And the total?")[0]) == len(again(many, "Compare all images.")[0]) == 10
    pair = turn("Q1", IMG_A) + turn("Q2", IMG_B, IMG_C)
    assert again(pair, "And the total?")[0] == [(IMG_B, "[Image 1 of 2]"), (IMG_C, "[Image 2 of 2]")]
    # several images in one message: its numbers; several messages of several images: "the second" may be either
    one, two = turn("Q1", IMG_A, IMG_B, IMG_C), turn("Q1", IMG_A) + turn("Q2", IMG_B, IMG_C)
    assert again(one, "And the total?")[0] == every and again(one, "In the second image: the total?")[0] == second
    assert again(two, "In the second image: the total?")[0] == every
    # an image shown twice is the second as well as the third; the limit
    twice = turn("Q1", IMG_A) + turn("Q2", IMG_B) + turn("Q3", IMG_B)
    assert again(twice, "In the third image: the total?")[0] == second
    runner.max_images = 4
    assert again(three, "Compare the first and the third image.")[0] == last and again(three, "Which image?")[0] == last
    runner.max_images = 3
    assert again(three, "In the first image: the total?")[0] == []


def test_a_long_conversation_about_one_image(readers):
    """Every question is asked with the image, however many came before (2026-12-24: the re-readings of the answered ones
    stayed in the conversation and counted, so from the 64th question on the image was not read again, silently)."""
    runner = ReaderRunner(readers["plain"])
    conv = [user(text_part("Q0"), image_part(IMG_A))]
    for t in range(1, 101):
        conv += [msg("assistant", "x"), msg("user", f"Q{t}")]
    whole = runner.render(conv, reread_followup="last")
    assert runner.max_images == 64 and readings(whole) == [(IMG_A, "Q0", False), (IMG_A, "Q100", False)]
    before = runner.render(conv[:-2], reread_followup="last")
    assert whole.keys[:before.lasting] == before.keys[:before.lasting] and before.lasting > 0


def test_the_image_limit(readers):
    """A conversation's images count toward the limit, and so does what a follow-up question reads again: the most recent
    images that fit, or none (its turn is then text, as without the option); it never fails. The limit is the server's
    (reader_max_images, default 64): 16 here."""
    vr = with_recipe(readers["plain"], image_numbers=True)
    runner = ReaderRunner(vr)
    runner.max_images = 16
    # three images, room for two: the last two of them, with the numbers they had
    three = [user(*[image_part(data_url(32, 32, 40 + i)) for i in range(11)], text_part("Q0")),
             msg("assistant", "x"), user(text_part("Q1"), image_part(IMG_A), image_part(IMG_B), image_part(IMG_C)),
             msg("assistant", "y"), msg("user", "Q2")]
    got = runner.render(three, reread_followup="last")
    assert len(got.images) == 16 and [(r.url, r.told) for r in got.images[14:]] == \
        [(IMG_B, "[Image 2 of 3] Q2"), (IMG_C, "[Image 3 of 3] Q2")]
    # the most recent ones of the whole conversation: their numbers in it; an image read alone has none
    assert [r.told for r in runner.render(three, reread_followup=2).images[14:]] == \
        ["[Image 13 of 14] Q2", "[Image 14 of 14] Q2"]
    assert [r.told for r in runner.render(three, reread_followup=1).images[14:]] == ["Q2"]
    # no room: text, as without the option
    full = [user(*[image_part(data_url(32, 32, 60 + i)) for i in range(16)], text_part("Q0")), msg("assistant", "x"),
            msg("user", "Q1")]
    assert runner.render(full, reread_followup="last") == runner.render(full)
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
