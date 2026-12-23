"""Images in a conversation as rwkvtune trains them (--followup, --later, --context; 2026-12-24) = as rwkvserve serves them (CPU, fp32).

"And in 2020?" after an answer, or a screenshot that comes as the result of a call: the message with the image does not say
what to look for, the conversation before it does. For the same conversation, rwkvserve's ``ReaderRunner.render`` and
prefill and rwkvtune's training sample must give the same sequence position by position, the same readings (the image,
the question seen, the conversation the reader is given before it), LoRA and state-channel positions, and the same RWKV
state at the end of the prompt. The two share the weights (test_vision_reader_boundary's ``models``), each runs its own
RWKV and tokenizer. Cases: a follow-up question, right after the images' message and some turns later, after a
question-first and an image-first message, about one image and several with their numbers; an image that comes in a later
message, with text or alone; with and without a recipe that gives the reader the conversation; thinking open and closed.
Then the service: a request goes on from the state the one before left, and answers as a cold one.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_conversation.py
"""
import dataclasses

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.vision_chat import decode_image
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner

from rwkvtune.vision.reader import VisionReaderRWKV
from rwkvtune.vision.reader.model import FOLLOWUP, clean_question

from test_vision_reader_boundary import models, weights  # noqa: F401
from test_vision_reader_multi_image import IMGS, serving_prefill
from test_vision_reader_reread_training import expand
from test_vision_reader_serving import app_client, chat, counting, image_part, max_diff, rel_diff, text_part

A, B, C2, D = IMGS
CALL = '```json\n{"name":"screenshot","arguments":{}}\n```'
LONG = " ".join(f"word{i}" for i in range(80))   # more than the recipe's context: cut in the middle


def user(*content):
    return "user", list(content)


CASES = {   # name: (the conversation, the training sample's format, images, whether the first message is image first)
    "a follow-up": ([user(text_part("How old  is Al?"), image_part(A)), ("assistant", "5"), user(text_part("And Bo?"))],
                    FOLLOWUP, [A], False),
    "some turns later": ([user(image_part(A), text_part("How old is Al?")), ("assistant", "5"), user(text_part("Sure?")),
                          ("assistant", LONG), user(text_part("And  Bo?"))], FOLLOWUP, [A], True),
    "several images": ([user(text_part("What are they?"), image_part(A), image_part(B)), ("assistant", "Two cats."),
                        user(text_part("Which one is black?"))], FOLLOWUP, [A, B], False),
    "after images alone": ([user(image_part(C2)), ("assistant", "Got it."), user(text_part("What is it?"))],
                           FOLLOWUP, [C2], True),
    "a later image": ([user(text_part("Count the dogs.")), ("assistant", CALL),
                       user(text_part("Function output:"), image_part(D))], None, [D], False),
    "a later image alone": ([user(text_part("Hi")), ("assistant", "Hello."), user(text_part("How many dogs?")),
                             ("assistant", "Please send it."), user(image_part(D))], "image_first", [D], True),
}


def messages(conversation):
    return [ChatMessage(role=role, content=content) for role, content in conversation]


def words(content):
    if isinstance(content, str):
        return content
    return clean_question("\n".join(p["text"] for p in content if p["type"] == "text"))


def sample_of(name):
    """The training sample of a case: the last message's question, the turns before it as the history."""
    conversation, fmt, urls, blind = CASES[name]
    said = [words(content) for _, content in conversation]
    return {"question": said[-1], "images": [decode_image(u) for u in urls], "fmt": fmt, "blind": blind,
            "history": list(zip(said[:-1:2], said[1:-1:2]))}


def training_stream(train, idx, img_pos):
    """Per position of a training row: its token id, "P" (a prefix vector: every message with images has them; token 0, the end
    of a document, is never in a text) or ("I", reading)."""
    image_of = {t: j for j, (s, k) in enumerate(img_pos) for t in range(s, s + k)}
    return [("I", image_of[t]) if t in image_of else tok or "P" for t, tok in enumerate(idx)]


def with_context(pair, tokens, numbers=True):
    """(served, training) models with a recipe that gives the reader the conversation, its learned mark moved."""
    out = []
    for vr in pair:
        reader = vr.reader
        vr = VisionReaderRWKV(vr.rwkv, vr.tower, vr.tok, reader, dataclasses.replace(vr.recipe, image_numbers=numbers)).eval()
        if tokens:
            vr.enable_context(tokens)
            with torch.no_grad():
                g = torch.Generator().manual_seed(3)
                reader.past.copy_(2 * torch.randn(reader.past.shape, generator=g))
            vr.requires_grad_(False)
        out.append(vr)
    return tuple(out)


@pytest.fixture(params=[0, 48], ids=["the message alone", "with the conversation"])
def pair(models, request):
    yield with_context(models["moved"], request.param)
    models["moved"][0].reader.past = None   # both models of a pair have the one reader


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("think", [False, True])
def test_trained_conversations_are_the_served_ones(pair, name, think):
    vr, train = pair
    runner, (conversation, fmt, urls, blind) = ReaderRunner(vr), CASES[name]
    rendered = runner.render(messages(conversation), think, reread_followup="last")
    sample = sample_of(name)
    n, before = len(urls), tuple(train.context_ids(sample["history"])) if train.recipe.context else ()

    # which readings, and what the reader is given with each
    first = "" if blind else sample["history"][0][0]
    want = ([(first, blind, ())] * n + [(sample["question"], False, before)] * n if fmt == FOLLOWUP else
            [("" if blind else sample["question"], blind, before)] * n)
    assert [(r.question, r.blind, r.past) for r in rendered.images] == want
    assert [r.place for r in rendered.images] == (["[Image 1 of 2]", "[Image 2 of 2]"] * 2 if n > 1 else [""] * len(want))
    assert (rendered.lasting > 0) == (fmt == FOLLOWUP)

    state_s, seen = serving_prefill(runner, rendered)
    x_s, mask_s, inject_s, spans_s, _ = seen["out"]
    with torch.no_grad():
        embeds_t, vecs_t = train.read_samples([sample], train.tower(sample["images"]), train=False)
    item = {"question": sample["question"], "has_image": True, "n_images": n, "fmt": fmt, "think": think, "blind": blind,
            "history": sample["history"], "target": train.tok.encode(train.recipe.answer_prefix)}
    x_t, ctx_t, _, lens, idx = train.assemble([item], embeds_t, vecs_t, pad=False)
    T = lens[0]

    # the same sequence, LoRA and state-channel positions
    assert [(e.shape[0], e.k2) for e in embeds_t] == [(e.shape[0], e.k2) for e in seen["embeds"]] and len(embeds_t) == len(want)
    assert training_stream(train, idx[0, :T].tolist(), train._img_pos[0]) == expand(vr, rendered.keys, seen["embeds"])
    assert x_s.shape[1] == T == rendered.positions
    assert torch.equal(ctx_t.mask[0, :, 0], mask_s[0]) and len(spans_s) == len(want)
    for layer in inject_s:
        assert torch.equal(inject_s[layer][0].abs().sum(-1) > 0, ctx_t.inject[layer][0].abs().sum(-1) > 0)
    # the same readings, and with the server's readings the same inputs bit for bit
    for a, b in zip(embeds_t, seen["embeds"]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    x_same, ctx_same, *_ = train.assemble([item], seen["embeds"], seen["vecs"], pad=False)
    assert torch.equal(x_same, x_s) and all(torch.equal(ctx_same.inject[layer], inject_s[layer]) for layer in inject_s)
    # the same state at the end of the prompt
    with torch.no_grad():
        _, st = train.rwkv.forward_from_embeddings_with_state(x_t, img=ctx_t)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st], state_s) <= 1e-5


def test_what_was_said_changes_the_reading(models):
    """Not vacuous: with a recipe that gives the reader the conversation, the same question after another one is another
    reading; without it, it is the same. The prompt's keys say the turns, not the image's key."""
    turns = lambda q: messages([user(text_part(q), image_part(A)), ("assistant", "5"), user(text_part("And Bo?"))])   # noqa: E731
    for tokens in (48, 0):
        vr, _ = with_context(models["moved"], tokens)
        try:
            runner = ReaderRunner(vr)
            one, two = (runner.render(turns(q), reread_followup="last") for q in ("How old is Al?", "How tall is Al?"))
            assert one.keys != two.keys and [k for k in one.keys if isinstance(k, tuple)][-2] == \
                [k for k in two.keys if isinstance(k, tuple)][-2]
            again = [serving_prefill(runner, r)[1]["embeds"][-1] for r in (one, two)]
            assert (max_diff([{"x": again[0]}], [{"x": again[1]}]) > 1e-3) == (tokens > 0)
            # one batch: each request's readings are its own
            alone = [runner.prefill_batch([PrefillJob(r, end=len(r.keys))])[0] for r in (one, two)]
            both = runner.prefill_batch([PrefillJob(r, end=len(r.keys)) for r in (one, two)])
            assert all(rel_diff(a, b) <= 1e-5 for a, b in zip(both, alone))
        finally:
            models["moved"][0].reader.past = None


def test_requests_of_a_conversation_go_on_from_the_state_kept_for_them(models):
    """A conversation of an agent through the HTTP API: a question, the screenshot as the result of the call, follow-up
    questions, another screenshot. Every request starts from the state kept for it and answers as a cold request does."""
    vr, _ = with_context(models["moved"], 48)
    steps = ["Count the dogs.", [text_part("Function output:"), image_part(D)], "And the cats?", "Which is larger?",
             [image_part(B), text_part("And here?")], "Sure?"]
    try:
        runner = ReaderRunner(vr)
        calls = counting(runner)
        conversation, asked, answers, renders = [], [], [], []
        with app_client(runner) as client:
            for step in steps:
                conversation = conversation + [{"role": "user", "content": step}]
                asked.append(conversation)
                answers.append(chat(client, conversation, max_tokens=8)["choices"][0]["message"]["content"])
                renders.append(runner.render([ChatMessage(**m) for m in conversation], reread=True, reread_followup="last"))
                conversation = conversation + [{"role": "assistant", "content": answers[-1]}]
        starts, n = [], 0
        for a, b in zip([None] + renders, renders):
            if a is not None:
                n = a.lasting or len(a.keys)
                assert b.keys[:n] == a.keys[:n]
            if b.images:
                starts += [n] + [b.lasting] * (b.lasting > 0)
        assert calls == starts and [r.lasting > 0 for r in renders] == [False, False, True, True, False, True]
        cold = ReaderRunner(vr)
        with app_client(cold, cache_level="none") as client:
            assert [chat(client, c, max_tokens=8)["choices"][0]["message"]["content"] for c in asked] == answers
    finally:
        models["moved"][0].reader.past = None
