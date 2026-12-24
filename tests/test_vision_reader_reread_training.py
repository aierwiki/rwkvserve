"""The re-read layout as rwkvtune trains it (--reread-frac, 2026-12-21) = as rwkvserve serves it (CPU, fp32).

For the same conversation, rwkvserve's ``ReaderRunner.render(reread=True)`` + ``_assemble_parts`` (what the final
prefill pass runs) and rwkvtune's training sample in the re-read format (fmt 'reread': ``read_samples``, ``assemble``,
``loss_items``, what ``loss`` and ``prefill`` run) must give the same token sequence, the same image segments (every
image twice: read blind, then read with the question), the same LoRA positions (the first look of every segment) and
state-channel positions, the same boundary vectors at every delimiter, and the same RWKV state at the end of the prompt.
The training side runs the training stack (rwkvtune's RWKV7Model and TRIE tokenizer); the serving side the server's
(rwkvserve's RWKV7Model and tokenizer, ``render``, ``prefill_batch``: one tower call per distinct image, one reader
pass per distinct (image, question seen)). The two share the weights (test_vision_reader_boundary's ``models``).
Cases: one image, several (one of them twice), text between the images; a reader with and without learned boundary
vectors; thinking open and closed; the recipe's question_after on and off; an image-first first turn of a conversation
with a later text turn (the trainer's multi-turn row); and the greedy answer (rwkvtune's ``generate``).

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_reread_training.py
"""
import dataclasses

import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.vision_chat import decode_image
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner

from rwkvtune.models.rwkv7.image_context import ImageContext
from rwkvtune.vision.reader import VisionReaderRWKV
from rwkvtune.vision.reader.model import STOP, clean_question

from test_vision_reader_boundary import models, weights  # noqa: F401
from test_vision_reader_multi_image import IMGS, serving_prefill, training_sample
from test_vision_reader_serving import (IMG_A, batched, greedy, image_part, max_diff, rand, rel_diff,  # noqa: F401
                                        text_part)

A, B, C2, D = IMGS
Q = "How many  red\n\n\nboxes?\nOptions: A: one, B: two"
Q1, Q2 = "Which  screenshot shows\n\n\nan error?", "Its number?"
CASES = {   # name: content of the user message, image first
    "one image": [image_part(IMG_A), text_part(Q)],
    "three images, one of them twice": [image_part(B), image_part(C2), image_part(B), text_part(Q1)],
    "text between the images": [image_part(D), text_part(Q1), image_part(A), text_part(Q2)],
}


def with_recipe(pair, **changes):
    """(served, training) models of a pair with the recipe changed in both."""
    return tuple(VisionReaderRWKV(vr.rwkv, vr.tower, vr.tok, vr.reader, dataclasses.replace(vr.recipe, **changes))
                 .eval() for vr in pair)


def expand(vr, keys, embeds):
    """Per input position of a rendering: a token id (the delimiters' ids where learned vectors stand), "P" (prefix
    vector) or ("I", reading) (an image embedding)."""
    out, j = [], 0
    for k in keys:
        if isinstance(k, int):
            out.append(k)
        elif k[0] == "prefix":
            out += ["P"] * k[1]
        elif k[0] in ("open", "close"):
            out += vr.ids_open if k[0] == "open" else vr.ids_close
        else:
            out += [("I", j)] * embeds[j].shape[0]
            j += 1
    return out


def training_stream(train, idx, img_pos):
    """The same for a training row: its token ids, the prefix and the image segments ``assemble`` placed."""
    P = 0 if train.reader.prefix is None else train.reader.prefix.shape[0]
    image_of = {t: j for j, (s, k) in enumerate(img_pos) for t in range(s, s + k)}
    return ["P" if t < P else ("I", image_of[t]) if t in image_of else tok for t, tok in enumerate(idx)]


# ---------------------------------------------------------------------------------------------- one message
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("kind", ["plain", "moved"])
@pytest.mark.parametrize("think", [False, True])
@pytest.mark.parametrize("question_after", [True, False])
def test_trained_rereading_is_the_served_one(models, case, kind, think, question_after):
    vr, train = with_recipe(models[kind], question_after=question_after)
    runner, content = ReaderRunner(vr), CASES[case]
    rendered = runner.render([ChatMessage(role="user", content=content)], think, reread=True)
    sample = training_sample(content, "reread")
    n = len(sample["images"])
    readings = [("", True)] * n + [(sample["question"], False)] * n   # every image blind, then with the question
    assert [(ref.question, ref.blind) for ref in rendered.images] == readings

    state_s, seen = serving_prefill(runner, rendered)
    x_s, mask_s, inject_s, spans_s, _ = seen["out"]
    embeds_s, vecs_s = seen["embeds"], seen["vecs"]

    # training: every image read twice (blind, then with the question) with its inference K, the prompt up to ">"
    with torch.no_grad():
        grids = train.tower(sample["images"])
        questions, Ks, blind, reads = train.read_args([sample], grids, train=False)
        embeds_t, vecs_t = train.read_samples([sample], grids, train=False)
    assert blind == [True] * n + [False] * n and Ks[:n] == Ks[n:] == [train.inference_k(g.shape[0] * g.shape[1])
                                                                      for g in grids]
    assert all(a is b for a, b in zip(reads, list(grids) * 2)) and questions == [sample["question"]] * (2 * n)
    item = {"question": sample["question"], "has_image": True, "n_images": n, "fmt": "reread", "think": think,
            "target": train.tok.encode(train.recipe.answer_prefix)}
    x_t, ctx_t, _, lens, idx = train.assemble([item], embeds_t, vecs_t, pad=False)
    T = lens[0]

    # 1. the same sequence, position by position: token ids, prefix, image segments (2n of them, in reading order)
    assert [e.shape[0] for e in embeds_t] == [e.shape[0] for e in embeds_s] and len(embeds_t) == 2 * n
    assert [e.k2 for e in embeds_t] == [e.k2 for e in embeds_s]
    got = training_stream(train, idx[0, :T].tolist(), train._img_pos[0])
    assert got == expand(vr, rendered.keys, embeds_s) and x_s.shape[1] == T == rendered.positions
    text = train.tok.decode([t for t in got if isinstance(t, int)])
    seg, q = "\n<image></image>" * n, clean_question(sample["question"])
    assert text == ("User:" + seg + "\n" + q + seg + ("\n" + q if question_after else "") + "\n\nAssistant: <think"
                    + ("" if think else "></think") + ">")

    # 2. the same LoRA positions (the first look of every segment, both readings) and state-channel positions
    mask_t = ctx_t.mask[0, :, 0]
    assert torch.equal(mask_t, mask_s[0]) and len(spans_s) == 2 * n
    assert spans_s == [(s, k - e.k2) for (s, k), e in zip(train._img_pos[0], embeds_t)]
    for layer in inject_s:
        assert torch.equal(inject_s[layer][0].abs().sum(-1) > 0, ctx_t.inject[layer][0].abs().sum(-1) > 0)

    # 3. the same reads (two RWKV implementations in the reader's passes: fp32 rounding only); with the server's reads
    #    the training assembly is the server's, bit for bit (prefix, boundary vectors, images, LoRA mask, state channel)
    for a, b in zip(embeds_t, embeds_s):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    for j in range(n):   # not vacuous: the question changes the second reading of the same image
        assert (embeds_t[j] - embeds_t[j + n]).abs().max() > 1e-3
    x_same, ctx_same, *_ = train.assemble([item], embeds_s, vecs_s, pad=False)
    assert torch.equal(x_same, x_s) and torch.equal(ctx_same.mask[0, :, 0], mask_s[0])
    assert all(torch.equal(ctx_same.inject[layer], inject_s[layer]) for layer in inject_s)
    if kind == "moved":   # the learned vectors at all 2n segments' delimiters, which stay text positions
        assert rendered.keys.count(("open", 4)) == rendered.keys.count(("close", 3)) == 2 * n

    # 4. the same RWKV state at the end of the prompt (training model and assembly vs the server's whole path)
    with torch.no_grad():
        _, st_t = train.rwkv.forward_from_embeddings_with_state(x_t, img=ctx_t)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st_t], state_s) <= 1e-5

    # 5. the training row (``loss_items``: the answer, and the thinking, as targets) is that prompt and its reply
    row = dict(sample, answer="two", **({"think": "Two red boxes."} if think else {}))
    items = train.loss_items([row])
    _, _, tgt, lens_r, idx_r = train.assemble(items, embeds_t, vecs_t, pad=False)
    (s, m), = tgt
    assert training_stream(train, idx_r[0, :s + 1].tolist(), train._img_pos[0]) == got
    assert idx_r[0, s:s + m].tolist() == items[0]["target"] == train.target_ids("two", row.get("think"))
    assert train._tgt_masks == [None]   # every target counts, none of the prompt does
    if think:   # nothing to think (think_open): the same prompt, and a reply that closes the block at once
        items = train.loss_items([dict(sample, answer="two", think_open=True)])
        _, _, tgt, lens_r, idx_r = train.assemble(items, embeds_t, vecs_t, pad=False)
        (s, m), = tgt
        assert training_stream(train, idx_r[0, :s + 1].tolist(), train._img_pos[0]) == got
        assert idx_r[0, s + 1:s + m].tolist() == train.tok.encode("</think>") + train.tok.encode("two\n\n")


def test_a_later_text_turn_after_a_reread_first_turn(models):
    """A conversation whose first message is image first: served, the first turn is re-read and the later turn is
    text after the earlier reply; trained, the multi-turn row in the re-read format, the later turn in its 'turns'."""
    vr, train = models["moved"]
    runner = ReaderRunner(vr)
    content = CASES["three images, one of them twice"]
    msgs = [ChatMessage(role="user", content=content), ChatMessage(role="assistant", content="The second."),
            ChatMessage(role="user", content="And  why?")]
    rendered = runner.render(msgs, reread=True)
    state_s, seen = serving_prefill(runner, rendered)
    sample = training_sample(content, "reread")
    row = dict(sample, answer="The second.", turns=[("And  why?", "It is red.")])
    items = train.loss_items([row])
    x, ctx, tgt, _, idx = train.assemble(items, seen["embeds"], seen["vecs"], pad=False)
    (s, m), = tgt
    # the served prompt = the training row up to the forced ">" of its last answer
    last = s + len(train._tgt_masks[0]) - len(train.target_ids("It is red."))
    assert training_stream(train, idx[0, :last + 1].tolist(), train._img_pos[0]) == expand(vr, rendered.keys,
                                                                                         seen["embeds"])
    assert [(r.question, r.blind) for r in rendered.images] == [("", True)] * 3 + [(sample["question"], False)] * 3
    L = last + 1
    assert torch.equal(x[:, :L], seen["out"][0]) and torch.equal(ctx.mask[0, :L, 0], seen["out"][1][0])
    head = ImageContext(mask=ctx.mask[:, :L, 0], lora=ctx.lora, inject={k: v[:, :L] for k, v in ctx.inject.items()})
    with torch.no_grad():
        _, st = train.rwkv.forward_from_embeddings_with_state(x[:, :L], img=head)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st], state_s) <= 1e-5


@pytest.mark.parametrize("images", [[IMG_A], [B, C2]])
def test_served_answer_is_the_trainers_generate(rand, images):
    """rwkvtune's ``generate`` of a re-read sample (its own reads, ``prefill``, greedy decoding) = the served answer
    (render, prefill_batch through the text tail, the plain RWKV's greedy steps)."""
    runner = ReaderRunner(rand)
    content = [image_part(u) for u in images] + [text_part(Q)]
    rendered = runner.render([ChatMessage(role="user", content=content)], reread=True)
    end = runner.prefill_end(rendered)
    served = runner.prefill_batch([PrefillJob(rendered, 0, None, runner.load_images(rendered), end)])[0]
    out = rand.tok.decode(greedy(rand.rwkv, rendered.keys[end:], 12, batched(served))).split(STOP)[0].strip()
    sample = {"question": Q, "images": [decode_image(u) for u in images]}
    with torch.no_grad():
        got = rand.generate([dict(sample, fmt="reread")], max_new=12)[0]
        # the state before the forced ">": rwkvtune's prefill of the sample (no target) = the served prefill
        st = rand.prefill({"question": Q, "has_image": True, "fmt": "reread", "target": []},
                          *rand.read_samples([dict(sample, fmt="reread")], rand.tower(sample["images"]),
                                             train=False))[1]
    assert got == out and len(got) > 2
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st], served) <= 1e-5
    # not vacuous: the image-first prompt (one blind reading) prefilled to its own last-but-one key is another state
    once = runner.render([ChatMessage(role="user", content=content)])
    assert max_diff(served, runner.prefill_batch([PrefillJob(once, 0, None, end=runner.prefill_end(once))])[0]) > 1e-3


def test_a_request_with_functions_is_a_row_with_a_system_message(models):
    """An agent's request: its instructions and the list of its functions (``api.tools``) in the system message, a question and a
    screenshot; trained: a row whose 'system' is that message and whose answer is the call."""
    from rwkvserve.api.tools import prepare_tools
    vr, train = models["moved"]
    runner = ReaderRunner(vr)
    point = {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]}
    tools = [{"type": "function", "function": {"name": "click", "description": "Click at a point.", "parameters": point}}]
    content = [text_part("Open the  settings."), image_part(IMG_A)]
    messages = prepare_tools([ChatMessage(role="system", content="You control a computer.\n\n\nBe brief."),
                              ChatMessage(role="user", content=content)], tools).messages
    rendered = runner.render(messages)
    _, seen = serving_prefill(runner, rendered)
    call = '<tool_call>\n{"name":"click","arguments":{"x":5,"y":7}}\n</tool_call>'
    row = dict(training_sample(content, None), answer=call, system="\n\n" + messages[0].content + "\n")
    items = train.loss_items([row])
    x, ctx, tgt, _, idx = train.assemble(items, seen["embeds"], seen["vecs"], pad=False)
    (s, m), = tgt
    n = len(train.system_ids(row["system"]))   # what follows it is a prompt as ever
    got = idx[0, :n].tolist() + training_stream(train, idx[0, n:s + 1].tolist(), [(at - n, k) for at, k in train._img_pos[0]])
    assert got == expand(vr, rendered.keys, seen["embeds"])
    text = train.tok.decode([t for t in idx[0].tolist() if t])
    assert text.startswith("System: You control a computer.\nBe brief.\nTools:\n[\n{") and text.endswith(call + "\n\n")
