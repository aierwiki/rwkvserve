"""Several images in one user message: the server's rendering = the trainer's sequence (CPU, fp32).

For the same conversation, rwkvserve's ``ReaderRunner.render`` + ``_assemble_parts`` (what the final prefill pass
runs) and rwkvtune's training ``VisionReaderRWKV.assemble`` (what ``loss`` and ``prefill`` run) must give the same
token sequence, the same image segments, LoRA positions (each image's first look) and state-channel positions, and
the same RWKV state at the end of the prompt. The training side runs the training stack: rwkvtune's RWKV7Model and
TRIE tokenizer, ``read_samples`` (one read per image, the sample's question, inference K per image), ``assemble``;
the serving side the server's: rwkvserve's RWKV7Model and tokenizer, ``render``, ``prefill_batch`` (one read per
distinct image and question, final pass over the whole prompt). The two share the weights (one random official
state dict, one reader with prefix, image-position LoRA, state channel and second look).

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_multi_image.py
"""
import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.vision_chat import decode_image
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner

from rwkvtune.models.auto_model import AutoModel as TuneAutoModel
from rwkvtune.models.rwkv7.model import RWKV7Model as TuneModel
from rwkvtune.vision.reader import VisionReaderRWKV
from rwkvtune.vision.reader.model import clean_question
from rwkvtune.vision.reader.modules import grid_for
from rwkvtune.vision.reader.train import official_tokenizer as tune_tokenizer

from test_vision_reader_serving import (FakeTower, app_client, chat, data_url, image_part, load_official, make_reader,
                                        max_diff, official_state_dict, rand, rel_diff, text_part, _valid)  # noqa: F401
from rwkvserve.inference.vision_reader import official_tokenizer as serve_tokenizer

IMGS = [data_url(64, 48, 10), data_url(80, 80, 11), data_url(160, 96, 12), data_url(48, 112, 13)]
A, B, C2, D = IMGS
# 13 x 16 tower grid (fake tower: 16 px per cell): both looks pooled; the second look asks 144 and gets 11 x 13 = 143
E = data_url(256, 208, 14)
Q1, Q2 = "Which  screenshot shows\n\n\nan error?", "Answer with its number."

CASES = {   # name: (content parts, fmt of the training sample)
    "two images, question first": ([text_part(Q1), image_part(A), image_part(B)], "qiq"),
    "three images, image first": ([image_part(A), image_part(B), image_part(C2), text_part(Q1)], "image_first"),
    "four images, one repeated": ([text_part(Q1), image_part(C2), image_part(A), image_part(C2), image_part(D)],
                                  "qiq"),
    "text between images, question first": ([text_part(Q1), image_part(B), text_part(Q2), image_part(D)], "qiq"),
    "text between images, image first": ([image_part(D), text_part(Q1), image_part(A), text_part(Q2)],
                                         "image_first"),
    "a pooled second look (143 of 144) and a small image": ([text_part(Q1), image_part(E), image_part(A)], "qiq"),
}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """(runner on rwkvserve's model, VisionReaderRWKV on rwkvtune's model): same weights, same reader."""
    tok = serve_tokenizer()
    sd = official_state_dict(0)
    with torch.no_grad():
        for i in [0] + [i for i, b in tok.idx2token.items() if not _valid(b)]:
            sd["head.weight"][i] = 0
    serve = make_reader(1, prefix=4, lora=8, model=load_official(sd, tmp_path_factory.mktemp("multi"), "multi"),
                        tower=FakeTower())
    tune_rwkv = TuneModel(TuneAutoModel.config_from_state_dict(sd))
    tune_rwkv.load_state_dict(sd, strict=True)
    train = VisionReaderRWKV(tune_rwkv.eval().requires_grad_(False), serve.tower, tune_tokenizer(), serve.reader,
                             serve.recipe).eval()
    return ReaderRunner(serve), train


def training_sample(content, fmt):
    """The training sample of a user message: its joined text as the question, its images in order."""
    texts = [p["text"] for p in content if p["type"] == "text"]
    images = [decode_image(p["image_url"]["url"]) for p in content if p["type"] == "image_url"]
    return {"question": clean_question("\n".join(texts)), "images": images, "fmt": fmt}


def serving_prefill(runner, rendered):
    """runner.prefill_batch through the whole prompt; returns (state, what _assemble_parts got and gave)."""
    seen = {}
    original = runner._assemble_parts

    def record(keys, embeds, vecs):
        out = original(keys, embeds, vecs)
        seen.update(keys=keys, embeds=embeds, vecs=vecs, out=out)
        return out

    runner._assemble_parts = record
    try:
        state = runner.prefill_batch([PrefillJob(rendered, 0, None, end=len(rendered.keys))])[0]
    finally:
        del runner._assemble_parts
    return state, seen


def stream(keys, embeds):
    """Per input position: a token id, "P" (prefix vector) or ("I", image number) (image embedding)."""
    out, j = [], 0
    for k in keys:
        if isinstance(k, int):
            out.append(k)
        elif k[0] == "prefix":
            out += ["P"] * k[1]
        else:
            out += [("I", j)] * embeds[j].shape[0]
            j += 1
    return out


@pytest.fixture(params=[False, True], ids=["", "image numbers"])
def numbers(request, pair):
    """The recipe's image_numbers, on both sides (they share the recipe)."""
    pair[1].recipe.image_numbers = request.param
    yield request.param
    pair[1].recipe.image_numbers = False


@pytest.mark.parametrize("case", list(CASES))
def test_server_rendering_is_the_training_sequence(pair, case, numbers):
    runner, train = pair
    content, fmt = CASES[case]
    rendered = runner.render([ChatMessage(role="user", content=content)])
    sample = training_sample(content, fmt)
    n = len(sample["images"])
    assert len(rendered.images) == n and all(ref.blind == (fmt == "image_first") for ref in rendered.images)
    assert all(ref.question == ("" if fmt == "image_first" else sample["question"]) for ref in rendered.images)
    assert [ref.place for ref in rendered.images] == [f"[Image {i} of {n}]" if numbers else "" for i in range(1, n + 1)]

    state_s, seen = serving_prefill(runner, rendered)
    x_s, mask_s, inject_s, spans_s, _ = seen["out"]
    embeds_s, vecs_s = seen["embeds"], seen["vecs"]

    # training: read every image (inference K, as served), assemble the prompt up to the forced ">"
    with torch.no_grad():
        grids = train.tower(sample["images"])
        embeds_t, vecs_t = train.read_samples([sample], grids, train=False)
    item = {"question": sample["question"], "has_image": True, "n_images": n, "fmt": fmt,
            "target": train.tok.encode(train.recipe.answer_prefix)}
    x_t, ctx_t, _, lens, idx = train.assemble([item], embeds_t, vecs_t, pad=False)
    T = lens[0]

    # 1. the same token sequence, prefix and image segments, position by position
    assert [e.shape[0] for e in embeds_t] == [e.shape[0] for e in embeds_s]
    # k2: the second-look tokens the reader returned (its grid_for cells), not the K2 asked
    assert [e.k2 for e in embeds_t] == [e.k2 for e in embeds_s] == [
        gh * gw for gh, gw in (grid_for(min(train.two_look_k, g.shape[0] * g.shape[1]), g.shape[0], g.shape[1])
                               for g in grids)]
    P = train.reader.prefix.shape[0]
    want = stream(rendered.keys, embeds_s)
    got = idx[0, :T].tolist()
    image_of = {}
    for j, (s, k) in enumerate(train._img_pos[0]):
        for t in range(s, s + k):
            image_of[t] = j
    got = ["P" if t < P else ("I", image_of[t]) if t in image_of else tok for t, tok in enumerate(got)]
    assert got == want and x_s.shape[1] == T == rendered.positions
    # the server's text is the training text (two tokenizers, the same ids)
    assert train.tok.decode([t for t in got if isinstance(t, int)]) == runner.tokenizer.decode(
        [k for k in rendered.keys if isinstance(k, int)])

    # 2. the same LoRA positions (first looks) and state-channel positions
    mask_t = ctx_t.mask[0, :, 0]
    assert torch.equal(mask_t, mask_s[0])
    assert spans_s == [(s, k - e.k2) for (s, k), e in zip(train._img_pos[0], embeds_t)]
    assert set(inject_s) == set(ctx_t.inject) == set(train.reader.state_layers)
    for layer in inject_s:
        assert torch.equal(inject_s[layer][0].abs().sum(-1) > 0, ctx_t.inject[layer][0].abs().sum(-1) > 0)

    # 3. the same reads (two RWKV implementations in the question passes: fp32 rounding only), and with the server's
    #    reads the training assembly is bit-identical to the server's
    for a, b in zip(embeds_t, embeds_s):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    x_same, ctx_same, *_ = train.assemble([item], embeds_s, vecs_s, pad=False)
    assert torch.equal(x_same, x_s)
    assert torch.equal(ctx_same.mask[0, :, 0], mask_s[0])
    assert all(torch.equal(ctx_same.inject[layer], inject_s[layer]) for layer in inject_s)

    # 4. the same RWKV state at the end of the prompt (training model and assembly vs the server's whole path)
    with torch.no_grad():
        _, st_t = train.rwkv.forward_from_embeddings_with_state(x_t, img=ctx_t)
    st_t = [{k: v[0] for k, v in layer.items()} for layer in st_t]
    assert rel_diff(st_t, state_s) <= 1e-5


def test_image_order_and_every_image_matter(pair):
    runner, _ = pair
    states = []
    for urls in ([A, B, C2], [B, A, C2], [A, B, D]):
        rendered = runner.render([ChatMessage(role="user", content=[text_part(Q1)] + [image_part(u) for u in urls])])
        states.append(serving_prefill(runner, rendered)[0])
    assert max_diff(states[0], states[1]) > 1e-3 and max_diff(states[0], states[2]) > 1e-3


@pytest.mark.parametrize("fmt", ["qiq", "image_first"])
def test_engine_greedy_matches_reader_generate_with_several_images(rand, fmt):
    """The served answer to a three-image message = rwkvtune's generate on the training sample."""
    urls = [A, C2, B]
    parts = [image_part(u) for u in urls]
    content = [text_part(Q1)] + parts if fmt == "qiq" else parts + [text_part(Q1)]
    with torch.no_grad():
        ref = rand.generate([{"question": Q1, "images": [decode_image(u) for u in urls], "fmt": fmt}], max_new=12)[0]
    with app_client(ReaderRunner(rand)) as client:   # "reread": false: image_first read once, as generate's fmt
        body = chat(client, [{"role": "user", "content": content}], max_tokens=12, reread=False)
    assert body["choices"][0]["message"]["content"].strip() == ref
    assert body["usage"]["prompt_tokens"] == ReaderRunner(rand).render(
        [ChatMessage(role="user", content=content)]).positions


def test_one_prefill_group_of_several_multi_image_requests(pair):
    """Several multi-image messages prefilled as one batch, as a caller's fixed group does it (``prefill_group`` of
    PrefillJobs with the images decoded beforehand and the prefill running through the text tail, ``prefill_end``):
    every state = that request prefilled alone; both formats in one batch, images shared between requests, a repeated
    request (deduplicated reads) and the same images in another order."""
    runner, _ = pair
    convs = [
        [text_part(Q1), image_part(A), image_part(B)],
        [image_part(C2), image_part(A), image_part(D), text_part(Q2)],
        [text_part(Q2), image_part(B), image_part(C2), image_part(D), image_part(A)],
        [text_part(Q1), image_part(A), image_part(B)],
        [text_part(Q1), image_part(B), image_part(A)],
    ]
    jobs = []
    for content in convs:
        rendered = runner.render([ChatMessage(role="user", content=content)])
        end = runner.prefill_end(rendered)
        assert end == len(rendered.keys) - 1   # short text tail: up to the last token, as the service prefills
        jobs.append(PrefillJob(rendered, 0, None, runner.load_images(rendered), end))
    single = [runner.prefill_batch([job])[0] for job in jobs]
    grouped = runner.prefill_group(jobs)
    assert len(grouped) == len(jobs)
    for a, b in zip(grouped, single):
        assert rel_diff(a, b) <= 2e-6
    assert rel_diff(grouped[0], grouped[3]) <= 2e-6  # the repeat (read again: the images of a pass share its matrix
    # products, so the last bits of an image depend on its place among them)
    assert max_diff(grouped[0], grouped[4]) > 1e-3    # image order matters
    again = runner.prefill_group(jobs)                # the same group again: the same states, bit for bit
    assert all(max_diff(a, b) == 0 for a, b in zip(again, grouped))


def test_image_numbers(pair):
    """What the reader is told which image it is: part of its key, and only in a layout of several images."""
    runner, train = pair
    both = [ChatMessage(role="user", content=[text_part(Q2), image_part(A), image_part(B), image_part(A)])]
    talk = [ChatMessage(role="user", content=[image_part(A), text_part(Q2)]), ChatMessage(role="assistant", content="1"),
            ChatMessage(role="user", content=[image_part(B)]), ChatMessage(role="assistant", content="2"),
            ChatMessage(role="user", content="And the first?")]
    told = lambda r: [key[2] for key in r.keys if isinstance(key, tuple) and key[0] == "image"]
    off = runner.render(both), runner.render(talk, reread=True, reread_followup="all")
    train.recipe.image_numbers = True
    try:
        on = runner.render(both), runner.render(talk, reread=True, reread_followup="all")
        assert told(off[0]) == [Q2] * 3 and told(on[0]) == [f"[Image {i} of 3] {Q2}" for i in (1, 2, 3)]
        # each message's own images are one: only the layout that reads both again has numbers, those of the conversation
        assert told(off[1]) == ["", Q2, "", "And the first?", "And the first?"]
        assert told(on[1]) == ["", Q2, "", "[Image 1 of 2] And the first?", "[Image 2 of 2] And the first?"]
        text = lambda r: [key if isinstance(key, int) else key[0] for key in r.keys]
        assert [text(r) for r in on] == [text(r) for r in off] and [r.positions for r in on] == [r.positions for r in off]
        # the image that is there twice is read once for each place, and not as without numbers
        state_on, seen_on = serving_prefill(runner, on[0])
        first, _, third = seen_on["embeds"]
        assert first.shape == third.shape and max_diff([{"x": first}], [{"x": third}]) > 1e-4
        blind = [ChatMessage(role="user", content=[image_part(A), image_part(B), text_part(Q2)])]
        assert told(runner.render(blind)) == ["[Image 1 of 2]", "[Image 2 of 2]"]
    finally:
        train.recipe.image_numbers = False
    state_off, seen_off = serving_prefill(runner, off[0])
    assert torch.equal(seen_off["embeds"][0], seen_off["embeds"][2]) and max_diff(state_on, state_off) > 1e-4
