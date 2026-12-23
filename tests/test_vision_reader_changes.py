"""Images of one view compared (a reader with ``changes``, rwkvtune's --image-changes): the server reads what the trainer reads.

- one message: the server's features, embeddings and state are the training side's for the same images, question first, image
  first and read again; without the comparison nothing is compared and the other way round it matters;
- a conversation: an image is compared with the last images of its size before it, in whatever message; a reading again compares
  as the first did; a prefill that goes on from a cached state gives the state of the whole one;
- a group of requests: every state is that of its request alone, readings that differ only in the earlier images included.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_changes.py
"""
import base64
import hashlib
from io import BytesIO

import pytest
import torch
from PIL import Image

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import CHANGES_WITHIN, PrefillJob, ReaderRunner

from test_vision_reader_multi_image import pair, serving_prefill, training_sample   # noqa: F401
from test_vision_reader_serving import data_url, image_part, max_diff, rand, rel_diff, text_part   # noqa: F401


def screenshot(*cells, w=160, h=112, seed=20):
    """A picture of 16 x 16 px cells (one feature each in the fake tower), some of them with another colour."""
    g = torch.Generator().manual_seed(seed)
    px = torch.randint(0, 256, (h // 16, w // 16, 3), generator=g, dtype=torch.uint8)
    for n, (i, j) in enumerate(cells):
        px[i, j] = torch.tensor([(90 * n + 40) % 256, 255 - px[i, j, 1].item(), (px[i, j, 2].item() + 128) % 256])
    px = px.repeat_interleave(16, 0).repeat_interleave(16, 1)
    buffer = BytesIO()
    Image.frombytes("RGB", (w, h), bytes(px.flatten().tolist())).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


S0, S1, S2 = screenshot(), screenshot((2, 3)), screenshot((2, 3), (5, 8))
OTHER, SMALL = screenshot(seed=77), data_url(64, 48, 10)
Q = "What changed?"
sha = lambda url: hashlib.sha256(base64.b64decode(url.split(",")[1])).hexdigest()   # noqa: E731
user = lambda *parts: ChatMessage(role="user", content=[text_part(p) if not p.startswith("data:") else image_part(p) for p in parts])   # noqa: E731
reply = lambda text: ChatMessage(role="assistant", content=text)   # noqa: E731


@pytest.fixture(scope="module")
def compared(pair):   # noqa: F811
    """``pair`` with a comparison that has learned something, for this module only (both sides share the reader)."""
    runner, train = pair
    torch.manual_seed(5)
    c = train.enable_changes().requires_grad_(False)
    c.out.weight.copy_(0.3 * torch.randn_like(c.out.weight))
    yield runner, train
    train.reader.changes, train.recipe.image_changes = None, False


def earlier(rendered):
    return [ref.earlier for ref in rendered.images]


@pytest.mark.parametrize("content, fmt, reread", [((Q, S0, S1), "qiq", False), ((S0, S1, Q), "image_first", False),
                                                  ((S0, S1, Q), "reread", True), ((Q, SMALL, S0, OTHER, S2), "qiq", False)])
def test_one_message_is_read_as_in_training(compared, content, fmt, reread):
    runner, train = compared
    rendered = runner.render([user(*content)], reread=reread)
    state, seen = serving_prefill(runner, rendered)
    parts = user(*content).model_dump()["content"]
    sample = training_sample(parts, fmt)
    with torch.no_grad():
        grids = train.tower(sample["images"])
        embeds, vecs = train.read_samples([sample], grids, train=False)
        item = {"question": sample["question"], "has_image": True, "n_images": len(sample["images"]), "fmt": fmt,
                "target": train.tok.encode(train.recipe.answer_prefix)}
        x, ctx, *_ = train.assemble([item], embeds, vecs, pad=False)
        _, want = train.rwkv.forward_from_embeddings_with_state(x, img=ctx)
    assert len(seen["embeds"]) == len(embeds) == len(sample["images"]) * (2 if reread else 1)
    for a, b in zip(embeds, seen["embeds"]):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in want], state) <= 1e-5

    changes, train.reader.changes = train.reader.changes, None   # the same images without the comparison
    try:
        plain = runner.render([user(*content)], reread=reread)
        assert not any(earlier(plain)) and plain.keys == rendered.keys
        assert max_diff(serving_prefill(runner, plain)[0], state) > 1e-3
    finally:
        train.reader.changes = changes


def test_which_images_are_compared(compared):
    runner, _ = compared
    r = runner.render([user(Q, S0, SMALL, S1), reply("one"), user("Now?", S2), reply("two"), user("And before?")],
                      reread_followup="all")
    one, two = (sha(S0),), (sha(S0), sha(S1))
    assert earlier(r) == [(), (), one, two] + [(), (), one, two]   # read again for the last question: as the first time
    # the same picture once more: it is compared with its first showing; only the last few images of its size count
    many = [S0, S1, S2, OTHER, screenshot((0, 0)), S0]
    r = runner.render([user(Q, *many)])
    assert earlier(r)[-1] == tuple(map(sha, many[-1 - CHANGES_WITHIN:-1]))
    assert [len(e) for e in earlier(r)] == [0, 1, 2, 3, 4, 4]


def test_going_on_from_a_cached_state(compared):
    runner, _ = compared
    talk = [user(Q, S0), reply("one"), user("Now?", S1), reply("two"), user("Now?", S2)]
    whole = runner.render(talk)
    first = runner.render(talk[:1])
    n = first.last_image_end
    assert whole.keys[:n] == first.keys[:n]
    assert set(runner.load_images(whole, n)) == {sha(S0), sha(S1), sha(S2)}   # the earlier ones to compare with
    end = len(whole.keys)
    want = runner.prefill_batch([PrefillJob(whole, 0, None, end=end)])[0]
    state = runner.prefill_batch([PrefillJob(first, 0, None)])[0]
    got = runner.prefill_batch([PrefillJob(whole, n, state, runner.load_images(whole, n), end)])[0]
    assert rel_diff(got, want) <= 1e-5
    pieces, runner.batch_images = runner.batch_images, 1   # image by image
    try:
        assert rel_diff(runner.prefill_batch([PrefillJob(whole, 0, None, end=end)])[0], want) <= 1e-5
    finally:
        runner.batch_images = pieces


def test_a_group_of_requests(compared):
    runner, _ = compared
    jobs = []
    for talk in ([user(Q, S1)], [user(Q, S0, S1)], [user(Q, S2, S1)], [user(Q, S0, S1)]):   # S1 alone, after S0, after S2
        r = runner.render(talk)
        jobs.append(PrefillJob(r, 0, None, runner.load_images(r), len(r.keys)))
    alone = [runner.prefill_batch([job])[0] for job in jobs]
    for a, b in zip(runner.prefill_batch(jobs), alone):
        assert rel_diff(a, b) <= 2e-6
    assert max_diff(alone[1], alone[2]) > 1e-3


def test_a_reader_without_it_compares_nothing(rand):   # noqa: F811
    assert not any(earlier(ReaderRunner(rand).render([user(Q, S0, S1), reply("one"), user(Q, S2)])))
