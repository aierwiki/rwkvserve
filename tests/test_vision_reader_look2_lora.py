"""Readers with the second look's own LoRA are served with it (2026-12-22), CPU, fp32.

rwkvtune's reader trainer can give the second look's positions an adapter of their own (--look2-lora-rank;
``rwkvtune.vision.reader.modules.Reader.look2_lora``). Serving must run exactly the training computation: the same
positions, the same RWKV state after the image segment, for one image and several, question first and image first, prefilled alone or
in one batch. A reader without it is served as before.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_look2_lora.py
"""
import pytest
import torch

from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner

from rwkvtune.models.auto_model import AutoModel as TuneAutoModel
from rwkvtune.models.rwkv7.model import RWKV7Model as TuneModel
from rwkvtune.vision.reader import VisionReaderRWKV
from rwkvtune.vision.reader.train import official_tokenizer as tune_tokenizer

from test_vision_reader_boundary import CASES, weights   # noqa: F401
from test_vision_reader_multi_image import serving_prefill, training_sample
from test_vision_reader_serving import FakeTower, load_official, make_reader, max_diff, rel_diff


@pytest.fixture(scope="module")
def models(weights, tmp_path_factory):   # noqa: F811
    """{kind: (served model, training model)}: one RWKV and the same reader weights without the adapter ('plain'), with
    it from zero ('init') and moved away from zero, as training does ('moved')."""
    serve_rwkv = load_official(weights, tmp_path_factory.mktemp("look2"), "look2")
    tune_rwkv = TuneModel(TuneAutoModel.config_from_state_dict(weights))
    tune_rwkv.load_state_dict(weights, strict=True)
    tune_rwkv.eval().requires_grad_(False)
    out = {}
    for kind in ("plain", "init", "moved"):
        vr = make_reader(1, prefix=4, lora=8, model=serve_rwkv, tower=FakeTower())
        if kind != "plain":
            with torch.no_grad():
                lora = vr.enable_look2_lora(6)
                if kind == "moved":
                    g = torch.Generator().manual_seed(9)
                    for p in lora.parameters():
                        p.add_(0.1 * torch.randn(p.shape, generator=g))
            vr.requires_grad_(False)
        out[kind] = vr, VisionReaderRWKV(tune_rwkv, vr.tower, tune_tokenizer(), vr.reader, vr.recipe).eval()
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_served_inputs_and_state_are_the_training_ones(models, case):
    content, fmt = CASES[case]
    msgs = [ChatMessage(role="user", content=content)]
    vr, train = models["moved"]
    runner, plain, init = (ReaderRunner(models[k][0]) for k in ("moved", "plain", "init"))
    rendered = runner.render(msgs)
    assert rendered.keys == plain.render(msgs).keys
    n = len(rendered.images)
    state_s, seen = serving_prefill(runner, rendered)
    x_s, mask_s, _, spans_s, second_s = seen["out"]
    sample = training_sample(content, fmt)
    item = {"question": sample["question"], "has_image": True, "n_images": n, "fmt": fmt,
            "target": train.tok.encode(train.recipe.answer_prefix)}
    x_t, ctx_t, *_ = train.assemble([item], seen["embeds"], seen["vecs"], pad=False)
    assert torch.equal(x_t, x_s)
    first, second = runner._split_mask(mask_s)
    assert torch.equal(ctx_t.mask[0, :, 0], first[0])
    assert ctx_t.at[1].tolist() == second[0].nonzero()[:, 0].tolist() and second.any()
    for spans, look in (spans_s, first), (second_s, second):   # what the final pass goes by
        assert [p for start, n_look in spans for p in range(start, start + n_look)] == look[0].nonzero()[:, 0].tolist()

    with torch.no_grad():   # the state rwkvtune's own model reaches from its own reads
        embeds_t, vecs_t = train.read_samples([sample], train.tower(sample["images"]), train=False)
        x_t, ctx_t, *_ = train.assemble([item], embeds_t, vecs_t, pad=False)
        _, st_t = train.rwkv.forward_from_embeddings_with_state(x_t, img=ctx_t)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st_t], state_s) <= 1e-5

    state_plain, seen_plain = serving_prefill(plain, plain.render(msgs))
    assert seen_plain["out"][1].dtype == torch.bool and max_diff(state_s, state_plain) > 1e-3
    assert max_diff(serving_prefill(init, init.render(msgs))[0], state_plain) == 0


def test_batched_prefills_equal_single_ones(models):
    """Different images and layouts prefilled together: each request's state is its own."""
    runner = ReaderRunner(models["moved"][0])
    rendered = [runner.render([ChatMessage(role="user", content=content)]) for content, _ in CASES.values()]
    single = [serving_prefill(runner, r)[0] for r in rendered]
    together = runner.prefill_batch([PrefillJob(r, 0, None, end=len(r.keys)) for r in rendered])
    assert all(rel_diff(a, b) <= 1e-5 for a, b in zip(single, together))
