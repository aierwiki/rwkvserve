"""Readers with learned image boundary vectors are served with them (2026-12-21), CPU, fp32.

rwkvtune's reader trainer can train the inputs at the positions of the image delimiters "\\n<image>" and "</image>"
(--boundary; ``rwkvtune.vision.reader.modules.ImageBoundary``: one vector per delimiter token, 4 + 3, the same for every
image segment, starting as the tokens' own embeddings). Serving must feed exactly the training inputs:

- the rendering has ("open", 4) / ("close", 3) where a reader without them has the delimiters' token ids: the same
  positions, the same text everywhere else, and the image segment the runner prefills ends after the closing vectors
  (the engine only embeds token ids);
- the whole served path (render, prefill_batch) gives the inputs rwkvtune's own ``assemble`` builds, bit for bit, and
  the RWKV state rwkvtune's own model reaches; for one image and several, question first and image first; every
  segment has the same vectors and the delimiters stay text positions (no LoRA, no state-channel vectors);
- vectors moved away from the embeddings change the served state; vectors as enabled (the embeddings) serve the very
  state of the reader without them;
- the engine and the chat API: greedy answers = rwkvtune's generate, a later turn starts from the cached state;
- a directory exported by rwkvtune from a checkpoint with the vectors is loaded and served with them; one exported
  without them is rendered with the delimiter tokens, as before.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_boundary.py
"""
import json

import pytest
import torch
from fastapi.testclient import TestClient

from rwkvserve.api.api_server import create_app
from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.vision_chat import decode_image
from rwkvserve.inference.vision_reader import PrefillJob, ReaderRunner
from rwkvserve.inference.vision_reader import official_tokenizer as serve_tokenizer

from rwkvtune.models.auto_model import AutoModel as TuneAutoModel
from rwkvtune.models.rwkv7.model import RWKV7Model as TuneModel
from rwkvtune.vision.reader import VisionReaderRWKV, export
from rwkvtune.vision.reader.model import STOP, clean_question
from rwkvtune.vision.reader.train import official_tokenizer as tune_tokenizer

from test_vision_reader_multi_image import CASES, serving_prefill, training_sample
from test_vision_reader_serving import (IMG_A, IMG_B, FakeTower, _valid, app_client, batched, chat, counting,
                                        image_part, load_official, make_reader, max_diff, official_state_dict,
                                        reference_read, rel_diff, text_part)

Q = "How many  red\n\n\nboxes?"
CASES = dict(CASES, **{"one image, question first": ([text_part(Q), image_part(IMG_A)], "qiq"),
                       "one image, image first": ([image_part(IMG_B), text_part(Q)], "image_first")})
OPEN, CLOSE = ("open", 4), ("close", 3)


@pytest.fixture(scope="module")
def weights():
    sd = official_state_dict(0)
    with torch.no_grad():   # valid UTF-8 outputs, so strings compare exactly
        for i in [0] + [i for i, b in serve_tokenizer().idx2token.items() if not _valid(b)]:
            sd["head.weight"][i] = 0
    return sd


@pytest.fixture(scope="module")
def models(weights, tmp_path_factory):
    """{kind: (served model on rwkvserve's RWKV, training model on rwkvtune's RWKV and tokenizer)}: the same RWKV and
    reader weights three times: 'plain' without boundary vectors, 'init' with them as enabled (the delimiter tokens'
    embeddings), 'moved' with them moved away, as training does."""
    serve_rwkv = load_official(weights, tmp_path_factory.mktemp("boundary"), "boundary")
    tune_rwkv = TuneModel(TuneAutoModel.config_from_state_dict(weights))
    tune_rwkv.load_state_dict(weights, strict=True)
    tune_rwkv.eval().requires_grad_(False)
    out = {}
    for kind in ("plain", "init", "moved"):
        vr = make_reader(1, prefix=4, lora=8, model=serve_rwkv, tower=FakeTower())
        if kind != "plain":
            with torch.no_grad():
                boundary = vr.enable_boundary()
                if kind == "moved":
                    g = torch.Generator().manual_seed(9)
                    for p in boundary.parameters():
                        p.add_(0.5 * torch.randn(p.shape, generator=g))
            vr.requires_grad_(False)
        out[kind] = vr, VisionReaderRWKV(tune_rwkv, vr.tower, tune_tokenizer(), vr.reader, vr.recipe).eval()
    assert all(torch.equal(a, b) for a, b in zip(out["plain"][0].reader.parameters(),
                                                 out["moved"][0].reader.parameters()))   # boundary comes last
    return out


def as_tokens(vr, keys):
    """The rendering with the delimiters' token ids where the learned vectors stand."""
    out = []
    for k in keys:
        out += vr.ids_open if k == OPEN else vr.ids_close if k == CLOSE else [k]
    return out


def delimiters(vr, idx):
    """First positions of the opening and of the closing delimiters, from the training token ids of one row."""
    def find(ids):
        return [s for s in range(len(idx) - len(ids) + 1) if idx[s:s + len(ids)] == ids]
    return find(vr.ids_open), find(vr.ids_close)


# ---------------------------------------------------------------------------------------------- the served inputs
@pytest.mark.parametrize("case", list(CASES))
def test_served_inputs_and_state_are_the_training_ones(models, case):
    content, fmt = CASES[case]
    msgs = [ChatMessage(role="user", content=content)]
    vr, train = models["moved"]
    boundary = vr.reader.boundary
    runner, plain = ReaderRunner(vr), ReaderRunner(models["plain"][0])
    rendered, old = runner.render(msgs), plain.render(msgs)
    n = len(rendered.images)

    # 1. the rendering: the plain one with a key in place of each delimiter's tokens; the same positions
    assert rendered.keys.count(OPEN) == rendered.keys.count(CLOSE) == n
    assert as_tokens(vr, rendered.keys) == old.keys and rendered.positions == old.positions
    assert not any(k in (OPEN, CLOSE) for k in old.keys)
    assert rendered.keys[rendered.last_image_end - 1] == CLOSE and old.keys[old.last_image_end - 1][0] == "image"
    assert all(isinstance(k, int) for k in rendered.keys[rendered.last_image_end:])   # the engine's part: token ids
    for i in rendered.image_at:
        assert rendered.keys[i - 1] == OPEN and rendered.keys[i][0] == "image" and rendered.keys[i + 1] == CLOSE

    # 2. the inputs of the served prefill = rwkvtune's assemble of the training sample (with the server's reads)
    state_s, seen = serving_prefill(runner, rendered)
    x_s, mask_s, inject_s, spans_s, _ = seen["out"]
    sample = training_sample(content, fmt)
    item = {"question": sample["question"], "has_image": True, "n_images": n, "fmt": fmt,
            "target": train.tok.encode(train.recipe.answer_prefix)}
    x_same, ctx_same, _, lens, idx = train.assemble([item], seen["embeds"], seen["vecs"], pad=False)
    assert torch.equal(x_same, x_s) and x_s.shape[1] == lens[0] == rendered.positions
    assert torch.equal(ctx_same.mask[0, :, 0], mask_s[0])
    assert all(torch.equal(ctx_same.inject[layer], inject_s[layer]) for layer in inject_s)

    # 3. every segment has the same vectors at its delimiters, which stay text positions
    opens, closes = delimiters(train, idx[0].tolist())
    assert len(opens) == len(closes) == n
    for starts, vec in ((opens, boundary.open), (closes, boundary.close)):
        for s in starts:
            assert torch.equal(x_s[0, s:s + vec.shape[0]], vec)
            assert not mask_s[0, s:s + vec.shape[0]].any()
            assert not any(v[0, s:s + vec.shape[0]].any() for v in inject_s.values())
    assert spans_s == [(s, k - e.k2) for (s, k), e in zip(train._img_pos[0], seen["embeds"])]

    # 4. the state rwkvtune's own model reaches from its own reads of the training sample
    with torch.no_grad():
        embeds_t, vecs_t = train.read_samples([sample], train.tower(sample["images"]), train=False)
        x_t, ctx_t, *_ = train.assemble([item], embeds_t, vecs_t, pad=False)
        _, st_t = train.rwkv.forward_from_embeddings_with_state(x_t, img=ctx_t)
    assert rel_diff([{k: v[0] for k, v in layer.items()} for layer in st_t], state_s) <= 1e-5

    # 5. moved vectors are another input; vectors as enabled are the plain delimiters' embeddings, to the bit
    state_old, seen_old = serving_prefill(plain, old)
    assert max_diff(state_s, state_old) > 1e-3
    init = ReaderRunner(models["init"][0])
    state_init, seen_init = serving_prefill(init, init.render(msgs))
    assert torch.equal(seen_init["out"][0], seen_old["out"][0]) and max_diff(state_init, state_old) == 0


@pytest.mark.parametrize("fmt", ["qiq", "image_first"])
def test_runner_prefills_through_the_closing_vectors(models, fmt):
    """The runner's image prefill ends after the closing vectors; the plain RWKV on the text after them gives the
    state of ``VisionReaderRWKV.prefill`` of the whole prompt. A prefill can also start right before the closing
    vectors (a state that already holds the image): no image is read."""
    vr, _ = models["moved"]
    runner = ReaderRunner(vr)
    content = [text_part(Q), image_part(IMG_A)] if fmt == "qiq" else [image_part(IMG_A), text_part(Q)]
    rendered = runner.render([ChatMessage(role="user", content=content)])
    pre, op, post = vr.prompt_parts(Q, True, fmt)
    end = rendered.last_image_end
    assert rendered.keys[:end] == [("prefix", 4)] + pre + [OPEN, rendered.keys[end - 2], CLOSE]
    assert rendered.keys[end:] == post[len(vr.ids_close):] + vr.tok.encode(">") and post[:3] == vr.ids_close
    K, K2 = runner.image_positions((64, 48))
    assert rendered.positions == 4 + len(pre) + len(op) + K + K2 + len(post) + 1
    assert runner.prefill_end(rendered) == len(rendered.keys) - 1
    assert runner.job_size(PrefillJob(rendered)) == (1, 4 + len(pre) + len(op) + K + K2 + len(vr.ids_close))

    state = runner.prefill(rendered, 0, None)
    embeds, vecs = reference_read(vr, IMG_A, clean_question(Q), fmt == "image_first")
    with torch.no_grad():
        _, ours = vr.rwkv.forward_with_state(torch.tensor([rendered.keys[end:-1]]), batched(state))
        _, ref = vr.prefill({"question": Q, "has_image": True, "fmt": fmt}, embeds, vecs)
    assert max_diff(ours, ref) <= 1e-5

    cut = end - 1   # right before the closing vectors
    x, ctx = runner._assemble(rendered.keys[:cut], [embeds], [[v] for v in vecs])
    with torch.no_grad():
        _, head = vr.rwkv.forward_from_embeddings_with_state(x, None, img=ctx, logits_to_keep=1)
    job = PrefillJob(rendered, cut, [{k: v[0] for k, v in layer.items()} for layer in head])
    assert runner.load_images(rendered, cut) == {} and runner.job_size(job) == (0, len(vr.ids_close))
    assert max_diff(runner.prefill_batch([job])[0], state) <= 1e-4   # fp32, another split into passes


# ---------------------------------------------------------------------------------------------- engine and API
@pytest.mark.parametrize("fmt", ["qiq", "image_first"])
def test_engine_greedy_matches_reader_generate(models, fmt):
    vr, _ = models["moved"]
    q = "What is shown?"
    urls = [IMG_A, IMG_B]
    parts = [image_part(u) for u in urls]
    content = [text_part(q)] + parts if fmt == "qiq" else parts + [text_part(q)]
    with torch.no_grad():
        ref = vr.generate([{"question": q, "images": [decode_image(u) for u in urls], "fmt": fmt}], max_new=12)[0]
        one = vr.generate([{"question": q, "image": decode_image(IMG_A), "fmt": fmt}], max_new=12)[0]
    runner = ReaderRunner(vr)
    once = {"reread": False}   # image_first read once, as generate's fmt (the service re-reads it by default)
    with app_client(runner) as client:
        body = chat(client, [{"role": "user", "content": content}], max_tokens=12, **once)
        single = chat(client, [{"role": "user", "content": [content[0], content[1]] if fmt == "qiq"
                                else [content[0], content[2]]}], max_tokens=12, **once)
    assert body["choices"][0]["message"]["content"].strip() == ref
    assert single["choices"][0]["message"]["content"].strip() == one
    assert body["usage"]["prompt_tokens"] == runner.render([ChatMessage(role="user", content=content)]).positions


def test_later_turn_starts_from_the_cached_state(models):
    vr, _ = models["moved"]
    runner = ReaderRunner(vr)
    calls = counting(runner)
    q1, q2 = "Describe the image.", "And the colours?"
    turn1 = [{"role": "user", "content": [text_part(q1), image_part(IMG_B)]}]
    with app_client(runner) as client:
        a1 = chat(client, turn1, max_tokens=10)["choices"][0]["message"]["content"]
        turn2 = turn1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
        # the training layout of a text-only later turn: without the follow-up re-read (on by default since 12-21)
        body = chat(client, turn2, max_tokens=10, reread_followup="off")
        assert calls == [0], "turn 2 must start from the cached turn-1 state, not re-read the image"
        from rwkvserve.api import api_server
        keys2 = runner.render([ChatMessage(**m) for m in turn2]).keys
        n, cached, _ = api_server.model_manager.get_loaded_model("reader").state_cache.lookup(keys2)
        assert n == len(keys2) and OPEN in keys2 and CLOSE in keys2
    embeds, vecs = reference_read(vr, IMG_B, q1, False)
    gt = vr.tok.encode(">")
    item = {"question": q1, "has_image": True, "target": gt + vr.tok.encode(clean_question(a1) + STOP),
            "cont": vr.tok.encode("User: " + q2) + list(vr.ids_asst) + gt}
    with torch.no_grad():
        logits, ref = vr.prefill(item, embeds, vecs)
        ref_answer = vr._decode([logits], [ref], 10, False)[0]
    assert rel_diff(cached, [{k: v[0] for k, v in layer.items()} for layer in ref]) <= 1e-6
    assert body["choices"][0]["message"]["content"].strip() == ref_answer


# ---------------------------------------------------------------------------------------------- exported directories
def tiny_qwen_dir(path):
    """What rwkvtune's export() reads of a Qwen3.5 directory (vision out width 32); the tower itself is patched."""
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    path.mkdir()
    Qwen3_5Config(vision_config={"depth": 1, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4,
                                 "out_hidden_size": 32}).save_pretrained(str(path))
    save_file({"model.visual.w": torch.zeros(2, 2)}, str(path / "model.safetensors"))
    (path / "preprocessor_config.json").write_text("{}")
    return str(path)


def exported(tmp_path, weights, vr, name, vectors=True):
    """rwkvtune's export() of a training checkpoint holding vr's reader (without its boundary vectors: a checkpoint
    of a run without the option)."""
    sd = {k: v.clone() for k, v in vr.reader.state_dict().items() if vectors or not k.startswith("boundary.")}
    recipe = vr.recipe.to_dict()
    if not vectors:
        recipe.pop("boundary")
    torch.save({"reader": sd, "recipe": recipe, "step": 7}, tmp_path / f"{name}.pt")
    if not (tmp_path / "rwkv.pth").exists():
        torch.save(weights, tmp_path / "rwkv.pth")
        tiny_qwen_dir(tmp_path / "qwen")
    out = tmp_path / name
    cfg = export.export(str(tmp_path / f"{name}.pt"), str(tmp_path / "rwkv.pth"), str(tmp_path / "qwen"), str(out),
                        link=True, state_layers=vr.reader.state_layers)
    return str(out), cfg


def test_exported_directory_is_served_with_its_vectors(models, weights, tmp_path, monkeypatch):
    vr, _ = models["moved"]
    monkeypatch.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
    with_dir, cfg = exported(tmp_path, weights, vr, "with")
    assert cfg["reader_config"]["boundary"] == [4, 3] and cfg["recipe"]["boundary"] is True
    without_dir, cfg = exported(tmp_path, weights, vr, "without", vectors=False)
    assert "boundary" not in json.dumps(cfg)   # a directory without them says nothing about them, as before

    content = [text_part(Q), image_part(IMG_A), image_part(IMG_B)]
    msgs = [ChatMessage(role="user", content=content)]
    states = {}
    for path, has in ((with_dir, True), (without_dir, False)):
        runner = ReaderRunner.from_pretrained(path, device="cpu", dtype=torch.float32)
        loaded = runner.vr
        assert loaded.recipe.boundary is has and (loaded.reader.boundary is not None) is has
        assert not any(p.requires_grad for p in loaded.reader.parameters())
        if has:
            assert torch.equal(loaded.reader.boundary.open, vr.reader.boundary.open)
            assert torch.equal(loaded.reader.boundary.close, vr.reader.boundary.close)
        rendered = runner.render(msgs)
        assert (rendered.keys.count(OPEN), rendered.keys.count(CLOSE)) == ((2, 2) if has else (0, 0))
        if not has:   # the delimiters' token ids, the image segment ending at the last image: the old rendering
            i = rendered.last_image_end
            assert rendered.keys[i - 1][0] == "image" and rendered.keys[i:i + 3] == loaded.ids_close
            assert rendered.keys[i - 5:i - 1] == loaded.ids_open
        # the served state = rwkvtune's prefill of the whole prompt on the loaded model
        states[has], _ = serving_prefill(runner, rendered)
        reads = [reference_read(loaded, u, clean_question(Q), False) for u in (IMG_A, IMG_B)]
        with torch.no_grad():
            _, ref = loaded.prefill({"question": Q, "has_image": True, "target": loaded.tok.encode(">")},
                                    [e for e, _ in reads], [[v[li] for _, v in reads] for li in range(2)])
        # relative: the runner reads both images in one batch, the reference one at a time (fp32 rounding)
        assert rel_diff(states[has], [{k: v[0] for k, v in layer.items()} for layer in ref]) <= 1e-5
    assert max_diff(states[True], states[False]) > 1e-3   # the vectors are served, not the delimiter tokens

    # through the model manager and the chat API: the answer of rwkvtune's generate on the loaded model
    app = create_app(model_path=with_dir, model_name="reader", device="cpu", dtype="fp32")
    with TestClient(app) as client:
        from rwkvserve.api import api_server
        loaded = api_server.model_manager.get_loaded_model("reader").chat_service.runner.vr
        assert loaded.reader.boundary is not None
        body = chat(client, [{"role": "user", "content": content}], max_tokens=8)
        with torch.no_grad():
            ref = loaded.generate([{"question": Q, "images": [decode_image(IMG_A), decode_image(IMG_B)]}], max_new=8)[0]
        assert body["choices"][0]["message"]["content"].strip() == ref
