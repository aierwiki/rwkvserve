"""Serving question-first vision reader models (rwkv7_vision_reader) and the engine/API fixes, on CPU.

A tiny random RWKV-7 in the official .pth layout (loaded through AutoModel's no-config fallback), a fake tower and a
small random reader with prefix vectors, image-position LoRA and state-channel vectors. References come from
rwkvtune's VisionReaderRWKV (prefill / generate), which training uses.

Two models:
- ``rand``: random weights, for exactness against VisionReaderRWKV (states, greedy outputs, multi-turn);
- ``chain``: blocks zeroed so the next token depends only on the current one, wired to emit a fixed text after
  the forced ">" (a character split over byte tokens, a stop-string candidate, then "\\n\\n"), for API behaviour.

Batched image prefill (several requests at once, ``prefill_batch`` / the service's batcher): states equal to one at a
time up to fp32 rounding (relative 1e-6: other batch shapes in the reader passes), the same greedy answers for
concurrent requests as for sequential ones, a failing request failing alone. A GPU test (skipped without CUDA) runs
the batches on their own stream.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_serving.py
"""
import asyncio
import base64
import json
from io import BytesIO

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from rwkvserve.api.api_server import create_app
from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.vision_chat import decode_image
from rwkvserve.inference.vision_reader import ReaderRunner, official_tokenizer
from rwkvserve.models import AutoModel

from rwkvtune.models.configuration import RWKVConfig as TuneConfig
from rwkvtune.models.rwkv7.model import RWKV7Model as TuneModel
from rwkvtune.vision.reader import ReaderRecipe, VisionReaderRWKV, pick_k
from rwkvtune.vision.reader.model import STOP, clean_question
from rwkvtune.vision.reader.modules import Reader

L, C, D_VIS = 4, 128, 32
CHAT = "/v1/chat/completions"
CHAIN_TEXT = "Hello图 wörld STOP tail"


# ---------------------------------------------------------------------------------------------- fixtures
class FakeTower:
    """Grids [h, w, 32] from the pixels: one cell per 16x16 px, content-dependent features."""
    out_dim, merge = D_VIS, 2

    def __init__(self):
        g = torch.Generator().manual_seed(3)
        self.proj = torch.randn(3, D_VIS, generator=g)
        self.pos = torch.randn(64, 64, D_VIS, generator=g) * 0.5

    def grid_size(self, image):
        return max(1, image.height // 16), max(1, image.width // 16)

    def to(self, *args, **kwargs):
        return self

    def __call__(self, images, prepared=None):
        grids = []
        for image in images:
            h, w = self.grid_size(image)
            px = torch.frombuffer(bytearray(image.resize((w, h)).tobytes()), dtype=torch.uint8)
            px = px.view(h, w, 3).float() / 255
            grids.append(torch.tanh(px @ self.proj) + self.pos[:h, :w])
        return grids


def official_state_dict(seed):
    torch.manual_seed(seed)
    src = TuneModel(TuneConfig(n_layer=L, n_embd=C, vocab_size=65536, head_size_a=64, dim_att_lora=32,
                               dim_gate_lora=32, dim_mv_lora=32, dim_ffn=4 * C))
    with torch.no_grad():
        for n, p in src.named_parameters():
            if n.endswith(("ln0.weight", "ln1.weight", "ln2.weight", "ln_out.weight", "ln_x.weight")):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif p.ndim >= 2:
                p.normal_(std=0.3 / p.shape[-1] ** 0.5 if not n.endswith("emb.weight") else 1.0)
            else:
                p.add_(0.1 * torch.randn_like(p))
    sd = {k: v.detach().clone() for k, v in src.state_dict().items()}
    # Larger time-mix weights and slow decay: the recurrent state, not just the current token, decides the next
    # token, so outputs differ between prompts and between images (with the defaults above they did not).
    g = torch.Generator().manual_seed(seed + 100)
    for k in sd:
        if k.endswith(("att.receptance.weight", "att.key.weight", "att.value.weight", "att.output.weight")):
            sd[k] *= 6
        elif k.endswith("att.w0"):
            sd[k] = -5 + 0.5 * torch.randn(sd[k].shape, generator=g)
    return sd


def load_official(sd, tmp_path, name):
    path = tmp_path / f"{name}.pth"
    torch.save(sd, path)
    # no config.json next to it: sizes come from the weight shapes
    return AutoModel.from_pretrained(str(path), device="cpu", dtype="fp32").eval().requires_grad_(False)


def make_reader(seed, prefix=0, lora=0, model=None, tower=None):
    torch.manual_seed(seed)
    reader = Reader(L, C, D_VIS, d=64, n_refine=2, heads=4, state_layers=(1, 3))
    with torch.no_grad():
        for p in reader.parameters():
            p.add_(0.05 * torch.randn_like(p))   # nonzero state heads
    vr = VisionReaderRWKV(model, tower, official_tokenizer(), reader, ReaderRecipe())
    if prefix:
        with torch.no_grad():
            vr.enable_prefix(prefix).add_(0.3 * torch.randn(prefix, C))
    if lora:
        vr.enable_lora(lora)
        with torch.no_grad():
            for n, p in reader.lora.named_parameters():
                if n.startswith("B_") or n in ("w0", "a0"):
                    p.normal_(std=0.05)
    return vr.eval().requires_grad_(False)


@pytest.fixture(scope="module")
def rand(tmp_path_factory):
    tok = official_tokenizer()
    sd = official_state_dict(0)
    with torch.no_grad():   # keep greedy outputs valid UTF-8 so strings compare exactly
        for i in [0] + [i for i, b in tok.idx2token.items() if not _valid(b)]:
            sd["head.weight"][i] = 0
    model = load_official(sd, tmp_path_factory.mktemp("rand"), "rand")
    return make_reader(1, prefix=4, lora=8, model=model, tower=FakeTower())


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """Next token = f(current token); after ">" the model writes CHAIN_TEXT, then "\\n\\n"."""
    tok = official_tokenizer()
    ids = [63] + tok.encode("Hello") + [tok.token2idx[bytes([b])] for b in "图".encode()] \
        + tok.encode(" wörld STOP tail") + [261]
    assert len(set(ids)) == len(ids) and tok.decode(ids[1:-1]) == CHAIN_TEXT
    sd = official_state_dict(2)
    for i in range(L):
        sd[f"blocks.{i}.att.output.weight"].zero_()
        sd[f"blocks.{i}.ffn.value.weight"].zero_()
    model = load_official(sd, tmp_path_factory.mktemp("chain"), "chain")
    with torch.no_grad():
        f = model.ln_out(model.blocks[0].ln0(model.emb.weight[ids[:-1]]))
        model.head.weight.zero_()
        model.head.weight[ids[1:]] = 20 * f / (f * f).sum(-1, keepdim=True)
    return make_reader(4, prefix=2, model=model, tower=FakeTower()), ids


def _valid(b):
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def data_url(w, h, seed):
    g = torch.Generator().manual_seed(seed)
    px = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.uint8)
    buffer = BytesIO()
    Image.frombytes("RGB", (w, h), bytes(px.flatten().tolist())).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


IMG_A, IMG_B = data_url(64, 48, 10), data_url(80, 80, 11)


def image_part(url):
    return {"type": "image_url", "image_url": {"url": url}}


def text_part(text):
    return {"type": "text", "text": text}


def counting(runner):
    """Records the start of every image prefill (batched or not, all go through prefill_batch)."""
    calls = []
    original = runner.prefill_batch

    def prefill_batch(jobs):
        calls.extend(job.start for job in jobs)
        return original(jobs)

    runner.prefill_batch = prefill_batch
    return calls


def app_client(runner, cache_level="prefix", reasoning_parser=None):
    app = create_app(reader_runners={"reader": runner}, reasoning_parser=reasoning_parser,
                     cache_config={"cache_level": cache_level, "max_cache_memory_gb": 0.5,
                                   "cache_first_message": False})
    return TestClient(app)


def chat(client, messages, **kw):
    body = {"model": "reader", "messages": messages, "temperature": 0, "max_tokens": 16} | kw
    response = client.post(CHAT, json=body)
    assert response.status_code == 200, response.text
    return response.json()


def stream(client, messages, **kw):
    body = {"model": "reader", "messages": messages, "temperature": 0, "max_tokens": 32, "stream": True} | kw
    events = []
    with client.stream("POST", CHAT, json=body) as response:
        assert response.status_code == 200
        for line in response.iter_lines():
            if line.startswith("data: "):
                events.append(line[6:])
    assert events[-1] == "[DONE]"
    return [json.loads(e) for e in events[:-1]]


def reference_read(vr, url, question, blind):
    grid = vr.tower([decode_image(url)])
    K = pick_k(grid[0].shape[0] * grid[0].shape[1], train=False, k_small=vr.recipe.k_small,
               k_large=vr.recipe.k_large)
    with torch.no_grad():
        embeds, state = vr.read_images([question], grid, [K], blind=[blind])
    return embeds[0], [v[0] for v in state]


def batched(state):
    return [{k: v.unsqueeze(0) for k, v in layer.items()} for layer in state]


def max_diff(a, b):
    return max((a[i][k].float() - b[i][k].float()).abs().max().item() for i in range(len(a)) for k in a[i])


def greedy(model, ids, n, state=None):
    """Plain RWKV greedy decoding (the base text path), stopping like the reader service."""
    out = []
    with torch.no_grad():
        logits, state = model.forward_with_state(torch.tensor([ids]), state)
        for _ in range(n):
            t = int(logits[0, -1].argmax())
            if t in (0, 261):
                break
            out.append(t)
            logits, state = model.forward_with_state(torch.tensor([[t]]), state)
    return out


# ---------------------------------------------------------------------------------------------- runner
@pytest.mark.parametrize("fmt", ["qiq", "image_first"])
def test_runner_prefill_equals_reader_prefill(rand, fmt):
    vr, runner = rand, ReaderRunner(rand)
    q = "How many  red\n\n\nboxes?"
    content = [text_part(q), image_part(IMG_A)] if fmt == "qiq" else [image_part(IMG_A), text_part(q)]
    rendered = runner.render([ChatMessage(role="user", content=content)])

    # rendering = the training format, piece by piece
    pre, op, post = vr.prompt_parts(q, True, fmt)
    i = rendered.last_image_end - 1
    assert rendered.keys[0] == ("prefix", 4)
    assert rendered.keys[1:i] == pre + op and rendered.keys[i][0] == "image"
    assert rendered.keys[i + 1:] == post + vr.tok.encode(">")
    K, K2 = runner.image_positions((64, 48))
    assert rendered.positions == 4 + len(pre) + len(op) + K + K2 + len(post) + 1

    # runner (image segment) + plain RWKV (text tail) = VisionReaderRWKV.prefill of the whole prompt
    state = runner.prefill(rendered, 0, None)
    tail = rendered.keys[rendered.last_image_end:-1]
    with torch.no_grad():
        _, ours = vr.rwkv.forward_with_state(torch.tensor([tail]), batched(state))
        embeds, vecs = reference_read(vr, IMG_A, clean_question(q), fmt == "image_first")
        assert embeds.shape[0] == K + K2
        _, ref = vr.prefill({"question": q, "has_image": True, "fmt": fmt}, embeds, vecs)
    assert max_diff(ours, ref) <= 1e-5

    # the image matters
    other = runner.prefill(runner.render([ChatMessage(role="user", content=[text_part(q), image_part(IMG_B)])]))
    assert max_diff(other, state) > 1e-3


def test_runner_starts_from_a_cached_state(rand):
    """Prefilling from a mid-conversation state = prefilling the whole span from zero."""
    runner = ReaderRunner(rand)
    msgs = [ChatMessage(role="user", content="Hi"), ChatMessage(role="assistant", content="Hello"),
            ChatMessage(role="user", content=[image_part(IMG_A), text_part("And this?")])]
    rendered = runner.render(msgs)
    cut = rendered.keys.index(("prefix", 4))
    assert all(isinstance(k, int) for k in rendered.keys[:cut])
    with torch.no_grad():
        _, head = rand.rwkv.forward_with_state(torch.tensor([rendered.keys[:cut]]))
    split = runner.prefill(rendered, cut, [{k: v[0] for k, v in layer.items()} for layer in head])
    whole = runner.prefill(rendered, 0, None)
    # fp32 on CPU: the split and the whole prefill run matrix products of different shapes, and BLAS picks kernels by
    # shape (3.8e-5 on a Colab A100 host's CPU, 12-17); a different image moves the state by more than 1e-3.
    assert max_diff(split, whole) <= 1e-4


# ---------------------------------------------------------------------------------------------- engine/API exactness
@pytest.mark.parametrize("fmt", ["qiq", "image_first"])
def test_engine_greedy_matches_reader_generate(rand, fmt):
    q = "What is shown?"
    content = [text_part(q), image_part(IMG_A)] if fmt == "qiq" else [image_part(IMG_A), text_part(q)]
    with torch.no_grad():
        ref = rand.generate([{"question": q, "image": decode_image(IMG_A), "fmt": fmt}], max_new=12)[0]
    with app_client(ReaderRunner(rand)) as client:
        # "reread": false: image_first read once, as generate's fmt (the service re-reads an image-first message by
        # default: test_vision_reader_chat_reread.py)
        body = chat(client, [{"role": "user", "content": content}], max_tokens=12, reread=False)
    assert body["choices"][0]["message"]["content"].strip() == ref
    assert body["choices"][0]["finish_reason"] in ("stop", "length")
    with torch.no_grad():   # not vacuous: the answer depends on the image and on the format
        other = rand.generate([{"question": q, "image": decode_image(IMG_B), "fmt": fmt}], max_new=12)[0]
        swapped = rand.generate([{"question": q, "image": decode_image(IMG_A),
                                  "fmt": "image_first" if fmt == "qiq" else "qiq"}], max_new=12)[0]
    assert len({ref, other, swapped}) == 3


def test_multi_turn_equals_single_prefill_and_reuses_the_image_state(rand):
    vr, runner = rand, ReaderRunner(rand)
    calls = counting(runner)
    q1, q2 = "Describe the image.", "And the colours?"
    turn1 = [{"role": "user", "content": [text_part(q1), image_part(IMG_B)]}]
    # The training layout of a text-only later turn: without the follow-up re-read (on by default since 12-21, it
    # reads the image again with q2: test_vision_reader_chat_reread.py)
    off = {"reread_followup": "off"}
    with app_client(runner) as client:
        a1 = chat(client, turn1, max_tokens=10)["choices"][0]["message"]["content"]
        turn2 = turn1 + [{"role": "assistant", "content": a1}, {"role": "user", "content": q2}]
        body = chat(client, turn2, max_tokens=10, **off)
        a2 = body["choices"][0]["message"]["content"]
        assert calls == [0], "turn 2 must start from the cached turn-1 state, not re-read the image"
        from rwkvserve.api import api_server
        loaded = api_server.model_manager.get_loaded_model("reader")
        keys2 = runner.render([ChatMessage(**m) for m in turn2]).keys
        n, cached, _ = loaded.state_cache.lookup(keys2)
        assert n == len(keys2)

    # one prefill of the whole conversation (training layout: first answer as target, second turn as 'cont')
    embeds, vecs = reference_read(vr, IMG_B, q1, False)
    gt = vr.tok.encode(">")
    item = {"question": q1, "has_image": True, "target": gt + vr.tok.encode(clean_question(a1) + STOP),
            "cont": vr.tok.encode("User: " + q2) + list(vr.ids_asst) + gt}
    with torch.no_grad():
        logits, ref = vr.prefill(item, embeds, vecs)
        ref_answer = vr._decode([logits], [ref], 10, False)[0]
    # relative: fp32 rounding of a different split into passes (states of magnitude ~500 here)
    assert rel_diff(cached, [{k: v[0] for k, v in layer.items()} for layer in ref]) <= 1e-6
    assert a2.strip() == ref_answer
    assert body["usage"]["prompt_tokens"] == runner.render([ChatMessage(**m) for m in turn2]).positions

    # without any cache the history image is read again from scratch: same answer
    runner2 = ReaderRunner(rand)
    calls2 = counting(runner2)
    with app_client(runner2, cache_level="none") as client:
        assert chat(client, turn2, max_tokens=10, **off)["choices"][0]["message"]["content"] == a2
    assert calls2 == [0]


def test_text_only_is_the_base_text_path(rand):
    runner = ReaderRunner(rand)
    calls = counting(runner)
    q = "Name three colours."
    ids = runner.render([ChatMessage(role="user", content=q)]).keys
    assert ids == vr_text_ids(rand, q)
    with app_client(runner) as client:
        body = chat(client, [{"role": "user", "content": q}], max_tokens=12)
        again = chat(client, [{"role": "user", "content": q}], max_tokens=12)   # full prefix-cache hit
        from rwkvserve.api import api_server
        cache = api_server.model_manager.get_loaded_model("reader").state_cache
        n, cached, _ = cache.lookup(ids)
    content = body["choices"][0]["message"]["content"]
    assert calls == []
    assert content == rand.tok.decode(greedy(rand.rwkv, ids, 12))
    assert again["choices"][0]["message"]["content"] == content
    with torch.no_grad():
        ref = rand.generate([{"question": q, "image": None}], max_new=12)[0]
        _, plain = rand.rwkv.forward_with_state(torch.tensor([ids]))
    assert content.strip() == ref
    # the state after the prompt is bit-identical to the plain RWKV's
    assert n == len(ids) and all(torch.equal(cached[i][k], plain[i][k][0]) for i in range(L) for k in plain[i])


def vr_text_ids(vr, q):
    pre, _, post = vr.prompt_parts(q, False)
    return pre + post + vr.tok.encode(">")


# ---------------------------------------------------------------------------------------------- API behaviour
def test_api_text_stop_strings_finish_reason(chain):
    vr, _ = chain
    with app_client(ReaderRunner(vr)) as client:
        msg = [{"role": "user", "content": [text_part("Say it"), image_part(IMG_A)]}]
        body = chat(client, msg, max_tokens=32)
        choice = body["choices"][0]
        assert choice["message"]["content"] == CHAIN_TEXT   # the EOS "\n\n" is not part of the output
        assert choice["finish_reason"] == "stop"
        assert body["usage"]["completion_tokens"] == 11

        choice = chat(client, msg, stop=["STOP"])["choices"][0]
        assert (choice["message"]["content"], choice["finish_reason"]) == ("Hello图 wörld ", "stop")
        choice = chat(client, msg, stop=" wö")["choices"][0]     # spans two tokens
        assert (choice["message"]["content"], choice["finish_reason"]) == ("Hello图", "stop")
        choice = chat(client, msg, max_tokens=6)["choices"][0]
        assert (choice["message"]["content"], choice["finish_reason"]) == ("Hello图 wör", "length")
        choice = chat(client, msg, max_tokens=3)["choices"][0]   # cut inside a character
        assert choice["finish_reason"] == "length" and choice["message"]["content"] == "Hello�"

        body = chat(client, [{"role": "user", "content": "text only"}], n=2, max_tokens=32)
        assert [c["message"]["content"] for c in body["choices"]] == [CHAIN_TEXT, CHAIN_TEXT]


def test_api_streaming_utf8_and_stop(chain):
    vr, _ = chain
    with app_client(ReaderRunner(vr)) as client:
        msg = [{"role": "user", "content": [image_part(IMG_B), text_part("Go")]}]
        chunks = stream(client, msg)
        deltas = [c["choices"][0]["delta"].get("content") or "" for c in chunks]
        assert "".join(deltas) == CHAIN_TEXT
        assert all("�" not in d for d in deltas)
        assert any("图" in d for d in deltas)   # the split character arrives whole, in one delta
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1])

        chunks = stream(client, msg, stop=["STOP"])
        deltas = [c["choices"][0]["delta"].get("content") or "" for c in chunks]
        assert "".join(deltas) == "Hello图 wörld "
        assert not any("S" in d for d in deltas)   # no partial stop string ever streamed
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        chunks = stream(client, msg, max_tokens=2)
        assert chunks[-1]["choices"][0]["finish_reason"] == "length"


def test_api_thinking_mode_and_reasoning_parser(chain):
    from rwkvserve.reasoning import ReasoningParserManager
    vr, _ = chain
    runner = ReaderRunner(vr)
    msgs = [ChatMessage(role="user", content="Think")]
    plain, think = runner.render(msgs).keys, runner.render(msgs, think=True).keys
    marker = vr.tok.encode("\n\nAssistant: <think")
    assert plain[-9:] == list(vr.ids_asst) + [63] and think[-len(marker) - 1:] == marker + [63]
    with app_client(runner, reasoning_parser=ReasoningParserManager.get_parser("deepseek_r1")) as client:
        # This model ends its turn inside the block: the server closes it there, and the model (whose text after any
        # ">" is the same) goes on with its answer (rwkvserve.inference.think_guard).
        on = {"chat_template_kwargs": {"enable_thinking": True}}
        body = chat(client, [{"role": "user", "content": "Think"}], max_tokens=64, n=2, **on)
        for choice in body["choices"]:
            assert choice["message"]["reasoning_content"] == CHAIN_TEXT and choice["finish_reason"] == "stop"
            assert choice["message"]["content"] == CHAIN_TEXT
        chunks = stream(client, [{"role": "user", "content": "Think"}], max_tokens=64, **on)
        for part in ("reasoning_content", "content"):
            assert "".join(c["choices"][0]["delta"].get(part) or "" for c in chunks) == CHAIN_TEXT
        for n, thinking in ((0, None), (1, "Hello")):
            message = chat(client, [{"role": "user", "content": "Think"}], max_tokens=64, thinking_budget=n, **on)["choices"][0]["message"]
            assert (message["reasoning_content"] or None) == thinking and message["content"] == CHAIN_TEXT
        response = client.post(CHAT, json={"model": "reader", "messages": [{"role": "user", "content": "Think"}],
                                           "thinking_budget": -1, **on})
        assert response.status_code == 400 and "thinking_budget" in response.text
        body = chat(client, [{"role": "user", "content": "Direct"}], max_tokens=32)
        assert body["choices"][0]["message"]["content"] == CHAIN_TEXT


def test_api_rejects_bad_requests(chain):
    vr, _ = chain
    with app_client(ReaderRunner(vr)) as client:
        for messages in ([{"role": "assistant", "content": "hi"}],
                         [{"role": "user", "content": [image_part("https://example.org/x.png")]}],
                         [{"role": "user", "content": [image_part("data:image/png;base64,AAAA")]}],
                         [{"role": "user", "content": "a"}, {"role": "system", "content": "late"}]):
            response = client.post(CHAT, json={"model": "reader", "messages": messages})
            assert response.status_code == 400, messages


def test_engine_survives_a_failed_step(chain):
    vr, _ = chain
    with app_client(ReaderRunner(vr)) as client:
        from rwkvserve.api import api_server
        engine = api_server.model_manager.get_loaded_model("reader").chat_service.engine
        core = engine.scheduler_core
        original = core._model_forward_with_state
        state = {"failed": False}

        def flaky(*args):
            if not state["failed"]:
                state["failed"] = True
                raise RuntimeError("injected failure")
            return original(*args)

        core._model_forward_with_state = flaky
        response = client.post(CHAT, json={"model": "reader", "messages": [{"role": "user", "content": "x"}],
                                           "temperature": 0})
        assert response.status_code == 500 and "injected failure" in response.json()["message"]
        assert chat(client, [{"role": "user", "content": "x"}], max_tokens=32)["choices"][0]["message"]["content"] \
            == CHAIN_TEXT
        assert len(core.free_slots) == core.max_batch_size


def test_exported_directory_loads_through_the_model_manager(rand, tmp_path, monkeypatch):
    """config.json model_type rwkv7_vision_reader -> ReaderRunner (official .pth without config, reader weights,
    tower) -> engine + reader chat service; the old rwkv7_vision route is untouched."""
    from safetensors.torch import save_file
    from rwkvtune.vision.reader import export

    sd = {k: v.contiguous() for k, v in rand.reader.state_dict().items()}
    (tmp_path / "text_model").mkdir()
    torch.save(rand.rwkv.state_dict(), tmp_path / "text_model" / "model.pth")
    save_file(sd, str(tmp_path / "reader.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({
        "model_type": "rwkv7_vision_reader", "format_version": export.FORMAT_VERSION,
        "text_model": "text_model/model.pth", "vision_tower": "vision_tower", "reader": "reader.safetensors",
        "recipe": rand.recipe.to_dict(), "reader_config": export.reader_config(sd, L, C, D_VIS),
        "state_layers": list(rand.reader.state_layers)}))
    monkeypatch.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
    app = create_app(model_path=str(tmp_path), model_name="reader", device="cpu", dtype="fp32")
    with TestClient(app) as client:
        from rwkvserve.api import api_server
        from rwkvserve.api.reader_chat import ReaderChatService
        loaded = api_server.model_manager.get_loaded_model("reader")
        assert isinstance(loaded.chat_service, ReaderChatService)
        runner = loaded.chat_service.runner
        assert all(torch.equal(p, q) for p, q in zip(runner.model.parameters(), rand.rwkv.parameters()))
        body = chat(client, [{"role": "user", "content": [text_part("What?"), image_part(IMG_A)]}], max_tokens=4)
        assert body["choices"][0]["finish_reason"] in ("stop", "length")


# ---------------------------------------------------------------------------------------------- units
def test_loading_a_model_leaves_cudnn_autotuning_off(tmp_path, monkeypatch):
    """Regression (12-18): loading a model for serving switched cuDNN autotuning on for the whole process on NVIDIA
    GPUs. Autotuning picks each convolution's algorithm by timing it, so a reader's vision tower (Conv3d patch
    embedding) and reader convolutions gave different features from run to run and greedy answers changed between
    identical runs (A100: 1-91% of a probe's answers). The loader keeps TF32 matmuls and leaves autotuning off; it
    stays available on request. (Simulated NVIDIA GPU: the flags are plain process settings.)"""
    import rwkvserve.models.rwkv7.model as rwkv7_model
    flags = [(torch.backends.cudnn, "benchmark"), (torch.backends.cudnn, "allow_tf32"),
             (torch.backends.cuda.matmul, "allow_tf32")]
    saved = [getattr(obj, name) for obj, name in flags]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    try:
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        path = tmp_path / "m.pth"
        torch.save(official_state_dict(0), path)
        assert AutoModel.from_pretrained(str(path), device="cpu", dtype="fp32") is not None
        assert torch.backends.cudnn.benchmark is False and torch.backends.cuda.matmul.allow_tf32 is True
        rwkv7_model.enable_fast_cuda_math(cudnn_benchmark=True)   # opt-in still works
        assert torch.backends.cudnn.benchmark is True
        monkeypatch.setattr(torch.version, "hip", "6.0")           # ROCm: untouched
        torch.backends.cudnn.benchmark = False
        rwkv7_model.enable_fast_cuda_math(cudnn_benchmark=True)
        assert torch.backends.cudnn.benchmark is False
    finally:
        for (obj, name), value in zip(flags, saved):
            setattr(obj, name, value)


def test_engine_abort_frees_the_slot(chain):
    from rwkvserve.engine.core import RWKVEngine
    vr, ids = chain
    engine = RWKVEngine(vr.rwkv, vr.tok, max_batch_size=2)

    async def run():
        engine.start()
        queue = await engine.add_request("a", ids[:1], {"max_tokens": 1000, "temperature": 0})
        await queue.get()
        engine.abort_request("a")
        await asyncio.sleep(0.01)
        engine.stop_background_loop()
        return queue

    asyncio.run(run())
    assert len(engine.scheduler_core.free_slots) == 2 and not engine.scheduler_core.has_pending_work()


def test_reasoning_streaming_split_points():
    from rwkvserve.reasoning.deepseek_r1 import DeepSeekR1ReasoningParser
    parser = DeepSeekR1ReasoningParser()
    text = "<think>step 1 </b> step 2</think>The answer"
    for cuts in ([3, 9, 20, 27, 30], [7, 26, 28], list(range(1, len(text))), [len(text)]):
        reasoning, content, prev = "", "", ""
        for a, b in zip([0] + cuts, cuts + [len(text)]):
            r, c = parser.extract_reasoning_content_streaming(prev, text[:b], text[a:b], [], [], [])
            reasoning += r or ""
            content += c or ""
            prev = text[:b]
        assert (reasoning, content) == ("step 1 </b> step 2", "The answer"), cuts
    r, c = parser.extract_reasoning_content_streaming("", "plain answer", "plain answer", [], [], [])
    assert (r, c) == (None, "plain answer")
    assert parser.extract_reasoning_content("plain answer") == (None, "plain answer")


def test_sample_batch_logit_bias_and_greedy_bias():
    from rwkvserve.inference.core import TokenSampler
    logits = torch.zeros(2, 8)
    tokens, _ = TokenSampler.sample_batch(logits, temperature=0.7, logit_bias={"5": 100})
    assert tokens.tolist() == [5, 5] and logits.abs().sum() == 0
    token, _ = TokenSampler.sample(torch.zeros(8), temperature=0, logit_bias={"3": 5})
    assert token == 3


# ---------------------------------------------------------------------------------------------- batched image prefill
IMG_C = data_url(40, 96, 12)


def batch_jobs(runner, rand):
    """Varied jobs: both formats, two images in one message, a later-turn image from a mid-conversation state, a
    duplicate (same image and question) and the same image with another question."""
    from rwkvserve.inference.vision_reader import PrefillJob
    user = lambda *parts: ChatMessage(role="user", content=list(parts))
    convs = [
        [user(text_part("How many boxes?"), image_part(IMG_A))],
        [user(image_part(IMG_B), text_part("What is this?"))],
        [user(text_part("Compare them."), image_part(IMG_A), image_part(IMG_C))],
        [user(text_part("How many boxes?"), image_part(IMG_A))],
        [user(text_part("Which colour dominates?"), image_part(IMG_A))],
        [user(text_part("Describe."), image_part(IMG_C))],
    ]
    jobs = [PrefillJob(runner.render(c)) for c in convs]
    msgs = [ChatMessage(role="user", content="Hi"), ChatMessage(role="assistant", content="Hello"),
            user(image_part(IMG_B), text_part("And this?"))]
    rendered = runner.render(msgs)
    cut = rendered.keys.index(("prefix", 4))
    with torch.no_grad():
        _, head = rand.rwkv.forward_with_state(torch.tensor([rendered.keys[:cut]]))
    jobs.append(PrefillJob(rendered, cut, [{k: v[0] for k, v in layer.items()} for layer in head]))
    return jobs


@pytest.mark.parametrize("pass_tokens,group_overhead", [(16384, 2048), (100, 0)])   # one pass / many pieces
def test_prefill_batch_equals_one_at_a_time(rand, pass_tokens, group_overhead):
    runner = ReaderRunner(rand)
    jobs = batch_jobs(runner, rand)
    single = [runner.prefill(job.rendered, job.start, job.state) for job in jobs]
    runner.pass_tokens, runner.group_overhead = pass_tokens, group_overhead
    rows = []   # batch size of every final-pass call
    forward = rand.rwkv.forward_from_embeddings_with_state

    def counted(x, *args, **kwargs):
        rows.append(x.shape[0])
        return forward(x, *args, **kwargs)

    rand.rwkv.forward_from_embeddings_with_state = counted
    try:
        batched = runner.prefill_batch(jobs)
    finally:
        del rand.rwkv.forward_from_embeddings_with_state
    lengths = sorted({runner.job_size(job)[1] for job in jobs})
    if pass_tokens > 1000:   # one call per distinct length, the batch shrinking as the shortest ones finish
        assert rows == sorted(rows, reverse=True) and len(rows) == len(lengths) and rows[0] == len(jobs)
    else:                    # the budget splits the segments further
        assert len(rows) > len(lengths) + 1 and max(rows) * min(lengths) > 100
    # fp32 rounding of other batch shapes in the reader passes (states of magnitude ~500 here)
    for job, a, b in zip(jobs, batched, single):
        assert rel_diff(a, b) <= 2e-6
    assert max_diff(batched_state(batched[0]), batched_state(batched[3])) == 0   # deduplicated read
    assert max_diff(batched_state(batched[0]), batched_state(batched[4])) > 1e-3   # the question matters
    # the images were decoded beforehand (as the service does) or inside the batch: same states
    pre = [type(job)(job.rendered, job.start, job.state, runner.load_images(job.rendered, job.start)) for job in jobs]
    again = runner.prefill_batch(pre)
    assert all(rel_diff(a, b) <= 2e-6 for a, b in zip(again, single))


def batched_state(state):
    return [{k: v.unsqueeze(0) for k, v in layer.items()} for layer in state]


def rel_diff(a, b):
    """Largest difference of two states relative to the largest value of their tensor."""
    return max(((a[i][k].float() - b[i][k].float()).abs().max() / b[i][k].float().abs().max().clamp(min=1e-6)).item()
               for i in range(len(a)) for k in a[i])


def test_groups_cover_every_index_once():
    runner = ReaderRunner.__new__(ReaderRunner)
    runner.pass_tokens, runner.group_overhead = 4000, 500
    lengths = [196 + 30, 1764 + 40, 196 + 31, 900, 1764 + 12, 340, 196 + 30]
    groups = runner._groups(lengths)
    assert sorted(i for g in groups for i in g) == list(range(len(lengths)))
    assert all(len(g) * max(lengths[i] for i in g) <= 4000 or len(g) == 1 for g in groups)
    assert len(groups) > 1    # the long ones are not padded together with the short ones
    runner.group_overhead = 10 ** 9
    assert len(runner._groups([10, 20, 30])) == 1


async def post_all(app, bodies):
    import httpx
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t", timeout=120) as c:
            return await asyncio.gather(*[c.post(CHAT, json=b) for b in bodies])


def concurrent_bodies():
    qs = [("How many boxes?", IMG_A, False), ("What is this?", IMG_B, True), ("Describe.", IMG_C, False),
          ("Which colour dominates?", IMG_A, False), ("Is it dark?", IMG_C, True), ("How many boxes?", IMG_B, False)]
    out = []
    for q, img, first in qs:
        content = [image_part(img), text_part(q)] if first else [text_part(q), image_part(img)]
        out.append({"model": "reader", "messages": [{"role": "user", "content": content}], "temperature": 0,
                    "max_tokens": 10})
    return out


def test_concurrent_requests_are_batched_and_answer_as_one_at_a_time(rand):
    bodies = concurrent_bodies()
    sequential = ReaderRunner(rand, batch_prefill=False)
    with app_client(sequential, cache_level="none") as client:
        want = [chat(client, b["messages"], max_tokens=10)["choices"][0]["message"]["content"] for b in bodies]
    assert len(set(want)) > 2   # not vacuous

    runner = ReaderRunner(rand, batch_prefill=True, linger=0.3)   # the first batch waits for the others
    app = create_app(reader_runners={"reader": runner}, cache_config={"cache_level": "none"})
    responses = asyncio.run(post_all(app, bodies))
    assert [r.status_code for r in responses] == [200] * len(bodies)
    assert [r.json()["choices"][0]["message"]["content"] for r in responses] == want
    stats = runner.batcher.stats
    assert stats["jobs"] == len(bodies) and stats["max_jobs"] > 1 and stats["batches"] < len(bodies)


def test_a_failing_request_does_not_fail_its_batch(rand, monkeypatch):
    bodies = concurrent_bodies()[:3]
    bad = {"model": "reader", "temperature": 0, "max_tokens": 10,
           "messages": [{"role": "user", "content": [text_part("POISON"), image_part(IMG_B)]}]}
    original = rand.read_images

    def read_images(questions, *args, **kwargs):
        if any("POISON" in q for q in questions):
            raise ValueError("unreadable image")
        return original(questions, *args, **kwargs)

    runner = ReaderRunner(rand, batch_prefill=True, linger=0.3)
    calls = counting(runner)
    app = create_app(reader_runners={"reader": runner}, cache_config={"cache_level": "none"})
    want = asyncio.run(post_all(app, bodies))
    monkeypatch.setattr(rand, "read_images", read_images)
    responses = asyncio.run(post_all(app, bodies[:2] + [bad] + bodies[2:]))
    assert [r.status_code for r in responses] == [200, 200, 400, 200]
    assert "unreadable image" in responses[2].json()["message"]
    assert [r.json() ["choices"][0]["message"]["content"] for r in responses[:2] + responses[3:]] \
        == [r.json()["choices"][0]["message"]["content"] for r in want]
    assert len(calls) > 2 * len(bodies) + 1   # the failed batch ran again request by request


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_gpu_batched_prefill_on_its_stream(tmp_path):
    """On a GPU: a batch on the prefill stream, while the default stream is kept busy, gives the states of the same
    batch on the default stream (same kernels and shapes: equal; a kernel launched on the wrong stream would race
    with its inputs). Through the API, concurrent requests are batched and answered."""
    import threading
    from rwkvserve.inference.vision_reader import PrefillJob
    tok = official_tokenizer()
    sd = official_state_dict(0)
    with torch.no_grad():
        for i in [0] + [i for i, b in tok.idx2token.items() if not _valid(b)]:
            sd["head.weight"][i] = 0
    model = load_official(sd, tmp_path, "gpu").to("cuda")
    vr = make_reader(1, prefix=4, lora=8, model=model, tower=FakeTower()).to("cuda")
    runner = ReaderRunner(vr, device="cuda", linger=0.3)
    assert runner.prefill_stream
    bodies = concurrent_bodies()
    jobs = [PrefillJob(r, 0, None, None, runner.prefill_end(r))
            for r in (runner.render([ChatMessage(**b["messages"][0])]) for b in bodies)]
    on_default = runner.prefill_batch(jobs)
    busy, stop = torch.randn(2048, 2048, device="cuda"), threading.Event()

    def noise():   # default-stream work from another thread, as the engine's decode steps
        while not stop.is_set():
            busy.mul_(0.5).add_(busy @ busy * 1e-9)
            # wait for it: an unsynchronized loop queues kernels far faster than the GPU runs them, and the backlog
            # (unbounded on ROCm) then stalls this test and every other process on the GPU for a long time
            torch.cuda.current_stream().synchronize()

    thread = threading.Thread(target=noise)
    thread.start()
    try:
        for _ in range(3):
            on_stream = runner.batcher._prefill(jobs)
            for a, b in zip(on_stream, on_default):
                assert rel_diff(a, b) <= 1e-6
    finally:
        stop.set()
        thread.join()

    app = create_app(reader_runners={"reader": runner}, cache_config={"cache_level": "none"})
    responses = asyncio.run(post_all(app, bodies))
    assert [r.status_code for r in responses] == [200] * len(bodies)
    assert runner.batcher.stats["max_jobs"] > 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_side_stream_prefill_waits_for_its_start_state(tmp_path):
    """A start state made on the engine's (default) stream, as the State Cache hands one over for a later turn (a
    fresh device clone, possibly still being written), must be complete before the prefill stream reads it. Here the
    default stream is held up (a GPU sleep) before it writes the state: the batch on the prefill stream must still
    start from the written values (it read zeros before the fix: the prefill stream did not wait for the default
    stream, which PyTorch's CUDA sanitizer also reports)."""
    from rwkvserve.inference.vision_reader import PrefillJob
    tok = official_tokenizer()
    sd = official_state_dict(0)
    with torch.no_grad():
        for i in [0] + [i for i, b in tok.idx2token.items() if not _valid(b)]:
            sd["head.weight"][i] = 0
    model = load_official(sd, tmp_path, "gpu").to("cuda")
    vr = make_reader(1, prefix=4, lora=8, model=model, tower=FakeTower()).to("cuda")
    runner = ReaderRunner(vr, device="cuda")
    assert runner.prefill_stream
    msgs = [ChatMessage(role="user", content="Hi"), ChatMessage(role="assistant", content="Hello"),
            ChatMessage(role="user", content=[image_part(IMG_A), text_part("And this?")])]
    rendered = runner.render(msgs)
    cut = rendered.keys.index(("prefix", 4))
    with torch.no_grad():
        _, head = vr.rwkv.forward_with_state(torch.tensor([rendered.keys[:cut]], device="cuda"))
    good = [{k: v[0].clone() for k, v in layer.items()} for layer in head]
    want = runner.prefill_batch([PrefillJob(rendered, cut, good)])[0]
    zero = runner.prefill_batch([PrefillJob(rendered, cut, [{k: torch.zeros_like(v) for k, v in layer.items()}
                                                            for layer in good])])[0]
    assert max_diff(zero, want) > 1e-3   # a stale (zero) start state would show
    torch.cuda.synchronize()
    for _ in range(3):
        late = [{k: torch.zeros_like(v) for k, v in layer.items()} for layer in good]
        torch.cuda._sleep(300_000_000)   # the default stream is busy ...
        for dst, src in zip(late, good):  # ... and only then writes the start state
            for k in dst:
                dst[k].copy_(src[k])
        got = runner.prefill_group([PrefillJob(rendered, cut, late)])[0]
        assert max_diff(got, want) <= 1e-5


def test_prefill_through_the_text_tail(rand):
    """The service prefills the text after the last image with the images (all but the forced ">"): same state as
    the image prefill followed by the plain RWKV on that text; the engine then runs one token per request, so
    requests leaving a prefill batch together share one engine forward."""
    from rwkvserve.inference.vision_reader import PrefillJob
    runner = ReaderRunner(rand)
    rendered = runner.render([ChatMessage(role="user", content=[text_part("How many boxes?"), image_part(IMG_A)])])
    end = runner.prefill_end(rendered)
    assert end == len(rendered.keys) - 1 > rendered.last_image_end
    whole = runner.prefill_batch([PrefillJob(rendered, 0, None, end=end)])[0]
    image = runner.prefill(rendered)
    with torch.no_grad():
        _, split = rand.rwkv.forward_with_state(torch.tensor([rendered.keys[rendered.last_image_end:end]]),
                                                batched_state(image))
    assert rel_diff(whole, [{k: v[0] for k, v in layer.items()} for layer in split]) <= 1e-6
    runner.tail_tokens = 3
    assert runner.prefill_end(rendered) == rendered.last_image_end   # long tails stay with the engine
    with pytest.raises(ValueError):
        runner.prefill_batch([PrefillJob(rendered, 0, None, end=rendered.last_image_end - 1)])

    runner = ReaderRunner(rand, batch_prefill=True, linger=0.3)
    app = create_app(reader_runners={"reader": runner}, cache_config={"cache_level": "none"})
    from rwkvserve.api import api_server
    engine = api_server.model_manager.get_loaded_model("reader").chat_service.engine
    forwards = []
    original = engine.scheduler_core._prefill_forward

    def prefill_forward(jobs):
        forwards.append([len(chunk) for _, chunk in jobs])
        return original(jobs)

    engine.scheduler_core._prefill_forward = prefill_forward
    responses = asyncio.run(post_all(app, concurrent_bodies()))
    assert all(r.status_code == 200 for r in responses)
    assert all(lengths == [1] * len(lengths) for lengths in forwards)   # one token per request ...
    assert sum(map(len, forwards)) == len(responses) and max(map(len, forwards)) > 1   # ... sharing forwards
