"""The re-read layouts through the vision reader chat service (rwkvserve.api.reader_chat, 2026-12-21), CPU, fp32.

The service renders a request with ``ReaderRunner.render(messages, think, reread, reread_followup)``. The settings
come from the server (ModelConfig.reader_reread / reader_reread_followup: YAML keys, ``serve --reader-reread`` /
``--reader-reread-followup``; every data-parallel worker: test_data_parallel.py) and a request's "reread" /
"reread_followup" fields override them. Checked here, through the HTTP API on test_vision_reader_serving's ``rand``
reader:
- the defaults: a follow-up question re-reads the conversation's images ("auto": those of the latest message with images
  unless it speaks of others), an image-first message reads its
  images again after its text (same-message re-read on, since 12-21: trained readers gain from it); the prompt the
  service built is the one ``render`` gives with those settings (usage prompt_tokens, and the State Cache key the
  prompt was cached under);
- per-request overrides both ways ("reread": false reads an image-first message once), at the top level and in
  extra_body; null = the server's setting; other values: HTTP 400 (streaming too); invalid server settings: ValueError
  when the config is made;
- settings in the model config reach the service through the loader (an exported reader directory; both off here);
  the CLI flags (--no-reader-reread) and the YAML keys (reader_reread: false) reach the model config (a flag over the
  file);
- the State Cache with both re-reads on (the defaults), question first and image first: every turn's rendering starts
  with what lasts of the previous turn's (all of it, or for a question that re-read earlier images what stands before it),
  the next request of a conversation starts from that state (only the new messages are prefilled) and answers as a cold
  request (no cache: the whole conversation from scratch) does, turn after turn.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_chat_reread.py
"""
import json
import sys

import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from rwkvserve.api.api_server import create_app
from rwkvserve.api.model_manager import ModelConfig
from rwkvserve.api.protocol import ChatMessage
from rwkvserve.inference.vision_reader import ReaderRunner

from test_vision_reader_serving import (C, CHAT, D_VIS, IMG_A, IMG_B, L, FakeTower, app_client, chat,  # noqa: F401
                                        counting, data_url, image_part, rand, stream, text_part)

IMG_C = data_url(96, 64, 13)
QFIRST = [{"role": "user", "content": [text_part("Describe the image."), image_part(IMG_B)]}]
IMAGE_FIRST = [{"role": "user", "content": [image_part(IMG_A), text_part("What is in the picture?")]}]
TWO_IMAGE_TURNS = [{"role": "user", "content": [text_part("What is this?"), image_part(IMG_A)]},
                   {"role": "assistant", "content": "Shapes."},
                   {"role": "user", "content": [text_part("And this one?"), image_part(IMG_C)]},
                   {"role": "assistant", "content": "More shapes."},
                   {"role": "user", "content": "Which of the two has more red?"}]


BOTH = TWO_IMAGE_TURNS[:-1] + [{"role": "user", "content": "Which image has more red?"}]


def follow(messages, answer, question):
    return messages + [{"role": "assistant", "content": answer}, {"role": "user", "content": question}]


def rendered(runner, messages, **kw):
    return runner.render([ChatMessage(**m) for m in messages], **kw)


def served():
    from rwkvserve.api import api_server
    return api_server.model_manager.get_loaded_model("reader")


def cached(keys) -> bool:
    """The State Cache holds a state for exactly this key sequence (what a prompt is cached under)."""
    n, state, _ = served().state_cache.lookup(list(keys))
    return state is not None and n == len(keys)


def kept(keys) -> bool:
    """The State Cache holds the state after exactly these keys for prompts that go on from there."""
    return served().state_cache.index.find_exact(list(keys)) is not None


def usage(body):
    return body["usage"]["prompt_tokens"]


def export_reader(vr, path):
    """A complete reader directory (rwkvtune.vision.reader.export layout) of ``vr``; the tower is FakeTower (patched
    in by the caller)."""
    from safetensors.torch import save_file
    from rwkvtune.vision.reader import export

    sd = {k: v.contiguous() for k, v in vr.reader.state_dict().items()}
    (path / "text_model").mkdir()
    torch.save(vr.rwkv.state_dict(), path / "text_model" / "model.pth")
    save_file(sd, str(path / "reader.safetensors"))
    (path / "config.json").write_text(json.dumps({
        "model_type": "rwkv7_vision_reader", "format_version": export.FORMAT_VERSION,
        "text_model": "text_model/model.pth", "vision_tower": "vision_tower", "reader": "reader.safetensors",
        "recipe": vr.recipe.to_dict(), "reader_config": export.reader_config(sd, L, C, D_VIS),
        "state_layers": list(vr.reader.state_layers)}))
    return path


# ---------------------------------------------------------------------------------------------- defaults
def test_defaults_reread_followups_and_image_first_messages(rand):
    runner = ReaderRunner(rand)
    calls = counting(runner)
    with app_client(runner) as client:
        service = served().chat_service
        assert (service.reread, service.reread_followup) == (True, "auto")

        # an image-first message: read blind, then again after its text, with the text (same-message re-read)
        body = chat(client, IMAGE_FIRST)
        once, twice = rendered(runner, IMAGE_FIRST), rendered(runner, IMAGE_FIRST, reread=True)
        assert [(r.url, r.question, r.blind) for r in twice.images] == [(IMG_A, "", True),
                                                                        (IMG_A, "What is in the picture?", False)]
        assert usage(body) == twice.positions > once.positions
        assert cached(twice.keys) and not cached(once.keys)

        # its follow-up question: the image read once more, with that question
        turn2 = follow(IMAGE_FIRST, body["choices"][0]["message"]["content"], "And the colours?")
        body2 = chat(client, turn2)
        on, off = rendered(runner, turn2, reread=True, reread_followup="last"), rendered(runner, turn2, reread=True)
        assert [(r.url, r.question, r.blind) for r in on.images] == [(IMG_A, "", True),
                                                                     (IMG_A, "What is in the picture?", False),
                                                                     (IMG_A, "And the colours?", False)]
        assert usage(body2) == on.positions > off.positions
        assert cached(on.keys) and not cached(off.keys)

        # "Which of the two has more red?": the question does not say that it is about images, or which: the latest and
        # the one before it are read
        body3 = chat(client, TWO_IMAGE_TURNS)
        last, both = rendered(runner, TWO_IMAGE_TURNS, reread_followup="last"), \
            rendered(runner, TWO_IMAGE_TURNS, reread_followup=2)
        assert usage(body3) == both.positions > last.positions and cached(both.keys) and not cached(last.keys)
        assert kept(on.keys[:on.lasting]) and kept(both.keys[:both.lasting]) and not cached(on.keys[:on.lasting])
    # the follow-up started from the cached state of turn 1 (its new messages only); a prompt that re-reads earlier images is
    # prefilled in two parts: what the next prompt starts with, and the question with the images
    assert calls == [0, len(twice.keys), on.lasting, 0, both.lasting]


# ---------------------------------------------------------------------------------------------- request fields
def test_request_fields_override_the_default_settings(rand):
    runner = ReaderRunner(rand)
    turn2 = follow(QFIRST, "Two boxes.", "And the colours?")
    image_first2 = follow(IMAGE_FIRST, "A drawing.", "What colour is it?")
    cases = [   # (request fields, conversation, render's (reread, reread_followup) the service must use)
        ({"reread_followup": "off"}, turn2, (True, "off")),
        ({"reread_followup": False}, turn2, (True, "off")),
        ({"reread_followup": "last"}, turn2, (True, "last")),
        ({"reread_followup": True}, turn2, (True, "last")),      # "auto": the only image
        ({"reread_followup": True}, BOTH, (True, "all")),
        ({}, TWO_IMAGE_TURNS, (True, 2)),
        ({}, BOTH, (True, "all")),
        ({"reread_followup": "last"}, BOTH, (True, "last")),
        ({"reread_followup": None}, turn2, (True, "last")),     # null: the server's setting
        ({"reread_followup": "all"}, TWO_IMAGE_TURNS, (True, "all")),
        ({"reread_followup": 2}, TWO_IMAGE_TURNS, (True, 2)),
        ({"reread_followup": "off"}, TWO_IMAGE_TURNS, (True, "off")),
        ({"reread": False}, IMAGE_FIRST, (False, "last")),       # the image-first message read once
        ({"reread": True}, IMAGE_FIRST, (True, "last")),
        ({"reread": None}, IMAGE_FIRST, (True, "last")),         # null: the server's setting
        ({"reread": False}, image_first2, (False, "last")),
        ({"reread": False, "reread_followup": "off"}, image_first2, (False, "off")),
        ({"reread": True, "reread_followup": "off"}, image_first2, (True, "off")),
        # extra_body (a client that sends it as a field), and the top level over it
        ({"extra_body": {"reread": False, "reread_followup": "off"}}, image_first2, (False, "off")),
        ({"extra_body": {"reread": False}, "reread": True}, image_first2, (True, "last")),
        ({"extra_body": {"reread_followup": "off"}, "reread_followup": "all"}, TWO_IMAGE_TURNS, (True, "all")),
    ]
    with app_client(runner) as client:
        for fields, messages, (reread, followup) in cases:
            want = rendered(runner, messages, reread=reread, reread_followup=followup)
            assert usage(chat(client, messages, **fields)) == want.positions, fields
            assert cached(want.keys), fields
        # streaming takes them too (a conversation no request above had)
        image_first3 = follow(IMAGE_FIRST, "A drawing.", "Is it large?")
        chunks = stream(client, image_first3, reread=False, max_tokens=4)
        assert chunks[-1]["choices"][0]["finish_reason"] in ("stop", "length")
        assert cached(rendered(runner, image_first3, reread_followup="last").keys)
        assert not cached(rendered(runner, image_first3, reread=True, reread_followup="last").keys)
    # not vacuous: the layouts differ in length per conversation
    for messages in (turn2, TWO_IMAGE_TURNS, IMAGE_FIRST, image_first2):
        layouts = {rendered(runner, messages, reread=r, reread_followup=f).positions
                   for r in (False, True) for f in ("off", "last", "all")}
        assert len(layouts) >= 2


def test_invalid_values_are_rejected(rand):
    turn2 = follow(QFIRST, "Two boxes.", "And the colours?")
    bad = [{"reread_followup": "both"}, {"reread_followup": "Last"}, {"reread_followup": 0},
           {"reread_followup": ["last"]}, {"reread": "yes"}, {"reread": 1}, {"reread": "true"},
           {"extra_body": {"reread_followup": "none"}}]
    with app_client(ReaderRunner(rand)) as client:
        for fields in bad:
            for messages in (turn2, [{"role": "user", "content": "text only"}]):
                for streaming in (False, True):
                    response = client.post(CHAT, json={"model": "reader", "messages": messages, "max_tokens": 4,
                                                       "stream": streaming} | fields)
                    assert response.status_code == 400, (fields, streaming)
                    assert "reread" in response.json()["message"]
        assert chat(client, turn2, max_tokens=4)["choices"][0]["finish_reason"] in ("stop", "length")   # still serving

    for kw in ({"reader_reread_followup": "both"}, {"reader_reread_followup": None}, {"reader_reread": "yes"},
               {"reader_reread": 1}):
        with pytest.raises(ValueError, match="reader_reread"):
            ModelConfig(name="r", path="p", device="cpu", **kw)
    with pytest.raises(ValueError, match="reread_followup"):
        from rwkvserve.api.reader_chat import ReaderChatService
        ReaderChatService(None, None, reread_followup="Last", model=None, tokenizer=None, model_name="r")


def test_setting_names(rand):
    """The follow-up re-read as a setting: "off" / "last" / "auto" / "all" or a number of images, as text too (booleans: True =
    "auto"), which render takes as they are ("off" = False: the rendering without the option)."""
    from rwkvserve.inference.vision_reader import followup_setting
    assert [followup_setting(v) for v in ("off", "last", "auto", "all", True, False, 1, 8, "8")] == \
        ["off", "last", "auto", "all", "auto", "off", 1, 8, 8]
    for bad in (None, "Last", "none", 0, -1, 1.0, "0", "-1", "1.5", ["last"]):
        with pytest.raises(ValueError, match="reread_followup"):
            followup_setting(bad)
    runner = ReaderRunner(rand)
    for messages in (follow(QFIRST, "x", "Why?"), TWO_IMAGE_TURNS):
        assert rendered(runner, messages, reread_followup="off") == rendered(runner, messages) \
            != rendered(runner, messages, reread_followup="last")


# ---------------------------------------------------------------------------------------------- server settings
def test_model_config_settings_reach_the_service_and_requests_override_them(rand, tmp_path, monkeypatch):
    """The loader (an exported reader directory, as ``rwkvserve --model-config``) gives the service the config's
    settings: here both re-reads off (the defaults are on); a request's fields override them back."""
    monkeypatch.setattr("rwkvtune.vision.reader.tower.Tower", lambda *a, **k: FakeTower())
    config = ModelConfig(name="reader", path=str(export_reader(rand, tmp_path)), device="cpu", dtype="fp32",
                         max_batch_size=8, reader_reread=False, reader_reread_followup="off")
    app = create_app(models=[config], cache_config={"cache_level": "prefix", "max_cache_memory_gb": 0.5,
                                                    "cache_first_message": False})
    conv = follow(IMAGE_FIRST, "A drawing.", "What colour is it?")
    with TestClient(app) as client:
        service = served().chat_service
        assert (service.reread, service.reread_followup) == (False, "off")
        runner = service.runner
        cases = [({}, {}),
                 ({"reread": True}, {"reread": True}),
                 ({"reread_followup": "last"}, {"reread_followup": "last"}),
                 ({"reread": True, "reread_followup": True}, {"reread": True, "reread_followup": "auto"})]
        got = []
        for fields, kw in cases:
            want = rendered(runner, conv, **kw)
            got.append(usage(chat(client, conv, **fields)))
            assert got[-1] == want.positions and cached(want.keys), fields
    assert len(set(got)) == len(cases)


def test_yaml_keys_and_cli_flags_reach_the_model_config(tmp_path, monkeypatch):
    configs = ModelConfig.from_dict
    loaded = yaml.safe_load("""
models:
  - {name: a, path: /a, device: cpu, reader_reread: false, reader_reread_followup: off}
  - {name: b, path: /b, device: cpu, reader_reread_followup: all}
  - {name: c, path: /c, device: cpu, reader_reread_followup: 8}
  - {name: e, path: /e, device: cpu, reader_reread: yes}
""")["models"]
    assert [(c.reader_reread, c.reader_reread_followup) for c in map(configs, loaded)] == \
        [(False, "off"), (True, "all"), (True, 8), (True, "auto")]   # YAML reads a bare off as false: "off"
    with pytest.raises(ValueError, match="reader_reread_followup"):
        configs({"name": "d", "path": "/d", "device": "cpu", "reader_reread_followup": "Last"})

    import rwkvserve.cli.serve as serve
    seen = []

    def fake_create_app(models=None, **kwargs):
        seen.append(models)
        raise KeyboardInterrupt   # main() stops here: "Server stopped", exit code 0

    monkeypatch.setattr(serve, "create_app", fake_create_app)
    model_file = tmp_path / "models.yaml"
    model_file.write_text(yaml.safe_dump({"models": [{"name": "r", "path": str(tmp_path), "reader_reread": False,
                                                      "reader_reread_followup": "off"}]}))

    def settings(*argv):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", *argv])
        assert serve.main() == 0
        return [(c.reader_reread, c.reader_reread_followup) for c in seen.pop()]

    path = ["--model-path", str(tmp_path)]
    assert settings(*path) == [(True, "auto")]   # the defaults: both on
    assert settings(*path, "--no-reader-reread", "--reader-reread-followup", "all") == [(False, "all")]
    assert settings(*path, "--reader-reread", "--reader-reread-followup", "off") == [(True, "off")]
    assert settings(*path, "--reader-reread-followup", "8") == [(True, 8)]
    assert settings("--model", f"r:{tmp_path}", "--no-reader-reread") == [(False, "auto")]
    assert settings("--model", f"r:{tmp_path}", "--reader-reread") == [(True, "auto")]
    assert settings("--model-config", str(model_file)) == [(False, "off")]
    assert settings("--model-config", str(model_file), "--reader-reread", "--reader-reread-followup", "last") \
        == [(True, "last")]
    monkeypatch.setattr(sys, "argv", ["rwkvserve", *path, "--reader-reread-followup", "both"])
    with pytest.raises(SystemExit):
        serve.main()


# ---------------------------------------------------------------------------------------------- State Cache
@pytest.mark.parametrize("first", ["question first", "image first"])
def test_followup_turns_continue_from_the_cache_and_answer_as_cold(rand, first):
    """Both re-reads on (the defaults), four turns: each request starts from the state the previous one left for it (turn 1:
    its whole prompt; a follow-up question: what stands before it) and prefills only the messages since, the image read
    once more with the new question; its answer is the one of a cold request (no State Cache: the whole conversation
    prefilled from scratch). An image-first first message is read twice in turn 1 (blind, then with its text), and
    every later rendering still starts with it. Not vacuous: without the follow-up re-read the follow-up answers
    differ; without the same-message re-read the image-first turn 1 is another prompt."""
    runner = ReaderRunner(rand)
    calls = counting(runner)
    questions = ["And the colours?", "How many boxes are there?", "Which one is the largest?"]
    conv, url = (QFIRST, IMG_B) if first == "question first" else (IMAGE_FIRST, IMG_A)
    convs, answers, renders = [], [], []
    with app_client(runner) as client:
        for q in [None] + questions:
            if q is not None:
                conv = follow(conv, answers[-1], q)
            body = chat(client, conv, max_tokens=10)
            convs.append(conv)
            answers.append(body["choices"][0]["message"]["content"])
            renders.append(rendered(runner, conv, reread=True, reread_followup="last"))
            assert usage(body) == renders[-1].positions and cached(renders[-1].keys)
            assert kept(renders[-1].keys[:renders[-1].lasting]) == (q is not None)
        offs = [chat(client, c, max_tokens=10, reread_followup="off")["choices"][0]["message"]["content"]
                for c in convs[1:]]
    turn1 = [(r.url, r.question, r.blind) for r in renders[0].images]
    if first == "question first":
        assert turn1 == [(url, "Describe the image.", False)]
        assert renders[0] == rendered(runner, convs[0])   # the same-message re-read leaves it as it was
    else:
        assert turn1 == [(url, "", True), (url, "What is in the picture?", False)]
        assert renders[0].positions > rendered(runner, convs[0]).positions
    own, starts = len(renders[0].images), [0]
    for a, b, q in zip(renders, renders[1:], questions):   # each turn's rendering starts with what lasts of the one before
        n = a.lasting or len(a.keys)
        assert b.keys[:n] == a.keys[:n] and n < b.lasting < len(b.keys)
        assert b.images[:own] == renders[0].images and [(r.url, r.question) for r in b.images[own:]] == [(url, q)]
        starts += [n, b.lasting]   # the messages since, then the question with the image read with it
    # each later request started from the state the previous one left ("off" requests: no image to prefill)
    assert calls == starts
    assert offs != answers[1:]

    cold_runner = ReaderRunner(rand)
    cold_calls = counting(cold_runner)
    with app_client(cold_runner, cache_level="none") as client:   # no cache: nothing to keep, every prompt in one part
        cold = [chat(client, c, max_tokens=10)["choices"][0]["message"]["content"] for c in convs]
    assert cold == answers and cold_calls == [0] * len(convs)
    assert all(a.strip() for a in answers)
