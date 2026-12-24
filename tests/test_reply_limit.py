"""The length of a reply, and text that comes in parts (2026-12-24), CPU.

- max_completion_tokens is max_tokens under its newer name, for both chat services; it holds when both are given.
- default_max_tokens (ModelConfig, YAML, command line) is for the requests that name no limit; without it nothing changes.
- A text model takes messages whose content is a list of text parts, as many clients send it; a picture is still HTTP 400.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_reply_limit.py
"""
import sys

import pytest
import yaml

from rwkvserve.api import api_server
from rwkvserve.api.model_manager import ModelConfig

from test_data_parallel import tiny_model_dir
from test_tool_calls import TOK, client, service, writes  # noqa: F401
from test_vision_reader_serving import CHAT, IMG_A, image_part, rand, text_part  # noqa: F401

ASK = [{"role": "user", "content": "Count."}]
LONG = " one two three four" * 100      # more tokens than any default


def asked(client, seen, model, messages=ASK, path=CHAT, **fields):  # noqa: F811
    """The limit the engine got, and the choice of the response."""
    body = {"model": model, **({"messages": messages} if path == CHAT else {"prompt": "Count."}), "temperature": 0, **fields}
    response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    return seen[-1][1]["max_tokens"], response.json()


@pytest.mark.parametrize("model", ["tiny", "reader"])
def test_the_newer_name_of_the_limit(client, writes, model):  # noqa: F811
    for fields, limit in (({"max_completion_tokens": 7}, 7), ({"max_completion_tokens": 7, "max_tokens": 5}, 7),
                          ({"max_completion_tokens": None, "max_tokens": 5}, 5), ({"max_tokens": 5}, 5), ({}, 100)):
        seen = writes(model, LONG)
        got, body = asked(client, seen, model, **fields)
        assert got == limit and body["usage"]["completion_tokens"] == limit
        assert body["choices"][0]["finish_reason"] == "length"
    for bad in (0, -1):
        response = client.post(CHAT, json={"model": model, "messages": ASK, "max_completion_tokens": bad})
        assert response.status_code == 400 and "at least 1" in response.json()["message"]


@pytest.mark.parametrize("model", ["tiny", "reader"])
def test_the_servers_own_limit(client, writes, model, monkeypatch):  # noqa: F811
    config = api_server.model_manager.get_loaded_model(model).config
    for default, limits in ((None, (100, 1024, 9, 9)), (250, (250, 250, 9, 9)), (30, (30, 30, 9, 9))):
        monkeypatch.setattr(config, "default_max_tokens", default)
        for fields, limit in zip(({}, {"max_tokens": None}, {"max_tokens": 9}, {"max_completion_tokens": 9}), limits, strict=True):
            seen = writes(model, LONG)
            assert asked(client, seen, model, **fields)[0] == limit
    seen = writes(model, LONG, LONG)
    for default, limits in ((None, (100, 16, 9)), (40, (40, 40, 9))):
        monkeypatch.setattr(config, "default_max_tokens", default)
        for fields, limit in zip(({}, {"max_tokens": None}, {"max_tokens": 9}), limits, strict=True):
            seen = writes(model, LONG)
            assert asked(client, seen, model, path="/v1/completions", **fields)[0] == limit


def test_text_in_parts_for_a_text_model(client, writes):  # noqa: F811
    """The prompt is the one of the joined text, for every role; the reader and a picture are as they were."""
    whole = [{"role": "system", "content": "Be brief.\nAnswer in English."}, {"role": "user", "content": "Hi"},
             {"role": "assistant", "content": "Hello.\nYes?"}, {"role": "user", "content": "File a.py:\nx = 1\nWhat is x?"}]
    parts = [dict(m, content=[text_part(t) for t in m["content"].split("\n")]) for m in whole]
    seen = writes("tiny", " 1.", " 1.", " 1.")
    prompts = [(asked(client, seen, "tiny", m), seen[-1][0])[1] for m in (whole, parts)]
    assert prompts[0] == prompts[1] == TOK.encode(
        "System: Be brief.\nAnswer in English.\n\nUser: Hi\n\nAssistant: Hello.\nYes?\n\nUser: File a.py:\nx = 1\nWhat is x?\n\nAssistant:")
    assert client.post(CHAT, json={"model": "tiny", "messages": parts, "stream": True}).text.rstrip().endswith("[DONE]")
    response = client.post(CHAT, json={"model": "tiny", "messages": [
        {"role": "user", "content": [text_part("What is it?"), image_part(IMG_A)]}]})
    assert response.status_code == 400 and "vision model" in response.json()["message"]


def test_the_setting(tmp_path, monkeypatch, capsys):
    import rwkvserve.cli.serve as serve
    path, seen = tiny_model_dir(tmp_path / "model"), []

    def fake_create_app(models=None, **kwargs):
        seen.append([m.default_max_tokens for m in models])
        raise KeyboardInterrupt   # main() stops here: "Server stopped", exit code 0
    monkeypatch.setattr(serve, "create_app", fake_create_app)
    file = tmp_path / "models.yaml"
    file.write_text(yaml.safe_dump({"models": [{"name": "a", "path": str(path), "default_max_tokens": 2048},
                                               {"name": "b", "path": str(path)}]}))
    for argv in (["--model-config", str(file)], ["--model-config", str(file), "--default-max-tokens", "512"],
                 ["--model-path", str(path)], ["--model-path", str(path), "--default-max-tokens", "512"]):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", *argv])
        assert serve.main() == 0
    assert seen == [[2048, None], [512, 512], [None], [512]]
    monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", "--model-path", str(path), "--default-max-tokens", "0"])
    with pytest.raises(SystemExit):
        serve.main()
    assert "at least 1" in capsys.readouterr().err
    for bad in (0, -5, 1.5, "many", True):
        with pytest.raises(ValueError, match="default_max_tokens"):
            ModelConfig(name="m", path="p", default_max_tokens=bad)
