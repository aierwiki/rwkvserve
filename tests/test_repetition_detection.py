"""A reply that goes round in circles is ended when asked for (2026-12-25): the option repetition_detection, CPU.

- RepetitionDetectionParams.found is its definition, and with min_tokens 0 vLLM's rule; what is refused.
- Both services and both endpoints, streamed or not: finish_reason "repetition", the text up to there; other sequences of the
  request go on; without the option nothing changes; the server's own setting, and a request that switches it off.
- The offline LLM; the setting from the command line and from a YAML file.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_repetition_detection.py
"""
import json
import random
import sys

import pytest
import yaml

from rwkvserve import LLM, RepetitionDetectionParams, SamplingParams

from test_data_parallel import tiny_model_dir
from test_tool_calls import TOK, client, service, writes  # noqa: F401
from test_vision_reader_serving import CHAT, rand  # noqa: F401

COMPLETIONS = "/v1/completions"
LOOP = {"max_pattern_size": 12, "min_count": 3, "min_tokens": 16}


def ends_in_a_repetition(tokens, p):
    """The definition, tried out count by count."""
    for size in range(max(p.min_pattern_size, 1), p.max_pattern_size + 1):
        pattern, count = tokens[-size:], 0
        while len(tokens) >= size * (count + 1) and tokens[len(tokens) - size * (count + 1):len(tokens) - size * count] == pattern:
            count += 1
        if count >= p.min_count and size * count >= p.min_tokens:
            return True
    return False


def test_found_is_the_definition():
    r, seen = random.Random(0), []
    for _ in range(6000):
        low = r.randint(0, 4)
        p = RepetitionDetectionParams(low + r.randint(0, 6) or 1, low, r.randint(2, 5), r.choice([0, 0, 7, 20]))
        pattern = [r.randint(0, 2) for _ in range(r.randint(1, 9))]
        tokens = [r.randint(0, 2) for _ in range(r.randint(0, 6))] + pattern * r.randint(0, 9) + pattern[:r.randint(0, len(pattern))]
        assert p.found(tokens) == ends_in_a_repetition(tokens, p), (p, tokens)
        seen.append((p.found(tokens), p.min_tokens > 0))
    assert all(seen.count(kind) > 200 for kind in [(a, b) for a in (True, False) for b in (True, False)])


def test_a_short_pattern_may_come_a_few_times():
    table = TOK.encode("| a | b | c | d | e | f |\n| --- | --- | --- | --- | --- | --- |\n")
    k = max(k for k in range(len(table)) if RepetitionDetectionParams(12, 0, 3).found(table[:k + 1]))
    assert k > 0 and not any(RepetitionDetectionParams(12, 0, 3, 48).found(table[:k + 1]) for k in range(len(table)))


def test_what_is_refused():
    of = RepetitionDetectionParams.of
    assert of(None) is None and of({}) is None and of({"max_pattern_size": 0}) is None
    assert of(LOOP) == RepetitionDetectionParams(12, 0, 3, 16) == of(of(LOOP))
    for bad in ({"max_pattern_size": 5}, {"max_pattern_size": 5, "min_count": 1}, {"max_pattern_size": -1}, {"min_tokens": 1.5},
                {"max_pattern_size": 5, "min_pattern_size": 6, "min_count": 2}, {"max_pattern_size": True, "min_count": 2},
                {"max_pattern": 5}, "on", 5, True, [5, 2]):
        with pytest.raises(ValueError, match="repetition_detection"):
            of(bad)
    assert SamplingParams.from_dict(SamplingParams(repetition_detection=LOOP).to_dict()).repetition_detection == of(LOOP)
    assert SamplingParams().to_dict()["repetition_detection"] is None


def ask(client, model, path, stream=False, status=200, **fields):  # noqa: F811
    """[(text, finish_reason)] of the choices."""
    body = {"model": model, "temperature": 0, "max_tokens": 90, "stream": stream, **fields,
            **({"messages": [{"role": "user", "content": "Copy it."}]} if path == CHAT else {"prompt": "Copy it."})}
    response = client.post(path, json=body)
    assert response.status_code == status, response.text
    if status != 200:
        return response.json()["message"]
    text = lambda choice, name: choice[name].get("content") or "" if path == CHAT else choice["text"]
    if not stream:
        return [(text(c, "message"), c["finish_reason"]) for c in response.json()["choices"]]
    events = [line[6:] for line in response.text.split("\n") if line]
    assert events.pop() == "[DONE]"
    out = {}
    for choice in (c for e in events for c in json.loads(e)["choices"]):
        said, reason = out.get(choice["index"], ("", None))
        assert reason is None
        out[choice["index"]] = said + text(choice, "delta"), choice["finish_reason"]
    return [out[i] for i in sorted(out)]


@pytest.mark.parametrize("model,path", [("tiny", CHAT), ("reader", CHAT), ("tiny", COMPLETIONS)])
def test_a_reply_that_goes_round_in_circles(client, writes, monkeypatch, model, path):  # noqa: F811
    head, turn = " It says: one two", " three four five"
    loop, fine = head + turn * 60, " It says: " + " ".join(f"line {i}" for i in range(12)) + "."
    end = next(k for k in range(1, 90) if RepetitionDetectionParams(**LOOP).found(TOK.encode(loop)[:k]))
    cut = TOK.decode(TOK.encode(loop)[:end])
    for stream in (False, True):
        writes(model, loop)
        whole, = ask(client, model, path, stream)
        assert whole[1] == "length" and whole[0].strip().startswith(cut.strip()) and len(whole[0]) > len(cut)
        writes(model, loop, fine)
        got = ask(client, model, path, stream, n=2, repetition_detection=LOOP)
        assert [(text.strip(), reason) for text, reason in got] == [(cut.strip(), "repetition"), (fine.strip(), "stop")]
        writes(model, loop)
        assert ask(client, model, path, stream, extra_body={"repetition_detection": LOOP})[0][1] == "repetition"
    # the server's own setting, and a request that has another one or none
    monkeypatch.setattr(service(model).engine, "repetition_detection", RepetitionDetectionParams(**LOOP))
    for fields, reason in (({}, "repetition"), ({"repetition_detection": {"max_pattern_size": 0}}, "length"),
                           ({"repetition_detection": {**LOOP, "min_tokens": 80}}, "repetition"),
                           ({"repetition_detection": {**LOOP, "min_tokens": 200}}, "length")):
        writes(model, loop)
        assert ask(client, model, path, **fields)[0][1] == reason
    for bad in ({"max_pattern_size": 5}, {"size": 5}, "yes"):
        assert "repetition_detection" in ask(client, model, path, status=400, repetition_detection=bad)


def test_the_offline_interface(tmp_path):
    """Greedy replies of a random model that may say three tokens only go round in circles by themselves."""
    llm = LLM(model=str(tiny_model_dir(tmp_path / "model")), device="cpu", dtype="fp32")
    prompts, p = ["User: Hi\n\nAssistant:", "a b c", "1 2 3 4"], RepetitionDetectionParams(8, 0, 4, 12)
    ended, three = 0, dict(temperature=0, max_tokens=60, logit_bias={str(t): 100 for t in (70, 71, 72)})
    whole = llm.generate(prompts, SamplingParams(**three), use_tqdm=False)
    for free, asked in zip(whole, llm.generate(prompts, SamplingParams(**three, repetition_detection=p), use_tqdm=False)):
        free, asked = free.outputs[0], asked.outputs[0]
        end = next((k for k in range(1, len(free.token_ids)) if p.found(free.token_ids[:k])), None)
        ended += end is not None
        assert asked.token_ids == free.token_ids[:end] and asked.finish_reason == ("repetition" if end else free.finish_reason)
    assert ended


def test_the_setting(tmp_path, monkeypatch, capsys):
    import rwkvserve.cli.serve as serve
    from rwkvserve.api.model_manager import ModelConfig, ModelManager
    path, seen = tiny_model_dir(tmp_path / "model"), []

    def fake_create_app(models=None, **kwargs):
        seen.append([m.engine_options.get("repetition_detection") for m in models])
        raise KeyboardInterrupt   # main() stops here: "Server stopped", exit code 0
    monkeypatch.setattr(serve, "create_app", fake_create_app)
    file, other = tmp_path / "models.yaml", {"max_pattern_size": 7, "min_count": 5}
    file.write_text(yaml.safe_dump({"models": [{"name": "a", "path": str(path), "repetition_detection": LOOP},
                                               {"name": "b", "path": str(path)}]}))
    for argv in (["--model-config", str(file)], ["--model-config", str(file), "--repetition-detection", json.dumps(other)],
                 ["--model-path", str(path)], ["--model-path", str(path), "--repetition-detection", json.dumps(LOOP)]):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", *argv])
        assert serve.main() == 0
    assert seen == [[LOOP, None], [other, other], [None], [LOOP]]
    for bad in ("many", "5", '{"max_pattern_size": 5}'):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", "--model-path", str(path), "--repetition-detection", bad])
        with pytest.raises(SystemExit):
            serve.main()
    assert "min_count must be at least 2" in capsys.readouterr().err
    config = ModelConfig.from_dict({"name": "a", "path": str(path), "device": "cpu", "dtype": "fp32", "repetition_detection": LOOP})
    assert ModelManager().load_model(config).chat_service.engine.repetition_detection == RepetitionDetectionParams(**LOOP)
