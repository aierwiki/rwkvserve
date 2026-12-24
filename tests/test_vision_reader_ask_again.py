"""The question said again with images that come after it (rwkvserve.api.reader_chat.ask_again, 2026-12-24), CPU, fp32.

A function's screenshot, or a picture sent after "please send me the image", says nothing of what is asked: the latest text of
the user's before it is put with it, so the prompt is the one of a question-first message. Checked here: which turns get
it and which are left alone, long questions, the results of several functions, the settings (model config, YAML, CLI flag,
request), and that a conversation that goes on starts from the state of the turn before.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_vision_reader_ask_again.py
"""
import sys

import pytest
import yaml

from rwkvserve.api.model_manager import ModelConfig
from rwkvserve.api.protocol import ChatMessage
from rwkvserve.api.reader_chat import ask_again
from rwkvserve.api.tools import prepare_tools
from rwkvserve.inference.vision_reader import ReaderRunner

from test_vision_reader_chat_reread import cached, rendered, usage
from test_vision_reader_serving import CHAT, IMG_A, IMG_B, app_client, chat, image_part, rand, text_part  # noqa: F401

ASK = {"role": "user", "content": "Which theme is active?"}
CALL = {"role": "assistant", "content": None, "tool_calls": [
    {"id": "a", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]}
SHOT = {"role": "tool", "tool_call_id": "a", "content": [image_part(IMG_A)]}
WAIT = {"role": "assistant", "content": "Please send me the image."}
PICTURE = {"role": "user", "content": [image_part(IMG_A)]}


def say(messages):
    return [ChatMessage(**m) for m in messages]


def spoken(messages):
    """[(role, its parts: a text as it is, an image as "<image>")]"""
    return [(m.role, [m.content] if isinstance(m.content, str) or m.content is None else
             [p.text if p.type == "text" else "<image>" for p in m.content]) for m in messages]


def test_an_image_without_a_word_gets_the_question_before_it(rand):
    tok = ReaderRunner(rand).tokenizer
    got = ask_again(say([ASK, WAIT, PICTURE]), tok)
    assert spoken(got) == [("user", [ASK["content"]]), ("assistant", [WAIT["content"]]), ("user", [ASK["content"]]), ("user", ["<image>"])]
    # the prompt is the one of the question and the picture in one message, after the same turns
    one = {"role": "user", "content": [text_part(ASK["content"]), image_part(IMG_A)]}
    runner = ReaderRunner(rand)
    assert runner.render(got).keys == rendered(runner, [ASK, WAIT, one]).keys


def test_the_result_of_a_function_is_followed_by_the_question(rand):
    runner = ReaderRunner(rand)
    messages = prepare_tools(ask_again(say([ASK, CALL, SHOT]), runner.tokenizer), tool_format="tags").messages
    assert spoken(messages)[2:] == [("user", ["<tool_response>\n</tool_response>", "<image>"]), ("user", [ASK["content"]])]
    one = {"role": "user", "content": [text_part("<tool_response>\n</tool_response>\n" + ASK["content"]), image_part(IMG_A)]}
    assert runner.render(messages).keys == rendered(
        runner, [ASK, {"role": "assistant", "content": spoken(messages)[1][1][0]}, one]).keys


def test_turns_that_say_something_are_left_alone(rand):
    tok = ReaderRunner(rand).tokenizer
    own = {"role": "user", "content": [image_part(IMG_A), text_part("And this one?")]}
    for messages in ([PICTURE], [ASK, WAIT, own], [ASK, WAIT, {"role": "user", "content": "Later."}], [ASK, CALL, SHOT, {"role": "user", "content": "Now?"}],
                     [ASK, CALL, dict(SHOT, content="no image")], [{"role": "system", "content": "Be brief."}, PICTURE], [ASK]):
        assert ask_again(say(messages), tok) == say(messages), messages
    assert ask_again(say([ASK, WAIT, PICTURE]), tok, 0) == say([ASK, WAIT, PICTURE])
    assert ask_again(say([ASK, WAIT, {"role": "user", "content": [text_part("  "), image_part(IMG_A)]}]), tok)[2].content[0].text == ASK["content"]


def test_every_such_turn_gets_the_latest_question(rand):
    """Not the last one only: the prompt of the next turn begins with this one's."""
    runner = ReaderRunner(rand)
    talk, prompts = [ASK, WAIT, PICTURE], []
    for more in ([], [{"role": "assistant", "content": "Dark."}, {"role": "user", "content": [image_part(IMG_B)]}],
                 [{"role": "assistant", "content": "Light."}, {"role": "user", "content": "Thanks. How many tabs?"}, WAIT, PICTURE]):
        talk = talk + more
        prompts.append(runner.render(ask_again(say(talk), runner.tokenizer)).keys)
    opened = len(runner.tokenizer.encode("\n\nAssistant: <think></think>")) - 1
    assert all(b[:len(a) - opened] == a[:len(a) - opened] for a, b in zip(prompts, prompts[1:]))
    texts = [parts[0] for role, parts in spoken(ask_again(say(talk), runner.tokenizer)) if role == "user" and parts[0] != "<image>"]
    assert texts == ["Which theme is active?"] * 3 + ["Thanks. How many tabs?"] * 2


def test_a_long_question_keeps_its_beginning_and_its_end(rand):
    tok = ReaderRunner(rand).tokenizer
    long = "First words. " + "and so on " * 400 + "Last words?"
    text = ask_again(say([dict(ASK, content=long), WAIT, PICTURE]), tok, 64)[2].content[0].text
    assert text.startswith("First words.") and text.endswith("Last words?") and " ... " in text and len(tok.encode(text)) <= 68
    assert ask_again(say([dict(ASK, content=long), WAIT, PICTURE]), tok, 10_000)[2].content[0].text == long.strip()


def test_the_service_says_it_again_and_a_request_decides(rand):
    runner = ReaderRunner(rand)
    talk = [ASK, WAIT, PICTURE]
    plain, again = rendered(runner, talk), runner.render(ask_again(say(talk), runner.tokenizer))
    assert again.positions > plain.positions
    with app_client(runner) as client:
        for fields, want in (({}, again), ({"ask_again": True}, again), ({"ask_again": None}, again), ({"ask_again": 0}, plain),
                             ({"ask_again": False}, plain)):
            body = chat(client, talk, max_tokens=4, **fields)
            assert usage(body) == want.positions and cached(want.keys), fields
        for bad in (-1, "yes", 1.5):
            response = client.post(CHAT, json={"model": "reader", "messages": talk, "ask_again": bad})
            assert response.status_code == 400 and "ask_again" in response.json()["message"], bad
        functions = [{"type": "function", "function": {"name": "screenshot"}}]
        shot = usage(chat(client, [ASK, CALL, SHOT], max_tokens=4, tools=functions))
        assert shot > usage(chat(client, [ASK, CALL, SHOT], max_tokens=4, tools=functions, ask_again=0))


def test_the_settings(tmp_path, monkeypatch):
    loaded = yaml.safe_load("[{name: a, path: /a, device: cpu}, {name: b, path: /b, device: cpu, reader_ask_again: 0}]")
    assert [ModelConfig.from_dict(c).reader_ask_again for c in loaded] == [256, 0]
    for bad in (-1, True, "64", 1.5, None):
        with pytest.raises(ValueError, match="reader_ask_again"):
            ModelConfig(name="r", path="p", device="cpu", reader_ask_again=bad)

    import rwkvserve.cli.serve as serve
    seen = []

    def fake_create_app(models=None, **kwargs):
        seen.append(models)
        raise KeyboardInterrupt   # main() stops here: "Server stopped", exit code 0

    monkeypatch.setattr(serve, "create_app", fake_create_app)
    for argv, want in (([], 256), (["--reader-ask-again", "0"], 0), (["--reader-ask-again", "32"], 32)):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", "--model-path", str(tmp_path), *argv])
        assert serve.main() == 0 and [c.reader_ask_again for c in seen.pop()] == [want]
    monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", "--model-path", str(tmp_path), "--reader-ask-again", "-1"])
    with pytest.raises(SystemExit):
        serve.main()
