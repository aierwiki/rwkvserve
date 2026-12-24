"""Function calls (rwkvserve.api.tools, 2026-12-24), CPU.

- The prompt: OpenAI-style messages, tools and tool_choice give the official RWKV-7 G1 examples character by character;
  tool lines, the client's system message, several calls and results, images in a result, no empty line anywhere; what
  is rejected.
- The reply: its calls and its text, the same whatever pieces it comes in; text is passed on at once, nothing is lost.
- Both chat services over HTTP. The model's logits come from a script; masks, guards, stop strings, streaming are the
  engine's own: forced and free calls, tokens and single bytes, n > 1, stop, max_tokens, reasoning, a call forced after
  the thinking, a picture in a result, HTTP 400.
- A request without tools: the engine gets what it always got, the JSON is what it always was, none of this code runs.
- The setting: ModelConfig, YAML, command line, data-parallel workers, a request's field.

Run: PYTHONPATH=<rwkvserve>:<rwkvtune> python -m pytest tests/test_tool_calls.py
"""
import json
import random
import re
import sys

import pytest
import yaml
from fastapi.testclient import TestClient

from rwkvserve.api import api_server, async_serving_chat
from rwkvserve.api.api_server import RequestLogger, create_app
from rwkvserve.api.dp_serving_chat import _response
from rwkvserve.api.model_manager import ModelConfig, ModelManager
from rwkvserve.api.protocol import ChatCompletionResponse, ChatMessage
from rwkvserve.api.reader_chat import ask_again
from rwkvserve.api.tools import CALL_IF_NEEDED, TOOL_FORMATS, ToolCallParser, prepare_tools
from rwkvserve.engine.core import RWKVEngine
from rwkvserve.engine.data_parallel import DataParallelEngine
from rwkvserve.inference.vision_reader import ReaderRunner, official_tokenizer
from rwkvserve.reasoning import ReasoningParserManager

from test_data_parallel import tiny_model_dir
from test_vision_reader_serving import CHAT, IMG_A, IMG_B, image_part, rand, text_part  # noqa: F401

TOK = official_tokenizer()
CACHE = {"cache_level": "prefix", "max_cache_memory_gb": 0.5, "cache_first_message": False}

# The second "Function call" example of RWKV-v7/RWKV7-G1x-templates.txt; FIRST: the prompt of its first turn
OFFICIAL = "System: Tools:\n[\n{\"name\":\"find_free_slots\",\"description\":\"Find free calendar slots\",\"arguments\":{\"date\":{\"type\":\"string\"},\"duration_minutes\":{\"type\":\"integer\"},\"time_window\":{\"type\":\"string\"}}},\n{\"name\":\"create_calendar_event\",\"description\":\"Create a calendar event\",\"arguments\":{\"title\":{\"type\":\"string\"},\"start_time\":{\"type\":\"string\"},\"end_time\":{\"type\":\"string\"},\"attendees\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}}\n]\nReturn only a JSON function call.\n\nUser: Schedule a 30-minute sync with Bob on 2026-05-08 afternoon.\n\nAssistant: ```json\n{\"name\":\"find_free_slots\",\"arguments\":{\"date\":\"2026-05-08\",\"duration_minutes\":30,\"time_window\":\"afternoon\"}}\n```\n\nUser: Function output:\n{\"free_slots\":[{\"start\":\"2026-05-08T15:00:00+09:00\",\"end\":\"2026-05-08T15:30:00+09:00\"}],\"bob_email\":\"bob@example.com\"}\n\nAssistant: ```json"  # noqa: E501
OPEN = '```json\n{"name":"'
FIRST = OFFICIAL[:OFFICIAL.index(OPEN) + len(OPEN)]
SECOND = OFFICIAL[:-len("```json")] + OPEN      # the whole example ends with the beginning of the next call


def tool(name, description=None, required=None, **properties):
    """An OpenAI tool definition; required: all of the properties unless given."""
    function = {"name": name, "parameters": {"type": "object", "properties": properties,
                                             "required": list(properties) if required is None else required}}
    if description is not None:
        function["description"] = description
    return {"type": "function", "function": function}


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def named(name):
    return {"type": "function", "function": {"name": name}}


STRING, INTEGER = {"type": "string"}, {"type": "integer"}
SLOTS = tool("find_free_slots", "Find free calendar slots", date=STRING, duration_minutes=INTEGER, time_window=STRING)
EVENT = tool("create_calendar_event", "Create a calendar event", title=STRING, start_time=STRING, end_time=STRING,
             attendees={"type": "array", "items": STRING})
ASK = {"role": "user", "content": "Schedule a 30-minute sync with Bob on 2026-05-08 afternoon."}
ARGUMENTS = '{"date":"2026-05-08","duration_minutes":30,"time_window":"afternoon"}'
RESULT = {"role": "tool", "tool_call_id": "call_1",
          "content": '{"free_slots":[{"start":"2026-05-08T15:00:00+09:00","end":"2026-05-08T15:30:00+09:00"}],'
                     '"bob_email":"bob@example.com"}'}
CALLED = {"role": "assistant", "content": None, "tool_calls": [call("find_free_slots", ARGUMENTS)]}
WEATHER = tool("weather", city=STRING)
TIME = tool("time", zone=STRING)


def prompt(messages, tools=None, choice=None, tool_format="json"):
    """The text the text service sends to the model (its chat template, then the beginning of a forced call)."""
    p = prepare_tools([ChatMessage(**m) for m in messages], tools, choice, tool_format)
    assert all(m.role in ("system", "user", "assistant") and m.tool_calls is None for m in p.messages)
    text = TOK.apply_chat_template([{"role": m.role, "content": m.content} for m in p.messages], tokenize=False,
                                   add_generation_prompt=True)
    return text + (" " + p.opener if p.opener else "")


# ---------------------------------------------------------------------------------------------- the prompt
def test_the_official_json_example():
    assert prompt([ASK], [SLOTS, EVENT], "required") == FIRST
    assert prompt([ASK, CALLED, RESULT], [SLOTS, EVENT], "required") == SECOND
    spaced = dict(CALLED, tool_calls=[call("find_free_slots", json.dumps(json.loads(ARGUMENTS), indent=1))])
    assert prompt([ASK, spaced, RESULT], [SLOTS, EVENT], "required") == SECOND


def test_the_official_tags_example():
    """huggingface.co/BlinkDL/rwkv7-g1, "closer to training data": several calls, then their results."""
    talk = [{"role": "user", "content": "Go"},
            {"role": "assistant", "content": "", "tool_calls": [call("weather", '{"city":"Oslo"}', "a"),
                                                                call("weather", '{"city":"Rome"}', "b")]},
            {"role": "tool", "tool_call_id": "a", "content": "4"}]
    calls = ('Assistant: <tool_call>\n{"name":"weather","arguments":{"city":"Oslo"}}\n</tool_call>\n'
             '<tool_call>\n{"name":"weather","arguments":{"city":"Rome"}}\n</tool_call>\n\n')
    assert prompt(talk, tool_format="tags") == \
        "User: Go\n\n" + calls + "User: <tool_response>\n4\n</tool_response>\n\nAssistant:"
    talk.append({"role": "tool", "tool_call_id": "b", "content": '{"t":9}'})
    assert prompt(talk, tool_format="tags") == (
        "User: Go\n\n" + calls + "User: <tool_response>\nweather:\n4\n</tool_response>\n"
        '<tool_response>\nweather:\n{"t":9}\n</tool_response>\n\nAssistant:')
    assert prompt(talk[:1], [WEATHER], "required", "tags") == (
        'System: Tools:\n[\n{"name":"weather","arguments":{"city":{"type":"string"}}}\n]\n'
        'Return only a JSON function call.\n\nUser: Go\n\nAssistant: <tool_call>\n{"name":"weather","arguments')
    assert "\nReturn only a JSON function call in <tool_call></tool_call> tags if a function is needed, otherwise " \
        "answer normally.\n\nUser: Go\n\nAssistant:" in prompt(talk[:1], [WEATHER], "auto", "tags")


def test_tool_lines():
    def line(t):
        return prompt([ASK], [t], "required").split("\n")[2]
    assert line(tool("f", "", ["b"], a=STRING, b=INTEGER)) == \
        '{"name":"f","arguments":{"a":{"type":"string"},"b":{"type":"integer"}},"required":["b"]}'
    assert line(tool("f", required=[], a=STRING)) == '{"name":"f","arguments":{"a":{"type":"string"}},"required":[]}'
    assert line({"type": "function", "function": {"name": "f", "description": "Größe\n\n图"}}) == \
        '{"name":"f","description":"Größe\\n\\n图","arguments":{}}'
    refers = tool("f", a={"$ref": "#/$defs/A"})
    refers["function"]["parameters"]["$defs"] = {"A": STRING}
    assert line(refers) == '{"name":"f","arguments":{"a":{"$ref":"#/$defs/A"}},"$defs":{"A":{"type":"string"}}}'


@pytest.mark.parametrize("tool_format", ["json", "tags"])
def test_the_beginning_of_a_forced_call(tool_format):
    """Up to the function's name, and up to its arguments when there is only one: the reply cannot be words, or a call of
    another function then. The model sees the tokens of a call that is written in one piece."""
    def begun(*names):
        return prepare_tools([ChatMessage(**ASK)], [tool(n, x=STRING) for n in names], "required", tool_format).opener
    names = ("f", "get_weather", "browser_mouse_click_xy", "readFile", "mcp__files__read", "web-search", "gpt4", "查天气")
    for name in names:
        call = f'{TOOL_FORMATS[tool_format][0]}\n{{"name":"{name}","arguments":{{"x":"1"}}}}\n'
        for opener in (begun(name), begun(name, "other")):
            assert call.startswith(opener) and TOK.encode(" " + call)[:len(TOK.encode(" " + opener))] == TOK.encode(" " + opener)
        assert begun(name).endswith(f'{{"name":"{name}","arguments') and begun(name, "other").endswith('{"name":"')


def test_the_system_message_and_tool_choice():
    own = [{"role": "system", "content": "You plan.\n\n\nBe short. "}, {"role": "system", "content": "In English."},
           ASK]
    lines = [prompt([ASK], [t], "required").split("\n")[2] for t in (WEATHER, TIME)]
    shown = "Tools:\n[\n" + ",\n".join(lines) + "\n]\n"
    turn = "\n\nUser: " + ASK["content"] + "\n\nAssistant:"
    free = "Return only a JSON function call if a function is needed, otherwise answer normally."
    assert CALL_IF_NEEDED.format("") == free
    tools = [WEATHER, TIME]
    for choice in (None, "auto"):
        assert prompt(own, tools, choice) == "System: You plan.\nBe short.\nIn English.\n" + shown + free + turn
        assert prompt([ASK], tools, choice) == "System: " + shown + free + turn
    assert prompt(own, tools, "none") == prompt(own[:2] + [ASK]) == \
        "System: You plan.\nBe short.\n\nSystem: In English." + turn
    assert prompt([ASK], tools, "none") == turn[2:]
    assert prompt([ASK], tools, named("time")) == \
        "System: Tools:\n[\n" + lines[1] + "\n]\nReturn only a JSON function call." + turn + ' ```json\n{"name":"time","arguments'
    names = [prepare_tools([ChatMessage(**ASK)], tools, c).names for c in ("auto", "required", named("time"), "none")]
    assert names == [["weather", "time"], ["weather", "time"], ["time"], []]


def test_calls_and_results_in_the_conversation():
    talk = [{"role": "user", "content": "Go\r\n\r\nnow"},
            {"role": "assistant", "content": "I look.\n\n", "tool_calls": [
                call("weather", '{"city": "Oslo", "note": "a\\n\\nb"}', "a"), call("time", "", "b"),
                call("time", "{oops", "c")]},
            {"role": "tool", "tool_call_id": "a", "content": "4\n\n\ndegrees\n"},
            {"role": "tool", "tool_call_id": "b", "content": [text_part("12:00"), text_part("noon")]},
            {"role": "tool", "tool_call_id": "c", "content": ""},
            {"role": "assistant", "content": "It is noon."},
            {"role": "user", "content": "And now?"},
            {"role": "assistant", "content": None, "tool_calls": [call("weather", "{}", "a")]},
            {"role": "tool", "tool_call_id": "a", "content": None},
            {"role": "user", "content": "Well?"}]
    text = prompt(talk)
    assert text == (
        "User: Go\nnow\n\n"
        'Assistant: I look.\n```json\n{"name":"weather","arguments":{"city":"Oslo","note":"a\\n\\nb"}}\n```\n'
        '```json\n{"name":"time","arguments":{}}\n```\n```json\n{"name":"time","arguments":"{oops"}\n```\n\n'
        "User: Function output (weather):\n4\ndegrees\nFunction output (time):\n12:00\nnoon\n"
        "Function output (time):\n\nAssistant: It is noon.\n\nUser: And now?\n\n"
        'Assistant: ```json\n{"name":"weather","arguments":{}}\n```\n\nUser: Function output:\n\n'
        "User: Well?\n\nAssistant:")
    assert len(re.split(r"\n\n(?=User: |Assistant:)", text)) == text.count("\n\n") + 1   # empty lines end turns only


@pytest.mark.parametrize("tool_format", ["json", "tags"])
def test_images_in_a_result(tool_format):
    """One user message, its text first, then the image parts as they came."""
    talk = [ChatMessage(**m) for m in (
        ASK, {"role": "assistant", "tool_calls": [call("shot", "{}", "a"), call("shot", "{}", "b")]},
        {"role": "tool", "tool_call_id": "a", "content": [image_part(IMG_A), text_part("Done.")]},
        {"role": "tool", "tool_call_id": "b", "content": [image_part(IMG_B)]})]
    first, second = talk[2].content[0], talk[3].content[0]
    *_, one = prepare_tools(talk[:3], tool_format=tool_format).messages
    *_, two = prepare_tools(talk, tool_format=tool_format).messages
    texts = {"json": ("Function output:\nDone.", "Function output (shot):\nDone.\nFunction output (shot):"),
             "tags": ("<tool_response>\nDone.\n</tool_response>",
                      "<tool_response>\nshot:\nDone.\n</tool_response>\n<tool_response>\nshot:\n</tool_response>")}
    assert [m.role for m in (one, two)] == ["user", "user"]
    assert [p.model_dump() for p in one.content] == [text_part(texts[tool_format][0]), first.model_dump()]
    assert [p.model_dump() for p in two.content] == \
        [text_part(texts[tool_format][1]), first.model_dump(), second.model_dump()]
    asked = ChatMessage(role="user", content=[image_part(IMG_A), text_part("a\n\n\nb"), image_part(IMG_B)])
    kept = prepare_tools([asked], [WEATHER]).messages[-1].content   # a picture stays where it stands in its message
    assert [p.type for p in kept] == ["image_url", "text", "image_url"] and kept[1].text == "a\nb"
    assert asked.content[1].text == "a\n\n\nb"                      # the request itself is not changed


BAD = [   # what is wrong, the fields of the request
    ("tools must be a list", {"tools": {"name": "f"}}),
    (r"tools\[1\] must be", {"tools": [WEATHER, "f"]}),
    (r"tools\[0\] must be", {"tools": [{"name": "f", "parameters": {}}]}),
    (r"tools\[0\] must be", {"tools": [{"type": "function", "function": {"description": "no name"}}]}),
    (r"tools\[0\] must be", {"tools": [{"type": "web_search"}], "tool_choice": "none"}),
    (r"tools\[0\] \(f\): parameters", {"tools": [{"type": "function", "function": {"name": "f", "parameters": "x"}}]}),
    (r"tools\[0\] \(f\): parameters", {"tools": [{"type": "function", "function": {
        "name": "f", "parameters": {"type": "object", "properties": ["a"]}}}]}),
    ("tool_choice must be", {"tools": [WEATHER], "tool_choice": "any"}),
    ("tool_choice must be", {"tools": [WEATHER], "tool_choice": {"type": "function"}}),
    ("tool_choice must be", {"tool_choice": "any"}),
    ("not in tools: 'time'", {"tools": [WEATHER], "tool_choice": named("time")}),
    ("needs tools", {"tool_choice": "required"}),
    ("tool_call_id", {"messages": [ASK, dict(RESULT)]}),
    ("tool_call_id", {"messages": [ASK, CALLED, dict(RESULT, tool_call_id="call_2")]}),
    ("tool_call_id", {"messages": [ASK, CALLED, {"role": "tool", "content": "4"}]}),
    ("tool_format", {"tools": [WEATHER], "tool_format": "xml"}),
    ("response_format", {"tools": [WEATHER], "response_format": {"type": "json_object"}}),
]


# ---------------------------------------------------------------------------------------------- the reply
OSLO = '{"name":"weather","arguments":{"city":"Oslo"}}'
NOON = '{"name": "time", "arguments": {"zone": "```x``` </tool_call> {\\"a\\": [1]} \\u56fe"}}'
REST = OSLO[OSLO.index("arguments") + len("arguments"):]   # what is left to write when only this function is offered
W, T = ("weather", '{"city":"Oslo"}'), ("time", '{"zone":"```x``` </tool_call> {\\"a\\": [1]} 图"}')
REPLIES = [   # reply, its text, its calls
    (f" ```json\n{OSLO}\n```", "", [W]),
    (f"<tool_call>\n{NOON}\n</tool_call>", "", [T]),
    (f" I look.\n```json\n{OSLO}\n```", " I look.", [W]),
    (f"I look. <tool_call>{OSLO}</tool_call>\nDone.", "I look.\nDone.", [W]),
    (f"```json\n{OSLO}\n```\n```json\n{NOON}\n```\n", "", [W, T]),
    (f"<tool_call>\n{OSLO}\n</tool_call>\n```json\n{NOON}\n```", "", [W, T]),
    (f"```json\n[{OSLO},\n {NOON}]\n```", "", [W, T]),
    (f"Both:\n```json\n{OSLO}\n{NOON}\n```", "Both:", [W, T]),
    (f"```json\n{OSLO}", "", [W]),                                          # complete, its fence is not
    (f"```json\n{OSLO}\n``", "", [W]),
    ('```json\n{"name":"time"}\n```', "", [("time", "{}")]),
    ('```json\n{"arguments":"{\\"zone\\": \\"Z\\"}","name":"time"}\n```', "", [("time", '{"zone":"Z"}')]),
    ('```json\n{"name":"time","arguments":{"zone":"a\nb \\ud83d"}}\n```', "", [("time", '{"zone":"a\\nb \\ud83d"}')]),
    # a reply that starts with a call may leave out its fence, or the "json"
    (f" {OSLO}", "", [W]),
    (f"[{OSLO}, {NOON}]", "", [W, T]),
    (f"```\n{NOON}\n```", "", [T]),
    (f"So: {OSLO}", f"So: {OSLO}", []),
    # no calls: every character is text
    (" Hi, 1 < 2, `x` and ``y``: </think> {a} [b]\n", None, []),
    ("```python\nprint({'name': 'time'})\n```\nThat is all.", None, []),
    ('```json\n{"a": [1, {"name": "time"}]}\n```\nThat is all.', None, []),
    ('{"answer": 4, "name": "time"}', None, []),
    ('```json\n{"name":"remove","arguments":{}}\n```\nNot offered.', None, []),
    (f'```json\n[{OSLO}, {{"name":"remove"}}]\n```', None, []),
    ("```json\n[]\n```", None, []),
    ("[1] is a source.", None, []),
    ('```json\n{"name":"time","arguments":{"zone":"Z"}\n```\nA bracket is missing.', None, []),
    ('<tool_call>\n{"name":"time","arguments":{"zone":"Z', None, []),       # cut
    ("```json\n[[[[", None, []),
    ('```json\n{"name":"time","arguments":{"zone":' + "9" * 5000 + "}}\n```", None, []),   # more than Python reads
    ("", None, []),
    (" \n", None, []),
    (f"```json\n{OSLO}\n```\n```json\n{NOON[:30]}", f"\n```json\n{NOON[:30]}", [W]),
    (f'```json\n{{"name": time}}\n```\n```json\n{OSLO}\n```', '```json\n{"name": time}\n```', [W]),
    # thinking, when no reasoning parser takes it out: what is quoted there is no call
    (f"<think>Maybe ```json\n{NOON}\n```?</think>\n```json\n{OSLO}\n```",
     f"<think>Maybe ```json\n{NOON}\n```?</think>", [W]),
    (f"<think>Hm.</think>{OSLO}", "<think>Hm.</think>", [W]),
]


def parse(pieces, thinking=False):
    parser = ToolCallParser(["weather", "time"], thinking)
    text, calls = "", []
    for i, piece in enumerate(pieces):
        more, found = parser.feed(piece, end=i == len(pieces) - 1)
        text += more
        calls += found
        assert parser.count == len(calls)
    assert all(re.fullmatch("call_[0-9a-f]{24}", c.id) for c in calls) and len({c.id for c in calls}) == len(calls)
    return text, [(c.function.name, c.function.arguments) for c in calls]


@pytest.mark.parametrize("reply, text, calls", REPLIES, ids=range(len(REPLIES)))
def test_a_reply_is_told_apart_whatever_its_pieces(reply, text, calls):
    want = reply if text is None else text, calls
    assert parse([reply]) == want
    tokens = [TOK.decode([t]) for t in TOK.encode(reply)]
    if "�" not in "".join(tokens):
        assert parse(tokens or [""]) == want
    if len(reply) < 1000:
        assert parse(list(reply) or [""]) == want
    rng = random.Random(0)
    for _ in range(20):
        cuts = sorted(rng.sample(range(len(reply) + 1), min(len(reply), rng.randint(0, 8))))
        assert parse([reply[a:b] for a, b in zip([0, *cuts], [*cuts, len(reply)])]) == want, cuts


def test_text_is_passed_on_at_once():
    """Only an end that may begin a call waits, until it is clear; so does what may be a call."""
    def out(*pieces):
        parser = ToolCallParser(["weather", "time"])
        return [parser.feed(p)[0] for p in pieces]
    assert out(" The", " sky", ",", " 1", " <", " 2", " `", "a", "`", ".", " B") == \
        [" The", " sky", ",", " 1", "", " < 2", "", " `a", "", "`.", " B"]
    assert out("```", "python", "\n", "x = {}", "\n", "```") == ["", "```python", "", "\nx = {}", "", ""]
    assert out("{", '"answer', '": 4}') == ["", '{"answer', '": 4}']
    assert out("```json", "\n{", '"name": "rm", ', '"arguments": {', "}}", "\nNo") == \
        ["", "", "", "", '```json\n{"name": "rm", "arguments": {}}', "\nNo"]
    assert out("```json", '\n{"name": "time"', "\n```", "\nNo") == ["", "", '```json\n{"name": "time"', "\n```\nNo"]
    assert parse(["I ", f"quote {OSLO}", f"<tool_call>{OSLO}</tool_call></thi", f"nk>{OSLO}"], thinking=True) == \
        (f"I quote {OSLO}<tool_call>{OSLO}</tool_call></think>", [W])


# ---------------------------------------------------------------------------------------------- the services
@pytest.fixture(scope="module")
def client(rand, tmp_path_factory):  # noqa: F811
    """One server with both services: the text model "tiny" and the vision reader "reader"."""
    path = tiny_model_dir(tmp_path_factory.mktemp("tools") / "model")
    app = create_app(models=[ModelConfig(name="tiny", path=str(path), device="cpu", dtype="fp32", max_batch_size=4)],
                     reader_runners={"reader": ReaderRunner(rand)}, cache_config=CACHE)
    with TestClient(app) as client:
        for name in ("tiny", "reader"):   # the replies of these tests are written in the fence; the default is "tags"
            service(name).tool_format = "json"
        yield client


def service(name):
    return api_server.model_manager.get_loaded_model(name).chat_service


@pytest.fixture
def writes(client, monkeypatch):
    """writes(model, *replies): the model writes these, one per sequence, each to the end of its turn; returns the list
    its engine's add_request calls go to. by_byte: every token is one byte."""
    def setup(name, *replies, by_byte=False):
        engine, seen, scripts, todo = service(name).engine, [], {}, list(replies)
        add = type(engine).add_request.__get__(engine)

        def script(seqs, logits):
            for seq, row in zip(seqs, logits):
                if seq.seq_id not in scripts:
                    text = todo.pop(0)
                    scripts[seq.seq_id] = ([TOK.token2idx[bytes([b])] for b in text.encode()] if by_byte
                                           else TOK.encode(text)) + [261]
                else:
                    wanted, got = scripts[seq.seq_id], seq.generated_tokens[-1]
                    if got == wanted[0] or wanted[0] == 261:    # an end that a guard refuses is not wanted again
                        del wanted[0]
                    elif TOK.idx2token[wanted[0]].startswith(TOK.idx2token[got]):       # a guard let part of it come
                        wanted[:1] = TOK.encode(TOK.idx2token[wanted[0]][len(TOK.idx2token[got]):].decode())
                row.zero_()
                row[scripts[seq.seq_id][0]] = 10
            RWKVEngine._mask_logits(seqs, logits)

        async def add_request(seq_id, prompt, sampling_params, **kw):
            seen.append((prompt, sampling_params, kw))
            return await add(seq_id, prompt, sampling_params, **kw)

        monkeypatch.setattr(engine, "_mask_logits", script)
        monkeypatch.setattr(engine, "add_request", add_request)
        return seen
    return setup


def post(client, model, messages, stream=False, status=200, **kw):
    response = client.post(CHAT, json={"model": model, "messages": messages, "temperature": 0, "max_tokens": 400,
                                       "stream": stream, **kw})
    assert response.status_code == status, response.text
    return response


def collect(client, model, messages, n=1, **kw):
    """[(content, reasoning, calls, finish_reason)] per choice, the same from the response and from its stream, and the
    response."""
    body = post(client, model, messages, n=n, **kw).json()
    whole = []
    for choice in body["choices"]:
        message = choice["message"]
        calls = message.get("tool_calls")
        assert calls is None or all(re.fullmatch("call_[0-9a-f]{24}", c["id"]) for c in calls)
        whole.append((message["content"], message["reasoning_content"],
                      [tuple(c["function"].values()) for c in calls or []], choice["finish_reason"]))
    parts = [["", "", [], None] for _ in range(n)]
    events = [line[6:] for line in post(client, model, messages, n=n, stream=True, **kw).text.split("\n") if line]
    assert events.pop() == "[DONE]"
    for event in map(json.loads, events[1:]):
        for choice in event["choices"]:
            part, delta = parts[choice["index"]], choice["delta"]
            assert part[3] is None                              # nothing comes after the finish_reason
            part[0] += delta["content"] or ""
            part[1] += delta["reasoning_content"] or ""
            for c in delta.get("tool_calls", []):
                assert c["index"] == len(part[2]) and c["type"] == "function" and c["id"].startswith("call_")
                part[2].append(tuple(c["function"].values()))
            part[3] = choice["finish_reason"]
    assert [tuple(p) for p in parts] == [(c or "", r or "", calls, reason) for c, r, calls, reason in whole]
    return whole, body


def test_a_forced_call_of_the_text_service(client, writes):
    """The official example over HTTP, and the turn after it, built from the reply and starting with its prompt."""
    reply = f'find_free_slots","arguments":{ARGUMENTS}}}\n```'
    for by_byte in (False, True):
        seen = writes("tiny", reply, reply, by_byte=by_byte)
        got, body = collect(client, "tiny", [ASK], tools=[SLOTS, EVENT], tool_choice="required")
        assert got == [(None, None, [("find_free_slots", ARGUMENTS)], "tool_calls")]
        assert [s[0] for s in seen] == [TOK.encode(FIRST)] * 2
        assert body["usage"]["prompt_tokens"] == len(TOK.encode(FIRST))
    message = body["choices"][0]["message"]
    assert message == {"role": "assistant", "content": None, "reasoning_content": None, "name": None, "tool_calls": [
        call("find_free_slots", ARGUMENTS, message["tool_calls"][0]["id"])]}
    seen = writes("tiny", reply)
    result = dict(RESULT, tool_call_id=message["tool_calls"][0]["id"], content=[text_part(RESULT["content"])])
    post(client, "tiny", [ASK, message, result], tools=[SLOTS, EVENT], tool_choice="required")
    assert seen[0][0] == TOK.encode(SECOND) and seen[0][0][:len(TOK.encode(FIRST))] == TOK.encode(FIRST)


@pytest.mark.parametrize("model", ["tiny", "reader"])
def test_free_calls_of_both_services(client, writes, model, monkeypatch):
    tools, both = [WEATHER, TIME], [W, T]

    def replies(*texts, n=1, **kw):
        writes(model, *texts, *texts)   # the response and its stream
        got, _ = collect(client, model, [ASK], n=n, tools=tools, **kw)
        return got if n > 1 else got[0]
    fenced = f" Both.\n```json\n{OSLO}\n```\n```json\n{NOON}\n```"
    assert replies(" It is\nnoon.") == (" It is\nnoon.", None, [], "stop")
    assert replies(fenced) == (" Both.", None, both, "tool_calls")
    assert replies(f"<tool_call>\n{OSLO}\n</tool_call>") == (None, None, [W], "tool_calls")
    assert replies(fenced, "No.", f"```json\n{OSLO}\n```", n=3) == [
        (" Both.", None, both, "tool_calls"), ("No.", None, [], "stop"), (None, None, [W], "tool_calls")]
    # a client's stop string ends the reply wherever it is: at the end of a call, or inside the second one
    assert replies(f"```json\n{OSLO}\n``` and more", stop=" and") == (None, None, [W], "tool_calls")
    assert replies(fenced, stop=["Rome", "time"]) == (' Both.\n```json\n{"name": "', None, [W], "tool_calls")
    # a call that max_tokens cuts is text, and "length" stays what it is beside a complete one
    half = TOK.encode(f"```json\n{OSLO}\n```")[:9]
    assert replies(TOK.decode(half) + "never", max_tokens=9) == (TOK.decode(half), None, [], "length")
    assert replies(f"```json\n{OSLO}\n``` and more", max_tokens=len(TOK.encode(f"```json\n{OSLO}\n``` and"))) == \
        (" and", None, [W], "length")
    # thinking first, then the call
    monkeypatch.setattr(service(model), "reasoning_parser", ReasoningParserManager.get_parser("deepseek_r1"))
    assert replies(f"<think>Use ```json\n{NOON}\n```?</think>\n```json\n{OSLO}\n```") == \
        (None, f"Use ```json\n{NOON}\n```?", [W], "tool_calls")
    tags = '{"name":"time","arguments":{"zone":"<think>a</think>b"}}'       # no reasoning, but what the call is about
    assert replies(f"I look.\n```json\n{tags}\n```") == \
        ("I look.", None, [("time", '{"zone":"<think>a</think>b"}')], "tool_calls")
    assert replies("Tags are <think>a</think>b.") == ("Tags are <think>a</think>b.", None, [], "stop")
    assert replies("") == ("", None, [], "stop")


@pytest.mark.parametrize("model", ["tiny", "reader"])
def test_offered_tools_do_not_delay_ordinary_text(client, writes, model):
    """The text a client can see grows by the same steps (white space alone waits for what follows it)."""
    def steps(**fields):
        writes(model, " It is noon: 12:00, {or so}.")
        events = post(client, model, [ASK], stream=True, **fields).text.split("\n\n")[:-2]
        pieces = [json.loads(e[len("data: "):])["choices"][0]["delta"]["content"] for e in events]
        return list(dict.fromkeys("".join(pieces[:i + 1]).rstrip() for i in range(len(pieces))))
    assert steps(tools=[WEATHER, TIME]) == steps() and len(steps()) > 10


def test_forced_calls_of_the_vision_service(client, writes, monkeypatch):
    """The call is opened after the forced ">" of the reader's prompt, and in its State Cache key: the next turn, with
    the call and its result (a picture) in the conversation, starts from the state after this prompt."""
    runner = service("reader").runner
    look = [{"role": "user", "content": [text_part("Weather\n\nhere?"), image_part(IMG_A)]}]
    fence = TOK.encode(OPEN + 'weather","arguments')
    turn = prepare_tools([ChatMessage(**m) for m in look], [WEATHER], "required", "json").messages
    keys = runner.render(turn, False, True, "last").keys + fence
    seen = writes("reader", f"{REST}\n```", f"{REST}\n```")
    got, body = collect(client, "reader", look, tools=[WEATHER], tool_choice="required")
    assert got == [(None, None, [W], "tool_calls")]
    assert body["usage"]["prompt_tokens"] == runner.render(turn, False, True, "last").positions + len(fence)
    for prompt_ids, params, kw in seen:
        assert list(prompt_ids) == [63] + fence and kw["cache_key"] == keys and kw["cached_state"] is not None
        assert params["stop"] == ["\n\n"] and params["stop_token_ids"] == [0]

    message = body["choices"][0]["message"]
    talk = look + [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"],
                             "content": [text_part("Radar:"), image_part(IMG_B)]}]
    seen = writes("reader", "Rain.")
    hits = []
    lookup = service("reader").state_cache.lookup
    monkeypatch.setattr(service("reader").state_cache, "lookup", lambda k: hits.append(lookup(k)) or hits[-1])
    answer = post(client, "reader", talk, tools=[WEATHER], tool_choice=named("weather"), tool_guard=False).json()["choices"][0]
    assert (answer["message"]["content"], answer["finish_reason"]) == (OPEN + 'weather","argumentsRain.', "stop")   # not a call after all
    # the picture came after its question: the service says it again behind the result (test_vision_reader_ask_again.py)
    asked = prepare_tools(ask_again([ChatMessage(**m) for m in talk], TOK), [WEATHER], "required", "json").messages
    assert asked[-2].content[0].text == "Function output:\nRadar:" and len(asked[-2].content) == 2
    assert asked[-1].content[0].text == "Weather\nhere?"
    assert seen[0][2]["cache_key"] == runner.render(asked, False, True, "last").keys + fence
    assert seen[0][2]["cache_key"][:len(keys)] == keys and hits[0][0] == len(keys)


@pytest.mark.parametrize("parser", [None, "deepseek_r1"])
@pytest.mark.parametrize("closes", ["model", "budget", "guard"])
def test_a_forced_call_after_the_thinking(client, writes, monkeypatch, parser, closes):
    """The prompt opens a think block: the call is opened when the block closes, whether the model does it, the budget
    is used up, or the model ends its turn inside the block. The script never writes the beginning of the call, and its
    '</think>"' has the token '>"': the beginning goes between."""
    assert REST.startswith('"') and TOK.idx2token[TOK.encode('</think>"')[2]] == b'>"'
    monkeypatch.setattr(service("reader"), "reasoning_parser", parser and ReasoningParserManager.get_parser(parser))
    thought = "It is raining"
    fields = {"tools": [WEATHER], "tool_choice": "required", "chat_template_kwargs": {"enable_thinking": True}}
    if closes == "budget":
        fields["thinking_budget"] = len(TOK.encode(thought))
    for tool_format, (_, end) in TOOL_FORMATS.items():
        reply = thought + {"model": "</think>", "budget": "", "guard": "\n\n"}[closes] + f"{REST}\n{end}"
        seen = writes("reader", *[reply] * 4)
        got, _ = collect(client, "reader", [ASK], n=2, tool_format=tool_format, **fields)
        assert got == [(None, thought, [W], "tool_calls") if parser else
                       (thought + "</think>", None, [W], "tool_calls")] * 2
        assert all(TOK.decode(list(prompt_ids)).endswith("\n\nAssistant: <think>") for prompt_ids, _, _ in seen)
        assert [params["enforcer"].guards[0].closed_by for _, params, _ in seen] == [closes] * 4


@pytest.mark.parametrize("message, fields", BAD, ids=range(len(BAD)))
def test_invalid_requests_are_http_400(client, message, fields, monkeypatch):
    monkeypatch.setattr(async_serving_chat, "is_structured_output_available", lambda: True)   # its package may be missing
    monkeypatch.setattr(async_serving_chat, "create_enforcer", lambda *args, **kw: object())
    for model in ("tiny", "reader"):
        for stream in (False, True):
            body = post(client, model, **{"messages": [ASK], "stream": stream, "status": 400, **fields}).json()
            assert re.search(message, body["message"]) and body["type"] == "invalid_request_error", body
    text_only = post(client, "tiny", [ASK, CALLED, dict(RESULT, content=[image_part(IMG_A)])], status=400).json()
    assert "vision model" in text_only["message"]


# ---------------------------------------------------------------------------------------------- without tools
def test_a_request_without_tools_is_served_as_before(client, writes, monkeypatch):
    """The prompt's text and token ids, the sampling parameters and the JSON, down to the byte, for both services; the
    fields of a client that has no tools to offer change nothing; no code of rwkvserve.api.tools runs but the question
    whether there are any."""
    def never(*args, **kw):
        raise AssertionError("a request without tools came here")
    monkeypatch.setattr(async_serving_chat, "prepare_tools", never)
    monkeypatch.setattr(async_serving_chat, "ToolCallParser", never)
    talk = [{"role": "system", "content": "Be  brief.\n\n\nPlease."}, {"role": "user", "content": "Hi\r\n\r\nthere "},
            {"role": "assistant", "content": f"```json\n{OSLO}\n```"}, {"role": "user", "content": "Bye"}]
    text = "System: Be  brief.\n\n\nPlease.\n\nUser: Hi\r\n\r\nthere\n\n" \
        f"Assistant: ```json\n{OSLO}\n```\n\nUser: Bye\n\nAssistant:"
    reply = f" ```json\n{OSLO}\n```\n"            # what would be a call if there were tools
    runner = service("reader").runner
    keys = runner.render([ChatMessage(**m) for m in talk], False, True, "last").keys
    expected = {"tiny": (TOK.encode(text), {"stop": [], "stop_token_ids": []}),
                "reader": (keys, {"stop": ["\n\n"], "stop_token_ids": [0]})}
    content = json.dumps(reply)
    whole = ('{"id":"ID","object":"chat.completion","created":0,"model":"%s","choices":[{"index":0,"message":{"role":'
             '"assistant","content":%s,"reasoning_content":null,"name":null},"finish_reason":"stop"}],"usage":'
             '{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}}')
    chunk = ('data: {"id":"ID","object":"chat.completion.chunk","created":0,"model":"%s","choices":[{"index":0,"delta":'
             '{"role":%s,"content":%s,"reasoning_content":null},"finish_reason":%s}]}\n\n')
    ends = [len(TOK.decode(TOK.encode(reply)[:i + 1])) for i in range(len(TOK.encode(reply)))]
    assert len(ends) > 10

    def fixed(response):
        return re.sub(r'"created":\d+', '"created":0', re.sub(r'"id":"[^"]+"', '"id":"ID"', response.text))
    for model, (ids, stops) in expected.items():
        for fields in ({}, {"tools": None, "tool_choice": None}, {"tools": [], "tool_choice": "auto"},
                       {"tool_choice": "none", "tool_format": "tags"}):
            seen = writes(model, reply, reply)
            n = len(TOK.encode(reply)) + 1
            got = fixed(client.post(CHAT, json={"model": model, "messages": talk, **fields}))
            assert got == whole % (model, content, len(ids), n, len(ids) + n)
            got = fixed(client.post(CHAT, json={"model": model, "messages": talk, "stream": True, **fields}))
            cuts = [e - (model == "reader") for e in ends]    # one character waits: it may begin the reader's "\n\n"
            assert got == chunk % (model, '"assistant"', '""', "null") + "".join(
                chunk % (model, "null", json.dumps(reply[a:b]), "null") for a, b in zip([0, *cuts], cuts)) + \
                chunk % (model, "null", json.dumps(reply[cuts[-1]:]), '"stop"') + "data: [DONE]\n\n"
            for prompt_ids, params, kw in seen:
                assert list(prompt_ids) == ids and set(kw) == {"output_queue"}
                assert params == {"max_tokens": 100, "temperature": 1.0, "top_p": 0.95, "top_k": 100,
                                  "logit_bias": None, "enforcer": None, "repetition_detection": None, **stops}


# ---------------------------------------------------------------------------------------------- the call guard
WRONG = '{"name":"weather","arguments":{"town":"Oslo"}}'       # the argument is called city


@pytest.fixture
def wishes(client, monkeypatch):
    """wishes(model, *texts): the model writes the first of these texts that goes on from what it has said, and has the
    others in mind: what a guard refuses gives way to the next one. Returns the guards of its replies."""
    def setup(name, *texts):
        engine, guards = service(name).engine, []

        def script(seqs, logits):
            for seq, row in zip(seqs, logits):
                if not seq.generated_tokens:
                    guards.append(seq.enforcer)
                said = TOK.decode(seq.generated_tokens)
                row.zero_()
                for k, text in enumerate(t[len(said):] + "\n\n" for t in texts if t.startswith(said)):
                    row[TOK.encode(text)[0]] = max(row[TOK.encode(text)[0]], 10 - k)
            RWKVEngine._mask_logits(seqs, logits)
        monkeypatch.setattr(engine, "_mask_logits", script)
        return guards
    return setup


@pytest.mark.parametrize("model", ["tiny", "reader"])
def test_a_free_call_is_guarded_from_the_tag_on(client, wishes, model):
    """The model writes an argument the function does not have: with the guard the client gets a call it can run, without
    it (the server's setting or the request's field) what the model wrote. Text and other JSON are left alone."""
    before = "" if model == "reader" else " "            # the reader's prompt ends with ">", the text model's with ":"
    wrong, right = (f"{before}Look.\n<tool_call>\n{c}\n</tool_call>" for c in (WRONG, OSLO))

    def got(*texts, **kw):
        guards = wishes(model, *texts)
        choice = post(client, model, [ASK], tools=[WEATHER], tool_format="tags", **kw).json()["choices"][0]
        calls = [json.loads(c["function"]["arguments"]) for c in choice["message"].get("tool_calls") or []]
        return (choice["message"]["content"] or "").strip(), calls, guards[0]
    text, calls, guard = got(wrong, right)
    assert (text, calls) == ("Look.", [{"city": "Oslo"}]) and guard is not None
    assert got(wrong, right, tool_guard=False) == ("Look.", [{"town": "Oslo"}], None)
    service(model).tool_guard = False
    try:
        assert got(wrong, right)[1:] == ([{"town": "Oslo"}], None)
        assert got(wrong, right, extra_body={"tool_guard": True})[1] == [{"city": "Oslo"}]
    finally:
        service(model).tool_guard = True
    other = '```json\n{"name": "Alice", "town": "Oslo"}\n```\nThat is all.'
    assert got(before + other)[:2] == (other, []) and got(right)[:2] == ("Look.", [{"city": "Oslo"}])
    assert "tool_guard" in post(client, model, [ASK], tools=[WEATHER], tool_guard="no", status=400).text


def test_the_guards_of_a_conversation_are_made_once(client, writes, monkeypatch):
    sets = service("tiny")._call_sets
    sets.clear()
    for tools in ([WEATHER], [WEATHER], [WEATHER, EVENT], [WEATHER]):
        writes("tiny", f"<tool_call>\n{OSLO}\n</tool_call>")
        post(client, "tiny", [ASK], tools=tools, tool_format="tags")
    assert len(sets) == 2 and [len(s.grammar.functions) for s in sets.values()] == [2, 1]
    monkeypatch.setattr(async_serving_chat, "CALL_SETS", 1)
    writes("tiny", "No.")
    post(client, "tiny", [ASK], tools=[SLOTS], tool_format="tags")
    assert len(sets) == 2 and list(sets.values())[-1].grammar.functions.keys() == {b"find_free_slots"}   # the oldest went


# ---------------------------------------------------------------------------------------------- the setting
def test_the_setting(client, writes, tmp_path, monkeypatch):
    request = {"tools": [WEATHER], "tool_choice": "required"}
    fence, tag = (TOK.encode(f' {begin}\n{{"name":"weather","arguments') for begin in ("```json", "<tool_call>"))
    for server, fields, end in (("json", {}, fence), ("json", {"tool_format": "tags"}, tag),
                                ("json", {"extra_body": {"tool_format": "tags"}}, tag), ("tags", {}, tag),
                                ("tags", {"tool_format": None}, tag), ("tags", {"tool_format": "json"}, fence)):
        monkeypatch.setattr(service("tiny"), "tool_format", server)
        seen = writes("tiny", REST)
        got = post(client, "tiny", [ASK], **request, **fields).json()["choices"][0]
        assert seen[0][0][-len(end):] == end and got["finish_reason"] == "tool_calls", (server, fields)

    # ModelConfig -> the services, in this process and in data-parallel workers
    path = tiny_model_dir(tmp_path / "model")
    manager = ModelManager(cache_config={"cache_level": "none"})
    for value in ("json", "tags"):
        config = ModelConfig(name=f"text-{value}", path=str(path), device="cpu", dtype="fp32", tool_format=value)
        assert manager.load_model(config).chat_service.tool_format == value
        config = ModelConfig(name=f"reader-{value}", path="", device="cpu", tool_format=value)
        loaded = manager.register_reader_runner(config.name, service("reader").runner, config=config)
        assert loaded.chat_service.tool_format == value
        config = ModelConfig(name="dp", path=str(path), device="cpu", gpu_ids=[0, 1], tool_format=value)
        assert DataParallelEngine.from_config(config, device="cpu").worker_config.tool_format == value
    for value in (True, False):
        config = ModelConfig(name=f"guard-{value}", path=str(path), device="cpu", dtype="fp32", tool_guard=value)
        assert manager.load_model(config).chat_service.tool_guard is value
        config = ModelConfig(name="dp", path=str(path), device="cpu", gpu_ids=[0, 1], tool_guard=value)
        assert DataParallelEngine.from_config(config, device="cpu").worker_config.tool_guard is value
    assert ModelConfig(name="m", path="p").tool_guard is True
    with pytest.raises(ValueError, match="tool_guard"):
        ModelConfig(name="m", path="p", tool_guard="yes")
    assert ModelConfig(name="m", path="p").tool_format == "tags"
    for bad in ("xml", None, True):
        with pytest.raises(ValueError, match="tool_format"):
            ModelConfig(name="m", path="p", tool_format=bad)

    # YAML and the command line: a flag overrides the file
    import rwkvserve.cli.serve as serve
    seen = []

    def fake_create_app(models=None, **kwargs):
        seen.append([m.tool_format for m in models] + [m.tool_guard for m in models if not m.tool_guard])
        raise KeyboardInterrupt   # main() stops here: "Server stopped", exit code 0
    monkeypatch.setattr(serve, "create_app", fake_create_app)
    file = tmp_path / "models.yaml"
    file.write_text(yaml.safe_dump({"models": [{"name": "a", "path": str(path), "tool_format": "json"},
                                               {"name": "b", "path": str(path)}]}))
    for argv in (["--model-config", str(file)], ["--model-config", str(file), "--tool-format", "json"],
                 ["--model-path", str(path)], ["--model-path", str(path), "--tool-format", "json"],
                 ["--model-path", str(path), "--no-tool-guard"], ["--model-path", str(path), "--tool-guard"]):
        monkeypatch.setattr(sys, "argv", ["rwkvserve", "--device", "cpu", *argv])
        assert serve.main() == 0
    assert seen == [["json", "tags"], ["json", "json"], ["tags"], ["json"], ["tags", False], ["tags"]]


def test_calls_come_through_the_data_parallel_service_and_the_request_log(client, writes, tmp_path, monkeypatch):
    writes("tiny", f" Look.\n```json\n{OSLO}\n```", f" Look.\n```json\n{OSLO}\n```")
    body = post(client, "tiny", [ASK], tools=[WEATHER]).json()
    again = _response(ChatCompletionResponse(**body).model_dump(), ChatCompletionResponse)   # what a worker sends back
    assert json.loads(again.model_dump_json()) == body
    monkeypatch.setattr(api_server, "request_logger", RequestLogger(str(tmp_path)))
    post(client, "tiny", [ASK], stream=True, tools=[WEATHER])
    logged, = (tmp_path / "chat_completions").iterdir()     # null content in a chunk used to lose the whole entry
    logged = json.loads(logged.read_text())
    assert logged["response"]["assembled_content"] == " Look." and logged["request"]["tools"] == [WEATHER]
